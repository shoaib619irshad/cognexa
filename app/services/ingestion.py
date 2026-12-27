import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import AsyncSessionLocal
from app.models import Document, DocumentChunk, DocumentStatus, IngestionJob
from app.services.chunker import chunk_pages
from app.services.document_parser import DocumentExtractionError, extract_text
from app.services.embeddings import (
    EmbeddingProvider,
    ProviderConfigurationError,
    get_embedding_provider,
)
from app.services.storage import DocumentValidationError, read_document_file
from app.services.vector_store import VectorRecord, VectorStore, get_vector_store

logger = logging.getLogger(__name__)


def _build_vector_metadata(
    document: Document,
    chunk_index: int,
    page_number: int | None,
    content_hash: str,
    content: str,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "document_id": str(document.id),
        "workspace_id": str(document.workspace_id),
        "filename": document.filename,
        "chunk_index": chunk_index,
        "content_hash": content_hash,
        "text": content,
    }
    # Pinecone rejects null metadata values, so include page_number only when present.
    if page_number is not None:
        metadata["page_number"] = page_number
    return metadata


async def _mark_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
    job_id: uuid.UUID,
    error_code: str,
    error_message: str,
) -> None:
    safe_message = error_message[:500]
    now = datetime.now(UTC)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        job = await session.get(IngestionJob, job_id)
        if document is not None:
            document.status = DocumentStatus.FAILED.value
        if job is not None:
            job.status = DocumentStatus.FAILED.value
            job.error_code = error_code[:64]
            job.error_message = safe_message
            job.completed_at = now
        await session.commit()


async def process_document_ingestion(
    document_id: uuid.UUID,
    job_id: uuid.UUID,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    storage_dir: Path | None = None,
) -> None:
    """Run extract -> clean -> chunk -> embed -> upsert in its own DB session."""
    factory = session_factory or AsyncSessionLocal

    try:
        async with factory() as session:
            document = await session.get(Document, document_id)
            job = await session.get(IngestionJob, job_id)
            if document is None or job is None:
                return

            document.status = DocumentStatus.PROCESSING.value
            job.status = DocumentStatus.PROCESSING.value
            job.attempt_count += 1
            job.started_at = datetime.now(UTC)
            job.completed_at = None
            job.error_code = None
            job.error_message = None
            await session.commit()

            storage_key = document.storage_key
            workspace_id = document.workspace_id
            filename = document.filename
            extension = Path(filename).suffix.lower()

            old_chunk_result = await session.execute(
                select(DocumentChunk.vector_id).where(
                    DocumentChunk.document_id == document_id
                )
            )
            old_vector_ids = list(old_chunk_result.scalars().all())

        raw_bytes = read_document_file(storage_key, base_dir=storage_dir)
        pages = extract_text(raw_bytes, extension)
        chunks = chunk_pages(document_id, pages)
        if not chunks:
            raise DocumentExtractionError(
                code="EMPTY_DOCUMENT",
                message="No usable text chunks could be produced from this document.",
            )

        embedder = embedding_provider or get_embedding_provider()
        store = vector_store or get_vector_store()

        embeddings = await embedder.embed_documents([c.content for c in chunks])
        if len(embeddings) != len(chunks):
            raise RuntimeError("Embedding count did not match chunk count")

        doc_stub = Document(
            id=document_id,
            workspace_id=workspace_id,
            filename=filename,
            storage_key=storage_key,
            checksum="",
        )
        records = [
            VectorRecord(
                id=chunk.vector_id,
                values=vector,
                metadata=_build_vector_metadata(
                    document=doc_stub,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    content_hash=chunk.content_hash,
                    content=chunk.content,
                ),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]

        namespace = str(workspace_id)
        await store.upsert(namespace=namespace, vectors=records)

        # Clean up any extra vectors left behind by an earlier attempt with more chunks.
        new_vector_id_set = {chunk.vector_id for chunk in chunks}
        stale_vector_ids = [vid for vid in old_vector_ids if vid not in new_vector_id_set]
        if stale_vector_ids:
            await store.delete_ids(namespace=namespace, vector_ids=stale_vector_ids)

        async with factory() as session:
            document = await session.get(Document, document_id)
            job = await session.get(IngestionJob, job_id)
            if document is None or job is None:
                # Document was deleted while indexing; clean up newly written vectors.
                await store.delete_ids(
                    namespace=namespace,
                    vector_ids=[r.id for r in records],
                )
                return

            await session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            session.add_all(
                [
                    DocumentChunk(
                        document_id=document_id,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        vector_id=chunk.vector_id,
                        content_hash=chunk.content_hash,
                    )
                    for chunk in chunks
                ]
            )
            document.status = DocumentStatus.READY.value
            document.embedding_version = embedder.model_name
            job.status = DocumentStatus.READY.value
            job.completed_at = datetime.now(UTC)
            await session.commit()

    except (
        DocumentExtractionError,
        DocumentValidationError,
        ProviderConfigurationError,
    ) as exc:
        logger.warning(
            "Document ingestion failed (document_id=%s, code=%s)",
            document_id,
            exc.code,
        )
        await _mark_failed(factory, document_id, job_id, exc.code, exc.message)
    except FileNotFoundError:
        logger.warning(
            "Document ingestion failed (document_id=%s, code=FILE_NOT_FOUND)",
            document_id,
        )
        await _mark_failed(
            factory,
            document_id,
            job_id,
            "FILE_NOT_FOUND",
            "Stored source file could not be found.",
        )
    except Exception as exc:
        logger.exception(
            "Unexpected error during document ingestion (document_id=%s, error=%s)",
            document_id,
            type(exc).__name__,
        )
        await _mark_failed(
            factory,
            document_id,
            job_id,
            "INGESTION_FAILED",
            f"Ingestion failed due to an unexpected error ({type(exc).__name__}).",
        )
