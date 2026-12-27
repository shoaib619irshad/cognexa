import logging
import uuid
from collections.abc import Callable
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import func, select

from pathlib import Path

from app.api.deps import AdminUser, CurrentUser, DbSession
from app.models import Document, DocumentChunk, DocumentStatus, IngestionJob, UserRole
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
    IngestionJobResponse,
)
from app.services.ingestion import process_document_ingestion
from app.services.storage import (
    DocumentValidationError,
    build_storage_key,
    delete_document_file,
    read_document_file,
    save_document_file,
    validate_upload,
)
from app.services.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def get_vector_store_factory() -> Callable[[], VectorStore]:
    """Return a lazy VectorStore factory (easy to override in tests)."""
    return get_vector_store


VectorStoreFactory = Annotated[
    Callable[[], VectorStore],
    Depends(get_vector_store_factory),
]


def _to_document_response(
    document: Document,
    *,
    chunk_count: int = 0,
    latest_job: IngestionJob | None = None,
) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        workspace_id=document.workspace_id,
        uploaded_by=document.uploaded_by,
        filename=document.filename,
        checksum=document.checksum,
        status=DocumentStatus(document.status),
        embedding_version=document.embedding_version,
        chunk_count=chunk_count,
        latest_job=(
            IngestionJobResponse.model_validate(latest_job)
            if latest_job is not None
            else None
        ),
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


async def _get_workspace_document(
    db: DbSession,
    document_id: uuid.UUID,
    workspace_id: uuid.UUID,
) -> Document:
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.workspace_id == workspace_id,
        )
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return document


async def _load_document_stats(
    db: DbSession,
    document_ids: list[uuid.UUID],
) -> tuple[dict[uuid.UUID, int], dict[uuid.UUID, IngestionJob]]:
    if not document_ids:
        return {}, {}

    count_result = await db.execute(
        select(DocumentChunk.document_id, func.count(DocumentChunk.id))
        .where(DocumentChunk.document_id.in_(document_ids))
        .group_by(DocumentChunk.document_id)
    )
    chunk_counts = {doc_id: int(count) for doc_id, count in count_result.all()}

    jobs_result = await db.execute(
        select(IngestionJob)
        .where(IngestionJob.document_id.in_(document_ids))
        .order_by(IngestionJob.created_at.desc())
    )
    latest_jobs: dict[uuid.UUID, IngestionJob] = {}
    for job in jobs_result.scalars().all():
        latest_jobs.setdefault(job.document_id, job)

    return chunk_counts, latest_jobs


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    admin_user: AdminUser,
    db: DbSession,
    file: UploadFile = File(...),
) -> DocumentUploadResponse:
    """Upload a PDF or TXT document (admin only) and queue background indexing."""
    content = await file.read()
    try:
        validated = validate_upload(file.filename, content)
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from None

    dup_result = await db.execute(
        select(Document).where(
            Document.workspace_id == admin_user.workspace_id,
            Document.checksum == validated.checksum,
        )
    )
    if dup_result.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An identical document already exists in this workspace.",
        )

    document_id = uuid.uuid4()
    storage_key = build_storage_key(
        admin_user.workspace_id,
        document_id,
        validated.extension,
    )
    save_document_file(storage_key, validated.content)

    document = Document(
        id=document_id,
        workspace_id=admin_user.workspace_id,
        uploaded_by=admin_user.id,
        filename=validated.filename,
        storage_key=storage_key,
        checksum=validated.checksum,
        status=DocumentStatus.PENDING.value,
    )
    job = IngestionJob(
        document_id=document_id,
        status=DocumentStatus.PENDING.value,
    )
    db.add(document)
    db.add(job)

    try:
        await db.commit()
    except Exception:
        await db.rollback()
        delete_document_file(storage_key)
        raise

    await db.refresh(document)
    await db.refresh(job)

    background_tasks.add_task(process_document_ingestion, document.id, job.id)

    job_response = IngestionJobResponse.model_validate(job)
    return DocumentUploadResponse(
        document=_to_document_response(document, chunk_count=0, latest_job=job),
        job=job_response,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentListResponse:
    """List documents belonging to the authenticated user's workspace.

    Employees see only ready documents; admins see all statuses.
    """
    stmt = select(Document).where(Document.workspace_id == current_user.workspace_id)
    if current_user.role != UserRole.ADMIN.value:
        stmt = stmt.where(Document.status == DocumentStatus.READY.value)
    stmt = stmt.order_by(Document.created_at.desc())

    result = await db.execute(stmt)
    documents = list(result.scalars().all())
    chunk_counts, latest_jobs = await _load_document_stats(
        db,
        [doc.id for doc in documents],
    )
    items = [
        _to_document_response(
            doc,
            chunk_count=chunk_counts.get(doc.id, 0),
            latest_job=latest_jobs.get(doc.id),
        )
        for doc in documents
    ]
    return DocumentListResponse(items=items, total=len(items))


@router.get("/{document_id}/content")
async def get_document_content(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> Response:
    """Stream the original PDF or TXT file for authorized workspace viewing."""
    document = await _get_workspace_document(
        db,
        document_id,
        current_user.workspace_id,
    )
    if (
        current_user.role != UserRole.ADMIN.value
        and document.status != DocumentStatus.READY.value
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    try:
        data = read_document_file(document.storage_key)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file not found",
        ) from None

    ext = Path(document.filename).suffix.lower()
    media_type = "application/pdf" if ext == ".pdf" else "text/plain; charset=utf-8"
    safe_name = document.filename.replace('"', "").replace("\r", "").replace("\n", "")

    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentResponse:
    """Fetch metadata, chunk count, and latest indexing status for a workspace document."""
    document = await _get_workspace_document(
        db,
        document_id,
        current_user.workspace_id,
    )
    chunk_counts, latest_jobs = await _load_document_stats(db, [document.id])
    return _to_document_response(
        document,
        chunk_count=chunk_counts.get(document.id, 0),
        latest_job=latest_jobs.get(document.id),
    )


@router.post(
    "/{document_id}/retry",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_document_ingestion(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    admin_user: AdminUser,
    db: DbSession,
) -> DocumentUploadResponse:
    """Retry ingestion for a failed workspace document (admin only)."""
    document = await _get_workspace_document(
        db,
        document_id,
        admin_user.workspace_id,
    )
    if document.status != DocumentStatus.FAILED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only failed documents can be retried.",
        )

    document.status = DocumentStatus.PENDING.value
    job = IngestionJob(
        document_id=document.id,
        status=DocumentStatus.PENDING.value,
    )
    db.add(job)
    await db.commit()
    await db.refresh(document)
    await db.refresh(job)

    chunk_counts, _ = await _load_document_stats(db, [document.id])
    background_tasks.add_task(process_document_ingestion, document.id, job.id)

    job_response = IngestionJobResponse.model_validate(job)
    return DocumentUploadResponse(
        document=_to_document_response(
            document,
            chunk_count=chunk_counts.get(document.id, 0),
            latest_job=job,
        ),
        job=job_response,
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_document(
    document_id: uuid.UUID,
    admin_user: AdminUser,
    db: DbSession,
    vector_store_factory: VectorStoreFactory,
) -> Response:
    """Delete a workspace document, its indexed vectors, and stored file (admin only)."""
    document = await _get_workspace_document(
        db,
        document_id,
        admin_user.workspace_id,
    )

    chunk_result = await db.execute(
        select(DocumentChunk.vector_id).where(DocumentChunk.document_id == document.id)
    )
    vector_ids = list(chunk_result.scalars().all())

    if vector_ids:
        try:
            store = vector_store_factory()
            await store.delete_ids(
                namespace=str(document.workspace_id),
                vector_ids=vector_ids,
            )
        except Exception as exc:
            logger.warning(
                "Vector deletion failed (document_id=%s, error=%s)",
                document.id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to remove indexed vectors. Document was not deleted.",
            ) from None

    storage_key = document.storage_key
    await db.delete(document)
    await db.commit()
    delete_document_file(storage_key)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
