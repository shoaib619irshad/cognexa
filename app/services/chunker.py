import hashlib
import uuid
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.services.document_parser import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    page_number: int | None
    content: str
    content_hash: str
    vector_id: str


def build_vector_id(document_id: uuid.UUID, chunk_index: int) -> str:
    """Build a deterministic Pinecone vector ID for safe idempotent retries."""
    return f"{document_id}:{chunk_index}"


def chunk_pages(
    document_id: uuid.UUID,
    pages: list[ExtractedPage],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """Split extracted pages into overlapping token-sized chunks preserving page metadata."""
    settings = get_settings()
    size = settings.chunk_size_tokens if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap_tokens if chunk_overlap is None else chunk_overlap

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=size,
        chunk_overlap=overlap,
    )

    chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        split_texts = splitter.split_text(page.text)
        for text in split_texts:
            cleaned = text.strip()
            if not cleaned:
                continue
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    content=cleaned,
                    content_hash=hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
                    vector_id=build_vector_id(document_id, chunk_index),
                )
            )
            chunk_index += 1

    return chunks
