import asyncio
from dataclasses import dataclass
from typing import Any, Protocol

from pinecone import NotFoundException, Pinecone

from app.core.config import get_settings
from app.services.embeddings import ProviderConfigurationError

_DELETE_BATCH_SIZE = 100
_UPSERT_BATCH_SIZE = 100


@dataclass(frozen=True)
class VectorRecord:
    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SearchMatch:
    id: str
    score: float
    metadata: dict[str, Any]


class VectorStore(Protocol):
    async def upsert(self, namespace: str, vectors: list[VectorRecord]) -> None: ...

    async def delete_ids(self, namespace: str, vector_ids: list[str]) -> None: ...

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchMatch]: ...


class PineconeVectorStore:
    """Async-friendly wrapper around the Pinecone 11.x dense vector Index API."""

    def __init__(self, api_key: str, index_name: str) -> None:
        self._client = Pinecone(api_key=api_key)
        self._index_name = index_name
        self._index: Any = None

    def _get_index(self) -> Any:
        if self._index is None:
            self._index = self._client.Index(name=self._index_name)
        return self._index

    async def upsert(self, namespace: str, vectors: list[VectorRecord]) -> None:
        if not vectors:
            return
        payload = [
            {
                "id": record.id,
                "values": record.values,
                "metadata": record.metadata,
            }
            for record in vectors
        ]
        index = self._get_index()
        await asyncio.to_thread(
            index.upsert,
            vectors=payload,
            namespace=namespace,
            batch_size=_UPSERT_BATCH_SIZE,
            show_progress=False,
        )

    async def delete_ids(self, namespace: str, vector_ids: list[str]) -> None:
        if not vector_ids:
            return
        index = self._get_index()
        for start in range(0, len(vector_ids), _DELETE_BATCH_SIZE):
            batch = vector_ids[start : start + _DELETE_BATCH_SIZE]
            try:
                await asyncio.to_thread(
                    index.delete,
                    ids=batch,
                    namespace=namespace,
                )
            except NotFoundException:
                # Namespace does not exist yet (nothing stored to delete).
                return

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchMatch]:
        index = self._get_index()
        response = await asyncio.to_thread(
            index.query,
            top_k=top_k,
            vector=vector,
            namespace=namespace,
            filter=metadata_filter,
            include_metadata=True,
        )
        matches = getattr(response, "matches", None) or []
        return [
            SearchMatch(
                id=str(match.id),
                score=float(match.score or 0.0),
                metadata=dict(match.metadata or {}),
            )
            for match in matches
        ]


def get_vector_store() -> VectorStore:
    """Build the configured Pinecone vector store from environment settings."""
    settings = get_settings()
    if not settings.pinecone_api_key:
        raise ProviderConfigurationError(
            code="MISSING_PINECONE_KEY",
            message="PINECONE_API_KEY is not configured.",
        )
    return PineconeVectorStore(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index_name,
    )
