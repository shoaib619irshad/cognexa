import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.api.documents import get_vector_store_factory  # noqa: E402
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import (  # noqa: E402
    Document,
    DocumentChunk,
    DocumentStatus,
    IngestionJob,
    User,
    UserRole,
)
from app.services.chunker import TextChunk  # noqa: E402
from app.services.document_parser import ExtractedPage  # noqa: E402
from app.services.embeddings import ProviderConfigurationError  # noqa: E402
from app.services.ingestion import process_document_ingestion  # noqa: E402
from app.services.storage import build_storage_key, save_document_file  # noqa: E402
from app.services.vector_store import VectorRecord  # noqa: E402


class _FakeScalars:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)


class _FakeResult:
    def __init__(
        self,
        items: list[Any] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self._items = items or []
        self._rows = rows

    def scalar_one_or_none(self) -> Any:
        return self._items[0] if self._items else None

    def scalars(self) -> _FakeScalars:
        return _FakeScalars(self._items)

    def all(self) -> list[tuple[Any, ...]]:
        if self._rows is not None:
            return list(self._rows)
        return [(item,) for item in self._items]


class _FakeStore:
    """In-memory relational fake for Document, IngestionJob, DocumentChunk, and User."""

    def __init__(
        self,
        users: list[User] | None = None,
        documents: list[Document] | None = None,
        jobs: list[IngestionJob] | None = None,
        chunks: list[DocumentChunk] | None = None,
    ) -> None:
        self.users: dict[uuid.UUID, User] = {u.id: u for u in (users or [])}
        self.documents: dict[uuid.UUID, Document] = {
            d.id: d for d in (documents or [])
        }
        self.jobs: dict[uuid.UUID, IngestionJob] = {j.id: j for j in (jobs or [])}
        self.chunks: dict[uuid.UUID, DocumentChunk] = {
            c.id: c for c in (chunks or [])
        }


class _FakeAsyncSession:
    def __init__(self, store: _FakeStore) -> None:
        self.store = store
        self._pending_add: list[Any] = []
        self._pending_delete: list[Any] = []

    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def add(self, obj: Any) -> None:
        self._pending_add.append(obj)

    def add_all(self, objs: list[Any]) -> None:
        self._pending_add.extend(objs)

    async def delete(self, obj: Any) -> None:
        self._pending_delete.append(obj)

    async def get(self, model: type[Any], ident: uuid.UUID) -> Any:
        if model is Document:
            return self.store.documents.get(ident)
        if model is IngestionJob:
            return self.store.jobs.get(ident)
        if model is User:
            return self.store.users.get(ident)
        return None

    async def commit(self) -> None:
        now = datetime.now(UTC)
        for obj in self._pending_add:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = now
            if isinstance(obj, Document):
                if getattr(obj, "updated_at", None) is None:
                    obj.updated_at = now
                self.store.documents[obj.id] = obj
            elif isinstance(obj, IngestionJob):
                if getattr(obj, "attempt_count", None) is None:
                    obj.attempt_count = 0
                self.store.jobs[obj.id] = obj
            elif isinstance(obj, DocumentChunk):
                self.store.chunks[obj.id] = obj
            elif isinstance(obj, User):
                self.store.users[obj.id] = obj
        self._pending_add.clear()

        for obj in self._pending_delete:
            if isinstance(obj, Document):
                self.store.documents.pop(obj.id, None)
                self.store.jobs = {
                    k: v for k, v in self.store.jobs.items() if v.document_id != obj.id
                }
                self.store.chunks = {
                    k: v
                    for k, v in self.store.chunks.items()
                    if v.document_id != obj.id
                }
        self._pending_delete.clear()

    async def rollback(self) -> None:
        self._pending_add.clear()
        self._pending_delete.clear()

    async def refresh(self, _obj: Any) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeResult:
        sql = str(stmt)
        params = stmt.compile().params

        if sql.startswith("DELETE FROM document_chunks"):
            doc_id = params.get("document_id_1")
            self.store.chunks = {
                k: v for k, v in self.store.chunks.items() if v.document_id != doc_id
            }
            return _FakeResult()

        if "document_chunks.vector_id" in sql and "SELECT" in sql.upper():
            doc_id = params.get("document_id_1")
            vids = [
                c.vector_id
                for c in self.store.chunks.values()
                if c.document_id == doc_id
            ]
            return _FakeResult(vids)

        entity = stmt.column_descriptions[0]["entity"]

        if entity is User:
            user_id = params.get("id_1")
            user = self.store.users.get(user_id) if user_id else None
            return _FakeResult([user] if user else [])

        if entity is Document:
            docs = list(self.store.documents.values())
            if "id_1" in params:
                docs = [d for d in docs if d.id == params["id_1"]]
            if "workspace_id_1" in params:
                docs = [d for d in docs if d.workspace_id == params["workspace_id_1"]]
            if "checksum_1" in params:
                docs = [d for d in docs if d.checksum == params["checksum_1"]]
            if "status_1" in params:
                docs = [d for d in docs if d.status == params["status_1"]]
            docs.sort(key=lambda d: d.created_at, reverse=True)
            return _FakeResult(docs)

        if entity is IngestionJob:
            doc_ids = params.get("document_id_1") or params.get("document_id_1_1")
            if isinstance(doc_ids, (list, tuple, set)):
                jobs = [j for j in self.store.jobs.values() if j.document_id in doc_ids]
            else:
                # Handle SQLAlchemy expanded IN params (document_id_1_1, document_id_1_2, ...)
                in_ids = {
                    v for k, v in params.items() if k.startswith("document_id_")
                }
                jobs = [j for j in self.store.jobs.values() if j.document_id in in_ids]
            jobs.sort(key=lambda j: j.created_at, reverse=True)
            return _FakeResult(jobs)

        if entity is None and "count(" in sql.lower():
            in_ids = {v for k, v in params.items() if k.startswith("document_id_")}
            counts: dict[uuid.UUID, int] = {}
            for chunk in self.store.chunks.values():
                if chunk.document_id in in_ids:
                    counts[chunk.document_id] = counts.get(chunk.document_id, 0) + 1
            return _FakeResult(rows=list(counts.items()))

        return _FakeResult([])


class _FakeEmbedder:
    model_name = "fake-embed-1"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(i), 0.5] for i in range(len(texts))]

    async def embed_query(self, _text: str) -> list[float]:
        return [0.1, 0.2]


class _FakeVectorStore:
    def __init__(self, fail_delete: bool = False) -> None:
        self.upserted: list[tuple[str, list[VectorRecord]]] = []
        self.deleted: list[tuple[str, list[str]]] = []
        self.fail_delete = fail_delete

    async def upsert(self, namespace: str, vectors: list[VectorRecord]) -> None:
        self.upserted.append((namespace, vectors))

    async def delete_ids(self, namespace: str, vector_ids: list[str]) -> None:
        if self.fail_delete:
            raise RuntimeError("Pinecone unreachable")
        self.deleted.append((namespace, vector_ids))

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Any]:
        return []


def _make_user(workspace_id: uuid.UUID, role: UserRole) -> User:
    return User(
        id=uuid.uuid4(),
        email=f"{role.value}-{uuid.uuid4().hex[:6]}@cognexa.local",
        password_hash=hash_password("secret1"),
        role=role.value,
        workspace_id=workspace_id,
        created_at=datetime.now(UTC),
    )


def _make_doc(
    workspace_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    status: DocumentStatus = DocumentStatus.READY,
    checksum: str = "a" * 64,
    storage_key: str = "ws/doc.txt",
) -> Document:
    now = datetime.now(UTC)
    return Document(
        id=uuid.uuid4(),
        workspace_id=workspace_id,
        uploaded_by=uploaded_by,
        filename="policy.txt",
        storage_key=storage_key,
        checksum=checksum,
        status=status.value,
        embedding_version="fake-embed-1" if status == DocumentStatus.READY else None,
        created_at=now,
        updated_at=now,
    )


def _override_deps(store: _FakeStore, vector_store: _FakeVectorStore) -> None:
    async def _db_gen() -> AsyncGenerator[_FakeAsyncSession, None]:
        yield _FakeAsyncSession(store)

    app.dependency_overrides[get_db] = _db_gen
    app.dependency_overrides[get_vector_store_factory] = lambda: (lambda: vector_store)


@pytest.mark.asyncio
async def test_process_ingestion_happy_path_and_stale_cleanup(tmp_path: Path) -> None:
    ws_id = uuid.uuid4()
    admin = _make_user(ws_id, UserRole.ADMIN)
    doc = _make_doc(
        ws_id,
        admin.id,
        status=DocumentStatus.PENDING,
        storage_key=f"{ws_id}/doc.txt",
    )
    save_document_file(doc.storage_key, b"Policy content", base_dir=tmp_path)
    job = IngestionJob(
        id=uuid.uuid4(),
        document_id=doc.id,
        status=DocumentStatus.PENDING.value,
        attempt_count=0,
        created_at=datetime.now(UTC),
    )
    stale_chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=99,
        page_number=None,
        vector_id=f"{doc.id}:99",
        content_hash="b" * 64,
        created_at=datetime.now(UTC),
    )
    store = _FakeStore(users=[admin], documents=[doc], jobs=[job], chunks=[stale_chunk])
    vector_store = _FakeVectorStore()
    embedder = _FakeEmbedder()

    fake_chunks = [
        TextChunk(
            chunk_index=0,
            page_number=None,  # must be omitted from Pinecone metadata
            content="Equipment policy text.",
            content_hash="c" * 64,
            vector_id=f"{doc.id}:0",
        ),
        TextChunk(
            chunk_index=1,
            page_number=2,
            content="Laptop replacement FAQ.",
            content_hash="d" * 64,
            vector_id=f"{doc.id}:1",
        ),
    ]

    def _session_factory() -> _FakeAsyncSession:
        return _FakeAsyncSession(store)

    with patch("app.services.ingestion.chunk_pages", return_value=fake_chunks):
        await process_document_ingestion(
            doc.id,
            job.id,
            embedding_provider=embedder,
            vector_store=vector_store,
            session_factory=_session_factory,  # type: ignore[arg-type]
            storage_dir=tmp_path,
        )

    assert doc.status == DocumentStatus.READY.value
    assert doc.embedding_version == "fake-embed-1"
    assert job.status == DocumentStatus.READY.value
    assert job.attempt_count == 1
    assert job.completed_at is not None

    assert len(vector_store.upserted) == 1
    namespace, records = vector_store.upserted[0]
    assert namespace == str(ws_id)
    assert len(records) == 2
    assert "page_number" not in records[0].metadata
    assert records[1].metadata["page_number"] == 2

    # Stale chunk vector ID from earlier attempt must be removed
    assert vector_store.deleted == [(str(ws_id), [f"{doc.id}:99"])]
    assert len(store.chunks) == 2


@pytest.mark.asyncio
async def test_process_ingestion_records_provider_error(tmp_path: Path) -> None:
    ws_id = uuid.uuid4()
    admin = _make_user(ws_id, UserRole.ADMIN)
    doc = _make_doc(
        ws_id,
        admin.id,
        status=DocumentStatus.PENDING,
        storage_key=f"{ws_id}/doc.txt",
    )
    save_document_file(doc.storage_key, b"Policy content", base_dir=tmp_path)
    job = IngestionJob(
        id=uuid.uuid4(),
        document_id=doc.id,
        status=DocumentStatus.PENDING.value,
        attempt_count=0,
        created_at=datetime.now(UTC),
    )
    store = _FakeStore(users=[admin], documents=[doc], jobs=[job])

    fake_chunks = [
        TextChunk(
            chunk_index=0,
            page_number=None,
            content="Chunk text",
            content_hash="e" * 64,
            vector_id=f"{doc.id}:0",
        )
    ]

    def _session_factory() -> _FakeAsyncSession:
        return _FakeAsyncSession(store)

    with (
        patch("app.services.ingestion.chunk_pages", return_value=fake_chunks),
        patch(
            "app.services.ingestion.get_embedding_provider",
            side_effect=ProviderConfigurationError(
                code="MISSING_OPENAI_KEY",
                message="OPENAI_API_KEY is not configured.",
            ),
        ),
    ):
        await process_document_ingestion(
            doc.id,
            job.id,
            vector_store=_FakeVectorStore(),
            session_factory=_session_factory,  # type: ignore[arg-type]
            storage_dir=tmp_path,
        )

    assert doc.status == DocumentStatus.FAILED.value
    assert job.status == DocumentStatus.FAILED.value
    assert job.error_code == "MISSING_OPENAI_KEY"
    assert job.error_message == "OPENAI_API_KEY is not configured."


@pytest.mark.asyncio
async def test_employee_cannot_upload_retry_or_delete() -> None:
    ws_id = uuid.uuid4()
    employee = _make_user(ws_id, UserRole.EMPLOYEE)
    admin = _make_user(ws_id, UserRole.ADMIN)
    ready_doc = _make_doc(ws_id, admin.id, status=DocumentStatus.READY)
    failed_doc = _make_doc(
        ws_id,
        admin.id,
        status=DocumentStatus.FAILED,
        checksum="b" * 64,
    )
    store = _FakeStore(users=[employee, admin], documents=[ready_doc, failed_doc])
    _override_deps(store, _FakeVectorStore())
    token = create_access_token(employee.id)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            headers = {"Authorization": f"Bearer {token}"}
            upload = await client.post(
                "/documents",
                headers=headers,
                files={"file": ("note.txt", b"hello", "text/plain")},
            )
            retry = await client.post(
                f"/documents/{failed_doc.id}/retry",
                headers=headers,
            )
            delete_res = await client.delete(
                f"/documents/{ready_doc.id}",
                headers=headers,
            )
            listing = await client.get("/documents", headers=headers)
            detail = await client.get(f"/documents/{ready_doc.id}", headers=headers)
    finally:
        app.dependency_overrides.clear()

    assert upload.status_code == 403
    assert retry.status_code == 403
    assert delete_res.status_code == 403
    assert listing.status_code == 200
    # Employees only see ready documents (failed_doc is filtered out)
    assert listing.json()["total"] == 1
    assert listing.json()["items"][0]["id"] == str(ready_doc.id)
    assert detail.status_code == 200


@pytest.mark.asyncio
async def test_document_content_viewer_authorization_and_headers(tmp_path: Path) -> None:
    ws_a = uuid.uuid4()
    ws_b = uuid.uuid4()
    employee_a = _make_user(ws_a, UserRole.EMPLOYEE)
    admin_a = _make_user(ws_a, UserRole.ADMIN)
    admin_b = _make_user(ws_b, UserRole.ADMIN)

    ready_key = build_storage_key(ws_a, uuid.uuid4(), ".txt")
    failed_key = build_storage_key(ws_a, uuid.uuid4(), ".txt")
    save_document_file(ready_key, b"Employee handbook content", base_dir=tmp_path)
    save_document_file(failed_key, b"Draft content", base_dir=tmp_path)

    ready_doc = _make_doc(ws_a, admin_a.id, status=DocumentStatus.READY, storage_key=ready_key)
    failed_doc = _make_doc(
        ws_a,
        admin_a.id,
        status=DocumentStatus.FAILED,
        checksum="c" * 64,
        storage_key=failed_key,
    )
    store = _FakeStore(
        users=[employee_a, admin_a, admin_b],
        documents=[ready_doc, failed_doc],
    )
    _override_deps(store, _FakeVectorStore())

    emp_h = {"Authorization": f"Bearer {create_access_token(employee_a.id)}"}
    admin_a_h = {"Authorization": f"Bearer {create_access_token(admin_a.id)}"}
    admin_b_h = {"Authorization": f"Bearer {create_access_token(admin_b.id)}"}

    try:
        with patch(
            "app.api.documents.read_document_file",
            side_effect=lambda key: (tmp_path / key).read_bytes(),
        ):
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                emp_ok = await client.get(f"/documents/{ready_doc.id}/content", headers=emp_h)
                emp_failed = await client.get(f"/documents/{failed_doc.id}/content", headers=emp_h)
                admin_failed = await client.get(f"/documents/{failed_doc.id}/content", headers=admin_a_h)
                other_ws = await client.get(f"/documents/{ready_doc.id}/content", headers=admin_b_h)
    finally:
        app.dependency_overrides.clear()

    assert emp_ok.status_code == 200
    assert emp_ok.content == b"Employee handbook content"
    assert emp_ok.headers["content-type"] == "text/plain; charset=utf-8"
    assert emp_ok.headers["x-content-type-options"] == "nosniff"
    assert emp_failed.status_code == 404
    assert admin_failed.status_code == 200
    assert other_ws.status_code == 404


@pytest.mark.asyncio
async def test_cross_workspace_access_is_denied() -> None:
    ws_a = uuid.uuid4()
    ws_b = uuid.uuid4()
    admin_a = _make_user(ws_a, UserRole.ADMIN)
    admin_b = _make_user(ws_b, UserRole.ADMIN)
    doc_a = _make_doc(ws_a, admin_a.id, status=DocumentStatus.FAILED)
    store = _FakeStore(users=[admin_a, admin_b], documents=[doc_a])
    _override_deps(store, _FakeVectorStore())
    headers_b = {"Authorization": f"Bearer {create_access_token(admin_b.id)}"}

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            listing = await client.get("/documents", headers=headers_b)
            detail = await client.get(f"/documents/{doc_a.id}", headers=headers_b)
            retry = await client.post(f"/documents/{doc_a.id}/retry", headers=headers_b)
            delete_res = await client.delete(f"/documents/{doc_a.id}", headers=headers_b)
    finally:
        app.dependency_overrides.clear()

    assert listing.status_code == 200
    assert listing.json()["total"] == 0
    assert detail.status_code == 404
    assert retry.status_code == 404
    assert delete_res.status_code == 404


@pytest.mark.asyncio
async def test_admin_upload_validation_and_duplicate_check() -> None:
    ws_id = uuid.uuid4()
    admin = _make_user(ws_id, UserRole.ADMIN)
    store = _FakeStore(users=[admin])
    _override_deps(store, _FakeVectorStore())
    headers = {"Authorization": f"Bearer {create_access_token(admin.id)}"}
    bg_mock = AsyncMock()

    try:
        with (
            patch("app.api.documents.save_document_file") as save_mock,
            patch("app.api.documents.process_document_ingestion", bg_mock),
        ):
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                bad_type = await client.post(
                    "/documents",
                    headers=headers,
                    files={"file": ("report.docx", b"abc", "application/octet-stream")},
                )
                ok = await client.post(
                    "/documents",
                    headers=headers,
                    files={"file": ("handbook.txt", b"Hello Cognexa", "text/plain")},
                )
                dup = await client.post(
                    "/documents",
                    headers=headers,
                    files={"file": ("copy.txt", b"Hello Cognexa", "text/plain")},
                )
    finally:
        app.dependency_overrides.clear()

    assert bad_type.status_code == 415
    assert ok.status_code == 202
    assert ok.json()["document"]["status"] == "pending"
    assert ok.json()["job"]["status"] == "pending"
    save_mock.assert_called_once()
    bg_mock.assert_awaited_once()
    assert dup.status_code == 409


@pytest.mark.asyncio
async def test_retry_rules_and_delete_consistency(tmp_path: Path) -> None:
    ws_id = uuid.uuid4()
    admin = _make_user(ws_id, UserRole.ADMIN)
    ready_doc = _make_doc(
        ws_id,
        admin.id,
        status=DocumentStatus.READY,
        storage_key=build_storage_key(ws_id, uuid.uuid4(), ".txt"),
    )
    save_document_file(ready_doc.storage_key, b"Ready doc", base_dir=tmp_path)
    failed_doc = _make_doc(
        ws_id,
        admin.id,
        status=DocumentStatus.FAILED,
        checksum="f" * 64,
        storage_key=build_storage_key(ws_id, uuid.uuid4(), ".txt"),
    )
    chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=ready_doc.id,
        chunk_index=0,
        page_number=1,
        vector_id=f"{ready_doc.id}:0",
        content_hash="1" * 64,
        created_at=datetime.now(UTC),
    )
    store = _FakeStore(
        users=[admin],
        documents=[ready_doc, failed_doc],
        chunks=[chunk],
    )
    headers = {"Authorization": f"Bearer {create_access_token(admin.id)}"}

    # 1. Failing Pinecone delete must return 502 and preserve DB row
    failing_vs = _FakeVectorStore(fail_delete=True)
    _override_deps(store, failing_vs)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            retry_ready = await client.post(
                f"/documents/{ready_doc.id}/retry",
                headers=headers,
            )
            with patch("app.api.documents.process_document_ingestion", AsyncMock()):
                retry_failed = await client.post(
                    f"/documents/{failed_doc.id}/retry",
                    headers=headers,
                )
            failed_del = await client.delete(
                f"/documents/{ready_doc.id}",
                headers=headers,
            )
    finally:
        app.dependency_overrides.clear()

    assert retry_ready.status_code == 409
    assert retry_failed.status_code == 202
    assert failed_del.status_code == 502
    assert ready_doc.id in store.documents

    # 2. Successful Pinecone delete removes vectors, DB row, and stored file
    ok_vs = _FakeVectorStore(fail_delete=False)
    _override_deps(store, ok_vs)
    try:
        with patch("app.api.documents.delete_document_file") as del_file_mock:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                ok_del = await client.delete(
                    f"/documents/{ready_doc.id}",
                    headers=headers,
                )
    finally:
        app.dependency_overrides.clear()

    assert ok_del.status_code == 204
    assert ok_vs.deleted == [(str(ws_id), [chunk.vector_id])]
    assert ready_doc.id not in store.documents
    del_file_mock.assert_called_once_with(ready_doc.storage_key)


def test_embedding_provider_prefers_openrouter_and_disables_ctx_tokenizing() -> None:
    from types import SimpleNamespace

    from app.services.embeddings import get_embedding_provider

    or_settings = SimpleNamespace(
        app_name="Cognexa",
        openrouter_api_key="sk-or-test",
        openrouter_base_url="https://openrouter.ai/api/v1",
        openai_api_key="sk-broken-openai",
        openai_base_url=None,
        embedding_model="openai/text-embedding-3-small",
    )
    with patch("app.services.embeddings.get_settings", return_value=or_settings):
        provider = get_embedding_provider()
    assert provider.model_name == "openai/text-embedding-3-small"
    assert provider._client.openai_api_base == "https://openrouter.ai/api/v1"  # type: ignore[attr-defined]
    assert provider._client.check_embedding_ctx_length is False  # type: ignore[attr-defined]

    missing_settings = SimpleNamespace(
        app_name="Cognexa",
        openrouter_api_key=None,
        openrouter_base_url="https://openrouter.ai/api/v1",
        openai_api_key=None,
        openai_base_url=None,
        embedding_model="text-embedding-3-small",
    )
    with (
        patch("app.services.embeddings.get_settings", return_value=missing_settings),
        pytest.raises(ProviderConfigurationError) as exc_info,
    ):
        get_embedding_provider()
    assert exc_info.value.code == "MISSING_EMBEDDING_KEY"
