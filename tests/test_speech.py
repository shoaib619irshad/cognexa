import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.api.speech import (  # noqa: E402
    get_stt_provider_factory,
    get_tts_provider_factory,
)
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Conversation, Message, MessageRole, User, UserRole  # noqa: E402
from app.services.embeddings import ProviderConfigurationError  # noqa: E402
from app.services.speech import (  # noqa: E402
    SpeechValidationError,
    TranscriptionResult,
    strip_markdown_for_speech,
    validate_audio_upload,
)


class _FakeResult:
    def __init__(self, item: Any) -> None:
        self._item = item

    def scalar_one_or_none(self) -> Any:
        return self._item


class _FakeAsyncSession:
    def __init__(
        self,
        users: list[User],
        conversations: list[Conversation],
        messages: list[Message],
    ) -> None:
        self.users = {u.id: u for u in users}
        self.conversations = {c.id: c for c in conversations}
        self.messages = {m.id: m for m in messages}

    async def execute(self, stmt: Any) -> _FakeResult:
        sql = str(stmt)
        params = stmt.compile().params
        entity = stmt.column_descriptions[0]["entity"]

        if entity is User:
            return _FakeResult(self.users.get(params.get("id_1")))

        if entity is Message and "JOIN CONVERSATIONS" in sql.upper():
            msg = self.messages.get(params.get("id_1"))
            if msg is None:
                return _FakeResult(None)
            conv = self.conversations.get(msg.conversation_id)
            if conv is None:
                return _FakeResult(None)
            if (
                conv.user_id == params.get("user_id_1")
                and conv.workspace_id == params.get("workspace_id_1")
            ):
                return _FakeResult(msg)
            return _FakeResult(None)

        return _FakeResult(None)


class _FakeSTT:
    def __init__(
        self,
        result: TranscriptionResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result or TranscriptionResult(
            transcript="What is our laptop replacement policy?",
            provider="faster-whisper",
            model="base",
            language="en",
            duration_seconds=3.2,
        )
        self._error = error

    async def transcribe(
        self,
        _audio_bytes: bytes,
        _extension: str,
    ) -> TranscriptionResult:
        if self._error is not None:
            raise self._error
        return self._result


class _FakeTTS:
    media_type = "audio/mpeg"

    def __init__(
        self,
        audio: bytes = b"ID3fake-mp3-bytes",
        error: Exception | None = None,
    ) -> None:
        self._audio = audio
        self._error = error
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> bytes:
        self.texts.append(text)
        if self._error is not None:
            raise self._error
        return self._audio


def _make_user(workspace_id: uuid.UUID, role: UserRole = UserRole.EMPLOYEE) -> User:
    return User(
        id=uuid.uuid4(),
        email=f"{role.value}-{uuid.uuid4().hex[:6]}@cognexa.local",
        password_hash=hash_password("secret1"),
        role=role.value,
        workspace_id=workspace_id,
        created_at=datetime.now(UTC),
    )


def _override_deps(
    session: _FakeAsyncSession,
    stt: _FakeSTT | None = None,
    tts: _FakeTTS | None = None,
) -> None:
    async def _db_gen() -> AsyncGenerator[_FakeAsyncSession, None]:
        yield session

    app.dependency_overrides[get_db] = _db_gen
    if stt is not None:
        app.dependency_overrides[get_stt_provider_factory] = lambda: (lambda: stt)
    if tts is not None:
        app.dependency_overrides[get_tts_provider_factory] = lambda: (lambda: tts)


def test_validate_audio_upload_and_markdown_stripper() -> None:
    ext, data = validate_audio_upload("recording.WEBM", b"audio-bytes")
    assert ext == ".webm"
    assert data == b"audio-bytes"

    with pytest.raises(SpeechValidationError) as bad_type:
        validate_audio_upload("note.txt", b"hello")
    assert bad_type.value.status_code == 415

    with pytest.raises(SpeechValidationError) as empty:
        validate_audio_upload("empty.wav", b"")
    assert empty.value.code == "EMPTY_AUDIO"

    with pytest.raises(SpeechValidationError) as too_big:
        validate_audio_upload("big.mp3", b"x" * (1024 * 1024 + 1), max_size_mb=1)
    assert too_big.value.status_code == 413

    spoken = strip_markdown_for_speech(
        "## Summary\n- **Title:** Laptop\nSee [policy](https://example.com)."
    )
    assert spoken == "Summary Title: Laptop See policy."


@pytest.mark.asyncio
async def test_transcribe_auth_validation_and_resilience() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id)
    session = _FakeAsyncSession([alice], [], [])
    headers = {"Authorization": f"Bearer {create_access_token(alice.id)}"}

    # Unauthenticated -> 401
    _override_deps(session, stt=_FakeSTT())
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            unauth = await client.post(
                "/speech/transcribe",
                files={"file": ("clip.webm", b"bytes", "audio/webm")},
            )
            bad_ext = await client.post(
                "/speech/transcribe",
                headers=headers,
                files={"file": ("clip.exe", b"bytes", "application/octet-stream")},
            )
            ok = await client.post(
                "/speech/transcribe",
                headers=headers,
                files={"file": ("clip.webm", b"bytes", "audio/webm")},
            )
    finally:
        app.dependency_overrides.clear()

    assert unauth.status_code == 401
    assert bad_ext.status_code == 415
    assert ok.status_code == 200
    assert ok.json()["transcript"] == "What is our laptop replacement policy?"
    assert ok.json()["provider"] == "faster-whisper"

    # Missing package -> 503
    _override_deps(
        session,
        stt=_FakeSTT(
            error=ProviderConfigurationError("STT_NOT_INSTALLED", "Install faster-whisper")
        ),
    )
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            missing = await client.post(
                "/speech/transcribe",
                headers=headers,
                files={"file": ("clip.wav", b"bytes", "audio/wav")},
            )
    finally:
        app.dependency_overrides.clear()
    assert missing.status_code == 503

    # Provider failure -> 502
    _override_deps(session, stt=_FakeSTT(error=RuntimeError("boom")))
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            failed = await client.post(
                "/speech/transcribe",
                headers=headers,
                files={"file": ("clip.wav", b"bytes", "audio/wav")},
            )
    finally:
        app.dependency_overrides.clear()
    assert failed.status_code == 502


@pytest.mark.asyncio
async def test_synthesize_authorization_and_resilience() -> None:
    ws_id = uuid.uuid4()
    alice = _make_user(ws_id, UserRole.EMPLOYEE)
    bob = _make_user(ws_id, UserRole.EMPLOYEE)
    admin = _make_user(ws_id, UserRole.ADMIN)
    now = datetime.now(UTC)

    conv = Conversation(
        id=uuid.uuid4(),
        user_id=alice.id,
        workspace_id=ws_id,
        title="Voice chat",
        created_at=now,
        updated_at=now,
    )
    user_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        role=MessageRole.USER.value,
        content="Hello",
        created_at=now,
    )
    assistant_msg = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        role=MessageRole.ASSISTANT.value,
        content="Laptops are replaced every 3 years.",
        created_at=now,
    )
    session = _FakeAsyncSession([alice, bob, admin], [conv], [user_msg, assistant_msg])

    alice_h = {"Authorization": f"Bearer {create_access_token(alice.id)}"}
    bob_h = {"Authorization": f"Bearer {create_access_token(bob.id)}"}
    admin_h = {"Authorization": f"Bearer {create_access_token(admin.id)}"}

    tts = _FakeTTS()
    _override_deps(session, tts=tts)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            ok = await client.post(
                "/speech/synthesize",
                headers=alice_h,
                json={"message_id": str(assistant_msg.id)},
            )
            user_role_err = await client.post(
                "/speech/synthesize",
                headers=alice_h,
                json={"message_id": str(user_msg.id)},
            )
            bob_denied = await client.post(
                "/speech/synthesize",
                headers=bob_h,
                json={"message_id": str(assistant_msg.id)},
            )
            admin_denied = await client.post(
                "/speech/synthesize",
                headers=admin_h,
                json={"message_id": str(assistant_msg.id)},
            )
    finally:
        app.dependency_overrides.clear()

    assert ok.status_code == 200
    assert ok.headers["content-type"] == "audio/mpeg"
    assert ok.content == b"ID3fake-mp3-bytes"
    assert user_role_err.status_code == 400
    assert bob_denied.status_code == 404
    assert admin_denied.status_code == 404

    # Provider error -> 502
    _override_deps(session, tts=_FakeTTS(error=RuntimeError("edge offline")))
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            failed = await client.post(
                "/speech/synthesize",
                headers=alice_h,
                json={"message_id": str(assistant_msg.id)},
            )
    finally:
        app.dependency_overrides.clear()
    assert failed.status_code == 502
