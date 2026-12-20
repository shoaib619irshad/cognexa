import os
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")
os.environ.setdefault("DEFAULT_WORKSPACE_NAME", "Test Workspace")

from app.api.deps import AdminUser  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import User, UserRole, Workspace  # noqa: E402


class _FakeResult:
    def __init__(self, item: Any) -> None:
        self._item = item

    def scalar_one_or_none(self) -> Any:
        return self._item


class _FakeAsyncSession:
    """Minimal in-memory fake supporting the queries used by auth endpoints."""

    def __init__(
        self,
        workspaces: list[Workspace] | None = None,
        users: list[User] | None = None,
    ) -> None:
        self.workspaces: dict[uuid.UUID, Workspace] = {
            ws.id: ws for ws in (workspaces or [])
        }
        self.users: dict[uuid.UUID, User] = {u.id: u for u in (users or [])}
        self._pending: list[Any] = []

    def add(self, obj: Any) -> None:
        self._pending.append(obj)

    async def commit(self) -> None:
        now = datetime.now(UTC)
        for obj in self._pending:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = now
            if isinstance(obj, User):
                self.users[obj.id] = obj
            elif isinstance(obj, Workspace):
                self.workspaces[obj.id] = obj
        self._pending.clear()

    async def rollback(self) -> None:
        self._pending.clear()

    async def refresh(self, _obj: Any) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeResult:
        entity = stmt.column_descriptions[0]["entity"]
        params = stmt.compile().params

        if entity is Workspace:
            name = params.get("name_1")
            for ws in self.workspaces.values():
                if ws.name == name:
                    return _FakeResult(ws)
            return _FakeResult(None)

        if entity is User:
            if "email_1" in params:
                email = params["email_1"]
                for user in self.users.values():
                    if user.email == email:
                        return _FakeResult(user)
                return _FakeResult(None)
            if "id_1" in params:
                user_id = params["id_1"]
                return _FakeResult(self.users.get(user_id))

        return _FakeResult(None)


def _make_workspace() -> Workspace:
    return Workspace(
        id=uuid.uuid4(),
        name=get_settings().default_workspace_name,
        created_at=datetime.now(UTC),
    )


def _make_user(
    workspace_id: uuid.UUID,
    email: str = "employee@cognexa.local",
    password: str = "secret1",
    role: UserRole = UserRole.EMPLOYEE,
) -> User:
    return User(
        id=uuid.uuid4(),
        email=email,
        password_hash=hash_password(password),
        role=role.value,
        workspace_id=workspace_id,
        created_at=datetime.now(UTC),
    )


def _override_db(session: _FakeAsyncSession) -> None:
    async def _gen() -> AsyncGenerator[_FakeAsyncSession, None]:
        yield session

    app.dependency_overrides[get_db] = _gen


@pytest.mark.asyncio
async def test_register_creates_employee_and_hides_password() -> None:
    workspace = _make_workspace()
    session = _FakeAsyncSession(workspaces=[workspace])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/auth/register",
                json={
                    "email": "Alice@Cognexa.Local",
                    "password": "secret",  # exact min length 6
                    "role": "admin",  # must be ignored
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == "alice@cognexa.local"
    assert body["role"] == "employee"
    assert body["workspace_id"] == str(workspace.id)
    assert "password_hash" not in body
    assert "password" not in body


@pytest.mark.asyncio
async def test_register_rejects_short_password() -> None:
    workspace = _make_workspace()
    session = _FakeAsyncSession(workspaces=[workspace])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/auth/register",
                json={"email": "short@cognexa.local", "password": "12345"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_register_rejects_invalid_email() -> None:
    workspace = _make_workspace()
    session = _FakeAsyncSession(workspaces=[workspace])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/auth/register",
                json={"email": "not-an-email", "password": "password1"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_register_duplicate_email_returns_409() -> None:
    workspace = _make_workspace()
    existing = _make_user(workspace.id, email="dup@cognexa.local")
    session = _FakeAsyncSession(workspaces=[workspace], users=[existing])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/auth/register",
                json={"email": "dup@cognexa.local", "password": "password1"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 409


@pytest.mark.asyncio
async def test_register_without_workspace_returns_503() -> None:
    session = _FakeAsyncSession(workspaces=[])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/auth/register",
                json={"email": "new@cognexa.local", "password": "password1"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_login_me_and_refresh_flow() -> None:
    workspace = _make_workspace()
    user = _make_user(
        workspace.id,
        email="user@cognexa.local",
        password="my7char",
    )
    session = _FakeAsyncSession(workspaces=[workspace], users=[user])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            login_res = await client.post(
                "/auth/login",
                json={"email": "USER@cognexa.local", "password": "my7char"},
            )
            assert login_res.status_code == 200
            tokens = login_res.json()
            assert tokens["token_type"] == "bearer"
            assert tokens["expires_in"] == get_settings().access_token_expire_minutes * 60
            assert tokens["user"]["email"] == "user@cognexa.local"
            assert "password_hash" not in tokens["user"]

            # /auth/me with access token -> 200
            me_res = await client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
            )
            assert me_res.status_code == 200
            assert me_res.json()["id"] == str(user.id)

            # /auth/me with refresh token -> 401 (token type confusion blocked)
            wrong_type_me = await client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {tokens['refresh_token']}"},
            )
            assert wrong_type_me.status_code == 401

            # /auth/refresh with access token -> 401 (token type confusion blocked)
            wrong_type_refresh = await client.post(
                "/auth/refresh",
                json={"refresh_token": tokens["access_token"]},
            )
            assert wrong_type_refresh.status_code == 401

            # /auth/refresh with valid refresh token -> 200 with rotated pair
            refresh_res = await client.post(
                "/auth/refresh",
                json={"refresh_token": tokens["refresh_token"]},
            )
            assert refresh_res.status_code == 200
            new_tokens = refresh_res.json()
            assert new_tokens["access_token"]
            assert new_tokens["refresh_token"] != tokens["refresh_token"]

            # Deleted user cannot use existing tokens
            session.users.clear()
            deleted_me = await client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
            )
            assert deleted_me.status_code == 401
            deleted_refresh = await client.post(
                "/auth/refresh",
                json={"refresh_token": new_tokens["refresh_token"]},
            )
            assert deleted_refresh.status_code == 401
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_login_invalid_credentials_returns_401() -> None:
    workspace = _make_workspace()
    user = _make_user(workspace.id, email="user@cognexa.local", password="correct")
    session = _FakeAsyncSession(workspaces=[workspace], users=[user])
    _override_db(session)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            bad_pw = await client.post(
                "/auth/login",
                json={"email": "user@cognexa.local", "password": "wrong"},
            )
            unknown_email = await client.post(
                "/auth/login",
                json={"email": "nobody@cognexa.local", "password": "correct"},
            )
    finally:
        app.dependency_overrides.clear()

    assert bad_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert bad_pw.json()["detail"] == unknown_email.json()["detail"]


@pytest.mark.asyncio
async def test_me_rejects_missing_and_expired_tokens() -> None:
    settings = get_settings()
    workspace = _make_workspace()
    user = _make_user(workspace.id)
    session = _FakeAsyncSession(workspaces=[workspace], users=[user])
    _override_db(session)

    now = datetime.now(UTC)
    expired_token = jwt.encode(
        {
            "sub": str(user.id),
            "type": "access",
            "iat": int((now - timedelta(hours=2)).timestamp()),
            "exp": int((now - timedelta(hours=1)).timestamp()),
        },
        settings.secret_key,
        algorithm=settings.jwt_algorithm,
    )

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            missing = await client.get("/auth/me")
            expired = await client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {expired_token}"},
            )
            tampered = await client.get(
                "/auth/me",
                headers={"Authorization": "Bearer not.a.valid.jwt"},
            )
    finally:
        app.dependency_overrides.clear()

    assert missing.status_code == 401
    assert expired.status_code == 401
    assert tampered.status_code == 401


@pytest.mark.asyncio
async def test_require_admin_dependency() -> None:
    workspace = _make_workspace()
    employee = _make_user(workspace.id, email="emp@cognexa.local", role=UserRole.EMPLOYEE)
    admin = _make_user(workspace.id, email="admin@cognexa.local", role=UserRole.ADMIN)
    session = _FakeAsyncSession(workspaces=[workspace], users=[employee, admin])

    test_app = FastAPI()

    @test_app.get("/admin-check")
    async def admin_check(current_admin: AdminUser) -> dict[str, str]:
        return {"role": current_admin.role}

    async def _gen() -> AsyncGenerator[_FakeAsyncSession, None]:
        yield session

    test_app.dependency_overrides[get_db] = _gen

    from app.core.security import create_access_token

    emp_token = create_access_token(employee.id)
    admin_token = create_access_token(admin.id)

    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        emp_res = await client.get(
            "/admin-check",
            headers={"Authorization": f"Bearer {emp_token}"},
        )
        admin_res = await client.get(
            "/admin-check",
            headers={"Authorization": f"Bearer {admin_token}"},
        )

    assert emp_res.status_code == 403
    assert admin_res.status_code == 200
    assert admin_res.json() == {"role": "admin"}
