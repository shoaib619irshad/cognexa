import os
from collections.abc import AsyncGenerator

import pytest
from httpx import ASGITransport, AsyncClient

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402


class _HealthySession:
    async def execute(self, _statement: object) -> None:
        return None


class _UnhealthySession:
    async def execute(self, _statement: object) -> None:
        raise ConnectionRefusedError("db down")


async def _override_healthy_db() -> AsyncGenerator[_HealthySession, None]:
    yield _HealthySession()


async def _override_unhealthy_db() -> AsyncGenerator[_UnhealthySession, None]:
    yield _UnhealthySession()


@pytest.mark.asyncio
async def test_health_ok() -> None:
    app.dependency_overrides[get_db] = _override_healthy_db
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


@pytest.mark.asyncio
async def test_health_degraded_when_db_unreachable() -> None:
    app.dependency_overrides[get_db] = _override_unhealthy_db
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "database": "unreachable"}
