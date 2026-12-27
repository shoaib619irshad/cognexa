import os

from httpx import ASGITransport, AsyncClient
import pytest

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/cognexa",
)
os.environ.setdefault("SECRET_KEY", "test-secret-key-at-least-32-bytes-long")

from app.main import app  # noqa: E402


@pytest.mark.asyncio
async def test_ui_serves_index_and_static_js() -> None:
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        index_res = await client.get("/")
        js_res = await client.get("/static/app.js")
        fav_res = await client.get("/favicon.ico")
        static_fav_res = await client.get("/static/favicon.png")

    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "Cognexa" in index_res.text
    assert "cdn.tailwindcss.com" in index_res.text
    assert "/static/favicon.png" in index_res.text

    assert js_res.status_code == 200
    assert "javascript" in js_res.headers["content-type"]

    assert fav_res.status_code == 200
    assert fav_res.headers["content-type"] == "image/png"
    assert static_fav_res.status_code == 200
    assert static_fav_res.headers["content-type"] == "image/png"
