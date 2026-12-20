import json
import hashlib
import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from core.logging_middleware import LoggingMiddleware
from core.settings import settings
from middlewares.cors import (
    DEFAULT_CORS_EXPOSE_HEADERS,
    register_cors_middleware,
    resolve_cors_allow_headers,
    resolve_cors_origins,
)
from middlewares.jwt_validator import JWTValidator


def _build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(JWTValidator)
    register_cors_middleware(app)

    @app.get("/api/private/resource")
    async def private_resource(request: Request):
        return {
            "ok": True,
            "user_id": str(request.state.user_id),
        }

    return app


def _make_token(user_id: str, session_id: str) -> str:
    payload = {
        "sub": user_id,
        "sid": session_id,
        "type": "access-token",
        "exp": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
    }
    return jwt.encode(
        payload,
        str(settings.ACCESS_JWT_SECRET_KEY),
        algorithm=settings.JWT_ALGORITHM,
    )


def test_resolve_cors_origins_normalizes_and_filters_unsafe_values(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        settings,
        "CORS_DEV_ORIGIN",
        " http://localhost:5173/ , http://127.0.0.1:3000, *, http://localhost:5173, None, null,  ",
    )
    monkeypatch.setattr(settings, "CORS_PROD_ORIGIN", "None")

    assert resolve_cors_origins(environment="dev") == [
        "http://localhost:5173",
        "http://127.0.0.1:3000",
    ]
    assert resolve_cors_origins(environment="test") == [
        "http://localhost:5173",
        "http://127.0.0.1:3000",
    ]
    assert resolve_cors_origins(environment="prod") == []


def test_resolve_cors_allow_headers_includes_configured_secret_header(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "SECRET_HEADER_NAME", "X-Internal-Secret")
    headers = resolve_cors_allow_headers()
    assert "Authorization" in headers
    assert "X-Internal-Secret" in headers
    assert headers.count("X-Internal-Secret") == 1


@pytest.mark.asyncio
async def test_cors_preflight_on_private_route_succeeds_without_jwt(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "CORS_DEV_ORIGIN", "http://localhost:5173")

    app = _build_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.options(
            "/api/private/resource",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )

    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert res.headers.get("access-control-allow-credentials") == "true"
    assert "GET" in (res.headers.get("access-control-allow-methods") or "")


@pytest.mark.asyncio
async def test_cors_headers_present_on_jwt_validator_401(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "CORS_DEV_ORIGIN", "http://localhost:5173")

    app = _build_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.get(
            "/api/private/resource",
            headers={"Origin": "http://localhost:5173"},
        )

    assert res.status_code == 401
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert res.headers.get("access-control-allow-credentials") == "true"
    expose = res.headers.get("access-control-expose-headers") or ""
    for header in DEFAULT_CORS_EXPOSE_HEADERS:
        assert header in expose


@pytest.mark.asyncio
async def test_cors_rejects_disallowed_origin_preflight(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "CORS_DEV_ORIGIN", "http://localhost:5173")

    app = _build_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.options(
            "/api/private/resource",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert res.status_code == 400
    assert "access-control-allow-origin" not in res.headers


@pytest.mark.asyncio
async def test_cors_and_jwt_validator_allow_authenticated_request(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client,
):
    monkeypatch.setattr(settings, "ENVIRONMENT", "dev")
    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "CORS_DEV_ORIGIN", "http://localhost:5173")

    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())
    token = _make_token(user_id, session_id)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

    mock_redis_client.get.side_effect = None
    mock_redis_client.get.return_value = json.dumps(
        {
            "id": session_id,
            "user_id": user_id,
            "is_active": True,
            "user_status": "ACTIVE",
            "access_token_hash": token_hash,
            "is_profile_completed": True,
        }
    )

    app = _build_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.get(
            "/api/private/resource",
            headers={
                "Origin": "http://localhost:5173",
                "Authorization": f"Bearer {token}",
            },
        )

    assert res.status_code == 200
    assert res.json()["user_id"] == user_id
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert res.headers.get("access-control-allow-credentials") == "true"
    assert "x-request-id" in res.headers


@pytest.mark.asyncio
async def test_jwt_validator_standalone_allows_options_preflight(
    monkeypatch: pytest.MonkeyPatch,
):
    """Defense-in-depth: OPTIONS bypasses JWTValidator even without CORSMiddleware in front."""
    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    app = FastAPI()
    app.add_middleware(JWTValidator)

    @app.options("/api/private/resource")
    async def opt():
        return {"ok": True}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        res = await client.options("/api/private/resource")

    assert res.status_code == 200
    assert res.json() == {"ok": True}
