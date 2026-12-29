from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from core.settings import settings

DEFAULT_CORS_ALLOW_METHODS: tuple[str, ...] = (
    "GET",
    "POST",
    "PUT",
    "PATCH",
    "DELETE",
    "OPTIONS",
    "HEAD",
)

DEFAULT_CORS_ALLOW_HEADERS: tuple[str, ...] = (
    "Authorization",
    "Content-Type",
    "Accept",
    "X-Request-ID",
    "Last-Event-ID",
    "Cache-Control",
)

DEFAULT_CORS_EXPOSE_HEADERS: tuple[str, ...] = (
    "X-Request-ID",
    "X-Agent-Run-Id",
    "X-Conversation-Id",
)

_IGNORED_ORIGIN_TOKENS: frozenset[str] = frozenset({"none", "null"})


def _parse_origin_list(raw_value: str | None) -> list[str]:
    """Parse a comma-separated origin string into normalized, unique origin URLs.

    Ignores blank entries and literal ``"none"``/``"null"`` values, strips trailing
    slashes, and drops wildcard ``"*"`` because credentialed CORS forbids it.
    """
    if not raw_value:
        return []

    origins: list[str] = []
    seen: set[str] = set()
    for part in raw_value.split(","):
        cleaned = part.strip().rstrip("/")
        if not cleaned or cleaned.lower() in _IGNORED_ORIGIN_TOKENS:
            continue
        if cleaned == "*":
            logger.warning(
                "Ignoring wildcard CORS origin '*' because allow_credentials=True requires explicit origins."
            )
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            origins.append(cleaned)
    return origins


def resolve_cors_origins(environment: str | None = None) -> list[str]:
    """Return allowed CORS origins for the active environment."""
    env = environment if environment is not None else settings.ENVIRONMENT
    raw_origins = (
        settings.CORS_PROD_ORIGIN if env == "prod" else settings.CORS_DEV_ORIGIN
    )
    return _parse_origin_list(raw_origins)


def resolve_cors_allow_headers() -> list[str]:
    """Return allowed request headers, including SECRET_HEADER_NAME when configured."""
    headers = list(DEFAULT_CORS_ALLOW_HEADERS)
    secret_header = (settings.SECRET_HEADER_NAME or "").strip()
    if secret_header and secret_header.lower() not in {h.lower() for h in headers}:
        headers.append(secret_header)
    return headers


def register_cors_middleware(
    app: FastAPI,
    *,
    environment: str | None = None,
    max_age: int = 600,
) -> list[str]:
    """Register Starlette ``CORSMiddleware`` as the outermost middleware layer.

    Must be called AFTER ``JWTValidator`` (and ``LoggingMiddleware``) in ``main.py``
    so Starlette's LIFO middleware stack executes CORS first: handling ``OPTIONS``
    preflights without requiring a JWT and attaching CORS headers even to
    ``401``/``403``/``500`` error responses.
    """
    allow_origins = resolve_cors_origins(environment=environment)
    allow_headers = resolve_cors_allow_headers()

    if allow_origins:
        logger.info(
            "CORS middleware configured for origins: {}",
            ", ".join(allow_origins),
        )
    else:
        logger.warning(
            "CORS middleware configured with no allowed origins for ENVIRONMENT='{}'. "
            "Set CORS_DEV_ORIGIN / CORS_PROD_ORIGIN in .env to enable browser cross-origin requests.",
            environment if environment is not None else settings.ENVIRONMENT,
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=list(DEFAULT_CORS_ALLOW_METHODS),
        allow_headers=allow_headers,
        expose_headers=list(DEFAULT_CORS_EXPOSE_HEADERS),
        max_age=max_age,
    )
    return allow_origins
