import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loguru import logger
from sqlalchemy import text
from starlette.types import ASGIApp, Receive, Scope, Send

from core.logging import setup_logging
from core.runtime_config import (
    get_runtime_config,
    pin_runtime_config,
    runtime_config_store,
)
from core.settings import settings

# import clients
from clients.classifier_client import (
    close_classifier_client,
    init_classifier_client,
    is_classifier_enabled,
)
from clients.duckdb_client import (
    close_duckdb_connection,
    duckdb_client,
    init_duckdb_client,
)
from clients.embedder_client import close_embedder_connection, init_embedder_client
from clients.langgraph_checkpointer import (
    close_langgraph_checkpointer,
    init_langgraph_checkpointer,
)
from clients.openai_client import (
    close_model_connection,
    init_model_clients,
    probe_model_vision_support,
)
from clients.postgres_client import (
    close_postgres_connection,
    get_db_engine,
    init_postgres_client,
    postgres_session,
)
from clients.qdrant_client import (
    close_qdrant_connection,
    init_qdrant_client,
    qdrant_client,
)
from clients.redis_client import (
    close_redis_connection,
    init_redis_client,
    redis_client,
)
from clients.reranker_client import is_reranker_active
from clients.s3_client import (
    close_s3_connection,
    init_s3_client,
    s3_client,
)

from modules.rag.retriever.calibration import calibrate_reranker
from modules.system.rbac.rbac_repository import RBACRepository

# import models
from modules.mcp_server import model as mcp_model  # noqa: F401
from modules.model_memory.personal_chat import model as memory_model  # noqa: F401
from modules.model_memory.workspace_chat import model as workspace_memory_model  # noqa: F401
from modules.personal_chat.agent import model as agent_model  # noqa: F401
from modules.personal_chat.chat import model as chat_model  # noqa: F401
from modules.workspace import model as workspace_model  # noqa: F401
from modules.coworkspace import model as workspace_documents_model  # noqa: F401
from modules.rag.ingestion_pipeline import *  # noqa: F401, F403
from modules.system.audit_trail import audit_trail_model  # noqa: F401
from modules.system.authentication import auth_model  # noqa: F401
from modules.system.config import model as system_config_model  # noqa: F401
from modules.system.profile import user_profile_model  # noqa: F401
from modules.system.rbac import rbac_model  # noqa: F401
from modules.system.session import session_model  # noqa: F401

# import routers & MCP server
from modules.mcp_server.registry.repository import MCPRegistryRepository
from modules.mcp_server.registry.router import router as mcp_registry_router
from modules.mcp_server.registry.service import MCPRegistryService
from modules.mcp_server.server import mcp_http_app
from modules.model_memory.personal_chat.router import router as personal_memory_router
from modules.model_memory.workspace_chat.router import router as workspace_memory_router
from modules.personal_chat.agent.router import router as personal_chat_agent_router
from modules.personal_chat.agent.run_manager import agent_run_manager
from modules.personal_chat.chat.router import router as personal_chat_router
from modules.workspace.realtime import workspace_realtime_hub
from modules.workspace.router import router as workspace_router
from modules.coworkspace.router import (
    router as personal_chat_documents_router,
)
from modules.personal_chat.folders.router import router as personal_chat_folders_router
from modules.rag.document_source.router import router as document_source_router
from modules.rag.ingestion_pipeline.router import router as ingestion_router
from modules.system.audit_trail.audit_trail_router import router as audit_trail_router
from modules.system.authentication.auth_router import router as auth_router
from modules.system.config.repository import SystemConfigRepository
from modules.system.config.router import router as system_config_router
from modules.system.config.service import seed_system_config_if_absent
from modules.system.profile.user_profile_router import router as user_profile_router
from modules.system.rbac.rbac_router import router as rbac_router
from modules.system.session.session_router import router as session_router

# import Middlewares
from core.logging_middleware import LoggingMiddleware
from exceptions.exception_handlers import register_exception_handlers
from middlewares.cors import register_cors_middleware
from middlewares.jwt_validator import JWTValidator

# Initialize Loguru logger configuration and intercept standard logging
setup_logging()


def resolve_docs_urls(
    environment: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(docs_url, redoc_url, openapi_url)`` for the given environment.

    In ``prod``, OpenAPI/Swagger/ReDoc routes default to ``None`` (disabled)
    unless explicitly configured via ``API_DOCS_URL`` / ``API_REDOC_URL`` / ``OPENAPI_URL``.
    """
    env = environment if environment is not None else settings.ENVIRONMENT
    if env == "prod":
        return (
            settings.API_DOCS_URL,
            settings.API_REDOC_URL,
            settings.OPENAPI_URL,
        )
    return (
        settings.API_DOCS_URL or "/docs",
        settings.API_REDOC_URL or "/redoc",
        settings.OPENAPI_URL or "/openapi.json",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI Lifespan context manager for startup and shutdown hooks."""
    logger.info(
        f" Starting up {settings.APP_NAME} (Environment: {settings.ENVIRONMENT})..."
    )

    try:
        try:
            await init_postgres_client()
            logger.info(" Startup -> Postgres initialized successfully.")

            if settings.ENABLE_LANGGRAPH_CHECKPOINTER:
                await init_langgraph_checkpointer()
                logger.info(" Startup -> LangGraph Postgres checkpointer initialized successfully.")
            else:
                logger.info(
                    " Startup -> LangGraph Postgres checkpointer disabled by configuration "
                    "(ENABLE_LANGGRAPH_CHECKPOINTER=False); using InMemorySaver fallback."
                )

            # Idempotently sync RBAC roles and permissions from code enums
            logger.info("Synchronizing RBAC enums and default presets to database...")
            session_factory = postgres_session()
            if session_factory is None:
                raise RuntimeError(
                    "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
                )
            async with session_factory() as session:
                rbac_repo = RBACRepository(db=session)
                sync_result = await rbac_repo.sync_enums_to_db()
                logger.info(f"RBAC enum sync on startup completed: {sync_result}")

            if settings.ENABLE_QDRANT:
                await init_qdrant_client()
                logger.info(" Startup -> Qdrant initialized successfully.")
            else:
                logger.info(" Startup -> Qdrant disabled by configuration (ENABLE_QDRANT=False).")

            if settings.ENABLE_S3:
                await init_s3_client()
                logger.info(" Startup -> S3 initialized successfully.")
            else:
                logger.info(" Startup -> S3 disabled by configuration (ENABLE_S3=False).")

            if is_reranker_active() and settings.RERANKER_CALIBRATE_ON_STARTUP:
                anchors = await calibrate_reranker()
                if anchors is not None:
                    logger.info(
                        f" Startup -> Reranker calibrated (neg={anchors.neg_anchor:.6f}, pos={anchors.pos_anchor:.6f})."
                    )
            else:
                logger.info(
                    " Startup -> Skipping reranker startup calibration (disabled by configuration)."
                )

            if settings.ENABLE_REDIS:
                await init_redis_client()
                logger.info(" Startup -> Redis initialized successfully.")
            else:
                if settings.ENABLE_AUTH_MIDDLEWARE:
                    logger.warning(
                        " Startup -> ENABLE_REDIS=False while ENABLE_AUTH_MIDDLEWARE=True; "
                        "JWT session checks require Redis."
                    )
                logger.info(" Startup -> Redis disabled by configuration (ENABLE_REDIS=False).")

            if settings.ENABLE_DUCKDB:
                await init_duckdb_client()
                logger.info(" Startup -> DuckDB initialized successfully.")
            else:
                logger.info(" Startup -> DuckDB disabled by configuration (ENABLE_DUCKDB=False).")

            await init_model_clients()
            logger.info(" Startup -> LLM client initialized successfully.")

            # Hydrate Tier 1 runtime configuration store (seed-if-absent -> DB load -> Pub/Sub + 30s poll)
            if settings.SYSTEM_CONFIG_SEED_PATH:
                async with session_factory() as seed_session:
                    seeded_sections = await seed_system_config_if_absent(
                        repo=SystemConfigRepository(db=seed_session),
                        seed_path=settings.SYSTEM_CONFIG_SEED_PATH,
                    )
                    logger.info(
                        f" Startup -> Tier 1 config seed-if-absent completed ({seeded_sections} seeded)."
                    )

            async def _load_config_entries():
                async with session_factory() as cfg_session:
                    return await SystemConfigRepository(db=cfg_session).load_effective_entries_map()

            async def _load_config_max_version() -> int:
                async with session_factory() as cfg_session:
                    return await SystemConfigRepository(db=cfg_session).get_max_version()

            runtime_config_store.configure_loaders(
                entries_loader=_load_config_entries,
                version_loader=_load_config_max_version,
                redis_client_getter=redis_client if settings.ENABLE_REDIS else None,
            )
            await runtime_config_store.reload(force=True)
            await runtime_config_store.start_background_sync(
                redis_client_getter=redis_client,
            )
            logger.info(
                f" Startup -> RuntimeConfigStore hydrated (version={runtime_config_store.version})."
            )

            if settings.LLM_VALIDATE_VISION_ON_STARTUP:
                active_main_model = get_runtime_config().models_active.main_llm_model
                await probe_model_vision_support(active_main_model)
                logger.info(
                    f" Startup -> Verified multimodal vision capability for '{active_main_model}'."
                )

            await init_embedder_client()
            logger.info(" Startup -> Embedder client initialized successfully.")

            if is_classifier_enabled():
                classifier_ready = await init_classifier_client()
                if classifier_ready:
                    logger.info(
                        f" Startup -> Zero-shot classifier '{settings.WORKSPACE_CLASSIFIER_MODEL_NAME}' initialized successfully."
                    )
                else:
                    logger.warning(
                        f" Startup -> Zero-shot classifier '{settings.WORKSPACE_CLASSIFIER_MODEL_NAME}' could not be loaded; "
                        "Workspace Auto-Assist will fall back to Mention-Only."
                    )
            else:
                logger.info(
                    " Startup -> Zero-shot classifier disabled by configuration (WORKSPACE_CLASSIFIER_ENABLED=False)."
                )

            async with session_factory() as session:
                mcp_registry_service = MCPRegistryService(
                    repo=MCPRegistryRepository(db=session),
                    rbac_service=None,  # type: ignore[arg-type]
                )
                seeded_mcp = await mcp_registry_service.seed_internal_mcp()
                logger.info(
                    f"Built-in MCP server seed on startup completed: slug={seeded_mcp.slug}"
                )

        except Exception:
            logger.exception("Failed during application startup.")
            raise

        async with mcp_http_app.lifespan(app):
            logger.info(" Startup -> FastMCP server initialized successfully.")
            yield
    finally:
        logger.info(f" Shutting down {settings.APP_NAME} clients...")
        try:
            await runtime_config_store.stop_background_sync()
            logger.info(" Shutdown -> RuntimeConfigStore background sync stopped cleanly.")
        except Exception:
            logger.exception(" Error stopping RuntimeConfigStore background sync.")
        try:
            await agent_run_manager.shutdown()
            logger.info(" Shutdown -> Detached agent runs drained cleanly.")
        except Exception:
            logger.exception(" Error shutting down detached agent runs.")
        try:
            await workspace_realtime_hub.shutdown()
            logger.info(" Shutdown -> Workspace realtime hub drained cleanly.")
        except Exception:
            logger.exception(" Error shutting down Workspace realtime hub.")
        for name, closer in (
            ("Classifier", close_classifier_client),
            ("S3", close_s3_connection),
            ("Qdrant", close_qdrant_connection),
            ("LangGraphCheckpointer", close_langgraph_checkpointer),
            ("Postgres", close_postgres_connection),
            ("Embedder", close_embedder_connection),
            ("OpenAI", close_model_connection),
            ("Redis", close_redis_connection),
            ("DuckDB", close_duckdb_connection),
        ):
            try:
                await closer()
                logger.info(" Shutdown -> Clients connection closed successfully.")
            except Exception:
                logger.exception(f" Error closing {name} client during shutdown.")


# Conditionally disable Swagger UI (/docs), ReDoc (/redoc), and OpenAPI schema (/openapi.json) in production
docs_url, redoc_url, openapi_url = resolve_docs_urls()

app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    docs_url=docs_url,
    redoc_url=redoc_url,
    openapi_url=openapi_url,
    lifespan=lifespan,
)

class _PinRuntimeConfigMiddleware:
    """Pure ASGI middleware pinning an immutable Tier 1 runtime config snapshot per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with pin_runtime_config():
            await self.app(scope, receive, send)


# Register global pure-ASGI middleware (LIFO order: last added = outermost)
# Using pure ASGI middleware everywhere avoids Starlette BaseHTTPMiddleware stream buffering.
# CORSMiddleware must be registered last so preflight OPTIONS bypass JWTValidator
# and error responses (401/403/500) still carry CORS headers.
app.add_middleware(_PinRuntimeConfigMiddleware)
app.add_middleware(LoggingMiddleware)
if settings.ENABLE_AUTH_MIDDLEWARE:
    app.add_middleware(JWTValidator)
register_cors_middleware(app)

# Register global exception handlers
register_exception_handlers(app)


# mount module routers & MCP server
app.include_router(auth_router)
app.include_router(user_profile_router)
app.include_router(session_router)
app.include_router(rbac_router)
app.include_router(audit_trail_router)
app.include_router(system_config_router)
app.include_router(ingestion_router)
app.include_router(document_source_router)
app.include_router(personal_chat_folders_router)
app.include_router(personal_chat_router)
app.include_router(personal_chat_agent_router)
app.include_router(personal_chat_documents_router)
app.include_router(personal_memory_router)
app.include_router(workspace_router)
app.include_router(workspace_memory_router)
app.include_router(mcp_registry_router)
app.mount("/mcp", mcp_http_app)


@app.get("/health", tags=["System"])
async def health_check():
    """Liveness check endpoint verifying the application process is responsive."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
    }


async def _check_postgres_ready() -> dict[str, str]:
    engine = get_db_engine()
    if engine is None:
        return {"status": "error", "detail": "Postgres engine is not initialized."}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


async def _check_redis_ready() -> dict[str, str]:
    if not settings.ENABLE_REDIS:
        return {"status": "disabled"}
    client = redis_client()
    if client is None:
        return {"status": "error", "detail": "Redis client is not initialized."}
    try:
        await client.ping()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


async def _check_qdrant_ready() -> dict[str, str]:
    if not settings.ENABLE_QDRANT:
        return {"status": "disabled"}
    client = qdrant_client()
    if client is None:
        return {"status": "error", "detail": "Qdrant client is not initialized."}
    try:
        await client.get_collections()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


async def _check_s3_ready() -> dict[str, str]:
    if not settings.ENABLE_S3:
        return {"status": "disabled"}
    client = s3_client()
    if client is None:
        return {"status": "error", "detail": "S3 client is not initialized."}
    try:
        await client.head_bucket(Bucket=settings.S3_BUCKET_NAME)
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


async def _check_duckdb_ready() -> dict[str, str]:
    if not settings.ENABLE_DUCKDB:
        return {"status": "disabled"}
    conn = duckdb_client()
    if conn is None:
        return {"status": "error", "detail": "DuckDB client is not initialized."}
    try:
        await asyncio.to_thread(conn.execute, "SELECT 1")
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


async def _check_runtime_config_ready() -> dict[str, Any]:
    if not runtime_config_store.is_hydrated:
        return {"status": "error", "detail": "RuntimeConfigStore is not hydrated."}
    return {"status": "ok", "version": runtime_config_store.version}


@app.get("/ready", tags=["System"])
async def readiness_check():
    """Readiness probe verifying live connectivity across all enabled infrastructure backends."""
    postgres_res, redis_res, qdrant_res, s3_res, duckdb_res, config_res = await asyncio.gather(
        _check_postgres_ready(),
        _check_redis_ready(),
        _check_qdrant_ready(),
        _check_s3_ready(),
        _check_duckdb_ready(),
        _check_runtime_config_ready(),
    )
    checks: dict[str, Any] = {
        "postgres": postgres_res,
        "redis": redis_res,
        "qdrant": qdrant_res,
        "s3": s3_res,
        "duckdb": duckdb_res,
        "runtime_config": config_res,
    }
    all_ready = all(c["status"] in ("ok", "disabled") for c in checks.values())
    status_code = 200 if all_ready else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ready" if all_ready else "not_ready",
            "app_name": settings.APP_NAME,
            "environment": settings.ENVIRONMENT,
            "checks": checks,
        },
    )
