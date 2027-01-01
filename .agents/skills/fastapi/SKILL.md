---
name: FastAPI Asynchronous & Architecture Standards
description: >-
    This document establishes the mandatory standards for route structuring, asynchronous I/O, lifespan management, HTTP status handling, and dependency injection across the Rem backend.

---

## 1. Route Structuring & API Architecture

- Domain modules live under `src/modules/<plane>/<domain>/` (`system/`, `rag/`, `mcp_server/`), with HTTP routes in `*_router.py` (or `router.py`) registered in `src/main.py` via `app.include_router(...)` (and MCP mounted via `app.mount("/mcp", mcp_http_app)`).
- Every route decorator MUST define `summary`, explicit `status_code=status.HTTP_*`, `response_model=<BaseSchema>`, and route `dependencies=[...]` (rate limiters, auth/RBAC guards).

```python
@router.post(
    "/api/private/admin/users/{user_id}/approve",
    summary="Approve pending user registration",
    status_code=status.HTTP_200_OK,
    response_model=UserApprovalActionResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN, RoleName.ADMIN)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def approve_user(
    user_id: UUID,
    service: AuthenticationService = Depends(),
) -> UserApprovalActionResponse:
    return await service.approve_user_registration(user_id=user_id)
```

---

## 2. Non-Blocking Asynchronous I/O Invariants

- Define all endpoints, services, and repository methods with `async def` and `await` all DB, cache, storage, and HTTP I/O.
- Never call blocking operations (`time.sleep`, `requests`, synchronous file I/O, legacy `session.query`) on the event loop.
- Offload CPU-bound work (Argon2id password hashing, Docling/PDF parsing, pandas/ReportLab) with `await asyncio.to_thread(...)`.

---

## 3. Lifespan Context Manager (`src/main.py`)

Manage all client startup/shutdown through `@asynccontextmanager async def lifespan(app: FastAPI)` in `src/main.py` (never `@app.on_event`):

- **Startup order:**
  1. `await init_postgres_client()`, then idempotently sync RBAC enums via `RBACRepository(db=session).sync_enums_to_db()`.
  2. Initialize capability-gated clients: `ENABLE_QDRANT` (`init_qdrant_client`), `ENABLE_S3` (`init_s3_client`), `is_reranker_active() and RERANKER_CALIBRATE_ON_STARTUP` (`calibrate_reranker`), `ENABLE_REDIS` (`init_redis_client`), `ENABLE_DUCKDB` (`init_duckdb_client`).
  3. Initialize AI clients: `await init_model_clients()` (LLM/VLM) and `await init_embedder_client()`.
  4. Enter nested `async with mcp_http_app.lifespan(app): yield`.
- **Shutdown (`finally:`):** Close every client individually (`close_s3_connection`, `close_qdrant_connection`, `close_postgres_connection`, `close_embedder_connection`, `close_model_connection`, `close_redis_connection`, `close_duckdb_connection`) with per-client `try/except` so one failure never skips remaining cleanups.
- **Docs & Probes:** Gate OpenAPI/Swagger in `prod` via `resolve_docs_urls()`, and expose `/health` (liveness) and `/ready` (dependency readiness).

---

## 4. HTTP Status Codes & Error Handling

- Always use `fastapi.status` constants (`HTTP_200_OK`, `HTTP_201_CREATED`, `HTTP_204_NO_CONTENT`, `HTTP_400_BAD_REQUEST`, `HTTP_401_UNAUTHORIZED`, `HTTP_403_FORBIDDEN`, `HTTP_404_NOT_FOUND`, `HTTP_409_CONFLICT`, `HTTP_422_UNPROCESSABLE_ENTITY`).
- Raise typed subclasses of `AppException` from `src/exceptions/app_exception.py` (`NotFoundException`, `ConflictException`, `UnauthorizedException`, `ForbiddenException`, `BadRequestException`, `InternalServerException`); global handlers registered via `register_exception_handlers(app)` serialize consistent JSON errors.

---

## 5. Dependency Injection (`Depends`) Hierarchy

Follow **Router ➔ Service ➔ Repository ➔ AsyncSession / Cache**:
- **Router:** `service: <Domain>Service = Depends()`, auth/RBAC/rate-limit guards, `Request`/`Response` for headers & HTTP-only cookies.
- **Service:** Domain repositories via `Depends()`, Redis via `Depends(get_async_cache)` (`database.cache_session`).
- **Repository:** `db: AsyncSession = Depends(get_async_db)` (`database.db_session`). Never instantiate `AsyncSession` manually in routers or services (except isolated background tasks using `postgres_session()`).
