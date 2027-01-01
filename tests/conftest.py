from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
import fnmatch
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import duckdb
from httpx import ASGITransport, AsyncClient
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

import clients.duckdb_client as duckdb_module
import clients.embedder_client as embedder_module
import clients.openai_client as openai_module
import clients.postgres_client as postgres_module
import clients.qdrant_client as qdrant_module
import clients.redis_client as redis_module
import clients.s3_client as s3_module
from core.settings import settings

# Provide safe test defaults when optional system env vars are omitted locally
_TEST_SETTINGS_DEFAULTS = {
    "SECRET_HEADER_NAME": "X-Test-Header",
    "SECRET_HEADER_VALUE": "test-secret-value",
    "ACCESS_JWT_SECRET_KEY": "test-access-secret-key-at-least-32-chars-long",
    "REFRESH_JWT_SECRET_KEY": "test-refresh-secret-key-at-least-32-chars-long",
    "ACCESS_JWT_EXPIRY_SEC": 900,
    "REFRESH_JWT_EXPIRY_SEC": 604800,
    "JWT_ALGORITHM": "HS256",
}
for _setting_key, _setting_val in _TEST_SETTINGS_DEFAULTS.items():
    if getattr(settings, _setting_key, None) is None:
        setattr(settings, _setting_key, _setting_val)

# Register all ORM models on Base.metadata
from modules.mcp_server import model as mcp_model  # noqa: F401
from modules.model_memory.personal_chat import model as memory_model  # noqa: F401
from modules.model_memory.workspace_chat import model as workspace_memory_model  # noqa: F401
from modules.personal_chat.agent import model as agent_model  # noqa: F401
from modules.personal_chat.chat import model as chat_model  # noqa: F401
from modules.workspace import model as workspace_model  # noqa: F401
from modules.coworkspace import model as workspace_documents_model  # noqa: F401
from modules.rag.ingestion_pipeline import model  # noqa: F401
from modules.system.authentication import auth_model  # noqa: F401
from modules.system.rbac import rbac_model  # noqa: F401
from modules.system.profile import user_profile_model  # noqa: F401
from modules.system.session import session_model  # noqa: F401
from modules.system.audit_trail import audit_trail_model  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent


def _strip_schema_query(url: str) -> str:
    return url.split("?schema=")[0] if "?schema=" in url else url


def _to_async_postgres_url(url: str) -> str:
    cleaned = _strip_schema_query(url)
    if cleaned.startswith("postgresql+psycopg://"):
        return cleaned.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    if cleaned.startswith("postgresql://"):
        return cleaned.replace("postgresql://", "postgresql+asyncpg://", 1)
    if cleaned.startswith("postgres://"):
        return cleaned.replace("postgres://", "postgresql+asyncpg://", 1)
    return cleaned


def _to_sync_postgres_url(url: str) -> str:
    cleaned = _strip_schema_query(url)
    if cleaned.startswith("postgresql+asyncpg://"):
        return cleaned.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
    if cleaned.startswith("postgresql://"):
        return cleaned.replace("postgresql://", "postgresql+psycopg://", 1)
    if cleaned.startswith("postgres://"):
        return cleaned.replace("postgres://", "postgresql+psycopg://", 1)
    return cleaned


def _resolve_test_database_url() -> str:
    return (os.getenv("TEST_DATABASE_URL") or settings.TEST_DATABASE_URL or "").strip()


@pytest.fixture
def anyio_backend() -> str:
    """Run @pytest.mark.anyio tests on asyncio only (trio is not installed)."""
    return "asyncio"


@pytest.fixture(scope="session")
def prepare_test_database() -> str:
    """Sync TEST_DATABASE_URL with Alembic migrations (exact parity with dev DB).

    Not autouse so pure offline unit tests run without needing PostgreSQL.
    Any test requesting ``mock_postgres_session`` triggers this once per session.
    """
    raw_url = _resolve_test_database_url()
    if not raw_url:
        if os.getenv("CI"):
            pytest.fail(
                "TEST_DATABASE_URL is not configured in CI. "
                "Ensure the CI PostgreSQL service container and TEST_DATABASE_URL env var are set."
            )
        pytest.skip("TEST_DATABASE_URL is not set; skipping real PostgreSQL tests.")

    alembic_cfg = AlembicConfig(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    alembic_cfg.attributes["sqlalchemy.url"] = _to_sync_postgres_url(raw_url)
    alembic_cfg.attributes["configure_logger"] = False

    alembic_command.upgrade(alembic_cfg, "head")
    return _to_async_postgres_url(raw_url)


@pytest_asyncio.fixture
async def mock_postgres_session(
    prepare_test_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[AsyncSession, None]:
    """Provide a real PostgreSQL AsyncSession wrapped in a rolled-back transaction.

    Use with ``@pytest.mark.asyncio``. Every ``session.commit()`` inside a test commits
    only a nested SAVEPOINT; the outer transaction always rolls back at teardown so real
    DB constraints (FKs, UNIQUE, ENUMs, CASCADE/SET NULL) are tested with full isolation.
    """
    engine = create_async_engine(
        prepare_test_database,
        echo=False,
        poolclass=NullPool,
    )

    try:
        async with engine.connect() as conn:
            outer_tx = await conn.begin()
            session = AsyncSession(
                bind=conn,
                expire_on_commit=False,
                join_transaction_mode="create_savepoint",
            )

            @asynccontextmanager
            async def _isolated_session_factory() -> AsyncGenerator[AsyncSession, None]:
                nested_session = AsyncSession(
                    bind=conn,
                    expire_on_commit=False,
                    join_transaction_mode="create_savepoint",
                )
                try:
                    yield nested_session
                finally:
                    await nested_session.close()

            monkeypatch.setattr(postgres_module, "_engine", engine)
            monkeypatch.setattr(
                postgres_module, "session_factory", _isolated_session_factory
            )

            try:
                yield session
            finally:
                await session.close()
                if outer_tx.is_active:
                    await outer_tx.rollback()
    finally:
        await engine.dispose()


@pytest.fixture
def mock_postgres_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Unit test fixture: replaces Postgres engine & session factory with offline mocks."""
    mock_result = MagicMock()
    mock_result.scalar = MagicMock(return_value=1)
    mock_result.scalar_one = MagicMock(return_value=1)
    mock_result.scalar_one_or_none = MagicMock(return_value=None)
    mock_result.fetchall = MagicMock(return_value=[])
    mock_result.fetchone = MagicMock(return_value=None)

    mock_conn = MagicMock()
    mock_conn.execute = AsyncMock(return_value=mock_result)

    mock_conn_ctx = MagicMock()
    mock_conn_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_engine = MagicMock()
    mock_engine.begin = MagicMock(return_value=mock_conn_ctx)
    mock_engine.connect = MagicMock(return_value=mock_conn_ctx)
    mock_engine.dispose = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.execute = AsyncMock(return_value=mock_result)
    mock_session.commit = AsyncMock(return_value=None)
    mock_session.rollback = AsyncMock(return_value=None)
    mock_session.flush = AsyncMock(return_value=None)
    mock_session.close = AsyncMock(return_value=None)
    mock_session.add = MagicMock()
    mock_session.delete = AsyncMock(return_value=None)

    mock_session_ctx = MagicMock()
    mock_session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_session_factory = MagicMock(return_value=mock_session_ctx)

    monkeypatch.setattr(postgres_module, "_engine", mock_engine)
    monkeypatch.setattr(postgres_module, "session_factory", mock_session_factory)
    return SimpleNamespace(
        engine=mock_engine,
        conn=mock_conn,
        session_factory=mock_session_factory,
        session=mock_session,
        result=mock_result,
    )


@pytest.fixture
def mock_model_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Unit test fixture: replaces the module-level AsyncOpenAI client with a mock."""
    mock_client = MagicMock()

    mock_message = MagicMock()
    mock_message.content = "Send a greeting."
    mock_message.tool_calls = None

    mock_choice = MagicMock()
    mock_choice.message = mock_message

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    monkeypatch.setattr(openai_module, "model_client", mock_client)
    return mock_client


@pytest.fixture
def mock_embedder_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Unit test fixture: replaces the module-level AsyncOpenAI embedder client with a mock."""
    mock_client = MagicMock()

    mock_embedding = MagicMock()
    mock_embedding.embedding = [0.1, 0.2, 0.3, 0.4]
    mock_embedding.index = 0

    mock_response = MagicMock()
    mock_response.data = [mock_embedding]

    mock_client.embeddings.create = AsyncMock(return_value=mock_response)
    mock_client.close = AsyncMock(return_value=None)

    monkeypatch.setattr(embedder_module, "embedder_model", mock_client)
    return mock_client


@pytest.fixture
def mock_qdrant_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Unit test fixture: replaces the module-level AsyncQdrantClient singleton with a mock."""
    mock_client = MagicMock()

    mock_collections = MagicMock()
    mock_collections.collections = []

    mock_points = MagicMock()
    mock_points.points = []

    mock_status = MagicMock()
    mock_status.status = "completed"

    mock_client.get_collections = AsyncMock(return_value=mock_collections)
    mock_client.collection_exists = AsyncMock(return_value=True)
    mock_client.create_collection = AsyncMock(return_value=True)
    mock_client.create_payload_index = AsyncMock(return_value=mock_status)
    mock_client.upsert = AsyncMock(return_value=mock_status)
    mock_client.scroll = AsyncMock(return_value=([], None))
    mock_client.query_points = AsyncMock(return_value=mock_points)
    mock_client.delete = AsyncMock(return_value=mock_status)
    mock_client.close = AsyncMock(return_value=None)

    monkeypatch.setattr(qdrant_module, "_qdrant_client", mock_client)
    return mock_client


@pytest.fixture
def mock_s3_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Unit test fixture: replaces the module-level async S3 singleton with an offline mock."""
    mock_body = MagicMock()
    mock_body.read = AsyncMock(return_value=b"")

    mock_client = MagicMock()
    mock_client.head_bucket = AsyncMock(return_value={})
    mock_client.put_object = AsyncMock(return_value={"ETag": '"mock-etag"'})
    mock_client.get_object = AsyncMock(return_value={"Body": mock_body})
    mock_client.head_object = AsyncMock(return_value={"ContentLength": 0})
    mock_client.list_objects_v2 = AsyncMock(
        return_value={"Contents": [], "IsTruncated": False}
    )
    mock_client.delete_object = AsyncMock(return_value={})
    mock_client.generate_presigned_url = AsyncMock(
        return_value="https://s3.example.test/project-storage/test-key"
    )

    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_client)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(s3_module, "_s3_client_ctx", mock_ctx)
    monkeypatch.setattr(s3_module, "_s3_client", mock_client)
    monkeypatch.setattr(s3_module, "_s3_presigner_ctx", None)
    monkeypatch.setattr(s3_module, "_s3_presigner_client", None)
    return mock_client


@pytest.fixture
def mock_duckdb_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Unit test fixture: replaces the module-level DuckDB singleton with an isolated in-memory DB."""
    conn = duckdb.connect(":memory:")
    monkeypatch.setattr(duckdb_module, "_duckdb_conn", conn)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def mock_redis_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Unit & integration test fixture: replaces the AsyncRedis singleton with an in-memory mock."""
    store: dict[str, str] = {}
    sets_store: dict[str, set[str]] = {}
    ttls: dict[str, int] = {}

    async def _get(name: str) -> str | None:
        return store.get(name)

    async def _set(name: str, value: str, *args, ex: int | None = None, **kwargs) -> bool:
        store[name] = value
        if ex is not None:
            ttls[name] = int(ex)
        return True

    async def _mget(keys: list[str]) -> list[str | None]:
        return [store.get(k) for k in keys]

    async def _delete(*names: str) -> int:
        removed = 0
        for k in names:
            if k in store:
                del store[k]
                ttls.pop(k, None)
                removed += 1
            if k in sets_store:
                del sets_store[k]
                removed += 1
        return removed

    async def _exists(*names: str) -> int:
        return sum(1 for k in names if k in store or k in sets_store)

    async def _incr(name: str, amount: int = 1) -> int:
        current = int(store.get(name, 0)) + amount
        store[name] = str(current)
        return current

    async def _expire(name: str, time: int) -> bool:
        if name in store or name in sets_store:
            ttls[name] = int(time)
            return True
        return False

    async def _ttl(name: str) -> int:
        if name not in store and name not in sets_store:
            return -2
        return ttls.get(name, -1)

    async def _sadd(name: str, *values: str) -> int:
        s = sets_store.setdefault(name, set())
        before = len(s)
        s.update(values)
        return len(s) - before

    async def _srem(name: str, *values: str) -> int:
        s = sets_store.get(name)
        if not s:
            return 0
        before = len(s)
        s.difference_update(values)
        return before - len(s)

    async def _scan_iter(match: str | None = None, *args, **kwargs):
        all_keys = list(store.keys()) + [k for k in sets_store.keys() if k not in store]
        for k in all_keys:
            if match is None or fnmatch.fnmatch(k, match):
                yield k

    async def _flushdb() -> bool:
        store.clear()
        sets_store.clear()
        ttls.clear()
        return True

    client = SimpleNamespace(
        store=store,
        get=AsyncMock(side_effect=_get),
        set=AsyncMock(side_effect=_set),
        mget=AsyncMock(side_effect=_mget),
        delete=AsyncMock(side_effect=_delete),
        exists=AsyncMock(side_effect=_exists),
        incr=AsyncMock(side_effect=_incr),
        expire=AsyncMock(side_effect=_expire),
        ttl=AsyncMock(side_effect=_ttl),
        sadd=AsyncMock(side_effect=_sadd),
        srem=AsyncMock(side_effect=_srem),
        scan_iter=_scan_iter,
        flushdb=AsyncMock(side_effect=_flushdb),
        ping=AsyncMock(return_value=True),
        aclose=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(redis_module, "_redis_client", client)
    return client


@pytest_asyncio.fixture
async def async_client(
    mock_postgres_session: AsyncSession,
    mock_redis_client: SimpleNamespace,
) -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP client fixture wired to server's isolated Postgres and Redis fixtures."""
    from database.cache_session import get_async_cache
    from database.db_session import get_async_db
    from main import app

    async def _override_get_async_db():
        yield mock_postgres_session

    async def _override_get_async_cache():
        yield mock_redis_client

    app.dependency_overrides[get_async_db] = _override_get_async_db
    app.dependency_overrides[get_async_cache] = _override_get_async_cache

    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()
