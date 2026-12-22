from types import TracebackType
from typing import TYPE_CHECKING, Generic, TypeVar

import duckdb
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy.ext.asyncio import AsyncSession

from clients.duckdb_client import duckdb_client
import clients.openai_client as openai_client_module
from clients.postgres_client import postgres_session
from clients.qdrant_client import qdrant_client
from clients.redis_client import redis_client
from core.runtime_config import get_runtime_config
from database.s3_service import S3StorageService
from modules.mcp_server.context import get_request_scope
from modules.mcp_server.schema import ToolRequestScope

if TYPE_CHECKING:
    from modules.mcp_server.resources.document_retrieval.guardrail import RetrievalGuardrail
    from modules.mcp_server.resources.duckdb_sql.guardrail import DuckDBSQLGuardrail
    from modules.mcp_server.resources.image_vision.guardrail import VisionGuardrail
    from modules.mcp_server.resources.turn_memory.guardrail import MemoryGuardrail
    from modules.rag.retriever.document_reranker import DocumentReranker
    from modules.rag.retriever.document_retriever import DocumentRetriever

T = TypeVar("T")


class _AsyncValueContext(Generic[T]):
    """Async context manager yielding a pre-built value without entering/closing it."""

    def __init__(self, value: T) -> None:
        self._value = value

    async def __aenter__(self) -> T:
        return self._value

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


class _DBSessionContext:
    """Per-call async SQLAlchemy session context manager with rollback on error."""

    def __init__(self, *, required: bool) -> None:
        self._required = required
        self._session_cm = None
        self._session: AsyncSession | None = None

    async def __aenter__(self) -> AsyncSession | None:
        factory = postgres_session()
        if factory is None:
            if self._required:
                raise RuntimeError(
                    "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
                )
            return None
        self._session_cm = factory()
        self._session = await self._session_cm.__aenter__()
        return self._session

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._session is not None and exc_type is not None:
            await self._session.rollback()
        if self._session_cm is not None:
            await self._session_cm.__aexit__(exc_type, exc, tb)
            self._session_cm = None
            self._session = None


class _DuckDBCursorContext:
    """Per-call read-only DuckDB cursor context manager backed by the shared singleton."""

    def __init__(self) -> None:
        self._cursor: duckdb.DuckDBPyConnection | None = None

    async def __aenter__(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb_client()
        if conn is None:
            raise RuntimeError(
                "DuckDB client is not initialized. Call init_duckdb_client() first."
            )
        cursor = conn.cursor()
        cursor.execute("BEGIN TRANSACTION READ ONLY")
        self._cursor = cursor
        return cursor

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        cursor = self._cursor
        self._cursor = None
        if cursor is not None:
            try:
                cursor.execute("ROLLBACK")
            except duckdb.Error:
                pass
            cursor.close()


# ===========================================================================================
# PER-CALL DEPENDENCIES (use with fastmcp.dependencies.Depends)
# ===========================================================================================


def get_db_session() -> _DBSessionContext:
    """Provide a per-call async SQLAlchemy session backed by the shared Postgres pool."""
    return _DBSessionContext(required=True)


def get_optional_db_session() -> _DBSessionContext:
    """Yield a Postgres session when initialized, or None for offline/non-tabular hydration."""
    return _DBSessionContext(required=False)


def get_duckdb_conn() -> _DuckDBCursorContext:
    """Provide a per-call read-only DuckDB cursor backed by the shared DuckDB singleton."""
    return _DuckDBCursorContext()


def get_redis_client() -> _AsyncValueContext[AsyncRedis]:
    """Yield the initialized shared AsyncRedis client without entering its own context manager."""
    client = redis_client()
    if client is None:
        raise RuntimeError(
            "Redis client is not initialized. Call init_redis_client() first."
        )
    return _AsyncValueContext(client)


def get_qdrant_client() -> _AsyncValueContext[AsyncQdrantClient]:
    """Yield the initialized shared AsyncQdrantClient without entering its own context manager."""
    client = qdrant_client()
    if client is None:
        raise RuntimeError(
            "Qdrant client is not initialized. Call init_qdrant_client() first."
        )
    return _AsyncValueContext(client)


def get_tool_request_scope() -> ToolRequestScope | None:
    """Return the active per-request security/deduplication scope if set."""
    return get_request_scope()


# ===========================================================================================
# APP-SCOPED SINGLETON DEPENDENCIES (use with fastmcp.dependencies.Shared)
# ===========================================================================================


def get_sql_guardrail() -> "DuckDBSQLGuardrail":
    """Shared stateless DuckDB read-only SQL guardrail."""
    from modules.mcp_server.resources.duckdb_sql.guardrail import DuckDBSQLGuardrail

    g = get_runtime_config().mcp_guardrails
    return DuckDBSQLGuardrail(
        max_rows=g.duckdb_max_rows,
        max_query_length=g.duckdb_max_query_length,
    )


def get_vision_guardrail() -> "VisionGuardrail":
    """Shared stateless S3 image inspection guardrail."""
    from modules.mcp_server.resources.image_vision.guardrail import VisionGuardrail

    g = get_runtime_config().mcp_guardrails
    return VisionGuardrail(max_question_length=g.vision_max_question_length)


def get_retrieval_guardrail() -> "RetrievalGuardrail":
    """Shared stateless retrieval expansion guardrail."""
    from modules.mcp_server.resources.document_retrieval.guardrail import RetrievalGuardrail

    g = get_runtime_config().mcp_guardrails
    return RetrievalGuardrail(
        max_query_length=g.retrieval_max_query_length,
        max_top_k=g.retrieval_max_top_k,
    )


def get_memory_guardrail() -> "MemoryGuardrail":
    """Shared stateless thread-isolated turn lookup guardrail."""
    from modules.mcp_server.resources.turn_memory.guardrail import MemoryGuardrail

    g = get_runtime_config().mcp_guardrails
    return MemoryGuardrail(
        max_turns=g.memory_max_turns,
        max_id_length=g.memory_max_id_length,
    )


def get_s3_service() -> S3StorageService:
    """Shared S3 storage helper backed by the initialized aioboto3 client."""
    return S3StorageService()


def get_document_retriever() -> "_AsyncValueContext[DocumentRetriever]":
    """Shared Hybrid DocumentRetriever (avoids reloading FastEmbed BM25 per call)."""
    from modules.rag.retriever.document_retriever import DocumentRetriever

    return _AsyncValueContext(DocumentRetriever())


def get_document_reranker() -> "_AsyncValueContext[DocumentReranker]":
    """Shared Two-Anchor calibrated DocumentReranker."""
    from modules.rag.retriever.document_reranker import DocumentReranker

    return _AsyncValueContext(DocumentReranker())


def get_llm_client() -> _AsyncValueContext[AsyncOpenAI]:
    """Shared OpenAI-compatible async client for unified multimodal LLM/vision inference."""
    return _AsyncValueContext(openai_client_module.get_llm_client())
