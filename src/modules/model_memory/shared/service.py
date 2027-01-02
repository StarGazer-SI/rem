import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from typing import Any
from uuid import UUID, uuid4

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.postgres_client import postgres_session
from clients.redis_client import redis_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.shared.protocols import (
    OptimisticLockError,
    TopicMemoryRepositoryProtocol,
)
from modules.model_memory.shared.pruner import MemoryPrunerEngine
from modules.model_memory.shared.read_graph import (
    _topic_orm_to_brief,
    build_memory_read_graph,
)
from modules.model_memory.shared.schema import (
    ConversationMemoryPort,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryWriteRequest,
    MemoryWriteResult,
    OutboxOp,
)
from modules.model_memory.shared.summarizer import MemorySummarizerEngine
from modules.model_memory.shared.topic_drift import TopicDriftEngine
from modules.model_memory.shared.vector_store import TopicMemoryVectorStore
from modules.model_memory.shared.write_graph import (
    _build_uncompacted_preview,
    build_memory_write_graph,
)
from utils.maintain_cache_key import MaintainCacheKeyUtils

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]
RepositoryFactory = Callable[[AsyncSession], TopicMemoryRepositoryProtocol]


class BaseTopicMemoryService:
    """Shared ``ConversationMemoryPort`` facade for Topic Bucket v2 Conversational Memory.

    Subclasses (`PersonalMemoryService`, `WorkspaceMemoryService`) supply:
    - `_create_repository(db)`: scoped Postgres repository implementation
    - `_default_vector_store()`: tenant-isolated Qdrant store
    - `cache_scope_prefix`: Redis key prefix (`"memory"` vs `"ws_memory"`)
    - `serialize_writes`: when True (Workspace Chat), serializes concurrent writes per stream
      via an in-process async lock + extended lock retry so busy multi-user channels never
      drop messages on lock contention.
    """

    cache_scope_prefix: str = "memory"
    serialize_writes: bool = False

    def __init__(
        self,
        *,
        session_factory: SessionFactory | None = None,
        repository_factory: RepositoryFactory | None = None,
        vector_store: TopicMemoryVectorStore | None = None,
        drift_engine: TopicDriftEngine | None = None,
        summarizer: MemorySummarizerEngine | None = None,
        pruner: MemoryPrunerEngine | None = None,
        cache_utils: MaintainCacheKeyUtils | None = None,
        read_graph: Any | None = None,
        write_graph: Any | None = None,
        lock_ttl_sec: int | None = None,
        lock_retry_attempts: int | None = None,
        lock_retry_delay_sec: float | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repository_factory = repository_factory
        self._vector_store = vector_store
        self._drift_engine = drift_engine
        self._summarizer = summarizer
        self._pruner = pruner
        self._cache_utils = cache_utils
        self._read_graph = read_graph
        self._write_graph = write_graph
        self._lock_ttl_override = lock_ttl_sec
        self._lock_retry_attempts_override = lock_retry_attempts
        self._lock_retry_delay_override = lock_retry_delay_sec
        self._stream_locks: dict[UUID, asyncio.Lock] = {}

    def _create_repository(self, db: AsyncSession) -> TopicMemoryRepositoryProtocol:
        if self._repository_factory is not None:
            return self._repository_factory(db)
        raise NotImplementedError("Subclasses must implement _create_repository or pass repository_factory.")

    def _default_vector_store(self) -> TopicMemoryVectorStore:
        return TopicMemoryVectorStore()

    def _default_summarizer(self) -> MemorySummarizerEngine | None:
        return None

    def _get_summarizer(self) -> MemorySummarizerEngine | None:
        if self._summarizer is None:
            self._summarizer = self._default_summarizer()
        return self._summarizer

    def _cache_kwargs(self) -> dict[str, Any]:
        return (
            {"scope_prefix": self.cache_scope_prefix}
            if self.cache_scope_prefix != "memory"
            else {}
        )

    def _get_stream_lock(self, stream_id: UUID) -> asyncio.Lock:
        lock = self._stream_locks.get(stream_id)
        if lock is None:
            lock = asyncio.Lock()
            self._stream_locks[stream_id] = lock
        return lock

    @property
    def lock_ttl_sec(self) -> int:
        return (
            self._lock_ttl_override
            if self._lock_ttl_override is not None
            else get_runtime_config().cache_ttls.memory_write_lock_ttl_sec
        )

    @property
    def lock_retry_attempts(self) -> int:
        val = (
            self._lock_retry_attempts_override
            if self._lock_retry_attempts_override is not None
            else get_runtime_config().memory_config.lock_retry_attempts
        )
        base = max(1, val)
        return max(base, 10) if self.serialize_writes and self._lock_retry_attempts_override is None else base

    @property
    def lock_retry_delay_sec(self) -> float:
        val = (
            self._lock_retry_delay_override
            if self._lock_retry_delay_override is not None
            else get_runtime_config().memory_config.lock_retry_delay_sec
        )
        return max(0.0, val)

    def _open_session(self) -> AbstractAsyncContextManager[AsyncSession]:
        factory = self._session_factory if self._session_factory is not None else postgres_session()
        if factory is None:
            raise RuntimeError(
                "PostgreSQL session factory is not initialized. Call init_postgres_client() first."
            )
        return factory()

    def _get_cache_utils(self) -> MaintainCacheKeyUtils:
        if self._cache_utils is None:
            self._cache_utils = MaintainCacheKeyUtils()
        return self._cache_utils

    def _get_vector_store(self) -> TopicMemoryVectorStore:
        if self._vector_store is None:
            self._vector_store = self._default_vector_store()
        return self._vector_store

    def _get_read_graph(self) -> Any:
        if self._read_graph is None:
            self._read_graph = build_memory_read_graph(
                vector_store=self._get_vector_store(),
                pruner=self._pruner,
                cache_utils=self._get_cache_utils(),
                cache_scope_prefix=self.cache_scope_prefix,
            )
        return self._read_graph

    def _get_write_graph(self) -> Any:
        if self._write_graph is None:
            self._write_graph = build_memory_write_graph(
                vector_store=self._get_vector_store(),
                drift_engine=self._drift_engine,
                summarizer=self._get_summarizer(),
                cache_utils=self._get_cache_utils(),
                cache_scope_prefix=self.cache_scope_prefix,
            )
        return self._write_graph

    def _has_live_redis(self) -> bool:
        cache = self._get_cache_utils()
        if not isinstance(cache, MaintainCacheKeyUtils):
            return True
        if getattr(cache, "_async_cache", None) is not None:
            return True
        return bool(settings.ENABLE_REDIS and redis_client() is not None)

    async def _acquire_write_lock_with_retry(
        self,
        conversation_id: UUID,
        lock_token: str,
    ) -> tuple[bool, bool]:
        """Return `(acquired, used_redis_lock)` with graceful fallback when Redis is off."""
        if not self._has_live_redis():
            return True, False

        cache = self._get_cache_utils()
        c_kwargs = self._cache_kwargs()
        for attempt in range(self.lock_retry_attempts):
            acquired = await cache.acquire_memory_write_lock(
                conversation_id=conversation_id,
                lock_token=lock_token,
                ttl_sec=self.lock_ttl_sec,
                **c_kwargs,
            )
            if acquired:
                return True, True
            if attempt + 1 < self.lock_retry_attempts and self.lock_retry_delay_sec > 0:
                await asyncio.sleep(self.lock_retry_delay_sec)
        return False, True

    async def get_hot_routing_hints(
        self,
        *,
        conversation_id: UUID,
        user_id: UUID | None = None,
    ) -> tuple[str | None, list[str]]:
        """Read lightweight `(focus_topic_title, recent_turn_hints)` from Redis before `classify()`."""
        if not self._has_live_redis():
            return None, []
        cache = self._get_cache_utils()
        c_kwargs = self._cache_kwargs()
        try:
            raw_focus, raw_recent = await asyncio.gather(
                cache.get_memory_focus_topic(conversation_id, **c_kwargs),
                cache.get_memory_recent_turns(conversation_id, **c_kwargs),
            )
        except Exception:
            return None, []

        focus_title: str | None = None
        if isinstance(raw_focus, dict):
            raw_t = raw_focus.get("title")
            if isinstance(raw_t, str) and raw_t.strip():
                focus_title = raw_t.strip()[:120]

        hints: list[str] = []
        if isinstance(raw_recent, list):
            for item in raw_recent[-3:]:
                if not isinstance(item, dict):
                    continue
                speaker_type = item.get("speaker_type")
                sender = str(item.get("sender_name") or "").strip()
                q = str(item.get("user_query") or "").strip()
                a = str(item.get("assistant_answer") or "").strip()
                if speaker_type == "human" and q:
                    label = sender or "Member"
                    hints.append(f"{label}: {q[:140]}".strip())
                elif speaker_type == "assistant" and a:
                    hints.append(f"Assistant: {a[:140]}".strip())
                elif q or a:
                    hints.append(f"User: {q[:90]} | Assistant: {a[:110]}".strip())
        return focus_title, hints

    async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext:
        """Assemble route-specific Topic Bucket v2 memory context using a short-lived read session."""
        read_graph = self._get_read_graph()
        async with self._open_session() as db:
            repo = self._create_repository(db)
            out = await read_graph.ainvoke(
                {"request": request},
                config={"configurable": {"repository": repo}},
            )
            return out["result"]

    async def _record_turn_unlocked(self, request: MemoryWriteRequest) -> MemoryWriteResult:
        cache = self._get_cache_utils()
        write_graph = self._get_write_graph()
        lock_token = str(uuid4())
        c_kwargs = self._cache_kwargs()

        acquired, used_redis_lock = await self._acquire_write_lock_with_retry(
            conversation_id=request.conversation_id,
            lock_token=lock_token,
        )
        if not acquired:
            logger.info(
                "Skipping memory write for stream={} because write lock is busy.",
                request.conversation_id,
            )
            return MemoryWriteResult(
                skipped=True,
                compaction_triggered=False,
                skip_reason="write_lock_busy",
            )

        try:
            for attempt in range(2):
                async with self._open_session() as db:
                    repo = self._create_repository(db)
                    try:
                        if not used_redis_lock:
                            try:
                                await repo.acquire_pg_advisory_xact_lock(request.conversation_id)
                            except Exception as exc:
                                logger.debug(
                                    "PG advisory lock skipped (non-PG dialect or mock): {}",
                                    exc,
                                )
                        out = await write_graph.ainvoke(
                            {"request": request},
                            config={"configurable": {"repository": repo}},
                        )
                        return out["result"]
                    except OptimisticLockError as exc:
                        await db.rollback()
                        if attempt == 0:
                            logger.warning(
                                "Optimistic lock conflict on stream={}; retrying once ({}).",
                                request.conversation_id,
                                exc,
                            )
                            continue
                        raise
                    except Exception:
                        await db.rollback()
                        raise
            return MemoryWriteResult(
                skipped=True,
                compaction_triggered=False,
                skip_reason="optimistic_lock_retry_exhausted",
            )
        finally:
            if used_redis_lock:
                await cache.release_memory_write_lock(
                    conversation_id=request.conversation_id,
                    lock_token=lock_token,
                    **c_kwargs,
                )

    async def record_turn(self, request: MemoryWriteRequest) -> MemoryWriteResult:
        """Run background per-topic routing + threshold compaction inside Redis/PG lock."""
        if self.serialize_writes:
            async with self._get_stream_lock(request.conversation_id):
                return await self._record_turn_unlocked(request)
        return await self._record_turn_unlocked(request)

    async def record_turn_safe(
        self,
        request: MemoryWriteRequest,
    ) -> MemoryWriteResult | None:
        """BackgroundTasks-safe wrapper around ``record_turn`` that logs and absorbs errors."""
        try:
            return await self.record_turn(request)
        except Exception as exc:
            logger.exception(
                "Background memory write failed for stream={}: {}",
                request.conversation_id,
                exc,
            )
            return None

    async def drain_outbox(
        self,
        *,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> int:
        """Replay pending sync_outbox mutations to Qdrant idempotently."""
        vector_store = self._get_vector_store()
        processed = 0

        async with self._open_session() as db:
            repo = self._create_repository(db)
            entries = await repo.list_pending_outbox(
                conversation_id=conversation_id,
                limit=limit,
            )
            if not entries:
                return 0

            succeeded_ids: list[UUID] = []
            failed_ids: list[UUID] = []

            for entry in entries:
                entry_tenant_id = getattr(entry, "owner_user_id", None) or getattr(
                    entry, "workspace_id", None
                )
                entry_stream_id = getattr(entry, "conversation_id", None) or getattr(
                    entry, "stream_id", None
                )
                try:
                    if entry.op == OutboxOp.DELETE_CONVERSATION.value:
                        await vector_store.delete_conversation_points(
                            entry_tenant_id,
                            entry_stream_id,
                        )
                    elif entry.topic_id is not None:
                        rows = await repo.get_topics_by_ids(
                            owner_user_id=entry_tenant_id,
                            conversation_id=entry_stream_id,
                            topic_ids=[entry.topic_id],
                        )
                        if rows:
                            row = rows[0]
                            if entry.op == OutboxOp.UPDATE_TOPIC_FLAGS.value:
                                await vector_store.update_topic_flags(
                                    entry_tenant_id,
                                    entry_stream_id,
                                    row.id,
                                    is_active=row.is_active,
                                    is_current_focus=row.is_current_focus,
                                    version=row.version,
                                )
                            else:
                                uncompacted = await repo.get_uncompacted_turns_for_topic(
                                    owner_user_id=entry_tenant_id,
                                    conversation_id=entry_stream_id,
                                    topic_id=row.id,
                                    max_turns=8,
                                )
                                brief = _topic_orm_to_brief(row, uncompacted_turns=uncompacted)
                                preview = _build_uncompacted_preview(uncompacted)
                                await vector_store.upsert_topic(
                                    entry_tenant_id,
                                    brief,
                                    uncompacted_preview=preview,
                                )
                            await repo.mark_topic_qdrant_synced(
                                topic_id=row.id,
                                synced_version=row.version,
                            )
                    succeeded_ids.append(entry.id)
                    processed += 1
                except Exception as exc:
                    logger.warning(
                        "Outbox drain failed for op={} stream={} ({}: {}).",
                        entry.op,
                        entry_stream_id,
                        type(exc).__name__,
                        exc,
                    )
                    failed_ids.append(entry.id)

            try:
                if succeeded_ids:
                    await repo.delete_outbox_entries(succeeded_ids)
                if failed_ids:
                    await repo.bump_outbox_attempts(failed_ids)
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        return processed

    async def on_conversation_delete(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
    ) -> None:
        """Delete Qdrant points + Redis cache for a deleted conversation/channel/thread."""
        enqueued = False
        try:
            async with self._open_session() as db:
                repo = self._create_repository(db)
                await repo.enqueue_outbox(
                    owner_user_id=user_id,
                    conversation_id=conversation_id,
                    topic_id=None,
                    op=OutboxOp.DELETE_CONVERSATION,
                )
                await db.commit()
                enqueued = True
        except Exception as exc:
            logger.warning(
                "Could not enqueue delete outbox for stream={} ({}: {}); attempting direct Qdrant delete.",
                conversation_id,
                type(exc).__name__,
                exc,
            )

        if enqueued:
            try:
                await self.drain_outbox(conversation_id=conversation_id)
            except Exception as exc:
                logger.warning(
                    "Qdrant delete cleanup deferred to outbox for stream={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )
        else:
            try:
                await self._get_vector_store().delete_conversation_points(
                    user_id,
                    conversation_id,
                )
            except Exception as exc:
                logger.warning(
                    "Direct Qdrant delete cleanup failed for stream={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )

        if self._has_live_redis():
            await self._get_cache_utils().invalidate_conversation_memory_cache(
                conversation_id=conversation_id,
                include_turns=True,
                **self._cache_kwargs(),
            )


__all__ = [
    "BaseTopicMemoryService",
    "ConversationMemoryPort",
    "RepositoryFactory",
    "SessionFactory",
]
