import asyncio
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any
from uuid import UUID, uuid4

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.postgres_client import postgres_session
from clients.redis_client import redis_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.personal_chat.model import ConversationTopic, MemoryTurn
from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
from modules.model_memory.personal_chat.read_graph import build_memory_read_graph
from modules.model_memory.personal_chat.repository import (
    OptimisticLockError,
    PersonalMemoryRepository,
)
from modules.model_memory.personal_chat.schema import (
    ConversationMemoryPort,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryTurnSummary,
    MemoryWriteRequest,
    MemoryWriteResult,
    OutboxOp,
    TopicBrief,
)
from modules.model_memory.personal_chat.summarizer import MemorySummarizerEngine
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from modules.model_memory.personal_chat.write_graph import (
    _build_uncompacted_preview,
    build_memory_write_graph,
)
from utils.maintain_cache_key import MaintainCacheKeyUtils

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


def _topic_orm_to_brief(
    topic: ConversationTopic,
    *,
    uncompacted_turns: list[MemoryTurnSummary] | None = None,
) -> TopicBrief:
    return TopicBrief(
        id=topic.id,
        conversation_id=topic.conversation_id,
        title=topic.title,
        summary_brief=topic.summary_brief or "",
        turn_count=topic.turn_count,
        uncompacted_token_est=topic.uncompacted_token_est,
        last_turn_index=topic.last_turn_index,
        is_active=topic.is_active,
        is_current_focus=topic.is_current_focus,
        needs_recompaction=topic.needs_recompaction,
        version=topic.version,
        qdrant_synced_version=topic.qdrant_synced_version,
        last_touched_at=topic.last_touched_at,
        uncompacted_turns=list(uncompacted_turns or []),
    )


class PersonalMemoryService:
    """Unified ``ConversationMemoryPort`` facade for Topic Bucket v2 Conversational Memory.

    Responsibilities:
    - Compiles and caches the LangGraph read and write pipelines while reading runtime
      thresholds dynamically on every call (Admin System Config hot-reload safe).
    - Opens short-lived isolated ``AsyncSession`` instances per operation.
    - Coordinates Redis distributed write lock with automatic PostgreSQL advisory-lock
      fallback when Redis is disabled or unavailable (`BUG-12` fix).
    - Reconciles PostgreSQL -> Qdrant mutations via the transactional `memory.sync_outbox`
      across writes, branch switches, forks, and conversation deletes (`BUG-02/03/05/09`).
    """

    def __init__(
        self,
        *,
        session_factory: SessionFactory | None = None,
        vector_store: PersonalMemoryVectorStore | None = None,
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
        return max(1, val)

    @property
    def lock_retry_delay_sec(self) -> float:
        val = (
            self._lock_retry_delay_override
            if self._lock_retry_delay_override is not None
            else get_runtime_config().memory_config.lock_retry_delay_sec
        )
        return max(0.0, val)

    # ------------------------------------------------------------------
    # Lazy Infrastructure Accessors
    # ------------------------------------------------------------------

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

    def _get_vector_store(self) -> PersonalMemoryVectorStore:
        if self._vector_store is None:
            self._vector_store = PersonalMemoryVectorStore()
        return self._vector_store

    def _get_read_graph(self) -> Any:
        if self._read_graph is None:
            self._read_graph = build_memory_read_graph(
                vector_store=self._get_vector_store(),
                pruner=self._pruner,
                cache_utils=self._get_cache_utils(),
            )
        return self._read_graph

    def _get_write_graph(self) -> Any:
        if self._write_graph is None:
            self._write_graph = build_memory_write_graph(
                vector_store=self._get_vector_store(),
                drift_engine=self._drift_engine,
                summarizer=self._summarizer,
                cache_utils=self._get_cache_utils(),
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
        for attempt in range(self.lock_retry_attempts):
            acquired = await cache.acquire_memory_write_lock(
                conversation_id=conversation_id,
                lock_token=lock_token,
                ttl_sec=self.lock_ttl_sec,
            )
            if acquired:
                return True, True
            if attempt + 1 < self.lock_retry_attempts and self.lock_retry_delay_sec > 0:
                await asyncio.sleep(self.lock_retry_delay_sec)
        return False, True

    # ------------------------------------------------------------------
    # Fast Pre-Classification Routing Hints (Fixes BUG-13, ~2ms Redis!)
    # ------------------------------------------------------------------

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
        try:
            raw_focus, raw_recent = await asyncio.gather(
                cache.get_memory_focus_topic(conversation_id),
                cache.get_memory_recent_turns(conversation_id),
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
                q = str(item.get("user_query") or "").strip()
                a = str(item.get("assistant_answer") or "").strip()
                if q or a:
                    hints.append(f"User: {q[:90]} | Assistant: {a[:110]}".strip())
        return focus_title, hints

    # ------------------------------------------------------------------
    # ConversationMemoryPort Implementation
    # ------------------------------------------------------------------

    async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext:
        """Assemble route-specific Topic Bucket v2 memory context using a short-lived read session."""
        read_graph = self._get_read_graph()
        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            out = await read_graph.ainvoke(
                {"request": request},
                config={"configurable": {"repository": repo}},
            )
            return out["result"]

    async def record_turn(self, request: MemoryWriteRequest) -> MemoryWriteResult:
        """Run background per-topic routing + threshold compaction inside Redis or PG lock."""
        cache = self._get_cache_utils()
        write_graph = self._get_write_graph()
        lock_token = str(uuid4())

        acquired, used_redis_lock = await self._acquire_write_lock_with_retry(
            conversation_id=request.conversation_id,
            lock_token=lock_token,
        )
        if not acquired:
            logger.info(
                "Skipping memory write for conversation={} because write lock is busy.",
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
                    repo = PersonalMemoryRepository(db)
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
                                "Optimistic lock conflict on conversation={}; retrying once ({}).",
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
                )

    async def record_turn_safe(
        self,
        request: MemoryWriteRequest,
    ) -> MemoryWriteResult | None:
        """BackgroundTasks-safe wrapper around ``record_turn`` that logs and absorbs errors."""
        try:
            return await self.record_turn(request)
        except Exception as exc:
            logger.exception(
                "Background memory write failed for conversation={}: {}",
                request.conversation_id,
                exc,
            )
            return None

    # ------------------------------------------------------------------
    # Transactional Outbox Sweeper (Dual-Store Consistency)
    # ------------------------------------------------------------------

    async def drain_outbox(
        self,
        *,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> int:
        """Replay pending `memory.sync_outbox` mutations to Qdrant idempotently."""
        vector_store = self._get_vector_store()
        processed = 0

        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            entries = await repo.list_pending_outbox(
                conversation_id=conversation_id,
                limit=limit,
            )
            if not entries:
                return 0

            succeeded_ids: list[UUID] = []
            failed_ids: list[UUID] = []

            for entry in entries:
                try:
                    if entry.op == OutboxOp.DELETE_CONVERSATION.value:
                        await vector_store.delete_conversation_points(
                            entry.owner_user_id,
                            entry.conversation_id,
                        )
                    elif entry.topic_id is not None:
                        rows = await repo.get_topics_by_ids(
                            owner_user_id=entry.owner_user_id,
                            conversation_id=entry.conversation_id,
                            topic_ids=[entry.topic_id],
                        )
                        if rows:
                            row = rows[0]
                            if entry.op == OutboxOp.UPDATE_TOPIC_FLAGS.value:
                                await vector_store.update_topic_flags(
                                    entry.owner_user_id,
                                    entry.conversation_id,
                                    row.id,
                                    is_active=row.is_active,
                                    is_current_focus=row.is_current_focus,
                                    version=row.version,
                                )
                            else:
                                uncompacted = await repo.get_uncompacted_turns_for_topic(
                                    owner_user_id=entry.owner_user_id,
                                    conversation_id=entry.conversation_id,
                                    topic_id=row.id,
                                    max_turns=8,
                                )
                                brief = _topic_orm_to_brief(row, uncompacted_turns=uncompacted)
                                preview = _build_uncompacted_preview(uncompacted)
                                await vector_store.upsert_topic(
                                    entry.owner_user_id,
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
                        "Outbox drain failed for op={} conv={} ({}: {}).",
                        entry.op,
                        entry.conversation_id,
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

    # ------------------------------------------------------------------
    # Message Branching, Copy-on-Fork & Conversation Delete Hooks
    # ------------------------------------------------------------------

    async def on_conversation_delete(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
    ) -> None:
        """Delete Qdrant points + Redis cache for a deleted conversation (fixes BUG-03)."""
        enqueued = False
        try:
            async with self._open_session() as db:
                repo = PersonalMemoryRepository(db)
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
                "Could not enqueue delete outbox for conv={} ({}: {}); attempting direct Qdrant delete.",
                conversation_id,
                type(exc).__name__,
                exc,
            )

        if enqueued:
            try:
                await self.drain_outbox(conversation_id=conversation_id)
            except Exception as exc:
                logger.warning(
                    "Qdrant delete cleanup deferred to outbox for conv={} ({}: {}).",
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
                    "Direct Qdrant delete cleanup failed for conv={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )

        if self._has_live_redis():
            await self._get_cache_utils().invalidate_conversation_memory_cache(
                conversation_id=conversation_id,
                include_turns=True,
            )

    async def on_branch_switch(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        active_assistant_message_ids: Sequence[UUID],
    ) -> tuple[list[UUID], list[UUID]]:
        """Sync Postgres (branch-safe topic invalidation), Qdrant outbox, and Redis."""
        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            try:
                deactivated_ids, reactivated_ids, _affected_topics = (
                    await repo.mark_inactive_branch_turns(
                        owner_user_id=user_id,
                        conversation_id=conversation_id,
                        active_assistant_message_ids=active_assistant_message_ids,
                    )
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        try:
            await self.drain_outbox(conversation_id=conversation_id)
        except Exception as exc:
            logger.warning(
                "Qdrant branch sync deferred to outbox for conv={} ({}: {}).",
                conversation_id,
                type(exc).__name__,
                exc,
            )

        if self._has_live_redis():
            await self._get_cache_utils().invalidate_conversation_memory_cache(
                conversation_id=conversation_id,
                include_turns=False,
            )
        return deactivated_ids, reactivated_ids

    async def on_conversation_fork(
        self,
        *,
        user_id: UUID,
        source_conversation_id: UUID,
        target_conversation_id: UUID,
        copied_message_id_map: dict[UUID, UUID],
    ) -> tuple[list[TopicBrief], list[MemoryTurnSummary]]:
        """Fork-safe Copy-on-Fork across PG, Qdrant outbox, and Redis (zero future-turn leaks)."""
        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            try:
                cloned_topics, cloned_turns = await repo.clone_memory_for_fork(
                    owner_user_id=user_id,
                    source_conversation_id=source_conversation_id,
                    target_conversation_id=target_conversation_id,
                    copied_message_id_map=copied_message_id_map,
                )
                await db.commit()
                hydrated_recent = await repo.get_recent_active_turns(
                    owner_user_id=user_id,
                    conversation_id=target_conversation_id,
                    limit=3,
                )
            except Exception:
                await db.rollback()
                raise

        try:
            await self.drain_outbox(conversation_id=target_conversation_id)
        except Exception as exc:
            logger.warning(
                "Qdrant fork sync deferred to outbox for target={} ({}: {}).",
                target_conversation_id,
                type(exc).__name__,
                exc,
            )

        topic_briefs = [_topic_orm_to_brief(t) for t in cloned_topics]
        focus_brief = next((b for b in topic_briefs if b.is_current_focus), None)
        if self._has_live_redis() and (focus_brief is not None or hydrated_recent):
            await self._get_cache_utils().cache_memory_hot_state(
                conversation_id=target_conversation_id,
                focus_topic_payload=(
                    focus_brief.model_dump(mode="json") if focus_brief else None
                ),
                recent_turns_payload=[
                    t.model_dump(mode="json") for t in hydrated_recent
                ],
            )

        return topic_briefs, hydrated_recent


assert isinstance(PersonalMemoryService, type)
__all__ = ["PersonalMemoryService", "ConversationMemoryPort"]
