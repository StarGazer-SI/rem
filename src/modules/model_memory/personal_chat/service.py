import asyncio
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any
from uuid import UUID, uuid4

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.postgres_client import postgres_session
from modules.model_memory.personal_chat.model import ConversationTopic, MemoryTurn
from core.runtime_config import get_runtime_config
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
    TopicBrief,
    TopicStructuredFacts,
)
from modules.model_memory.personal_chat.summarizer import MemorySummarizerEngine
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from modules.model_memory.personal_chat.write_graph import build_memory_write_graph
from utils.maintain_cache_key import (
    MEMORY_WRITE_LOCK_TTL_SEC,
    MaintainCacheKeyUtils,
)

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


def _topic_orm_to_brief(topic: ConversationTopic) -> TopicBrief:
    raw_facts = topic.structured_facts if isinstance(topic.structured_facts, dict) else {}
    return TopicBrief(
        id=topic.id,
        conversation_id=topic.conversation_id,
        title=topic.title,
        summary_brief=topic.summary_brief or "",
        structured_facts=TopicStructuredFacts.model_validate(raw_facts),
        turn_count=topic.turn_count,
        last_turn_index=topic.last_turn_index,
        is_active=topic.is_active,
        is_current_focus=topic.is_current_focus,
        version=topic.version,
        last_touched_at=topic.last_touched_at,
    )


def _turn_orm_to_summary(
    turn: MemoryTurn,
    topic_ids: list[UUID] | None = None,
) -> MemoryTurnSummary:
    return MemoryTurnSummary(
        turn_id=str(turn.id),
        turn_index=turn.turn_index,
        summary=turn.summary,
        user_message_id=turn.user_message_id,
        assistant_message_id=turn.assistant_message_id,
        topic_ids=list(topic_ids or []),
        created_at=turn.created_at,
    )


class PersonalMemoryService:
    """Unified ``ConversationMemoryPort`` facade for Phase 1 Personal Conversational Memory.

    Responsibilities:
    - Compiles and caches the LangGraph read and write pipelines once per service instance.
    - Opens short-lived isolated ``AsyncSession`` instances per operation (never leaks
      request-scoped sessions into SSE streaming or background tasks).
    - Owns the Redis distributed write lock (``memory:lock:{conversation_id}``) with
      guaranteed Lua token-safe release in ``finally:``.
    - Coordinates Message Branching (``on_branch_switch``) and Copy-on-Fork
      (``on_conversation_fork``) across PostgreSQL, Qdrant, and Redis.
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
        cfg = get_runtime_config()
        m_cfg = cfg.memory_config
        self._session_factory = session_factory
        self._vector_store = vector_store
        self._drift_engine = drift_engine
        self._summarizer = summarizer
        self._pruner = pruner
        self._cache_utils = cache_utils
        self._read_graph = read_graph
        self._write_graph = write_graph
        self.lock_ttl_sec = (
            lock_ttl_sec
            if lock_ttl_sec is not None
            else cfg.cache_ttls.memory_write_lock_ttl_sec
        )
        resolved_attempts = (
            lock_retry_attempts
            if lock_retry_attempts is not None
            else m_cfg.lock_retry_attempts
        )
        resolved_delay = (
            lock_retry_delay_sec
            if lock_retry_delay_sec is not None
            else m_cfg.lock_retry_delay_sec
        )
        self.lock_retry_attempts = max(1, resolved_attempts)
        self.lock_retry_delay_sec = max(0.0, resolved_delay)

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

    async def _acquire_write_lock_with_retry(
        self,
        conversation_id: UUID,
        lock_token: str,
    ) -> bool:
        cache = self._get_cache_utils()
        for attempt in range(self.lock_retry_attempts):
            acquired = await cache.acquire_memory_write_lock(
                conversation_id=conversation_id,
                lock_token=lock_token,
                ttl_sec=self.lock_ttl_sec,
            )
            if acquired:
                return True
            if attempt + 1 < self.lock_retry_attempts and self.lock_retry_delay_sec > 0:
                await asyncio.sleep(self.lock_retry_delay_sec)
        return False

    # ------------------------------------------------------------------
    # ConversationMemoryPort Implementation
    # ------------------------------------------------------------------

    async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext:
        """Assemble route-specific memory context using a short-lived read session."""
        read_graph = self._get_read_graph()
        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            out = await read_graph.ainvoke(
                {"request": request},
                config={"configurable": {"repository": repo}},
            )
            return out["result"]

    async def record_turn(self, request: MemoryWriteRequest) -> MemoryWriteResult:
        """Run background post-turn memory maintenance inside a Redis lock & isolated DB session."""
        cache = self._get_cache_utils()
        write_graph = self._get_write_graph()
        lock_token = str(uuid4())

        acquired = await self._acquire_write_lock_with_retry(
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
            # Unreachable, kept for type checkers
            return MemoryWriteResult(
                skipped=True,
                compaction_triggered=False,
                skip_reason="optimistic_lock_retry_exhausted",
            )
        finally:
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
    # Message Branching & Copy-on-Fork Lifecycle Hooks
    # ------------------------------------------------------------------

    async def on_branch_switch(
        self,
        *,
        user_id: UUID,
        conversation_id: UUID,
        active_assistant_message_ids: Sequence[UUID],
    ) -> tuple[list[UUID], list[UUID]]:
        """Sync Postgres, Qdrant, and Redis after a user switches message branches."""
        async with self._open_session() as db:
            repo = PersonalMemoryRepository(db)
            try:
                deactivated_ids, reactivated_ids = await repo.mark_inactive_branch_turns(
                    owner_user_id=user_id,
                    conversation_id=conversation_id,
                    active_assistant_message_ids=active_assistant_message_ids,
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        vector_store = self._get_vector_store()
        try:
            if deactivated_ids:
                await vector_store.set_turns_branch_active(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    turn_ids=deactivated_ids,
                    is_active=False,
                )
            if reactivated_ids:
                await vector_store.set_turns_branch_active(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    turn_ids=reactivated_ids,
                    is_active=True,
                )
        except Exception as exc:
            logger.warning(
                "Qdrant branch sync failed for conversation={} ({}: {}); "
                "Postgres truth committed and Redis cache invalidated.",
                conversation_id,
                type(exc).__name__,
                exc,
            )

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
        """Clone active-branch memory into a Copy-on-Fork conversation across PG, Qdrant, and Redis."""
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
            except Exception:
                await db.rollback()
                raise

        topic_briefs = [_topic_orm_to_brief(t) for t in cloned_topics]
        turn_summaries = [_turn_orm_to_summary(turn) for turn in cloned_turns]

        vector_store = self._get_vector_store()
        try:
            for brief in topic_briefs:
                await vector_store.upsert_topic(user_id, brief)
            if turn_summaries:
                await vector_store.upsert_turns(
                    user_id,
                    target_conversation_id,
                    turn_summaries,
                )
        except Exception as exc:
            logger.warning(
                "Qdrant fork indexing failed for target_conversation={} ({}: {}).",
                target_conversation_id,
                type(exc).__name__,
                exc,
            )

        focus_brief = next((b for b in topic_briefs if b.is_current_focus), None)
        if focus_brief is not None or turn_summaries:
            await self._get_cache_utils().cache_memory_hot_state(
                conversation_id=target_conversation_id,
                focus_topic_payload=(
                    focus_brief.model_dump(mode="json") if focus_brief else None
                ),
                recent_turns_payload=[
                    t.model_dump(mode="json") for t in turn_summaries[-3:]
                ],
            )

        return topic_briefs, turn_summaries


assert isinstance(PersonalMemoryService, type)
__all__ = ["PersonalMemoryService", "ConversationMemoryPort"]
