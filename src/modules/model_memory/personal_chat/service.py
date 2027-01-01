from collections.abc import Sequence
from uuid import UUID

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from modules.model_memory.personal_chat.model import ConversationTopic
from modules.model_memory.personal_chat.repository import PersonalMemoryRepository
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from modules.model_memory.shared.read_graph import _topic_orm_to_brief
from modules.model_memory.shared.schema import (
    ConversationMemoryPort,
    MemoryTurnSummary,
    TopicBrief,
)
from modules.model_memory.shared.service import BaseTopicMemoryService, SessionFactory


class PersonalMemoryService(BaseTopicMemoryService):
    """Personal Chat ``ConversationMemoryPort`` facade extending ``BaseTopicMemoryService``.

    Adds Personal Chat-specific lifecycle hooks:
    - ``on_branch_switch`` (tree message branching & invalidation)
    - ``on_conversation_fork`` (fork-safe Copy-on-Fork without leaking future turns)
    """

    cache_scope_prefix: str = "memory"
    serialize_writes: bool = False

    def _create_repository(self, db: AsyncSession) -> PersonalMemoryRepository:
        if self._repository_factory is not None:
            return self._repository_factory(db)  # type: ignore[return-value]
        return PersonalMemoryRepository(db)

    def _default_vector_store(self) -> PersonalMemoryVectorStore:
        return PersonalMemoryVectorStore()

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
                cloned_topics, _cloned_turns = await repo.clone_memory_for_fork(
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
__all__ = ["PersonalMemoryService", "ConversationMemoryPort", "SessionFactory", "_topic_orm_to_brief"]
