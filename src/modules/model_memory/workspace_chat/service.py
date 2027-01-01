from typing import Literal
from uuid import UUID

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from modules.model_memory.shared.read_graph import _topic_orm_to_brief
from modules.model_memory.shared.schema import (
    ConversationMemoryPort,
    MemoryScopeType,
    MemoryWriteRequest,
    MemoryWriteResult,
    TopicBrief,
    TurnActionTrace,
)
from modules.model_memory.shared.service import BaseTopicMemoryService
from modules.model_memory.shared.summarizer import (
    MemorySummarizerEngine,
    WORKSPACE_COMPACTOR_SYSTEM_PROMPT,
    WORKSPACE_TOPIC_ROUTER_SYSTEM_PROMPT,
)
from modules.model_memory.workspace_chat.repository import WorkspaceMemoryRepository
from modules.model_memory.workspace_chat.vector_store import WorkspaceMemoryVectorStore


class WorkspaceMemoryService(BaseTopicMemoryService):
    """Workspace Chat ``ConversationMemoryPort`` facade extending ``BaseTopicMemoryService``.

    Key invariants:
    - Physically isolated per-workspace Qdrant collection (`{prefix}_ws_memory_{workspace_id}`).
    - Redis keys namespaced under ``ws_memory:*``.
    - ``serialize_writes = True`` so concurrent teammate messages serialize cleanly per
      channel/thread and never drop on lock contention.
    - Uses multi-speaker aware Topic Router & Compactor prompts preserving who decided what.
    """

    cache_scope_prefix: str = "ws_memory"
    serialize_writes: bool = True

    def __init__(self, **kwargs) -> None:
        if kwargs.get("summarizer") is None:
            kwargs["summarizer"] = MemorySummarizerEngine(
                router_system_prompt=WORKSPACE_TOPIC_ROUTER_SYSTEM_PROMPT,
                compactor_system_prompt=WORKSPACE_COMPACTOR_SYSTEM_PROMPT,
            )
        super().__init__(**kwargs)

    def _create_repository(self, db: AsyncSession) -> WorkspaceMemoryRepository:
        if self._repository_factory is not None:
            return self._repository_factory(db)  # type: ignore[return-value]
        return WorkspaceMemoryRepository(db)

    def _default_vector_store(self) -> WorkspaceMemoryVectorStore:
        return WorkspaceMemoryVectorStore()

    async def record_workspace_message(
        self,
        *,
        workspace_id: UUID,
        stream_id: UUID,
        turn_index: int,
        message_id: UUID,
        speaker_type: Literal["human", "assistant"],
        content: str,
        sender_user_id: UUID | None = None,
        sender_name: str | None = None,
        reply_to_message_id: UUID | None = None,
        route_used: str | None = None,
        action_trace: TurnActionTrace | None = None,
    ) -> MemoryWriteResult | None:
        """Record one atomic human or assistant workspace message into Topic Bucket memory."""
        req = MemoryWriteRequest(
            workspace_id=workspace_id,
            scope_type=MemoryScopeType.WORKSPACE,
            conversation_id=stream_id,
            turn_index=turn_index,
            speaker_type=speaker_type,
            sender_user_id=sender_user_id,
            sender_name=sender_name,
            message_id=message_id,
            reply_to_message_id=reply_to_message_id,
            user_message_id=message_id if speaker_type == "human" else None,
            assistant_message_id=message_id if speaker_type == "assistant" else None,
            user_query=content if speaker_type == "human" else "",
            assistant_answer=content if speaker_type == "assistant" else "",
            route_used=route_used,
            action_trace=action_trace,
        )
        return await self.record_turn_safe(req)

    async def seed_thread_memory(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID,
        thread_title: str,
        anchor_message_text: str,
        anchor_sender_name: str | None = None,
    ) -> TopicBrief:
        """Seed a new thread's initial Topic Bucket from its parent anchor message + parent brief."""
        async with self._open_session() as db:
            repo = WorkspaceMemoryRepository(db)
            try:
                topic = await repo.seed_thread_from_parent(
                    workspace_id=workspace_id,
                    channel_id=channel_id,
                    thread_id=thread_id,
                    thread_title=thread_title,
                    anchor_message_text=anchor_message_text,
                    anchor_sender_name=anchor_sender_name,
                )
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        try:
            await self.drain_outbox(conversation_id=thread_id)
        except Exception as exc:
            logger.warning(
                "Deferred Qdrant sync for seeded thread={} ({}: {}).",
                thread_id,
                type(exc).__name__,
                exc,
            )

        brief = _topic_orm_to_brief(topic)
        if self._has_live_redis():
            await self._get_cache_utils().cache_memory_hot_state(
                conversation_id=thread_id,
                focus_topic_payload=brief.model_dump(mode="json"),
                recent_turns_payload=[],
                **self._cache_kwargs(),
            )
        return brief


_workspace_memory_service: WorkspaceMemoryService | None = None


def get_workspace_memory_service() -> WorkspaceMemoryService:
    global _workspace_memory_service
    if _workspace_memory_service is None:
        _workspace_memory_service = WorkspaceMemoryService()
    return _workspace_memory_service


__all__ = [
    "WorkspaceMemoryService",
    "ConversationMemoryPort",
    "get_workspace_memory_service",
]
