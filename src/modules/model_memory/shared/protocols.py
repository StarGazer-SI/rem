from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence, runtime_checkable
from uuid import UUID

from modules.model_memory.shared.schema import MemoryTurnSummary, OutboxOp


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent update bumps a topic bucket's optimistic `version` before flush."""


@dataclass(slots=True)
class RawTurnInsert:
    """Payload for persisting one immediate raw turn row into a Topic Bucket turn ledger."""

    turn_index: int
    topic_id: UUID
    secondary_topic_id: UUID | None
    user_message_id: UUID | None
    assistant_message_id: UUID | None
    token_count: int
    action_trace: dict[str, Any]
    original_content_hash: str
    speaker_type: Literal["paired", "human", "assistant"] = "paired"
    sender_user_id: UUID | None = None
    message_id: UUID | None = None
    reply_to_message_id: UUID | None = None


@runtime_checkable
class TopicMemoryRepositoryProtocol(Protocol):
    """Structural repository contract consumed by shared read_graph, write_graph, and BaseTopicMemoryService.

    Both `PersonalMemoryRepository` (tenant = owner_user_id, stream = conversation_id) and
    `WorkspaceMemoryRepository` (tenant = workspace_id, stream = channel_id/thread_id)
    implement this interface while preserving strict table-level isolation and FKs.
    """

    db: Any

    async def acquire_pg_advisory_xact_lock(self, conversation_id: UUID) -> None: ...

    async def count_conversation_topics(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> int: ...

    async def get_focus_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> Any | None: ...

    async def get_topics_by_ids(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_ids: Sequence[UUID],
    ) -> list[Any]: ...

    async def turn_exists_for_message(
        self,
        conversation_id: UUID,
        message_id: UUID,
    ) -> bool: ...

    async def get_uncompacted_turns_for_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        *,
        max_turns: int = 40,
    ) -> list[MemoryTurnSummary]: ...

    async def get_recent_active_turns(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 3,
    ) -> list[MemoryTurnSummary]: ...

    async def get_turn_details_by_ids_or_indices(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        turn_ids: Sequence[UUID] | None = None,
        turn_indices: Sequence[int] | None = None,
    ) -> list[MemoryTurnSummary]: ...

    async def create_topic_bucket(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        title: str,
        summary_brief: str = "",
        initial_turn_index: int = 0,
        uncompacted_token_est: int = 0,
        set_focus: bool = True,
    ) -> Any: ...

    async def touch_topic_with_uncompacted_turn(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        added_tokens: int,
        latest_turn_index: int,
        set_focus: bool = True,
        expected_version: int | None = None,
    ) -> Any: ...

    async def apply_topic_compaction(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        title: str,
        summary_brief: str,
        compacted_turn_ids: Sequence[UUID],
        latest_turn_index: int,
        expected_version: int | None = None,
        rebuilt_full_brief: bool = False,
    ) -> Any: ...

    async def insert_raw_turn(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        item: RawTurnInsert,
    ) -> Any: ...

    async def cold_archive_stale_topics(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        current_turn_index: int,
        turn_gap: int = 50,
    ) -> list[UUID]: ...

    async def enqueue_outbox(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID | None,
        op: OutboxOp,
        payload: dict[str, Any] | None = None,
    ) -> Any: ...

    async def list_pending_outbox(
        self,
        *,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> list[Any]: ...

    async def delete_outbox_entries(self, entry_ids: Sequence[UUID]) -> None: ...

    async def bump_outbox_attempts(self, entry_ids: Sequence[UUID]) -> None: ...

    async def mark_topic_qdrant_synced(
        self,
        *,
        topic_id: UUID,
        synced_version: int,
    ) -> None: ...


__all__ = [
    "OptimisticLockError",
    "RawTurnInsert",
    "TopicMemoryRepositoryProtocol",
]
