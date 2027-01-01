from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from modules.model_memory.shared.protocols import (
    OptimisticLockError,
    RawTurnInsert,
)
from modules.model_memory.shared.schema import (
    MemoryTurnSummary,
    OutboxOp,
    TurnActionTrace,
)
from modules.model_memory.workspace_chat.model import (
    WorkspaceConversationTopic,
    WorkspaceMemorySyncOutbox,
    WorkspaceMemoryTurn,
)
from modules.system.profile.user_profile_model import UserProfile
from modules.workspace.model import WorkspaceMessage, WorkspaceThread


def _parse_action_trace(raw: Any) -> TurnActionTrace | None:
    if not isinstance(raw, dict) or not raw:
        return None
    try:
        trace = TurnActionTrace.model_validate(raw)
        return None if trace.is_empty() and not trace.route else trace
    except Exception:
        return None


class WorkspaceMemoryRepository:
    """Async SQLAlchemy 2.0 flush-only repository implementing ``TopicMemoryRepositoryProtocol`` for Workspaces.

    Conventions mapping shared protocol parameters to Workspace scope:
    - ``owner_user_id`` -> ``workspace_id``
    - ``conversation_id`` -> ``stream_id`` (``thread_id`` if inside a thread, else ``channel_id``)
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def _resolve_channel_and_thread(
        self,
        workspace_id: UUID,
        stream_id: UUID,
    ) -> tuple[UUID, UUID | None]:
        """Resolve `(channel_id, thread_id)` from `stream_id` (checks threads table first)."""
        thread_row = (
            await self.db.execute(
                select(WorkspaceThread.id, WorkspaceThread.channel_id)
                .where(
                    WorkspaceThread.id == stream_id,
                    WorkspaceThread.workspace_id == workspace_id,
                )
                .limit(1)
            )
        ).first()
        if thread_row is not None:
            return thread_row.channel_id, thread_row.id
        return stream_id, None

    # ------------------------------------------------------------------
    # Concurrency Fallback (Postgres Transaction-Scoped Advisory Lock)
    # ------------------------------------------------------------------

    async def acquire_pg_advisory_xact_lock(self, conversation_id: UUID) -> None:
        await self.db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
            {"lock_key": f"ws_memory:lock:{conversation_id}"},
        )

    # ------------------------------------------------------------------
    # Read Operations (Strictly Scoped by workspace_id + stream_id)
    # ------------------------------------------------------------------

    async def count_conversation_topics(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> int:
        stmt = select(func.count(WorkspaceConversationTopic.id)).where(
            WorkspaceConversationTopic.workspace_id == owner_user_id,
            WorkspaceConversationTopic.stream_id == conversation_id,
        )
        return int((await self.db.execute(stmt)).scalar_one() or 0)

    async def get_focus_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> WorkspaceConversationTopic | None:
        stmt = (
            select(WorkspaceConversationTopic)
            .where(
                WorkspaceConversationTopic.workspace_id == owner_user_id,
                WorkspaceConversationTopic.stream_id == conversation_id,
                WorkspaceConversationTopic.is_current_focus.is_(True),
            )
            .limit(1)
        )
        focus = (await self.db.execute(stmt)).scalars().first()
        if focus is not None:
            return focus

        fallback_stmt = (
            select(WorkspaceConversationTopic)
            .where(
                WorkspaceConversationTopic.workspace_id == owner_user_id,
                WorkspaceConversationTopic.stream_id == conversation_id,
                WorkspaceConversationTopic.is_active.is_(True),
            )
            .order_by(WorkspaceConversationTopic.last_touched_at.desc())
            .limit(1)
        )
        return (await self.db.execute(fallback_stmt)).scalars().first()

    async def get_topics_by_ids(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_ids: Sequence[UUID],
    ) -> list[WorkspaceConversationTopic]:
        if not topic_ids:
            return []
        unique_ids = list(dict.fromkeys(topic_ids))
        stmt = select(WorkspaceConversationTopic).where(
            WorkspaceConversationTopic.workspace_id == owner_user_id,
            WorkspaceConversationTopic.stream_id == conversation_id,
            WorkspaceConversationTopic.id.in_(unique_ids),
        )
        rows_by_id = {row.id: row for row in (await self.db.execute(stmt)).scalars().all()}
        return [rows_by_id[tid] for tid in unique_ids if tid in rows_by_id]

    async def list_topics_for_stream(
        self,
        workspace_id: UUID,
        stream_id: UUID,
        *,
        limit: int = 30,
    ) -> list[WorkspaceConversationTopic]:
        stmt = (
            select(WorkspaceConversationTopic)
            .where(
                WorkspaceConversationTopic.workspace_id == workspace_id,
                WorkspaceConversationTopic.stream_id == stream_id,
            )
            .order_by(
                WorkspaceConversationTopic.is_current_focus.desc(),
                WorkspaceConversationTopic.is_active.desc(),
                WorkspaceConversationTopic.last_touched_at.desc(),
            )
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def turn_exists_for_message(
        self,
        conversation_id: UUID,
        message_id: UUID,
    ) -> bool:
        stmt = (
            select(WorkspaceMemoryTurn.id)
            .where(
                WorkspaceMemoryTurn.stream_id == conversation_id,
                WorkspaceMemoryTurn.message_id == message_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none() is not None

    async def get_uncompacted_turns_for_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        *,
        max_turns: int = 40,
    ) -> list[MemoryTurnSummary]:
        if max_turns < 1:
            return []
        stmt = (
            select(WorkspaceMemoryTurn)
            .where(
                WorkspaceMemoryTurn.workspace_id == owner_user_id,
                WorkspaceMemoryTurn.stream_id == conversation_id,
                WorkspaceMemoryTurn.topic_id == topic_id,
                WorkspaceMemoryTurn.is_active_branch.is_(True),
                WorkspaceMemoryTurn.is_compacted.is_(False),
            )
            .order_by(WorkspaceMemoryTurn.turn_index.asc())
            .limit(max_turns)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        return await self._hydrate_turn_rows(owner_user_id, rows)

    async def get_recent_active_turns(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 3,
    ) -> list[MemoryTurnSummary]:
        if limit < 1:
            return []
        stmt = (
            select(WorkspaceMemoryTurn)
            .where(
                WorkspaceMemoryTurn.workspace_id == owner_user_id,
                WorkspaceMemoryTurn.stream_id == conversation_id,
                WorkspaceMemoryTurn.is_active_branch.is_(True),
            )
            .order_by(WorkspaceMemoryTurn.turn_index.desc())
            .limit(limit)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        rows.reverse()
        return await self._hydrate_turn_rows(owner_user_id, rows)

    async def get_turn_details_by_ids_or_indices(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        turn_ids: Sequence[UUID] | None = None,
        turn_indices: Sequence[int] | None = None,
    ) -> list[MemoryTurnSummary]:
        conditions = []
        if turn_ids:
            uniq_ids = list(dict.fromkeys(turn_ids))
            conditions.append(WorkspaceMemoryTurn.id.in_(uniq_ids))
            conditions.append(WorkspaceMemoryTurn.message_id.in_(uniq_ids))
        if turn_indices:
            conditions.append(
                WorkspaceMemoryTurn.turn_index.in_(list(dict.fromkeys(turn_indices)))
            )
        if not conditions:
            return []

        stmt = (
            select(WorkspaceMemoryTurn)
            .where(
                WorkspaceMemoryTurn.workspace_id == owner_user_id,
                WorkspaceMemoryTurn.stream_id == conversation_id,
                WorkspaceMemoryTurn.is_active_branch.is_(True),
                or_(*conditions),
            )
            .order_by(WorkspaceMemoryTurn.turn_index.asc())
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        return await self._hydrate_turn_rows(owner_user_id, rows)

    # ------------------------------------------------------------------
    # Write Operations (Flush-Only)
    # ------------------------------------------------------------------

    async def clear_focus_topic(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        exclude_topic_id: UUID | None = None,
    ) -> list[UUID]:
        where_clauses = [
            WorkspaceConversationTopic.workspace_id == owner_user_id,
            WorkspaceConversationTopic.stream_id == conversation_id,
            WorkspaceConversationTopic.is_current_focus.is_(True),
        ]
        if exclude_topic_id is not None:
            where_clauses.append(WorkspaceConversationTopic.id != exclude_topic_id)

        stmt = (
            update(WorkspaceConversationTopic)
            .where(and_(*where_clauses))
            .values(
                is_current_focus=False,
                version=WorkspaceConversationTopic.version + 1,
            )
            .returning(WorkspaceConversationTopic.id)
        )
        cleared_ids = list((await self.db.execute(stmt)).scalars().all())
        if cleared_ids:
            await self.db.flush()
            for tid in cleared_ids:
                await self.enqueue_outbox(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    topic_id=tid,
                    op=OutboxOp.UPDATE_TOPIC_FLAGS,
                )
        return cleared_ids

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
    ) -> WorkspaceConversationTopic:
        now_utc = datetime.now(timezone.utc)
        if set_focus:
            await self.clear_focus_topic(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )

        channel_id, thread_id = await self._resolve_channel_and_thread(
            owner_user_id, conversation_id
        )
        topic_id = generate_uuid()
        topic = WorkspaceConversationTopic(
            id=topic_id,
            workspace_id=owner_user_id,
            channel_id=channel_id,
            thread_id=thread_id,
            stream_id=conversation_id,
            title=title[:160],
            summary_brief=summary_brief,
            turn_count=0,
            uncompacted_token_est=max(0, uncompacted_token_est),
            last_turn_index=max(0, initial_turn_index),
            qdrant_point_id=topic_id,
            is_active=True,
            is_current_focus=set_focus,
            needs_recompaction=False,
            version=1,
            qdrant_synced_version=0,
            last_touched_at=now_utc,
        )
        self.db.add(topic)
        await self.db.flush()
        await self.enqueue_outbox(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            topic_id=topic.id,
            op=OutboxOp.UPSERT_TOPIC,
        )
        return topic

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
    ) -> WorkspaceConversationTopic:
        now_utc = datetime.now(timezone.utc)
        if set_focus:
            await self.clear_focus_topic(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                exclude_topic_id=topic_id,
            )

        where_clauses = [
            WorkspaceConversationTopic.id == topic_id,
            WorkspaceConversationTopic.workspace_id == owner_user_id,
            WorkspaceConversationTopic.stream_id == conversation_id,
        ]
        if expected_version is not None:
            where_clauses.append(WorkspaceConversationTopic.version == expected_version)

        stmt = (
            update(WorkspaceConversationTopic)
            .where(and_(*where_clauses))
            .values(
                uncompacted_token_est=WorkspaceConversationTopic.uncompacted_token_est
                + max(0, added_tokens),
                last_turn_index=func.greatest(
                    WorkspaceConversationTopic.last_turn_index, latest_turn_index
                ),
                is_active=True,
                is_current_focus=(
                    True if set_focus else WorkspaceConversationTopic.is_current_focus
                ),
                version=WorkspaceConversationTopic.version + 1,
                last_touched_at=now_utc,
            )
            .returning(WorkspaceConversationTopic)
        )
        updated = (await self.db.execute(stmt)).scalars().first()
        if updated is None:
            raise OptimisticLockError(
                f"Workspace topic {topic_id} could not be touched (missing or version mismatch)."
            )
        await self.db.flush()
        await self.enqueue_outbox(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            topic_id=updated.id,
            op=OutboxOp.UPSERT_TOPIC,
        )
        return updated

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
    ) -> WorkspaceConversationTopic:
        now_utc = datetime.now(timezone.utc)
        where_clauses = [
            WorkspaceConversationTopic.id == topic_id,
            WorkspaceConversationTopic.workspace_id == owner_user_id,
            WorkspaceConversationTopic.stream_id == conversation_id,
        ]
        if expected_version is not None:
            where_clauses.append(WorkspaceConversationTopic.version == expected_version)

        new_turn_count_expr = (
            len(compacted_turn_ids)
            if rebuilt_full_brief
            else WorkspaceConversationTopic.turn_count + len(compacted_turn_ids)
        )
        stmt = (
            update(WorkspaceConversationTopic)
            .where(and_(*where_clauses))
            .values(
                title=title[:160],
                summary_brief=summary_brief,
                turn_count=new_turn_count_expr,
                uncompacted_token_est=0,
                last_turn_index=func.greatest(
                    WorkspaceConversationTopic.last_turn_index, latest_turn_index
                ),
                is_active=True,
                needs_recompaction=False,
                version=WorkspaceConversationTopic.version + 1,
                last_touched_at=now_utc,
            )
            .returning(WorkspaceConversationTopic)
        )
        updated = (await self.db.execute(stmt)).scalars().first()
        if updated is None:
            raise OptimisticLockError(
                f"Workspace topic {topic_id} compaction failed (missing or version mismatch)."
            )

        if compacted_turn_ids:
            await self.db.execute(
                update(WorkspaceMemoryTurn)
                .where(
                    WorkspaceMemoryTurn.workspace_id == owner_user_id,
                    WorkspaceMemoryTurn.stream_id == conversation_id,
                    WorkspaceMemoryTurn.id.in_(list(compacted_turn_ids)),
                )
                .values(is_compacted=True)
            )

        await self.db.flush()
        await self.enqueue_outbox(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            topic_id=updated.id,
            op=OutboxOp.UPSERT_TOPIC,
        )
        return updated

    async def insert_raw_turn(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        item: RawTurnInsert,
    ) -> WorkspaceMemoryTurn:
        channel_id, thread_id = await self._resolve_channel_and_thread(
            owner_user_id, conversation_id
        )
        anchor_msg_id = item.message_id or item.assistant_message_id or item.user_message_id
        turn = WorkspaceMemoryTurn(
            id=generate_uuid(),
            workspace_id=owner_user_id,
            channel_id=channel_id,
            thread_id=thread_id,
            stream_id=conversation_id,
            topic_id=item.topic_id,
            secondary_topic_id=(
                item.secondary_topic_id
                if item.secondary_topic_id != item.topic_id
                else None
            ),
            speaker_type=item.speaker_type if item.speaker_type != "paired" else "human",
            sender_user_id=item.sender_user_id,
            message_id=anchor_msg_id,
            reply_to_message_id=item.reply_to_message_id,
            turn_index=item.turn_index,
            is_compacted=False,
            is_active_branch=True,
            token_count=max(0, item.token_count),
            action_trace=dict(item.action_trace or {}),
            original_content_hash=item.original_content_hash,
        )
        self.db.add(turn)
        await self.db.flush()
        return turn

    async def cold_archive_stale_topics(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        current_turn_index: int,
        turn_gap: int = 50,
    ) -> list[UUID]:
        cutoff = current_turn_index - turn_gap
        if cutoff < 0:
            return []

        stmt = (
            update(WorkspaceConversationTopic)
            .where(
                WorkspaceConversationTopic.workspace_id == owner_user_id,
                WorkspaceConversationTopic.stream_id == conversation_id,
                WorkspaceConversationTopic.is_active.is_(True),
                WorkspaceConversationTopic.is_current_focus.is_(False),
                WorkspaceConversationTopic.last_turn_index <= cutoff,
            )
            .values(
                is_active=False,
                version=WorkspaceConversationTopic.version + 1,
            )
            .returning(WorkspaceConversationTopic.id)
        )
        archived_ids = list((await self.db.execute(stmt)).scalars().all())
        if archived_ids:
            await self.db.flush()
            for tid in archived_ids:
                await self.enqueue_outbox(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    topic_id=tid,
                    op=OutboxOp.UPDATE_TOPIC_FLAGS,
                )
        return archived_ids

    # ------------------------------------------------------------------
    # Thread Seeding (Parent Anchor Message + Snapshot of Parent Topic Brief)
    # ------------------------------------------------------------------

    async def seed_thread_from_parent(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID,
        thread_title: str,
        anchor_message_text: str,
        anchor_sender_name: str | None = None,
    ) -> WorkspaceConversationTopic:
        """Seed a newly spawned thread with a Topic Bucket containing the parent anchor + parent brief snapshot."""
        parent_focus = await self.get_focus_topic(
            owner_user_id=workspace_id,
            conversation_id=channel_id,
        )
        seed_parts: list[str] = ["### Thread Origin"]
        speaker = anchor_sender_name or "Member"
        seed_parts.append(f"- Anchor message ({speaker}): {anchor_message_text.strip()[:1200]}")
        if parent_focus is not None and (parent_focus.summary_brief or "").strip():
            seed_parts.append(
                f"### Parent Channel Context Snapshot ({parent_focus.title})\n"
                f"{parent_focus.summary_brief.strip()[:1200]}"
            )
        seed_brief = "\n\n".join(seed_parts)
        return await self.create_topic_bucket(
            owner_user_id=workspace_id,
            conversation_id=thread_id,
            title=thread_title[:160] or "Thread Discussion",
            summary_brief=seed_brief,
            initial_turn_index=0,
            uncompacted_token_est=0,
            set_focus=True,
        )

    # ------------------------------------------------------------------
    # Transactional Outbox Operations
    # ------------------------------------------------------------------

    async def enqueue_outbox(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID | None,
        op: OutboxOp,
        payload: dict[str, Any] | None = None,
    ) -> WorkspaceMemorySyncOutbox:
        entry = WorkspaceMemorySyncOutbox(
            id=generate_uuid(),
            workspace_id=owner_user_id,
            stream_id=conversation_id,
            topic_id=topic_id,
            op=op.value,
            payload=dict(payload or {}),
            attempts=0,
        )
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def list_pending_outbox(
        self,
        *,
        conversation_id: UUID | None = None,
        limit: int = 50,
    ) -> list[WorkspaceMemorySyncOutbox]:
        stmt = select(WorkspaceMemorySyncOutbox)
        if conversation_id is not None:
            stmt = stmt.where(WorkspaceMemorySyncOutbox.stream_id == conversation_id)
        stmt = stmt.order_by(WorkspaceMemorySyncOutbox.created_at.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_outbox_entries(self, entry_ids: Sequence[UUID]) -> None:
        if not entry_ids:
            return
        await self.db.execute(
            delete(WorkspaceMemorySyncOutbox).where(
                WorkspaceMemorySyncOutbox.id.in_(list(entry_ids))
            )
        )
        await self.db.flush()

    async def bump_outbox_attempts(self, entry_ids: Sequence[UUID]) -> None:
        if not entry_ids:
            return
        await self.db.execute(
            update(WorkspaceMemorySyncOutbox)
            .where(WorkspaceMemorySyncOutbox.id.in_(list(entry_ids)))
            .values(attempts=WorkspaceMemorySyncOutbox.attempts + 1)
        )
        await self.db.flush()

    async def mark_topic_qdrant_synced(
        self,
        *,
        topic_id: UUID,
        synced_version: int,
    ) -> None:
        await self.db.execute(
            update(WorkspaceConversationTopic)
            .where(
                WorkspaceConversationTopic.id == topic_id,
                WorkspaceConversationTopic.qdrant_synced_version < synced_version,
            )
            .values(qdrant_synced_version=synced_version)
        )
        await self.db.flush()

    # ------------------------------------------------------------------
    # Internal Hydration Helpers (Messages + Safe Non-PII Speaker Names)
    # ------------------------------------------------------------------

    async def _hydrate_turn_rows(
        self,
        workspace_id: UUID,
        rows: list[WorkspaceMemoryTurn],
    ) -> list[MemoryTurnSummary]:
        if not rows:
            return []

        msg_ids = list(
            dict.fromkeys(r.message_id for r in rows if r.message_id is not None)
        )
        sender_ids = list(
            dict.fromkeys(r.sender_user_id for r in rows if r.sender_user_id is not None)
        )

        messages_by_id: dict[UUID, WorkspaceMessage] = {}
        if msg_ids:
            msg_stmt = select(WorkspaceMessage).where(
                WorkspaceMessage.workspace_id == workspace_id,
                WorkspaceMessage.id.in_(msg_ids),
            )
            messages_by_id = {
                m.id: m for m in (await self.db.execute(msg_stmt)).scalars().all()
            }

        names_by_uid: dict[UUID, str] = {}
        if sender_ids:
            prof_stmt = select(UserProfile).where(UserProfile.user_id.in_(sender_ids))
            for prof in (await self.db.execute(prof_stmt)).scalars().all():
                preferred = (prof.nickname or prof.first_name or "").strip()
                if preferred:
                    names_by_uid[prof.user_id] = preferred

        out: list[MemoryTurnSummary] = []
        for row in rows:
            msg = messages_by_id.get(row.message_id) if row.message_id else None
            content = msg.content if msg is not None else None
            is_assistant = row.speaker_type == "assistant"
            speaker_name = (
                "Assistant"
                if is_assistant
                else (
                    names_by_uid.get(row.sender_user_id)
                    if row.sender_user_id is not None
                    else None
                )
            )
            tids = [tid for tid in (row.topic_id, row.secondary_topic_id) if tid is not None]
            out.append(
                MemoryTurnSummary(
                    turn_id=str(row.id),
                    turn_index=row.turn_index,
                    speaker_type="assistant" if is_assistant else "human",
                    sender_user_id=row.sender_user_id,
                    sender_name=speaker_name,
                    message_id=row.message_id,
                    reply_to_message_id=row.reply_to_message_id,
                    summary=None,
                    user_query=None if is_assistant else content,
                    assistant_answer=content if is_assistant else None,
                    user_message_id=None if is_assistant else row.message_id,
                    assistant_message_id=row.message_id if is_assistant else None,
                    topic_id=row.topic_id,
                    secondary_topic_id=row.secondary_topic_id,
                    topic_ids=tids,
                    is_compacted=row.is_compacted,
                    token_count=row.token_count,
                    action_trace=_parse_action_trace(row.action_trace),
                    created_at=row.created_at,
                )
            )
        return out


__all__ = ["WorkspaceMemoryRepository"]
