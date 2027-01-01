from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from modules.model_memory.personal_chat.model import (
    ConversationTopic,
    MemorySyncOutbox,
    MemoryTurn,
)
from modules.model_memory.personal_chat.schema import (
    MemoryTurnSummary,
    OutboxOp,
    TurnActionTrace,
)
from modules.personal_chat.chat.model import Message


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent update bumps `conversation_topics.version` before flush."""


@dataclass(slots=True)
class RawTurnInsert:
    """Payload for persisting one immediate raw turn row into `memory.memory_turns`."""

    turn_index: int
    topic_id: UUID
    secondary_topic_id: UUID | None
    user_message_id: UUID | None
    assistant_message_id: UUID | None
    token_count: int
    action_trace: dict[str, Any]
    original_content_hash: str


def _parse_action_trace(raw: Any) -> TurnActionTrace | None:
    if not isinstance(raw, dict) or not raw:
        return None
    try:
        trace = TurnActionTrace.model_validate(raw)
        return None if trace.is_empty() and not trace.route else trace
    except Exception:
        return None


class PersonalMemoryRepository:
    """Async SQLAlchemy 2.0 flush-only repository for Topic Bucket v2 Conversational Memory."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Concurrency Fallback (Postgres Transaction-Scoped Advisory Lock)
    # ------------------------------------------------------------------

    async def acquire_pg_advisory_xact_lock(self, conversation_id: UUID) -> None:
        """Acquire a transaction-scoped PostgreSQL advisory lock when Redis lock is unavailable."""
        await self.db.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
            {"lock_key": f"memory:lock:{conversation_id}"},
        )

    # ------------------------------------------------------------------
    # Read Operations (Strictly Scoped by owner_user_id + conversation_id)
    # ------------------------------------------------------------------

    async def count_conversation_topics(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> int:
        stmt = select(func.count(ConversationTopic.id)).where(
            ConversationTopic.owner_user_id == owner_user_id,
            ConversationTopic.conversation_id == conversation_id,
        )
        result = await self.db.execute(stmt)
        return int(result.scalar_one() or 0)

    async def get_focus_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> ConversationTopic | None:
        stmt = (
            select(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.is_current_focus.is_(True),
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        focus = result.scalars().first()
        if focus is not None:
            return focus

        # Graceful fallback: most recently touched active topic if focus flag was cleared
        fallback_stmt = (
            select(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.is_active.is_(True),
            )
            .order_by(ConversationTopic.last_touched_at.desc())
            .limit(1)
        )
        return (await self.db.execute(fallback_stmt)).scalars().first()

    async def get_topics_by_ids(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_ids: Sequence[UUID],
    ) -> list[ConversationTopic]:
        if not topic_ids:
            return []
        unique_ids = list(dict.fromkeys(topic_ids))
        stmt = select(ConversationTopic).where(
            ConversationTopic.owner_user_id == owner_user_id,
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.id.in_(unique_ids),
        )
        result = await self.db.execute(stmt)
        rows_by_id = {row.id: row for row in result.scalars().all()}
        return [rows_by_id[tid] for tid in unique_ids if tid in rows_by_id]

    async def list_topics_for_conversation(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        *,
        limit: int = 20,
    ) -> list[ConversationTopic]:
        stmt = (
            select(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
            )
            .order_by(
                ConversationTopic.is_current_focus.desc(),
                ConversationTopic.last_touched_at.desc(),
            )
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def turn_exists_for_assistant_message(
        self,
        conversation_id: UUID,
        assistant_message_id: UUID,
    ) -> bool:
        stmt = (
            select(MemoryTurn.id)
            .where(
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.assistant_message_id == assistant_message_id,
            )
            .limit(1)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none() is not None

    async def get_uncompacted_turns_for_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        *,
        max_turns: int = 40,
    ) -> list[MemoryTurnSummary]:
        """O(1) indexed fetch of one Topic Bucket's uncompacted active-branch raw turns (oldest first)."""
        if max_turns < 1:
            return []

        stmt = (
            select(MemoryTurn)
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.topic_id == topic_id,
                MemoryTurn.is_active_branch.is_(True),
                MemoryTurn.is_compacted.is_(False),
            )
            .order_by(MemoryTurn.turn_index.asc())
            .limit(max_turns)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        return await self._hydrate_turn_rows(owner_user_id, conversation_id, rows)

    async def get_all_active_turns_for_topic(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID,
        *,
        max_turns: int = 60,
    ) -> list[MemoryTurnSummary]:
        """Fetch active-branch turns for a topic (used when rebuilding a brief after branch/fork)."""
        stmt = (
            select(MemoryTurn)
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.topic_id == topic_id,
                MemoryTurn.is_active_branch.is_(True),
            )
            .order_by(MemoryTurn.turn_index.asc())
            .limit(max_turns)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        return await self._hydrate_turn_rows(owner_user_id, conversation_id, rows)

    async def get_recent_active_turns(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 3,
    ) -> list[MemoryTurnSummary]:
        """Return up to `limit` latest active-branch turns across the conversation (oldest first)."""
        if limit < 1:
            return []

        stmt = (
            select(MemoryTurn)
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.is_active_branch.is_(True),
            )
            .order_by(MemoryTurn.turn_index.desc())
            .limit(limit)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        rows.reverse()
        return await self._hydrate_turn_rows(owner_user_id, conversation_id, rows)

    async def get_turn_details_by_ids_or_indices(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        turn_ids: Sequence[UUID] | None = None,
        turn_indices: Sequence[int] | None = None,
    ) -> list[MemoryTurnSummary]:
        """Batch-fetch active-branch turns by MemoryTurn.id, assistant_message_id, or turn_index."""
        conditions = []
        if turn_ids:
            uniq_ids = list(dict.fromkeys(turn_ids))
            conditions.append(MemoryTurn.id.in_(uniq_ids))
            conditions.append(MemoryTurn.assistant_message_id.in_(uniq_ids))
        if turn_indices:
            conditions.append(MemoryTurn.turn_index.in_(list(dict.fromkeys(turn_indices))))
        if not conditions:
            return []

        stmt = (
            select(MemoryTurn)
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == conversation_id,
                MemoryTurn.is_active_branch.is_(True),
                or_(*conditions),
            )
            .order_by(MemoryTurn.turn_index.asc())
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        return await self._hydrate_turn_rows(owner_user_id, conversation_id, rows)

    # ------------------------------------------------------------------
    # Write Operations (Flush-Only; Commit/Rollback Owned by Caller)
    # ------------------------------------------------------------------

    async def clear_focus_topic(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        exclude_topic_id: UUID | None = None,
    ) -> list[UUID]:
        """Clear `is_current_focus` on prior focus topic(s) and return affected topic IDs."""
        where_clauses = [
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.owner_user_id == owner_user_id,
            ConversationTopic.is_current_focus.is_(True),
        ]
        if exclude_topic_id is not None:
            where_clauses.append(ConversationTopic.id != exclude_topic_id)

        stmt = (
            update(ConversationTopic)
            .where(and_(*where_clauses))
            .values(
                is_current_focus=False,
                version=ConversationTopic.version + 1,
            )
            .returning(ConversationTopic.id)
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
    ) -> ConversationTopic:
        """Create a new Topic Bucket and enqueue Qdrant sync outbox row."""
        now_utc = datetime.now(timezone.utc)
        if set_focus:
            await self.clear_focus_topic(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
            )

        topic_id = generate_uuid()
        topic = ConversationTopic(
            id=topic_id,
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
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
    ) -> ConversationTopic:
        """Attach a new raw turn's token count & recency to an existing topic without compacting yet."""
        now_utc = datetime.now(timezone.utc)
        if set_focus:
            await self.clear_focus_topic(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                exclude_topic_id=topic_id,
            )

        where_clauses = [
            ConversationTopic.id == topic_id,
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.owner_user_id == owner_user_id,
        ]
        if expected_version is not None:
            where_clauses.append(ConversationTopic.version == expected_version)

        stmt = (
            update(ConversationTopic)
            .where(and_(*where_clauses))
            .values(
                uncompacted_token_est=ConversationTopic.uncompacted_token_est + max(0, added_tokens),
                last_turn_index=func.greatest(ConversationTopic.last_turn_index, latest_turn_index),
                is_active=True,
                is_current_focus=True if set_focus else ConversationTopic.is_current_focus,
                version=ConversationTopic.version + 1,
                last_touched_at=now_utc,
            )
            .returning(ConversationTopic)
        )
        updated = (await self.db.execute(stmt)).scalars().first()
        if updated is None:
            raise OptimisticLockError(
                f"Topic {topic_id} could not be touched (missing or version mismatch)."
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
    ) -> ConversationTopic:
        """Persist compacted Two-Band Topic Brief, mark turns compacted, and enqueue Qdrant sync."""
        now_utc = datetime.now(timezone.utc)
        where_clauses = [
            ConversationTopic.id == topic_id,
            ConversationTopic.conversation_id == conversation_id,
            ConversationTopic.owner_user_id == owner_user_id,
        ]
        if expected_version is not None:
            where_clauses.append(ConversationTopic.version == expected_version)

        new_turn_count_expr = (
            len(compacted_turn_ids)
            if rebuilt_full_brief
            else ConversationTopic.turn_count + len(compacted_turn_ids)
        )
        stmt = (
            update(ConversationTopic)
            .where(and_(*where_clauses))
            .values(
                title=title[:160],
                summary_brief=summary_brief,
                turn_count=new_turn_count_expr,
                uncompacted_token_est=0,
                last_turn_index=func.greatest(ConversationTopic.last_turn_index, latest_turn_index),
                is_active=True,
                needs_recompaction=False,
                version=ConversationTopic.version + 1,
                last_touched_at=now_utc,
            )
            .returning(ConversationTopic)
        )
        updated = (await self.db.execute(stmt)).scalars().first()
        if updated is None:
            raise OptimisticLockError(
                f"Topic {topic_id} compaction failed (missing or version mismatch)."
            )

        if compacted_turn_ids:
            await self.db.execute(
                update(MemoryTurn)
                .where(
                    MemoryTurn.owner_user_id == owner_user_id,
                    MemoryTurn.conversation_id == conversation_id,
                    MemoryTurn.id.in_(list(compacted_turn_ids)),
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
    ) -> MemoryTurn:
        """Immediately persist a raw uncompacted MemoryTurn row linked to its Topic Bucket."""
        turn = MemoryTurn(
            id=generate_uuid(),
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            topic_id=item.topic_id,
            secondary_topic_id=(
                item.secondary_topic_id
                if item.secondary_topic_id != item.topic_id
                else None
            ),
            user_message_id=item.user_message_id,
            assistant_message_id=item.assistant_message_id,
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
        """Mark non-focus topics untouched for >= `turn_gap` turns as `is_active = False` + outbox."""
        cutoff = current_turn_index - turn_gap
        if cutoff < 0:
            return []

        stmt = (
            update(ConversationTopic)
            .where(
                ConversationTopic.owner_user_id == owner_user_id,
                ConversationTopic.conversation_id == conversation_id,
                ConversationTopic.is_active.is_(True),
                ConversationTopic.is_current_focus.is_(False),
                ConversationTopic.last_turn_index <= cutoff,
            )
            .values(
                is_active=False,
                version=ConversationTopic.version + 1,
            )
            .returning(ConversationTopic.id)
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

    async def mark_inactive_branch_turns(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        active_assistant_message_ids: Sequence[UUID],
    ) -> tuple[list[UUID], list[UUID], list[UUID]]:
        """Sync `is_active_branch` after branch switch and flag affected topics for recompaction.

        Returns `(deactivated_turn_ids, reactivated_turn_ids, affected_topic_ids)`.
        """
        active_set = set(active_assistant_message_ids)
        stmt = select(MemoryTurn).where(
            MemoryTurn.owner_user_id == owner_user_id,
            MemoryTurn.conversation_id == conversation_id,
        )
        rows = list((await self.db.execute(stmt)).scalars().all())

        deactivated: list[UUID] = []
        reactivated: list[UUID] = []
        affected_topic_ids: set[UUID] = set()

        for row in rows:
            should_be_active = (
                row.assistant_message_id in active_set
                if row.assistant_message_id is not None
                else False
            )
            if row.is_active_branch and not should_be_active:
                row.is_active_branch = False
                deactivated.append(row.id)
                if row.topic_id is not None:
                    affected_topic_ids.add(row.topic_id)
            elif not row.is_active_branch and should_be_active:
                row.is_active_branch = True
                reactivated.append(row.id)
                if row.topic_id is not None:
                    affected_topic_ids.add(row.topic_id)

        if affected_topic_ids:
            # Compute which topics still have active-branch turns and which topic owns the
            # latest active-branch turn so abandoned-branch focus topics never leak!
            active_rows_with_topic = [
                r for r in rows if r.is_active_branch and r.topic_id is not None
            ]
            active_topic_ids = {r.topic_id for r in active_rows_with_topic}
            empty_affected_ids = [
                tid for tid in affected_topic_ids if tid not in active_topic_ids
            ]
            latest_active_topic_id = (
                max(active_rows_with_topic, key=lambda r: getattr(r, "turn_index", 0)).topic_id
                if active_rows_with_topic
                else None
            )

            # Reset active turns in affected topics to uncompacted and clear stale brief so
            # abandoned branch facts NEVER leak into the newly selected branch!
            await self.db.execute(
                update(ConversationTopic)
                .where(
                    ConversationTopic.owner_user_id == owner_user_id,
                    ConversationTopic.conversation_id == conversation_id,
                    ConversationTopic.id.in_(list(affected_topic_ids)),
                )
                .values(
                    summary_brief="",
                    needs_recompaction=True,
                    version=ConversationTopic.version + 1,
                )
            )
            await self.db.execute(
                update(MemoryTurn)
                .where(
                    MemoryTurn.owner_user_id == owner_user_id,
                    MemoryTurn.conversation_id == conversation_id,
                    MemoryTurn.topic_id.in_(list(affected_topic_ids)),
                    MemoryTurn.is_active_branch.is_(True),
                )
                .values(is_compacted=False)
            )

            # Deactivate & defocus any affected topic that now has 0 active-branch turns
            if empty_affected_ids:
                await self.db.execute(
                    update(ConversationTopic)
                    .where(
                        ConversationTopic.owner_user_id == owner_user_id,
                        ConversationTopic.conversation_id == conversation_id,
                        ConversationTopic.id.in_(empty_affected_ids),
                    )
                    .values(
                        is_active=False,
                        is_current_focus=False,
                        uncompacted_token_est=0,
                        version=ConversationTopic.version + 1,
                    )
                )

            # Restore focus to the restored branch's latest active topic
            if latest_active_topic_id is not None:
                await self.clear_focus_topic(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    exclude_topic_id=latest_active_topic_id,
                )
                await self.db.execute(
                    update(ConversationTopic)
                    .where(
                        ConversationTopic.owner_user_id == owner_user_id,
                        ConversationTopic.conversation_id == conversation_id,
                        ConversationTopic.id == latest_active_topic_id,
                    )
                    .values(
                        is_active=True,
                        is_current_focus=True,
                        version=ConversationTopic.version + 1,
                    )
                )
                affected_topic_ids.add(latest_active_topic_id)

            for tid in affected_topic_ids:
                await self.enqueue_outbox(
                    owner_user_id=owner_user_id,
                    conversation_id=conversation_id,
                    topic_id=tid,
                    op=OutboxOp.UPSERT_TOPIC,
                )

        if deactivated or reactivated or affected_topic_ids:
            await self.db.flush()

        return deactivated, reactivated, list(affected_topic_ids)

    async def clone_memory_for_fork(
        self,
        *,
        owner_user_id: UUID,
        source_conversation_id: UUID,
        target_conversation_id: UUID,
        copied_message_id_map: dict[UUID, UUID],
    ) -> tuple[list[ConversationTopic], list[MemoryTurn]]:
        """Fork-safe Copy-on-Fork clone: never leaks future turns from mid-topic forks."""
        copied_source_msg_ids = set(copied_message_id_map.keys())
        if not copied_source_msg_ids:
            return [], []

        turns_stmt = (
            select(MemoryTurn)
            .where(
                MemoryTurn.owner_user_id == owner_user_id,
                MemoryTurn.conversation_id == source_conversation_id,
                MemoryTurn.is_active_branch.is_(True),
                MemoryTurn.assistant_message_id.in_(copied_source_msg_ids),
            )
            .order_by(MemoryTurn.turn_index.asc())
        )
        source_turns = list((await self.db.execute(turns_stmt)).scalars().all())
        if not source_turns:
            return [], []

        max_fork_turn_index = max(t.turn_index for t in source_turns)
        referenced_topic_ids = {
            tid
            for turn in source_turns
            for tid in (turn.topic_id, turn.secondary_topic_id)
            if tid is not None
        }
        source_topics = await self.get_topics_by_ids(
            owner_user_id=owner_user_id,
            conversation_id=source_conversation_id,
            topic_ids=list(referenced_topic_ids),
        )

        # Determine which topic owned the latest copied turn so fork ALWAYS has a valid focus
        latest_turn_topic_id = next(
            (t.topic_id for t in reversed(source_turns) if t.topic_id is not None),
            source_topics[-1].id if source_topics else None,
        )

        topic_id_map: dict[UUID, UUID] = {}
        sliced_topic_ids: set[UUID] = set()
        cloned_topics: list[ConversationTopic] = []
        for src_topic in source_topics:
            new_tid = generate_uuid()
            topic_id_map[src_topic.id] = new_tid
            # If the source topic had turns AFTER the fork point, its summary_brief may contain
            # future facts! Clear brief and mark uncompacted so zero future turns leak.
            was_sliced_mid_topic = src_topic.last_turn_index > max_fork_turn_index
            if was_sliced_mid_topic:
                sliced_topic_ids.add(src_topic.id)

            topic_copied_turns = [t for t in source_turns if t.topic_id == src_topic.id]
            topic_max_idx = max((t.turn_index for t in topic_copied_turns), default=0)
            uncompacted_est = sum(
                t.token_count
                for t in topic_copied_turns
                if was_sliced_mid_topic or not t.is_compacted
            )
            compacted_cnt = (
                0
                if was_sliced_mid_topic
                else sum(1 for t in topic_copied_turns if t.is_compacted)
            )
            is_focus = src_topic.id == latest_turn_topic_id

            cloned_topics.append(
                ConversationTopic(
                    id=new_tid,
                    conversation_id=target_conversation_id,
                    owner_user_id=owner_user_id,
                    title=src_topic.title,
                    summary_brief="" if was_sliced_mid_topic else src_topic.summary_brief,
                    turn_count=compacted_cnt,
                    uncompacted_token_est=uncompacted_est,
                    last_turn_index=topic_max_idx,
                    qdrant_point_id=new_tid,
                    is_active=True,
                    is_current_focus=is_focus,
                    needs_recompaction=was_sliced_mid_topic,
                    version=1,
                    qdrant_synced_version=0,
                    last_touched_at=src_topic.last_touched_at,
                )
            )

        self.db.add_all(cloned_topics)
        await self.db.flush()

        cloned_turns: list[MemoryTurn] = []
        for src_turn in source_turns:
            was_sliced = src_turn.topic_id in sliced_topic_ids
            cloned_turns.append(
                MemoryTurn(
                    id=generate_uuid(),
                    conversation_id=target_conversation_id,
                    owner_user_id=owner_user_id,
                    topic_id=topic_id_map.get(src_turn.topic_id) if src_turn.topic_id else None,
                    secondary_topic_id=(
                        topic_id_map.get(src_turn.secondary_topic_id)
                        if src_turn.secondary_topic_id
                        else None
                    ),
                    user_message_id=(
                        copied_message_id_map.get(src_turn.user_message_id)
                        if src_turn.user_message_id
                        else None
                    ),
                    assistant_message_id=(
                        copied_message_id_map.get(src_turn.assistant_message_id)
                        if src_turn.assistant_message_id
                        else None
                    ),
                    turn_index=src_turn.turn_index,
                    is_compacted=False if was_sliced else src_turn.is_compacted,
                    is_active_branch=True,
                    token_count=src_turn.token_count,
                    action_trace=dict(src_turn.action_trace or {}),
                    original_content_hash=src_turn.original_content_hash,
                )
            )

        self.db.add_all(cloned_turns)
        await self.db.flush()

        for topic in cloned_topics:
            await self.enqueue_outbox(
                owner_user_id=owner_user_id,
                conversation_id=target_conversation_id,
                topic_id=topic.id,
                op=OutboxOp.UPSERT_TOPIC,
            )

        return cloned_topics, cloned_turns

    # ------------------------------------------------------------------
    # Transactional Outbox Operations (Dual-Store Consistency)
    # ------------------------------------------------------------------

    async def enqueue_outbox(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        topic_id: UUID | None,
        op: OutboxOp,
        payload: dict[str, Any] | None = None,
    ) -> MemorySyncOutbox:
        entry = MemorySyncOutbox(
            id=generate_uuid(),
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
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
    ) -> list[MemorySyncOutbox]:
        stmt = select(MemorySyncOutbox)
        if conversation_id is not None:
            stmt = stmt.where(MemorySyncOutbox.conversation_id == conversation_id)
        stmt = stmt.order_by(MemorySyncOutbox.created_at.asc()).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_outbox_entries(self, entry_ids: Sequence[UUID]) -> None:
        if not entry_ids:
            return
        await self.db.execute(
            delete(MemorySyncOutbox).where(MemorySyncOutbox.id.in_(list(entry_ids)))
        )
        await self.db.flush()

    async def bump_outbox_attempts(self, entry_ids: Sequence[UUID]) -> None:
        if not entry_ids:
            return
        await self.db.execute(
            update(MemorySyncOutbox)
            .where(MemorySyncOutbox.id.in_(list(entry_ids)))
            .values(attempts=MemorySyncOutbox.attempts + 1)
        )
        await self.db.flush()

    async def mark_topic_qdrant_synced(
        self,
        *,
        topic_id: UUID,
        synced_version: int,
    ) -> None:
        await self.db.execute(
            update(ConversationTopic)
            .where(
                ConversationTopic.id == topic_id,
                ConversationTopic.qdrant_synced_version < synced_version,
            )
            .values(qdrant_synced_version=synced_version)
        )
        await self.db.flush()

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    async def _hydrate_turn_rows(
        self,
        owner_user_id: UUID,
        conversation_id: UUID,
        rows: list[MemoryTurn],
    ) -> list[MemoryTurnSummary]:
        if not rows:
            return []

        msg_ids: list[UUID] = []
        for row in rows:
            if row.user_message_id is not None:
                msg_ids.append(row.user_message_id)
            if row.assistant_message_id is not None:
                msg_ids.append(row.assistant_message_id)

        messages_by_id = await self._fetch_messages_by_ids(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            message_ids=msg_ids,
        )

        out: list[MemoryTurnSummary] = []
        for row in rows:
            user_msg = messages_by_id.get(row.user_message_id) if row.user_message_id else None
            asst_msg = (
                messages_by_id.get(row.assistant_message_id)
                if row.assistant_message_id
                else None
            )
            tids = [tid for tid in (row.topic_id, row.secondary_topic_id) if tid is not None]
            out.append(
                MemoryTurnSummary(
                    turn_id=str(row.id),
                    turn_index=row.turn_index,
                    summary=None,
                    user_query=user_msg.content if user_msg else None,
                    assistant_answer=asst_msg.content if asst_msg else None,
                    user_message_id=row.user_message_id,
                    assistant_message_id=row.assistant_message_id,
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

    async def _fetch_messages_by_ids(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        message_ids: Sequence[UUID],
    ) -> dict[UUID, Message]:
        if not message_ids:
            return {}
        unique_ids = list(dict.fromkeys(message_ids))
        stmt = select(Message).where(
            Message.owner_user_id == owner_user_id,
            Message.conversation_id == conversation_id,
            Message.id.in_(unique_ids),
        )
        rows = (await self.db.execute(stmt)).scalars().all()
        return {m.id: m for m in rows}


__all__ = [
    "OptimisticLockError",
    "RawTurnInsert",
    "PersonalMemoryRepository",
]
