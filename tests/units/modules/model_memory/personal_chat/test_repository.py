from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.model import (
    ConversationTopic,
    MemorySyncOutbox,
    MemoryTurn,
)
from modules.model_memory.personal_chat.repository import (
    OptimisticLockError,
    PersonalMemoryRepository,
    RawTurnInsert,
)
from modules.model_memory.personal_chat.schema import OutboxOp


def _scalar_result(first=None, all_items=None, one_or_none=None, scalar_val=None) -> MagicMock:
    scalars = MagicMock()
    scalars.first.return_value = first
    scalars.all.return_value = list(all_items or [])
    result = MagicMock()
    result.scalars.return_value = scalars
    result.scalar_one_or_none.return_value = one_or_none
    result.scalar.return_value = scalar_val
    return result


@pytest.mark.asyncio
async def test_create_topic_bucket_clears_previous_focus_and_sets_v2_fields() -> None:
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result())
    db.flush = AsyncMock()
    db.add = MagicMock()

    repo = PersonalMemoryRepository(db)
    uid, cid = uuid4(), uuid4()

    created = await repo.create_topic_bucket(
        owner_user_id=uid,
        conversation_id=cid,
        title="Memory Management",
        initial_turn_index=1,
        uncompacted_token_est=180,
    )

    assert isinstance(created, ConversationTopic)
    assert created.is_current_focus is True
    assert created.is_active is True
    assert created.summary_brief == ""
    assert created.turn_count == 0
    assert created.uncompacted_token_est == 180
    assert created.version == 1
    assert created.qdrant_synced_version == 0
    # Flush after creating topic + flush after enqueue_outbox
    assert db.flush.await_count == 2
    assert db.execute.await_count == 1


@pytest.mark.asyncio
async def test_apply_topic_compaction_raises_on_optimistic_version_mismatch() -> None:
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result(first=None))
    db.flush = AsyncMock()

    repo = PersonalMemoryRepository(db)
    with pytest.raises(OptimisticLockError, match="version mismatch"):
        await repo.apply_topic_compaction(
            owner_user_id=uuid4(),
            conversation_id=uuid4(),
            topic_id=uuid4(),
            expected_version=2,
            title="Memory",
            summary_brief="### Pinned Rules\n- Turn #1: Postgres primary.",
            compacted_turn_ids=[uuid4()],
            latest_turn_index=1,
        )


@pytest.mark.asyncio
async def test_insert_raw_turn_stores_v2_topic_and_action_trace() -> None:
    db = MagicMock()
    db.add = MagicMock()
    db.flush = AsyncMock()

    repo = PersonalMemoryRepository(db)
    topic_id = uuid4()
    secondary_id = uuid4()
    user_msg_id = uuid4()
    asst_msg_id = uuid4()

    turn = await repo.insert_raw_turn(
        owner_user_id=uuid4(),
        conversation_id=uuid4(),
        item=RawTurnInsert(
            turn_index=3,
            topic_id=topic_id,
            secondary_topic_id=secondary_id,
            user_message_id=user_msg_id,
            assistant_message_id=asst_msg_id,
            token_count=240,
            original_content_hash="a" * 64,
            action_trace={"route": "single_step", "tools": [{"tool": "run_duckdb_sql"}]},
        ),
    )

    assert isinstance(turn, MemoryTurn)
    assert turn.topic_id == topic_id
    assert turn.secondary_topic_id == secondary_id
    assert turn.is_compacted is False
    assert turn.token_count == 240
    assert turn.action_trace["route"] == "single_step"
    db.add.assert_called_once_with(turn)
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_outbox_enqueue_and_pg_advisory_lock() -> None:
    db = MagicMock()
    db.add = MagicMock()
    db.flush = AsyncMock()
    db.execute = AsyncMock(return_value=_scalar_result(scalar_val=True))

    repo = PersonalMemoryRepository(db)
    uid, cid, tid = uuid4(), uuid4(), uuid4()

    outbox_row = await repo.enqueue_outbox(
        owner_user_id=uid,
        conversation_id=cid,
        topic_id=tid,
        op=OutboxOp.UPSERT_TOPIC,
        payload={"version": 2},
    )
    assert isinstance(outbox_row, MemorySyncOutbox)
    assert outbox_row.op == OutboxOp.UPSERT_TOPIC.value
    assert outbox_row.topic_id == tid

    await repo.acquire_pg_advisory_xact_lock(cid)
    db.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_cold_archive_and_branch_switch_marks_affected_topics_for_recompaction() -> None:
    archived_id = uuid4()
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result(all_items=[archived_id]))
    db.flush = AsyncMock()
    db.add = MagicMock()

    repo = PersonalMemoryRepository(db)
    uid, cid = uuid4(), uuid4()

    # Too early (< turn_gap) -> skips query
    assert (
        await repo.cold_archive_stale_topics(
            owner_user_id=uid, conversation_id=cid, current_turn_index=10, turn_gap=50
        )
        == []
    )
    assert db.execute.await_count == 0

    archived = await repo.cold_archive_stale_topics(
        owner_user_id=uid, conversation_id=cid, current_turn_index=60, turn_gap=50
    )
    assert archived == [archived_id]

    # Branch flip test: switching off an abandoned branch topic clears its stale brief,
    # deactivates empty abandoned topics, and restores focus to the active branch's latest topic.
    topic_restored = uuid4()
    topic_abandoned = uuid4()
    live_asst = uuid4()
    dead_asst = uuid4()
    t_live = SimpleNamespace(
        id=uuid4(),
        topic_id=topic_restored,
        turn_index=2,
        assistant_message_id=live_asst,
        is_active_branch=False,
        is_compacted=False,
        token_count=100,
    )
    t_dead = SimpleNamespace(
        id=uuid4(),
        topic_id=topic_abandoned,
        turn_index=3,
        assistant_message_id=dead_asst,
        is_active_branch=True,
        is_compacted=True,
        token_count=200,
    )
    db.execute = AsyncMock(
        side_effect=[
            _scalar_result(all_items=[t_live, t_dead]),
            _scalar_result(),  # UPDATE conversation_topics SET summary_brief='', needs_recompaction=True
            _scalar_result(),  # UPDATE memory_turns SET is_compacted=False
            _scalar_result(),  # UPDATE empty abandoned topics SET is_active=False, is_current_focus=False
            _scalar_result(all_items=[]),  # clear_focus_topic
            _scalar_result(),  # UPDATE latest active topic SET is_active=True, is_current_focus=True
        ]
    )

    deactivated, reactivated, affected_ids = await repo.mark_inactive_branch_turns(
        owner_user_id=uid,
        conversation_id=cid,
        active_assistant_message_ids=[live_asst],
    )
    assert deactivated == [t_dead.id]
    assert reactivated == [t_live.id]
    assert set(affected_ids) == {topic_restored, topic_abandoned}
    assert t_dead.is_active_branch is False
    assert t_live.is_active_branch is True
    assert db.execute.await_count == 6
