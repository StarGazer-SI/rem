from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.repository import OptimisticLockError
from modules.model_memory.personal_chat.schema import (
    ConversationMemoryPort,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryWriteRequest,
    MemoryWriteResult,
    OutboxOp,
)
from modules.model_memory.personal_chat.service import PersonalMemoryService
from shares.route_enums import PipelineRoute


def _make_session_factory():
    sessions: list[SimpleNamespace] = []

    @asynccontextmanager
    async def _factory():
        session = SimpleNamespace(
            commit=AsyncMock(),
            rollback=AsyncMock(),
            close=AsyncMock(),
            closed=False,
        )
        sessions.append(session)
        try:
            yield session
        finally:
            session.closed = True

    return _factory, sessions


def _make_cache_mock(*, lock_results=None):
    return SimpleNamespace(
        acquire_memory_write_lock=AsyncMock(
            side_effect=lock_results if lock_results is not None else [True]
        ),
        release_memory_write_lock=AsyncMock(return_value=True),
        invalidate_conversation_memory_cache=AsyncMock(),
        cache_memory_hot_state=AsyncMock(),
        get_memory_focus_topic=AsyncMock(return_value=None),
        get_memory_recent_turns=AsyncMock(return_value=None),
    )


def _make_vector_store_mock():
    return SimpleNamespace(
        upsert_topic=AsyncMock(),
        update_topic_flags=AsyncMock(return_value=1),
        delete_conversation_points=AsyncMock(return_value=True),
    )


def test_personal_memory_service_conforms_to_conversation_memory_port() -> None:
    factory, _ = _make_session_factory()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=_make_cache_mock(),
        vector_store=_make_vector_store_mock(),
    )
    assert isinstance(service, ConversationMemoryPort)


@pytest.mark.asyncio
async def test_get_hot_routing_hints_reads_redis_without_touching_postgres() -> None:
    factory, sessions = _make_session_factory()
    cache = _make_cache_mock()
    cache.get_memory_focus_topic.return_value = {"title": "Q4 Budget Review"}
    cache.get_memory_recent_turns.return_value = [
        {"user_query": "Check Q4 margin", "assistant_answer": "Margin is 28%."},
        {"user_query": "Compare with Q3", "assistant_answer": "Q3 was 25%."},
    ]

    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=_make_vector_store_mock(),
    )
    title, hints = await service.get_hot_routing_hints(
        user_id=uuid4(),
        conversation_id=uuid4(),
    )
    assert title == "Q4 Budget Review"
    assert len(hints) == 2
    assert "Q4 margin" in hints[0]
    assert len(sessions) == 0


@pytest.mark.asyncio
async def test_read_context_opens_and_closes_short_lived_session() -> None:
    factory, sessions = _make_session_factory()
    expected_ctx = MemoryReadContext(route=PipelineRoute.SNAPSHOT, cache_hit=True)
    mock_read_graph = SimpleNamespace(
        ainvoke=AsyncMock(return_value={"result": expected_ctx})
    )

    service = PersonalMemoryService(
        session_factory=factory,
        read_graph=mock_read_graph,
        cache_utils=_make_cache_mock(),
        vector_store=_make_vector_store_mock(),
    )
    req = MemoryReadRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        query="hi",
        route=PipelineRoute.SNAPSHOT,
    )
    ctx = await service.read_context(req)

    assert ctx == expected_ctx
    assert len(sessions) == 1
    assert sessions[0].closed is True
    call_config = mock_read_graph.ainvoke.call_args.kwargs["config"]
    assert call_config["configurable"]["repository"].db is sessions[0]


@pytest.mark.asyncio
async def test_record_turn_acquires_and_always_releases_lock_even_on_error() -> None:
    factory, sessions = _make_session_factory()
    cache = _make_cache_mock(lock_results=[True])
    mock_write_graph = SimpleNamespace(
        ainvoke=AsyncMock(side_effect=RuntimeError("llm failure"))
    )

    service = PersonalMemoryService(
        session_factory=factory,
        write_graph=mock_write_graph,
        cache_utils=cache,
        vector_store=_make_vector_store_mock(),
        lock_retry_delay_sec=0.0,
    )
    req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=1,
        assistant_message_id=uuid4(),
        user_query="Question",
        assistant_answer="Answer",
    )

    with pytest.raises(RuntimeError, match="llm failure"):
        await service.record_turn(req)

    cache.acquire_memory_write_lock.assert_awaited_once()
    cache.release_memory_write_lock.assert_awaited_once()
    acquired_token = cache.acquire_memory_write_lock.call_args.kwargs["lock_token"]
    released_token = cache.release_memory_write_lock.call_args.kwargs["lock_token"]
    assert acquired_token == released_token
    assert sessions[0].rollback.await_count == 1
    assert sessions[0].closed is True


@pytest.mark.asyncio
async def test_record_turn_skips_when_lock_busy_and_retries_once_on_optimistic_lock() -> None:
    factory_busy, sessions_busy = _make_session_factory()
    cache_busy = _make_cache_mock(lock_results=[False, False, False])
    mock_write_graph = SimpleNamespace(ainvoke=AsyncMock())

    svc_busy = PersonalMemoryService(
        session_factory=factory_busy,
        write_graph=mock_write_graph,
        cache_utils=cache_busy,
        vector_store=_make_vector_store_mock(),
        lock_retry_attempts=3,
        lock_retry_delay_sec=0.0,
    )
    req = MemoryWriteRequest(
        user_id=uuid4(),
        conversation_id=uuid4(),
        turn_index=2,
        assistant_message_id=uuid4(),
        user_query="Check",
        assistant_answer="Checked.",
    )
    busy_res = await svc_busy.record_turn(req)
    assert busy_res.skipped is True
    assert busy_res.skip_reason == "write_lock_busy"
    assert len(sessions_busy) == 0
    cache_busy.release_memory_write_lock.assert_not_awaited()

    factory_retry, sessions_retry = _make_session_factory()
    cache_retry = _make_cache_mock(lock_results=[True])
    ok_result = MemoryWriteResult(skipped=False, compaction_triggered=True)
    mock_write_graph_retry = SimpleNamespace(
        ainvoke=AsyncMock(
            side_effect=[OptimisticLockError("version bumped"), {"result": ok_result}]
        )
    )
    svc_retry = PersonalMemoryService(
        session_factory=factory_retry,
        write_graph=mock_write_graph_retry,
        cache_utils=cache_retry,
        vector_store=_make_vector_store_mock(),
        lock_retry_delay_sec=0.0,
    )
    retry_res = await svc_retry.record_turn(req)
    assert retry_res == ok_result
    assert len(sessions_retry) == 2
    assert sessions_retry[0].rollback.await_count == 1
    cache_retry.release_memory_write_lock.assert_awaited_once()


@pytest.mark.asyncio
async def test_on_branch_switch_drains_outbox_and_invalidates_redis() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    deactivated = [uuid4()]
    reactivated = [uuid4()]
    affected_topics = [uuid4()]

    factory, sessions = _make_session_factory()
    cache = _make_cache_mock()
    vector_store = _make_vector_store_mock()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=vector_store,
    )

    with (
        patch(
            "modules.model_memory.personal_chat.service.PersonalMemoryRepository.mark_inactive_branch_turns",
            new=AsyncMock(return_value=(deactivated, reactivated, affected_topics)),
        ),
        patch.object(service, "drain_outbox", new=AsyncMock(return_value=1)) as mock_drain,
    ):
        deact_out, react_out = await service.on_branch_switch(
            user_id=user_id,
            conversation_id=conv_id,
            active_assistant_message_ids=[uuid4()],
        )

    assert deact_out == deactivated
    assert react_out == reactivated
    sessions[0].commit.assert_awaited_once()
    mock_drain.assert_awaited_once_with(conversation_id=conv_id)
    cache.invalidate_conversation_memory_cache.assert_awaited_once_with(
        conversation_id=conv_id,
        include_turns=False,
    )


@pytest.mark.asyncio
async def test_on_conversation_delete_cleans_qdrant_and_invalidates_redis() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    factory, _ = _make_session_factory()
    cache = _make_cache_mock()
    vector_store = _make_vector_store_mock()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=vector_store,
    )

    await service.on_conversation_delete(user_id=user_id, conversation_id=conv_id)

    vector_store.delete_conversation_points.assert_awaited_once_with(user_id, conv_id)
    cache.invalidate_conversation_memory_cache.assert_awaited_once_with(
        conversation_id=conv_id,
        include_turns=True,
    )


@pytest.mark.asyncio
async def test_on_conversation_fork_clones_pg_drains_outbox_and_warms_redis() -> None:
    user_id = uuid4()
    src_conv = uuid4()
    tgt_conv = uuid4()
    cloned_topic = SimpleNamespace(
        id=uuid4(),
        conversation_id=tgt_conv,
        title="Budget Planning",
        summary_brief="Turn #1: Set Q4 budget.",
        turn_count=1,
        last_turn_index=1,
        uncompacted_token_est=50,
        needs_recompaction=False,
        is_active=True,
        is_current_focus=True,
        version=1,
        qdrant_synced_version=0,
        last_touched_at=datetime.now(timezone.utc),
    )
    cloned_turn = SimpleNamespace(
        id=uuid4(),
        topic_id=cloned_topic.id,
        turn_index=1,
        is_compacted=False,
        token_count=50,
        user_message_id=uuid4(),
        assistant_message_id=uuid4(),
        created_at=datetime.now(timezone.utc),
    )

    factory, sessions = _make_session_factory()
    cache = _make_cache_mock()
    vector_store = _make_vector_store_mock()
    service = PersonalMemoryService(
        session_factory=factory,
        cache_utils=cache,
        vector_store=vector_store,
    )

    with (
        patch(
            "modules.model_memory.personal_chat.service.PersonalMemoryRepository.clone_memory_for_fork",
            new=AsyncMock(return_value=([cloned_topic], [cloned_turn])),
        ),
        patch(
            "modules.model_memory.personal_chat.service.PersonalMemoryRepository.get_recent_active_turns",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(service, "drain_outbox", new=AsyncMock(return_value=1)) as mock_drain,
    ):
        briefs, turns = await service.on_conversation_fork(
            user_id=user_id,
            source_conversation_id=src_conv,
            target_conversation_id=tgt_conv,
            copied_message_id_map={uuid4(): uuid4()},
        )

    assert len(briefs) == 1
    assert briefs[0].conversation_id == tgt_conv
    assert turns == []
    sessions[0].commit.assert_awaited_once()
    mock_drain.assert_awaited_once_with(conversation_id=tgt_conv)
    cache.cache_memory_hot_state.assert_awaited_once()
