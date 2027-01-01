from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.schema import (
    MemoryTurnSummary,
    MemoryWriteRequest,
    OutboxOp,
    SummarizerOutput,
    TopicAction,
    TopicRouterOutput,
    TurnActionTrace,
    TurnToolAction,
)
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from modules.model_memory.personal_chat.write_graph import build_memory_write_graph


def _make_topic_orm(
    *,
    topic_id=None,
    conv_id=None,
    title="Memory Architecture",
    brief="",
    is_current_focus=True,
    version=1,
    uncompacted_token_est=0,
    needs_recompaction=False,
):
    return SimpleNamespace(
        id=topic_id or uuid4(),
        conversation_id=conv_id or uuid4(),
        title=title,
        summary_brief=brief,
        turn_count=1,
        last_turn_index=1,
        uncompacted_token_est=uncompacted_token_est,
        needs_recompaction=needs_recompaction,
        qdrant_synced_version=0,
        is_active=True,
        is_current_focus=is_current_focus,
        version=version,
        last_touched_at=datetime.now(timezone.utc),
    )


def _make_mocks():
    db = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
    )
    repo = SimpleNamespace(
        db=db,
        turn_exists_for_assistant_message=AsyncMock(return_value=False),
        get_focus_topic=AsyncMock(return_value=None),
        get_topics_by_ids=AsyncMock(return_value=[]),
        get_recent_active_turns=AsyncMock(return_value=[]),
        get_uncompacted_turns_for_topic=AsyncMock(return_value=[]),
        create_topic_bucket=AsyncMock(),
        touch_topic_with_uncompacted_turn=AsyncMock(),
        insert_raw_turn=AsyncMock(),
        apply_topic_compaction=AsyncMock(),
        cold_archive_stale_topics=AsyncMock(return_value=[]),
        enqueue_outbox=AsyncMock(),
        list_pending_outbox=AsyncMock(return_value=[]),
        delete_outbox_entries=AsyncMock(),
        bump_outbox_attempts=AsyncMock(),
        mark_topic_qdrant_synced=AsyncMock(),
    )
    vector_store = SimpleNamespace(
        encode_query=AsyncMock(return_value=[0.1, 0.2, 0.3, 0.4]),
        search_topic_candidates=AsyncMock(return_value=[]),
        upsert_topic=AsyncMock(),
        update_topic_flags=AsyncMock(),
        delete_conversation_points=AsyncMock(return_value=True),
    )
    summarizer = SimpleNamespace(
        route_turn=AsyncMock(),
        compact_topic=AsyncMock(),
    )
    cache = SimpleNamespace(
        cache_memory_hot_state=AsyncMock(),
        cache_memory_turn_details=AsyncMock(),
    )
    return repo, vector_store, summarizer, cache


@pytest.mark.asyncio
async def test_write_graph_skips_already_recorded_assistant_message() -> None:
    repo, vector_store, summarizer, cache = _make_mocks()
    repo.turn_exists_for_assistant_message.return_value = True

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=uuid4(),
                conversation_id=uuid4(),
                turn_index=1,
                assistant_message_id=uuid4(),
                user_query="Hello",
                assistant_answer="Hi there!",
            )
        }
    )

    res = out["result"]
    assert res.skipped is True
    assert res.compaction_triggered is False
    assert res.skip_reason == "assistant_message_already_recorded"
    summarizer.route_turn.assert_not_awaited()
    summarizer.compact_topic.assert_not_awaited()
    repo.db.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_graph_below_4k_appends_raw_turn_without_compacting_and_enqueues_outbox() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    asst_msg_id = uuid4()
    inserted_turn_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Memory Architecture",
        uncompacted_token_est=200,
        version=2,
    )
    updated_focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Memory Architecture",
        uncompacted_token_est=230,
        version=3,
    )
    repo.get_focus_topic.return_value = focus_orm
    vector_store.search_topic_candidates.return_value = [(focus_id, 0.88)]
    repo.get_topics_by_ids.return_value = [focus_orm]
    repo.touch_topic_with_uncompacted_turn.return_value = updated_focus_orm
    repo.insert_raw_turn.return_value = SimpleNamespace(
        id=inserted_turn_id,
        turn_index=2,
        user_message_id=None,
        assistant_message_id=asst_msg_id,
        created_at=datetime.now(timezone.utc),
    )
    repo.get_uncompacted_turns_for_topic.return_value = [
        MemoryTurnSummary(
            turn_id=str(inserted_turn_id),
            turn_index=2,
            topic_id=focus_id,
            user_query="Let's keep 4k compaction threshold.",
            assistant_answer="Agreed, 4,000 tokens per topic.",
        )
    ]
    repo.get_recent_active_turns.return_value = repo.get_uncompacted_turns_for_topic.return_value

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        drift_engine=TopicDriftEngine(),
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=2,
                assistant_message_id=asst_msg_id,
                user_query="Let's keep 4k compaction threshold.",
                assistant_answer="Agreed, 4,000 tokens per topic.",
                route_used="single_step",
                action_trace=TurnActionTrace(
                    route="single_step",
                    tools=[TurnToolAction(tool="search_document_chunks")],
                ),
            )
        }
    )

    res = out["result"]
    assert res.skipped is False
    assert res.compaction_triggered is False
    assert res.topic_routed_via_llm is False
    assert res.primary_topic_id == focus_id
    assert res.turn_id == inserted_turn_id
    assert res.topic_action_applied == TopicAction.UPSERT_ACTIVE

    # No LLM router or compaction called!
    summarizer.route_turn.assert_not_awaited()
    summarizer.compact_topic.assert_not_awaited()
    repo.insert_raw_turn.assert_awaited_once()
    inserted_item = repo.insert_raw_turn.call_args.kwargs["item"]
    assert inserted_item.action_trace["route"] == "single_step"
    assert repo.db.commit.await_count >= 1
    cache.cache_memory_hot_state.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_graph_option_b_router_and_pre_creation_dedup_preserves_existing_brief() -> None:
    """When LLM router proposes CREATE_NEW but semantic dedup >= 0.85 matches an existing topic,
    it MUST route into the existing topic WITHOUT overwriting its summary_brief."""
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    existing_dup_id = uuid4()
    asst_id = uuid4()
    inserted_turn_id = uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(topic_id=focus_id, conv_id=conv_id, title="CSS Layout", version=1)
    existing_dup_orm = _make_topic_orm(
        topic_id=existing_dup_id,
        conv_id=conv_id,
        title="Qdrant Vector Setup",
        brief="### Standing Facts\n- Turn #1: Existing precious brief NEVER overwritten!",
        is_current_focus=False,
        uncompacted_token_est=100,
        version=5,
    )
    touched_dup_orm = _make_topic_orm(
        topic_id=existing_dup_id,
        conv_id=conv_id,
        title="Qdrant Vector Setup",
        brief="### Standing Facts\n- Turn #1: Existing precious brief NEVER overwritten!",
        is_current_focus=True,
        uncompacted_token_est=150,
        version=6,
    )

    repo.get_focus_topic.return_value = focus_orm
    # 1. Candidate fetch -> ambiguous low score -> triggers Option B LLM router
    # 2. Pre-creation dedup check -> 0.91 >= 0.85 matches existing_dup_id!
    vector_store.search_topic_candidates.side_effect = [
        [(focus_id, 0.30)],
        [(existing_dup_id, 0.91)],
    ]
    repo.get_topics_by_ids.side_effect = [
        [focus_orm],
        [existing_dup_orm],
    ]
    summarizer.route_turn.return_value = TopicRouterOutput(
        topic_action=TopicAction.CREATE_NEW,
        topic_title="Qdrant BM25 Weights",
        reason="New Qdrant tuning topic.",
    )
    repo.touch_topic_with_uncompacted_turn.return_value = touched_dup_orm
    repo.insert_raw_turn.return_value = SimpleNamespace(
        id=inserted_turn_id,
        turn_index=8,
        user_message_id=None,
        assistant_message_id=asst_id,
        created_at=datetime.now(timezone.utc),
    )

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        drift_engine=TopicDriftEngine(),
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=8,
                assistant_message_id=asst_id,
                user_query="Let's tune Qdrant BM25 weights.",
                assistant_answer="Use k=60 and weights=[1.3, 0.7].",
            )
        }
    )

    res = out["result"]
    assert res.topic_routed_via_llm is True
    assert res.dedup_converted_to_upsert is True
    assert res.topic_action_applied == TopicAction.UPSERT_EXISTING
    assert res.primary_topic_id == existing_dup_id
    # Existing topic was touched (raw turn appended), NEVER overwritten via create_topic_bucket!
    repo.create_topic_bucket.assert_not_awaited()
    repo.touch_topic_with_uncompacted_turn.assert_awaited_once()
    assert repo.touch_topic_with_uncompacted_turn.call_args.kwargs["topic_id"] == existing_dup_id
    assert repo.touch_topic_with_uncompacted_turn.call_args.kwargs["expected_version"] == 5


@pytest.mark.asyncio
async def test_write_graph_triggers_two_band_compaction_at_4000_tokens() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    asst_id = uuid4()
    t1_id, t2_id = uuid4(), uuid4()

    repo, vector_store, summarizer, cache = _make_mocks()
    focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Memory Architecture",
        brief="### Standing Facts\n- Turn #1: Postgres primary.",
        uncompacted_token_est=3800,
        version=4,
    )
    touched_focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Memory Architecture",
        brief="### Standing Facts\n- Turn #1: Postgres primary.",
        uncompacted_token_est=4150,
        version=5,
    )
    compacted_focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Memory Architecture",
        brief="### Standing Facts\n- Turn #1: Postgres primary.\n- Turn #9: 4k compaction confirmed.",
        uncompacted_token_est=0,
        version=6,
    )

    repo.get_focus_topic.return_value = focus_orm
    vector_store.search_topic_candidates.return_value = [(focus_id, 0.90)]
    repo.get_topics_by_ids.return_value = [focus_orm]
    repo.touch_topic_with_uncompacted_turn.return_value = touched_focus_orm
    repo.insert_raw_turn.return_value = SimpleNamespace(
        id=t2_id,
        turn_index=9,
        user_message_id=None,
        assistant_message_id=asst_id,
        created_at=datetime.now(timezone.utc),
    )
    long_block = "Detailed architecture discussion about compaction. " * 250
    repo.get_uncompacted_turns_for_topic.return_value = [
        MemoryTurnSummary(
            turn_id=str(t1_id),
            turn_index=8,
            topic_id=focus_id,
            token_count=2000,
            user_query=long_block,
            assistant_answer=long_block,
        ),
        MemoryTurnSummary(
            turn_id=str(t2_id),
            turn_index=9,
            topic_id=focus_id,
            token_count=2150,
            user_query="Confirm 4k threshold.",
            assistant_answer="Confirmed 4,000 tokens.",
        ),
    ]
    summarizer.compact_topic.return_value = SummarizerOutput(
        topic_title="Memory Architecture",
        updated_summary_brief=compacted_focus_orm.summary_brief,
    )
    repo.apply_topic_compaction.return_value = compacted_focus_orm

    graph = build_memory_write_graph(
        vector_store=vector_store,
        drift_engine=TopicDriftEngine(),
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=9,
                assistant_message_id=asst_id,
                user_query="Confirm 4k threshold.",
                assistant_answer="Confirmed 4,000 tokens.",
                compaction_token_threshold=4000,
            )
        },
        config={"configurable": {"repository": repo}},
    )

    res = out["result"]
    assert res.compaction_triggered is True
    assert res.compacted_turn_ids == [t1_id, t2_id]
    summarizer.compact_topic.assert_awaited_once()
    repo.apply_topic_compaction.assert_awaited_once()
    assert repo.apply_topic_compaction.call_args.kwargs["expected_version"] == 5
    assert repo.db.commit.await_count >= 2


@pytest.mark.asyncio
async def test_write_graph_rolls_back_postgres_on_commit_error() -> None:
    repo, vector_store, summarizer, cache = _make_mocks()
    summarizer.route_turn.return_value = TopicRouterOutput(
        topic_action=TopicAction.CREATE_NEW,
        topic_title="Architecture",
        reason="First topic.",
    )
    repo.create_topic_bucket.side_effect = RuntimeError("db error")

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        summarizer=summarizer,
        cache_utils=cache,
    )
    with pytest.raises(RuntimeError, match="db error"):
        await graph.ainvoke(
            {
                "request": MemoryWriteRequest(
                    user_id=uuid4(),
                    conversation_id=uuid4(),
                    turn_index=1,
                    assistant_message_id=uuid4(),
                    user_query="Design memory",
                    assistant_answer="Let's design Topic Bucket v2.",
                )
            }
        )

    repo.db.rollback.assert_awaited_once()
    repo.db.commit.assert_not_awaited()
    vector_store.upsert_topic.assert_not_awaited()


@pytest.mark.asyncio
async def test_trivial_greeting_attaches_to_active_focus_without_fragmenting_topics() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_id = uuid4()
    asst_id = uuid4()
    turn_id = uuid4()
    focus_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Project Gutenberg Analysis",
        brief="Analyzed gap sizes 6, 10, and 15.",
        version=2,
    )
    touched_orm = _make_topic_orm(
        topic_id=focus_id,
        conv_id=conv_id,
        title="Project Gutenberg Analysis",
        brief="Analyzed gap sizes 6, 10, and 15.",
        version=3,
    )

    repo, vector_store, summarizer, cache = _make_mocks()
    repo.get_focus_topic.return_value = focus_orm
    repo.touch_topic_with_uncompacted_turn.return_value = touched_orm
    repo.insert_raw_turn.return_value = SimpleNamespace(
        id=turn_id,
        turn_index=2,
        user_message_id=None,
        assistant_message_id=asst_id,
        created_at=datetime.now(timezone.utc),
    )
    repo.get_uncompacted_turns_for_topic.return_value = [
        MemoryTurnSummary(
            turn_id=str(turn_id),
            turn_index=2,
            topic_id=focus_id,
            user_query="Hi, rem what ya doin?",
            assistant_answer="Hello! Ready to help.",
        )
    ]

    graph = build_memory_write_graph(
        repository=repo,
        vector_store=vector_store,
        drift_engine=TopicDriftEngine(),
        summarizer=summarizer,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryWriteRequest(
                user_id=user_id,
                conversation_id=conv_id,
                turn_index=2,
                assistant_message_id=asst_id,
                user_query="Hi, rem what ya doin?",
                assistant_answer="Hello! Ready to help.",
            )
        }
    )

    res = out["result"]
    assert res.topic_action_applied == TopicAction.UPSERT_ACTIVE
    assert res.primary_topic_id == focus_id
    assert res.topic_routed_via_llm is False
    summarizer.route_turn.assert_not_awaited()
    repo.create_topic_bucket.assert_not_awaited()
    vector_store.search_topic_candidates.assert_not_awaited()
