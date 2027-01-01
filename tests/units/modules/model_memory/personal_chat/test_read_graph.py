from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.read_graph import build_memory_read_graph
from modules.model_memory.personal_chat.schema import (
    MemoryReadRequest,
    MemoryTurnSummary,
    TopicBrief,
)
from shares.route_enums import PipelineRoute


def _make_topic_orm(
    *,
    topic_id=None,
    conv_id=None,
    title="Redis Locking",
    brief="Turn #1: NX EX 30.",
    is_current_focus=True,
):
    return SimpleNamespace(
        id=topic_id or uuid4(),
        conversation_id=conv_id or uuid4(),
        title=title,
        summary_brief=brief,
        turn_count=2,
        last_turn_index=2,
        uncompacted_token_est=120,
        needs_recompaction=False,
        is_active=True,
        is_current_focus=is_current_focus,
        version=1,
        qdrant_synced_version=1,
        last_touched_at=datetime.now(timezone.utc),
    )


def _make_mocks():
    repo = SimpleNamespace(
        count_conversation_topics=AsyncMock(return_value=1),
        get_focus_topic=AsyncMock(return_value=None),
        get_topics_by_ids=AsyncMock(return_value=[]),
        get_recent_active_turns=AsyncMock(return_value=[]),
        get_uncompacted_turns_for_topic=AsyncMock(return_value=[]),
    )
    vector_store = SimpleNamespace(
        search_topics_for_read=AsyncMock(return_value=[]),
    )
    pruner = SimpleNamespace(
        prune_topics=AsyncMock(return_value=([], False)),
    )
    cache = SimpleNamespace(
        get_memory_focus_topic=AsyncMock(return_value=None),
        get_memory_recent_turns=AsyncMock(return_value=None),
        cache_memory_hot_state=AsyncMock(),
    )
    return repo, vector_store, pruner, cache


@pytest.mark.asyncio
async def test_snapshot_cache_hit_skips_postgres_qdrant_and_pruner() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_id = uuid4()
    turn_id = str(uuid4())

    repo, vector_store, pruner, cache = _make_mocks()
    cached_focus = TopicBrief(
        id=topic_id,
        conversation_id=conv_id,
        title="Memory Design",
        summary_brief="Turn #1: Approved Topic Buckets.",
        is_current_focus=True,
    )
    cached_turn = MemoryTurnSummary(
        turn_id=turn_id,
        turn_index=1,
        user_query="Let's use Topic Buckets.",
        assistant_answer="Approved.",
    )
    cache.get_memory_focus_topic.return_value = cached_focus.model_dump(mode="json")
    cache.get_memory_recent_turns.return_value = [cached_turn.model_dump(mode="json")]

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Thanks!",
                route=PipelineRoute.SNAPSHOT,
            )
        }
    )

    ctx = out["result"]
    assert ctx.route == PipelineRoute.SNAPSHOT
    assert ctx.cache_hit is True
    assert ctx.primary_topic is not None
    assert ctx.primary_topic.id == topic_id
    assert len(ctx.recent_turns) == 1
    assert ctx.reranker_fallback_used is False

    repo.get_focus_topic.assert_not_awaited()
    vector_store.search_topics_for_read.assert_not_awaited()
    pruner.prune_topics.assert_not_awaited()


@pytest.mark.asyncio
async def test_working_route_single_topic_short_circuits_qdrant_and_reranker() -> None:
    """When <= 1 topic exists in the conversation, skip Qdrant & Reranker at 0ms."""
    user_id = uuid4()
    conv_id = uuid4()
    topic_orm = _make_topic_orm(conv_id=conv_id, title="Q4 Revenue")
    uncomp_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=2,
        topic_id=topic_orm.id,
        user_query="What was Q4 revenue?",
        assistant_answer="$4.2M.",
    )

    repo, vector_store, pruner, cache = _make_mocks()
    repo.count_conversation_topics.return_value = 1
    repo.get_focus_topic.return_value = topic_orm
    repo.get_uncompacted_turns_for_topic.return_value = [uncomp_turn]
    repo.get_recent_active_turns.return_value = [uncomp_turn]

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Break that down by region.",
                route=PipelineRoute.SINGLE_STEP,
            )
        }
    )

    ctx = out["result"]
    assert ctx.topic_count == 1
    assert ctx.primary_topic is not None
    assert ctx.primary_topic.id == topic_orm.id
    assert len(ctx.primary_topic.uncompacted_turns) == 1
    assert ctx.topic_shift_suspected is False
    vector_store.search_topics_for_read.assert_not_awaited()
    pruner.prune_topics.assert_not_awaited()


@pytest.mark.asyncio
async def test_working_route_multi_topic_runs_dynamic_topic_rag_and_hydrates_uncompacted_turns() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    topic_a_id = uuid4()
    topic_b_id = uuid4()

    repo, vector_store, pruner, cache = _make_mocks()
    repo.count_conversation_topics.return_value = 2

    topic_a_orm = _make_topic_orm(
        topic_id=topic_a_id,
        conv_id=conv_id,
        title="PostgreSQL Migration",
        brief="Turn #2: Alembic head b2d4e6f80912 applied.",
        is_current_focus=False,
    )
    topic_b_orm = _make_topic_orm(
        topic_id=topic_b_id,
        conv_id=conv_id,
        title="Redis Lock",
        brief="Turn #4: Lock TTL 30s.",
        is_current_focus=True,
    )
    uncomp_a = [
        MemoryTurnSummary(
            turn_id=str(uuid4()),
            turn_index=3,
            topic_id=topic_a_id,
            user_query="Did we add ix_mem_turns_topic_uncompacted?",
            assistant_answer="Yes, partial index on (topic_id, turn_index).",
        )
    ]

    qdrant_hit_a = TopicBrief(
        id=topic_a_id,
        conversation_id=conv_id,
        title="PostgreSQL Migration",
        summary_brief="",
        score=0.035,
    )
    vector_store.search_topics_for_read.return_value = [qdrant_hit_a]
    repo.get_topics_by_ids.return_value = [topic_a_orm]
    repo.get_focus_topic.return_value = topic_b_orm
    repo.get_uncompacted_turns_for_topic.return_value = uncomp_a
    pruner.prune_topics.return_value = (
        [
            TopicBrief(
                id=topic_a_id,
                conversation_id=conv_id,
                title=topic_a_orm.title,
                summary_brief=topic_a_orm.summary_brief,
                uncompacted_turns=uncomp_a,
                score=0.92,
            )
        ],
        False,
    )

    graph = build_memory_read_graph(
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Which alembic revision and index did we apply?",
                route=PipelineRoute.SINGLE_STEP,
            )
        },
        config={"configurable": {"repository": repo}},
    )

    ctx = out["result"]
    assert ctx.topic_count == 2
    assert ctx.primary_topic is not None
    assert ctx.primary_topic.id == topic_a_id
    assert "b2d4e6f80912" in ctx.primary_topic.summary_brief
    assert len(ctx.primary_topic.uncompacted_turns) == 1
    assert ctx.topic_shift_suspected is False


@pytest.mark.asyncio
async def test_multi_topic_unrelated_query_flags_topic_shift_while_short_confirmation_keeps_focus() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    focus_orm = _make_topic_orm(conv_id=conv_id, title="Qdrant Setup", brief="Turn #1: RRF k=60.")
    focus_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=2,
        topic_id=focus_orm.id,
        user_query="Should we enable sparse BM25?",
        assistant_answer="Yes, please confirm.",
    )

    repo, vector_store, pruner, cache = _make_mocks()
    repo.count_conversation_topics.return_value = 3
    repo.get_focus_topic.return_value = focus_orm
    repo.get_uncompacted_turns_for_topic.return_value = [focus_turn]
    repo.get_recent_active_turns.return_value = [focus_turn]
    vector_store.search_topics_for_read.return_value = [
        TopicBrief(id=focus_orm.id, conversation_id=conv_id, title="Qdrant Setup", summary_brief="RRF")
    ]
    repo.get_topics_by_ids.return_value = [focus_orm]
    # Pruner drops all topics (low similarity!)
    pruner.prune_topics.return_value = ([], False)

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )

    # Case 1: Brand-new unrelated query -> keeps focus topic for continuity AND sets topic_shift_suspected=True
    # so the model can autonomously answer the new topic or offer to connect/expand!
    out_shift = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="How do I bake sourdough bread with a Dutch oven?",
                route=PipelineRoute.AGENTIC,
            )
        }
    )
    ctx_shift = out_shift["result"]
    assert ctx_shift.primary_topic is not None
    assert ctx_shift.primary_topic.id == focus_orm.id
    assert ctx_shift.topic_shift_suspected is True
    assert len(ctx_shift.recent_turns) == 1

    # Case 2: Short referential confirmation ("I approved!") -> attaches focus topic, NOT a shift!
    out_confirm = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="I approved!",
                route=PipelineRoute.SINGLE_STEP,
            )
        }
    )
    ctx_confirm = out_confirm["result"]
    assert ctx_confirm.primary_topic is not None
    assert ctx_confirm.primary_topic.id == focus_orm.id
    assert ctx_confirm.topic_shift_suspected is False


@pytest.mark.asyncio
async def test_multi_topic_recall_preserves_chronological_recent_turns_and_zone3_continuity() -> None:
    """Recalling an older topic as primary_topic must NEVER drop the immediate chronological turn."""
    from modules.router.personal_chat.single_step import SingleStepRouter

    user_id = uuid4()
    conv_id = uuid4()
    old_topic = _make_topic_orm(
        conv_id=conv_id,
        title="Project Gutenberg Analysis",
        brief="Turn #1: Analyzed gap sizes 6, 10, and 15.",
    )
    greeting_topic_id = uuid4()
    old_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=1,
        topic_id=old_topic.id,
        user_query="Analyze Project Gutenberg gap sizes 6, 10, 15.",
        assistant_answer="Classification mistakes grow with false-alarm probability.",
    )
    latest_turn = MemoryTurnSummary(
        turn_id=str(uuid4()),
        turn_index=2,
        topic_id=greeting_topic_id,
        user_query="Hi, rem what ya doin?",
        assistant_answer="Hello! Ready to help with whatever you need.",
    )

    repo, vector_store, pruner, cache = _make_mocks()
    repo.count_conversation_topics.return_value = 2
    repo.get_topics_by_ids.return_value = [old_topic]
    repo.get_uncompacted_turns_for_topic.return_value = [old_turn]
    repo.get_recent_active_turns.return_value = [old_turn, latest_turn]
    vector_store.search_topics_for_read.return_value = [
        TopicBrief(
            id=old_topic.id,
            conversation_id=conv_id,
            title=old_topic.title,
            summary_brief=old_topic.summary_brief,
            score=0.82,
        )
    ]
    pruner.prune_topics.return_value = (
        [
            TopicBrief(
                id=old_topic.id,
                conversation_id=conv_id,
                title=old_topic.title,
                summary_brief=old_topic.summary_brief,
                score=0.82,
            )
        ],
        False,
    )

    graph = build_memory_read_graph(
        repository=repo,
        vector_store=vector_store,
        pruner=pruner,
        cache_utils=cache,
    )
    out = await graph.ainvoke(
        {
            "request": MemoryReadRequest(
                user_id=user_id,
                conversation_id=conv_id,
                query="Hi, rem what did I asked you before this chat?",
                route=PipelineRoute.SINGLE_STEP,
            )
        }
    )
    ctx = out["result"]
    assert ctx.primary_topic is not None
    assert ctx.primary_topic.id == old_topic.id
    # Chronological latest turn is preserved in recent_turns!
    assert [t.turn_index for t in ctx.recent_turns] == [1, 2]

    # Zone 1 + Zone 2 stay dedicated to primary_topic (KV cache intact), while the
    # missing immediate chronological turn appears cleanly in Zone 3!
    messages = SingleStepRouter.build_kv_messages(
        base_directive="You are Rem.",
        user_query_text="Hi, rem what did I asked you before this chat?",
        memory_context=ctx,
    )
    assert "Earlier In This Conversation — Topic Summary: Project Gutenberg Analysis" in messages[0]["content"]
    # Zone 2 has ONLY old_turn (primary_topic)
    assert messages[1] == {"role": "user", "content": old_turn.user_query}
    assert messages[2] == {"role": "assistant", "content": old_turn.assistant_answer}
    # Zone 3 trailing user message includes the missing chronological Turn #2!
    zone3_text = messages[-1]["content"]
    assert "Most Recent Turns In This Chat (Chronological)" in zone3_text
    assert "Hi, rem what ya doin?" in zone3_text
    assert "Analyze Project Gutenberg" not in zone3_text
