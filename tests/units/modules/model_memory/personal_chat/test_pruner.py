from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import modules.model_memory.personal_chat.pruner as pruner_mod
import modules.rag.retriever.document_reranker as reranker_mod
from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
from modules.model_memory.personal_chat.schema import (
    MemoryPruneBudget,
    MemoryTurnSummary,
    TopicBrief,
)
from modules.rag.retriever.calibration import RerankerAnchors


def _make_topic(
    title: str,
    brief: str,
    *,
    score: float = 0.02,
    uncompacted_turns: list[MemoryTurnSummary] | None = None,
) -> TopicBrief:
    return TopicBrief(
        id=uuid4(),
        conversation_id=uuid4(),
        title=title,
        summary_brief=brief,
        uncompacted_turns=uncompacted_turns or [],
        score=score,
    )


def _patch_reranker(
    monkeypatch: pytest.MonkeyPatch,
    scores_by_call: list[list[float]],
) -> AsyncMock:
    """Mock Two-Anchor calibration (0..1 identity) and reranker_client responses."""
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(reranker_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(
        reranker_mod,
        "calibrate_reranker",
        AsyncMock(return_value=RerankerAnchors(neg_anchor=0.0, pos_anchor=1.0)),
    )

    responses = [
        SimpleNamespace(
            results=[
                {"index": idx, "relevance_score": score}
                for idx, score in enumerate(scores)
            ]
        )
        for scores in scores_by_call
    ]
    client_mock = AsyncMock(side_effect=responses)
    monkeypatch.setattr(reranker_mod, "reranker_client", client_mock)
    return client_mock


@pytest.mark.asyncio
async def test_prune_topics_unrelated_query_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_reranker(monkeypatch, [[0.18, 0.12]])
    engine = MemoryPrunerEngine()

    topics = [
        _make_topic("Memory Management", "Turn #1: Redis 24h TTL."),
        _make_topic("SQL Migration", "Turn #2: Added memory schema."),
    ]

    kept_topics, fallback = await engine.prune_topics(
        query="How do I fix CSS 100dvh viewport height on Safari?",
        candidate_topics=topics,
    )

    assert kept_topics == []
    assert fallback is False


@pytest.mark.asyncio
async def test_prune_topics_dominant_hit_cuts_weak_tail_via_relative_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #0 = 0.90 (kept), #1 = 0.50 (< 0.90 * 0.65 = 0.585 -> dropped!)
    _patch_reranker(monkeypatch, [[0.90, 0.50]])
    engine = MemoryPrunerEngine()

    t_mem = _make_topic("Memory Management", "Turn #4: Redis lock uses NX EX 30.")
    t_css = _make_topic("Window Viewport", "Turn #5: Use 100dvh.")

    kept_topics, fallback = await engine.prune_topics(
        query="What lock TTL did we choose for Redis?",
        candidate_topics=[t_mem, t_css],
    )

    assert fallback is False
    assert [t.id for t in kept_topics] == [t_mem.id]
    assert kept_topics[0].score == pytest.approx(0.90)


@pytest.mark.asyncio
async def test_prune_topics_scores_uncompacted_turns_even_when_brief_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_reranker(monkeypatch, [[0.91]])
    engine = MemoryPrunerEngine()

    young_topic = _make_topic(
        "Q4 Revenue Audit",
        "",
        uncompacted_turns=[
            MemoryTurnSummary(
                turn_id=str(uuid4()),
                turn_index=1,
                user_query="What was Q4 operating margin?",
                assistant_answer="Q4 operating margin was 28.4%.",
            )
        ],
    )

    kept_topics, fallback = await engine.prune_topics(
        query="Did we check Q4 operating margin?",
        candidate_topics=[young_topic],
    )
    assert fallback is False
    assert len(kept_topics) == 1
    assert kept_topics[0].id == young_topic.id


@pytest.mark.asyncio
async def test_prune_topics_respects_token_budget_and_max_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_reranker(monkeypatch, [[0.95, 0.90, 0.88]])
    engine = MemoryPrunerEngine()

    topics = [
        _make_topic("Topic 1", " ".join(["architecture"] * 60)),
        _make_topic("Topic 2", " ".join(["database"] * 60)),
        _make_topic("Topic 3", " ".join(["networking"] * 60)),
    ]

    kept_topics, fallback = await engine.prune_topics(
        query="Give me everything",
        candidate_topics=topics,
        topic_budget=MemoryPruneBudget(
            max_k=2,
            min_score=0.45,
            relative_ratio=0.65,
            token_budget=80,
        ),
    )

    assert fallback is False
    assert len(kept_topics) == 1
    assert kept_topics[0].title == "Topic 1"


@pytest.mark.asyncio
async def test_prune_topics_when_reranker_disabled_preserves_small_rrf_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: False)
    engine = MemoryPrunerEngine()

    # Typical tiny RRF scores (~0.015 - 0.032) must NOT be wiped out by min_score=0.45
    topics = [
        _make_topic("Memory Management", "Turn #1: Postgres + Redis.", score=0.031),
        _make_topic("Window Viewport", "Turn #5: 100dvh fix.", score=0.022),
        _make_topic("Extra Topic", "Turn #9: Should be cut by max_k=2.", score=0.018),
    ]

    kept_topics, fallback = await engine.prune_topics(
        query="Back to memory",
        candidate_topics=topics,
    )

    assert fallback is True
    assert len(kept_topics) == 2
    assert [t.title for t in kept_topics] == ["Memory Management", "Window Viewport"]


@pytest.mark.asyncio
async def test_prune_topics_recovers_on_reranker_exception_and_handles_empty_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pruner_mod, "is_reranker_active", lambda: True)
    monkeypatch.setattr(
        reranker_mod,
        "calibrate_reranker",
        AsyncMock(side_effect=RuntimeError("reranker unavailable")),
    )
    engine = MemoryPrunerEngine()

    assert await engine.prune_topics("   ", [_make_topic("A", "B")]) == ([], False)
    assert await engine.prune_topics("valid query", []) == ([], False)

    topic = _make_topic("Memory Management", "Turn #1: Resilient fallback.", score=0.025)
    kept_topics, fallback = await engine.prune_topics(
        query="Memory fallback test",
        candidate_topics=[topic],
    )

    assert fallback is True
    assert len(kept_topics) == 1
    assert kept_topics[0].id == topic.id
