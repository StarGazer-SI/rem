import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from openai import APITimeoutError, BadRequestError, RateLimitError
from openai.lib._pydantic import to_strict_json_schema
from tenacity import wait_none

from modules.model_memory.personal_chat.schema import (
    DriftHint,
    DriftHintDecision,
    SummarizerInput,
    TopicAction,
    TopicCandidate,
    TopicRouterInput,
    TurnToSummarize,
)
from modules.model_memory.personal_chat.summarizer import (
    MemorySummarizerEngine,
    _COMPACTOR_SYSTEM_PROMPT,
    _TOPIC_ROUTER_SYSTEM_PROMPT,
    _TopicCompactorWire,
    _TopicRouterWire,
)


def _make_parsed_completion(parsed, content: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=content))]
    )


def _make_raw_completion(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_timeout_error() -> APITimeoutError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return APITimeoutError(request=req)


def _make_rate_limit_error() -> RateLimitError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return RateLimitError("429", response=httpx.Response(429, request=req), body=None)


def _make_bad_request_error() -> BadRequestError:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return BadRequestError(
        "json_schema not supported",
        response=httpx.Response(400, request=req),
        body=None,
    )


@pytest.fixture
def mock_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    parse_mock = AsyncMock()
    create_mock = AsyncMock()
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(parse=parse_mock, create=create_mock)
        )
    )
    monkeypatch.setattr(MemorySummarizerEngine._structured_call.retry, "wait", wait_none())
    return client


@pytest.fixture
def engine(mock_client: SimpleNamespace) -> MemorySummarizerEngine:
    return MemorySummarizerEngine(client=mock_client, model_name="test-model")


def _make_candidate(title: str, *, is_focus: bool = False) -> TopicCandidate:
    return TopicCandidate(
        topic_id=uuid4(),
        title=title,
        summary_brief=f"- Turn #1: Existing summary for {title}",
        is_current_focus=is_focus,
        similarity_score=0.82 if is_focus else 0.55,
        turn_count=2,
    )


def _ambiguous_hint() -> DriftHint:
    return DriftHint(
        decision=DriftHintDecision.LLM_DECIDE,
        top_similarity=0.52,
        reason="Ambiguous band.",
    )


def test_v2_wire_schemas_are_strict_and_prompts_contain_two_band_and_turn_anchors() -> None:
    router_schema = to_strict_json_schema(_TopicRouterWire)
    assert router_schema["additionalProperties"] is False
    assert set(router_schema["required"]) == set(_TopicRouterWire.model_fields.keys())
    assert "I approved" in _TOPIC_ROUTER_SYSTEM_PROMPT or "ok fine" in _TOPIC_ROUTER_SYSTEM_PROMPT

    comp_schema = to_strict_json_schema(_TopicCompactorWire)
    assert comp_schema["additionalProperties"] is False
    assert set(comp_schema["required"]) == set(_TopicCompactorWire.model_fields.keys())
    assert "Pinned Rules" in _COMPACTOR_SYSTEM_PROMPT
    assert "Chronological Milestones" in _COMPACTOR_SYSTEM_PROMPT
    assert "Turn #N:" in _COMPACTOR_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_route_turn_catches_short_ambiguous_confirmation_like_i_approved(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    focus = _make_candidate("Q4 Vendor Contract", is_focus=True)
    wire = _TopicRouterWire(
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=str(focus.topic_id),
        topic_title="Q4 Vendor Contract",
        secondary_topic_id=None,
        reason="User approved the previous turn's contract terms.",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.route_turn(
        TopicRouterInput(
            turn_index=4,
            user_query="I approved!",
            assistant_answer="Great, I'll lock in the Q4 vendor contract terms.",
            previous_turn_preview="User: Approve $45k vendor quote? | Assistant: Please confirm.",
            candidate_topics=[focus],
            drift_hint=_ambiguous_hint(),
        )
    )

    assert result.topic_action == TopicAction.UPSERT_ACTIVE
    assert result.target_topic_id == focus.topic_id


@pytest.mark.asyncio
async def test_route_turn_sanitizes_hallucinated_uuids_and_falls_back_cleanly(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    topic_a = _make_candidate("Memory Management", is_focus=True)

    # Hallucinated UUID -> converted to CREATE_NEW
    bad_wire = _TopicRouterWire(
        topic_action=TopicAction.UPSERT_EXISTING,
        target_topic_id=str(uuid4()),
        topic_title="Viewport CSS",
        secondary_topic_id=str(uuid4()),
        reason="Hallucinated ID test.",
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(bad_wire)

    res = await engine.route_turn(
        TopicRouterInput(
            turn_index=5,
            user_query="How do I fix 100dvh on Safari?",
            assistant_answer="Use dvh units.",
            candidate_topics=[topic_a],
            drift_hint=_ambiguous_hint(),
        )
    )
    assert res.topic_action == TopicAction.CREATE_NEW
    assert res.target_topic_id is None
    assert res.secondary_topic_id is None
    assert res.topic_title == "Viewport CSS"

    # LLM timeout -> deterministic fallback attaches to focus for short confirmation
    mock_client.chat.completions.parse.side_effect = _make_timeout_error()
    fb_short = await engine.route_turn(
        TopicRouterInput(
            turn_index=6,
            user_query="ok fine",
            assistant_answer="Proceeding.",
            candidate_topics=[topic_a],
            drift_hint=_ambiguous_hint(),
        )
    )
    assert fb_short.topic_action == TopicAction.UPSERT_ACTIVE
    assert fb_short.target_topic_id == topic_a.topic_id


@pytest.mark.asyncio
async def test_compact_topic_two_band_happy_path_and_json_fallback(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    wire = _TopicCompactorWire(
        topic_title="Memory Architecture",
        updated_summary_brief=(
            "### Pinned Rules, Decisions & Exact Identifiers\n"
            "- Postgres is durable source of truth (Turn #2).\n"
            "- Redis lock uses 30s TTL (`memory:lock:{conv_id}`) (Turn #3).\n\n"
            "### Chronological Milestones\n"
            "- Turn #2: Decided Postgres as primary store.\n"
            "- Turn #3: Set Redis lock TTL to 30s and configured Qdrant hybrid RRF."
        ),
    )
    mock_client.chat.completions.parse.return_value = _make_parsed_completion(wire)

    result = await engine.compact_topic(
        SummarizerInput(
            topic_title="Memory Architecture",
            existing_summary_brief="",
            turns=[
                TurnToSummarize(
                    turn_index=2,
                    user_query="Postgres or Redis primary?",
                    assistant_answer="Postgres primary.",
                ),
                TurnToSummarize(
                    turn_index=3,
                    user_query="What Redis TTL?",
                    assistant_answer="30s lock TTL.",
                    action_note="tools: search_document_chunks",
                ),
            ],
            max_brief_tokens=1500,
        )
    )

    assert result.topic_title == "Memory Architecture"
    assert "### Pinned Rules" in result.updated_summary_brief
    assert "Turn #2:" in result.updated_summary_brief
    assert "Turn #3:" in result.updated_summary_brief

    # Provider rejects json_schema -> falls back to json_object cleanly
    mock_client.chat.completions.parse.side_effect = _make_bad_request_error()
    fenced = "```json\n" + json.dumps(
        {
            "topic_title": "Window Viewport CSS",
            "updated_summary_brief": "### Pinned Rules, Decisions & Exact Identifiers\n- Turn #5: Use 100dvh.",
        }
    ) + "\n```"
    mock_client.chat.completions.create.return_value = _make_raw_completion(fenced)

    fb_json = await engine.compact_topic(
        SummarizerInput(
            topic_title="Window Viewport",
            turns=[
                TurnToSummarize(
                    turn_index=5,
                    user_query="How to fix Safari height?",
                    assistant_answer="Use 100dvh.",
                )
            ],
        )
    )
    assert fb_json.topic_title == "Window Viewport CSS"
    assert "100dvh" in fb_json.updated_summary_brief


@pytest.mark.asyncio
async def test_compact_topic_retries_and_deterministic_fallback_preserves_existing_brief(
    engine: MemorySummarizerEngine,
    mock_client: SimpleNamespace,
) -> None:
    ok_wire = _TopicCompactorWire(
        topic_title="Memory Architecture",
        updated_summary_brief="- Turn #3: Recovered after transient errors.",
    )
    mock_client.chat.completions.parse.side_effect = [
        _make_timeout_error(),
        _make_rate_limit_error(),
        _make_parsed_completion(ok_wire),
    ]

    recovered = await engine.compact_topic(
        SummarizerInput(
            topic_title="Memory Architecture",
            turns=[TurnToSummarize(turn_index=3, user_query="Retry?", assistant_answer="Yes.")],
        )
    )
    assert mock_client.chat.completions.parse.await_count == 3
    assert "Recovered" in recovered.updated_summary_brief

    # Exhausted retries -> deterministic fallback preserves existing brief + appends new turn anchors
    mock_client.chat.completions.parse.side_effect = _make_timeout_error()
    fallback = await engine.compact_topic(
        SummarizerInput(
            topic_title="Memory Architecture",
            existing_summary_brief="### Pinned Rules\n- Turn #1: Approved Topic Bucket v2.",
            turns=[
                TurnToSummarize(turn_index=6, user_query="Keep TTL 24h", assistant_answer="Kept 24h."),
                TurnToSummarize(turn_index=7, user_query="Lock 30s?", assistant_answer="Yes 30s."),
            ],
        )
    )
    assert "Approved Topic Bucket v2" in fallback.updated_summary_brief
    assert "Turn #6:" in fallback.updated_summary_brief
    assert "Turn #7:" in fallback.updated_summary_brief
