from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from clients.classifier_client import ZeroShotClassificationResult
from modules.router.workspace_chat.engagement_gate import (
    EngagementContextMessage,
    EngagementRequest,
    WorkspaceEngagementClassifier,
    detect_ai_mention,
)
from modules.router.workspace_chat.query_router import WorkspaceQueryRouter
from shares.route_enums import PipelineRoute


def _make_nli_result(engage_label: str, silent_label: str, engage_prob: float) -> ZeroShotClassificationResult:
    return ZeroShotClassificationResult(
        labels=(engage_label, silent_label),
        scores=(engage_prob, 1.0 - engage_prob),
        scores_by_label={engage_label: engage_prob, silent_label: 1.0 - engage_prob},
        model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device="cpu",
        latency_ms=8.5,
    )


def test_detect_ai_mention_matches_rem_ai_assistant() -> None:
    assert detect_ai_mention("Hey @rem can you check Q3?")
    assert detect_ai_mention("@AI summarize this thread")
    assert detect_ai_mention("please help @assistant")
    assert not detect_ai_mention("email me at alice@rem.com")
    assert not detect_ai_mention("hey @alice check this out")


@pytest.mark.asyncio
async def test_mention_reply_to_ai_and_hil_always_engage_even_in_mention_only() -> None:
    classifier_mock = AsyncMock()
    gate = WorkspaceEngagementClassifier(classifier_fn=classifier_mock)
    stream_id = uuid4()

    # 1. Explicit @mention
    d_mention = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="@rem summarize our pricing decision",
            ai_mode="mention_only",
        )
    )
    assert d_mention.engage is True
    assert d_mention.source == "mention"

    # 2. Direct reply to AI message
    d_reply = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="can you expand point 2?",
            ai_mode="mention_only",
            reply_to_sender_type="assistant",
        )
    )
    assert d_reply.engage is True
    assert d_reply.source == "reply_to_ai"

    # 3. Pending HIL assigned to sender/admin
    d_hil = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="yes proceed",
            ai_mode="mention_only",
            has_pending_hil_for_sender=True,
        )
    )
    assert d_hil.engage is True
    assert d_hil.source == "hil_resume"
    classifier_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_deterministic_suppressions_prevent_nuisance_without_calling_deberta() -> None:
    classifier_mock = AsyncMock()
    gate = WorkspaceEngagementClassifier(classifier_fn=classifier_mock)
    stream_id = uuid4()

    # Mention-only mode
    d1 = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="Does anyone know Q3 margin?",
            ai_mode="mention_only",
        )
    )
    assert d1.engage is False
    assert d1.source == "mention_only_mode"

    # Human @mention
    d2 = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="@bob can you review PR #42?",
            has_human_mentions=True,
        )
    )
    assert d2.engage is False
    assert d2.source == "human_mention_suppressed"

    # Direct reply to human
    d3 = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            message_text="I think we should ship Friday",
            reply_to_sender_type="human",
        )
    )
    assert d3.engage is False
    assert d3.source == "reply_to_human_suppressed"

    # Trivial social / emoji reaction
    for msg in ("lol", "thanks!", "👍🔥", "good morning everyone"):
        d4 = await gate.evaluate(
            EngagementRequest(stream_id=stream_id, message_text=msg)
        )
        assert d4.engage is False
        assert d4.source == "trivial_social_suppressed"

    classifier_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_deberta_auto_assist_threshold_context_window_and_cooldown() -> None:
    captured_inputs: list[str] = []
    now = [100.0]

    async def _fake_clf(text, labels, hypothesis_template, multi_label):
        captured_inputs.append(text)
        prob = 0.87 if "calculate" in text.lower() else 0.62
        return _make_nli_result(labels[0], labels[1], prob)

    gate = WorkspaceEngagementClassifier(
        classifier_fn=_fake_clf,
        threshold_override=0.80,
        cooldown_sec_override=15.0,
        context_window_override=3,
        clock_fn=lambda: now[0],
    )
    stream_id = uuid4()
    recent = [
        EngagementContextMessage(speaker_type="human", sender_name="Alice", content="We need Q3 numbers"),
        EngagementContextMessage(speaker_type="human", sender_name="Bob", content="Let's check the spreadsheet"),
    ]

    # Below 0.80 threshold -> stay silent
    d_low = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            sender_name="Carol",
            message_text="Anyone free for lunch at noon?",
            recent_messages=recent,
        )
    )
    assert d_low.engage is False
    assert d_low.source == "deberta_below_threshold"
    assert "[Alice]: We need Q3 numbers" in captured_inputs[-1]
    assert "[Current message by Carol]: Anyone free for lunch at noon?" in captured_inputs[-1]

    # Above 0.80 threshold -> engage
    d_high = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            sender_name="Carol",
            message_text="Can someone calculate the YoY growth rate from 120k to 156k?",
            recent_messages=recent,
        )
    )
    assert d_high.engage is True
    assert d_high.source == "deberta_auto"
    assert d_high.confidence == pytest.approx(0.87)

    # Immediate follow-up within cooldown -> suppressed
    now[0] = 105.0
    d_cool = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            sender_name="Bob",
            message_text="Also calculate Q4 projection please",
        )
    )
    assert d_cool.engage is False
    assert d_cool.source == "cooldown_suppressed"

    # After cooldown expires -> evaluates again and engages
    now[0] = 120.0
    d_after = await gate.evaluate(
        EngagementRequest(
            stream_id=stream_id,
            sender_name="Bob",
            message_text="Also calculate Q4 projection please",
        )
    )
    assert d_after.engage is True
    assert d_after.source == "deberta_auto"


@pytest.mark.asyncio
async def test_deberta_fails_closed_when_classifier_unavailable() -> None:
    gate = WorkspaceEngagementClassifier(
        classifier_fn=AsyncMock(return_value=None),
    )
    decision = await gate.evaluate(
        EngagementRequest(
            stream_id=uuid4(),
            message_text="What was our Q3 gross margin?",
        )
    )
    assert decision.engage is False
    assert decision.source == "classifier_unavailable_fail_closed"


@pytest.mark.asyncio
async def test_workspace_query_router_fast_paths_direct_greetings_to_snapshot() -> None:
    from modules.router.shared.schema import RoutingRequest
    from modules.router.workspace_chat.query_router import (
        WORKSPACE_ROUTER_SYSTEM_INSTRUCTION,
        WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB,
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=AsyncMock(side_effect=AssertionError("LLM should not be called for direct greetings")),
                create=AsyncMock(side_effect=AssertionError("LLM should not be called for direct greetings")),
            )
        )
    )
    ws_router = WorkspaceQueryRouter(client=fake_client)
    assert ws_router.enable_greeting_fast_path is True

    # Stage-0 suppresses unmentioned human greetings; any greeting that reaches WorkspaceQueryRouter
    # was explicitly directed at Rem (e.g. `@rem hello`) and MUST hit 0ms SNAPSHOT even with pinned docs.
    for greeting in ("hello", "hi rem", "good morning!", "thanks rem", "how are you?"):
        decision = await ws_router.classify(
            RoutingRequest(
                query=greeting,
                has_pinned_documents=True,
                focus_topic_title="Platform Operations Runbook",
                recent_turn_hints=["Discussed database recovery steps"],
            )
        )
        assert decision.route == PipelineRoute.SNAPSHOT
        assert decision.reason == "greeting_or_empty_fast_path"
        assert decision.confidence == 1.0

    # Router system instructions must explicitly keep trivial/generic queries on snapshot even with pinned docs
    for prompt in (WORKSPACE_ROUTER_SYSTEM_INSTRUCTION, WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB):
        assert "colors" in prompt.lower()
        assert "has_pinned_documents=true" in prompt
        assert "never choose multi_step for greetings" in prompt.lower()
        assert "never choose agentic for greetings" in prompt.lower()
