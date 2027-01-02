import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import BadRequestError
from tenacity import wait_none

from core.settings import settings
import modules.router.shared.query_router as qr_mod
from modules.router.shared.query_router import QueryRouter, _RoutingLLMResponse
from modules.router.shared.schema import RoutingRequest
from shares.route_enums import PipelineRoute


def _make_mock_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(QueryRouter._classify_llm.retry, "wait", wait_none())
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                parse=AsyncMock(),
                create=AsyncMock(),
            )
        )
    )


def test_project_root_resolves_repo_root_and_loads_greetings_wordlist() -> None:
    expected_root = Path(__file__).resolve().parents[5]
    assert qr_mod._PROJECT_ROOT == expected_root
    greetings_file = qr_mod._PROJECT_ROOT / "public" / "greetings.txt"
    assert greetings_file.exists()
    assert len(qr_mod.GREETINGS_SET) > 100
    assert {"hi", "hello", "good morning"}.issubset(qr_mod.GREETINGS_SET)


def test_get_greetings_path_respects_settings_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom_greetings.txt"
    custom.write_text("ahoy\nyo-ho\n", encoding="utf-8")
    monkeypatch.setattr(settings, "GREETINGS_FILE_PATH", str(custom))

    resolved = qr_mod.get_greetings_path()
    assert resolved == custom
    assert qr_mod.load_greetings(resolved) == {"ahoy", "yo-ho"}


@pytest.mark.anyio
async def test_hil_lock_bypasses_greeting_fast_path_and_routes_to_agentic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    router = QueryRouter(client=client)

    decision = await router.classify(
        RoutingRequest(query="ok!", has_pending_hil=True)
    )

    assert decision.route == PipelineRoute.AGENTIC
    assert decision.confidence == 1.0
    assert decision.reason == "active_hil_resume"
    assert decision.fallback_used is False
    client.chat.completions.parse.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "greeting",
    [
        "",
        "   ",
        "Hello!!!",
        "Good morning?",
        "Hello Rem.",
        "Hi there!",
        "good morning rem",
        "How are you?",
        "thanks rem!",
        "thank you so much",
    ],
)
async def test_greeting_and_empty_fast_path_skips_llm(
    monkeypatch: pytest.MonkeyPatch,
    greeting: str,
) -> None:
    client = _make_mock_client(monkeypatch)
    router = QueryRouter(client=client)

    decision = await router.classify(
        RoutingRequest(
            query=greeting,
            has_pinned_documents=True,
            focus_topic_title="Quarterly Financial Report",
            recent_turn_hints=["Checked Q3 revenue table"],
        )
    )

    assert decision.route == PipelineRoute.SNAPSHOT
    assert decision.confidence == 1.0
    assert decision.fallback_used is False
    client.chat.completions.parse.assert_not_awaited()


@pytest.mark.anyio
async def test_structured_output_classification_and_stream_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    parsed = _RoutingLLMResponse(
        route=PipelineRoute.MULTI_STEP,
        confidence=0.92,
        reason="Comparing two policy revisions requires multi-doc synthesis.",
        needs_clarification=False,
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=None))]
    )
    router = QueryRouter(client=client)

    decision = await router.classify(
        RoutingRequest(
            query="Compare the 2022 and 2024 remote work policies",
            focus_topic_title="HR Policies",
            has_pinned_documents=True,
        )
    )

    assert decision.route == PipelineRoute.MULTI_STEP
    assert decision.confidence == pytest.approx(0.92)
    assert decision.fallback_used is False
    ev = QueryRouter.to_stream_event(decision)
    assert ev.event == "route_selected"
    assert ev.route == PipelineRoute.MULTI_STEP
    assert ev.data["route"] == "multi_step"


@pytest.mark.anyio
async def test_low_confidence_snapshot_escalates_to_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    parsed = _RoutingLLMResponse(
        route=PipelineRoute.SNAPSHOT,
        confidence=0.52,
        reason="Might be general knowledge.",
        needs_clarification=False,
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=None))]
    )
    router = QueryRouter(client=client, min_snapshot_confidence=0.70)

    decision = await router.classify("What is our travel reimbursement cap?")

    assert decision.route == PipelineRoute.SINGLE_STEP
    assert decision.fallback_used is True
    assert "low_confidence_snapshot_escalated" in decision.reason


@pytest.mark.anyio
async def test_bad_request_falls_back_to_json_object_and_error_falls_back_to_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_mock_client(monkeypatch)
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    client.chat.completions.parse.side_effect = BadRequestError(
        "json_schema unsupported",
        response=httpx.Response(400, request=req),
        body=None,
    )
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "route": "agentic",
                            "confidence": 0.95,
                            "reason": "Requires drafting a doc and emailing.",
                            "needs_clarification": False,
                        }
                    )
                )
            )
        ]
    )
    router = QueryRouter(client=client)

    decision = await router.classify("Draft the onboarding guide and email HR")
    assert decision.route == PipelineRoute.AGENTIC
    assert decision.fallback_used is False
    client.chat.completions.create.assert_awaited_once()

    # Runtime failure -> safe fallback to single_step
    client.chat.completions.parse.side_effect = RuntimeError("provider down")
    fallback = await router.classify("Check Q3 revenue")
    assert fallback.route == PipelineRoute.SINGLE_STEP
    assert fallback.fallback_used is True
    assert fallback.confidence == 0.0



@pytest.mark.anyio
async def test_query_router_graph_dispatches_greeting_to_snapshot_with_route_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import uuid4
    from modules.model_memory.shared.schema import (
        MemoryReadContext,
        MemoryTurnSummary,
        TopicBrief,
    )
    from modules.router.shared.schema import (
        RouterDispatchRequest,
        RouterStreamEvent,
    )

    client = _make_mock_client(monkeypatch)
    user_id = uuid4()
    conv_id = uuid4()

    snap_mem = MemoryReadContext(
        route=PipelineRoute.SNAPSHOT,
        topic_briefs=[
            TopicBrief(
                id=uuid4(),
                conversation_id=conv_id,
                title="Onboarding",
                summary_brief="Turn #1: Welcomed user.",
            )
        ],
        recent_turns=[
            MemoryTurnSummary(turn_id=str(uuid4()), turn_index=1, summary="Turn 1"),
            MemoryTurnSummary(turn_id=str(uuid4()), turn_index=2, summary="Turn 2"),
            MemoryTurnSummary(turn_id=str(uuid4()), turn_index=3, summary="Turn 3"),
        ],
    )
    mock_memory_service = SimpleNamespace(
        read_context=AsyncMock(return_value=snap_mem),
        record_turn=AsyncMock(),
    )

    captured_snap_req = []

    async def _fake_stream_snapshot(snap_req):
        captured_snap_req.append(snap_req)
        yield RouterStreamEvent(
            event="token", route=PipelineRoute.SNAPSHOT, data={"delta": "Hi!"}
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SNAPSHOT,
            data={"route": "snapshot", "model_answer": "Hi!", "latency_ms": 1.0},
        )

    fake_snapshot = SimpleNamespace(stream_snapshot=_fake_stream_snapshot)
    fake_single = SimpleNamespace(stream=AsyncMock())
    fake_multi = SimpleNamespace(stream=AsyncMock())

    router = QueryRouter(
        client=client,
        snapshot_router=fake_snapshot,
        single_step_router=fake_single,
        multi_step_router=fake_multi,
        memory_service=mock_memory_service,
    )
    assert {
        "classify_query",
        "load_memory",
        "run_snapshot",
        "run_single_step",
        "run_multi_step",
        "run_agentic",
    }.issubset(set(router.graph.nodes.keys()))

    decision, done = await router.route(
        RouterDispatchRequest(
            query="Hello!",
            user_id=user_id,
            thread_id=str(conv_id),
        )
    )

    assert decision.route == PipelineRoute.SNAPSHOT
    assert done["model_answer"] == "Hi!"
    mock_memory_service.read_context.assert_awaited_once()
    assert mock_memory_service.read_context.await_args.args[0].route == PipelineRoute.SNAPSHOT
    assert len(captured_snap_req) == 1
    assert len(captured_snap_req[0].recent_turns) == 3
    fake_single.stream.assert_not_called()
    fake_multi.stream.assert_not_called()


@pytest.mark.anyio
async def test_query_router_graph_dispatches_multi_step_and_hil_agentic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import uuid4
    from modules.router.shared.schema import (
        RouterDispatchRequest,
        RouterStreamEvent,
    )

    client = _make_mock_client(monkeypatch)
    parsed = _RoutingLLMResponse(
        route=PipelineRoute.MULTI_STEP,
        confidence=0.94,
        reason="Multi-doc comparison.",
        needs_clarification=False,
    )
    client.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=None))]
    )

    async def _fake_multi_stream(ms_req):
        yield RouterStreamEvent(
            event="token", route=PipelineRoute.MULTI_STEP, data={"delta": "Compared."}
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.MULTI_STEP,
            data={"route": "multi_step", "model_answer": "Compared.", "latency_ms": 5.0},
        )

    async def _fake_agentic_stream(ag_req):
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.AGENTIC,
            data={"route": "agentic", "model_answer": "HIL resumed.", "latency_ms": 3.0},
        )

    router = QueryRouter(
        client=client,
        multi_step_router=SimpleNamespace(stream=_fake_multi_stream),
        agentic_router=SimpleNamespace(stream=_fake_agentic_stream),
    )

    # 1. Multi-step dispatch
    events_ms = [
        ev
        async for ev in router.stream_route(
            RouterDispatchRequest(
                query="Compare 2022 and 2024 policies",
                user_id=uuid4(),
                thread_id=str(uuid4()),
            )
        )
    ]
    assert [ev.event for ev in events_ms] == ["route_selected", "token", "done"]
    assert events_ms[0].route == PipelineRoute.MULTI_STEP
    assert events_ms[-1].data["model_answer"] == "Compared."

    # 2. Pending HIL bypasses greeting "ok" and dispatches straight to agentic_router
    decision_hil, done_hil = await router.route(
        RouterDispatchRequest(
            query="ok",
            has_pending_hil=True,
        )
    )
    assert decision_hil.route == PipelineRoute.AGENTIC
    assert done_hil["model_answer"] == "HIL resumed."
