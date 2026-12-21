"""Offline unit tests for Detached Chat Orchestration, SSE Re-Attach, Keyset Cursors & Cancel."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi import FastAPI
import pytest

from exceptions.app_exception import BadRequestException
from modules.personal_chat.agent.model import AgentRun, RunStatus
from modules.personal_chat.agent.orchestrator import (
    ChatOrchestratorService,
    estimate_cost_usd,
    sanitize_step_payload,
)
from modules.personal_chat.agent.router import router as personal_chat_agent_router
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import (
    ResumeRunRequest,
    SendChatMessageRequest,
)
from modules.personal_chat.chat.model import (
    Conversation,
    ConversationStatus,
    Message,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.router.personal_chat.schema import RouterStreamEvent
from shares.route_enums import PipelineRoute
from utils.pagination import decode_keyset_cursor, encode_keyset_cursor


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_fake_session_factory():
    """Return a session factory counter verifying short-lived isolated transactions."""
    opened_count = {"count": 0, "closed": 0}

    @asynccontextmanager
    async def _cm():
        opened_count["count"] += 1
        db = MagicMock()
        db.commit = AsyncMock()
        db.rollback = AsyncMock()
        try:
            yield db
        finally:
            opened_count["closed"] += 1

    return _cm, opened_count


# =====================================================================
# 1. OpenAPI Routes, BaseSchema camelCase & Composite B-Tree Indexes
# =====================================================================


def test_agent_orchestration_openapi_and_composite_btree_indexes() -> None:
    app = FastAPI()
    app.include_router(personal_chat_agent_router)

    schema = app.openapi()
    paths = set(schema["paths"].keys())
    expected = {
        "/api/private/chat/conversations/{conversation_id}/messages",
        "/api/private/chat/conversations/{conversation_id}/messages/{message_id}/regenerate",
        "/api/private/chat/conversations/{conversation_id}/runs",
        "/api/private/chat/runs/{run_id}/steps",
        "/api/private/chat/runs/{run_id}/stream",
        "/api/private/chat/runs/{run_id}/resume",
        "/api/private/chat/runs/{run_id}/cancel",
    }
    assert expected.issubset(paths)

    run_props = set(schema["components"]["schemas"]["AgentRunResponse"]["properties"].keys())
    assert {
        "estimatedCostUsd",
        "promptTokens",
        "completionTokens",
        "latencyMs",
        "resumable",
        "pauseReason",
    }.issubset(run_props)

    # Verify composite B-tree keyset indexes exist on ORM metadata
    conv_indexes = {idx.name for idx in Conversation.__table__.indexes}
    msg_indexes = {idx.name for idx in Message.__table__.indexes}
    run_indexes = {idx.name for idx in AgentRun.__table__.indexes}
    assert "ix_chat_conv_owner_activity_id_desc" in conv_indexes
    assert "ix_chat_msg_conv_created_id_desc" in msg_indexes
    assert "ix_agent_runs_conv_created_id_desc" in run_indexes


# =====================================================================
# 2. Keyset Cursor Codec, Decimal Cost Precision & Step Sanitization
# =====================================================================


def test_keyset_cursor_roundtrip_cost_precision_and_sanitization() -> None:
    ts = datetime(2026, 12, 16, 8, 30, 0, tzinfo=timezone.utc)
    rec_id = uuid4()
    token = encode_keyset_cursor(ts, rec_id)
    decoded_ts, decoded_id = decode_keyset_cursor(token)
    assert decoded_ts == ts
    assert decoded_id == rec_id

    with pytest.raises(BadRequestException) as bad_cur:
        decode_keyset_cursor("not-a-valid-cursor!!!")
    assert bad_cur.value.error_code == "INVALID_PAGINATION_CURSOR"

    # Decimal cost precision (6 decimal places, never float)
    cost = estimate_cost_usd(prompt_tokens=1000, completion_tokens=500)
    assert isinstance(cost, Decimal)
    assert cost == Decimal("0.000450")

    # Secret stripping & string truncation
    sanitized = sanitize_step_payload(
        {
            "api_key": "sk-secret",
            "bearer_token": "tok-123",
            "nested": {"oauth_tokens": {"access": "x"}, "note": "A" * 50},
        },
        max_str_len=20,
    )
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["bearer_token"] == "[REDACTED]"
    assert sanitized["nested"]["oauth_tokens"] == "[REDACTED]"
    assert sanitized["nested"]["note"].endswith("...[truncated]")


# =====================================================================
# 3. Detached Background Worker Survives SSE Disconnect + Re-Attach Works!
# =====================================================================


@pytest.mark.asyncio
async def test_detached_worker_continues_after_client_disconnect_and_supports_reattach() -> (
    None
):
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()
    cit_doc_id = uuid4()

    session_factory, counts = _make_fake_session_factory()
    run_manager = AgentRunManager()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()

    continue_gate = asyncio.Event()

    async def _fake_router_stream(_req):
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.SINGLE_STEP,
            data={"route": "single_step", "reason": "policy question"},
        )
        # Pause so the first SSE client disconnects mid-flight!
        await continue_gate.wait()
        yield RouterStreamEvent(
            event="step_completed",
            route=PipelineRoute.SINGLE_STEP,
            data={"step": "retrieval", "chunk_count": 1, "latency_ms": 12.5},
        )
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.SINGLE_STEP,
            data={"delta": "Remote work is "},
        )
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.SINGLE_STEP,
            data={"delta": "3 days/week [1]."},
        )
        yield RouterStreamEvent(
            event="citations",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "citations": [
                    {
                        "chunk_id": uuid4(),
                        "document_id": cit_doc_id,
                        "chunk_type": "text",
                        "score": 0.91,
                        "path": "HR Policy",
                    }
                ]
            },
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "model_answer": "Remote work is 3 days/week [1].",
                "model_name": "gpt-4o-mini",
            },
        )

    fake_router = SimpleNamespace(stream=_fake_router_stream)

    # Track repository calls across short-lived DB sessions
    persisted_steps: list[dict] = []
    persisted_citations: list[dict] = []
    final_msg_updates: list[dict] = []
    final_run_updates: list[dict] = []

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, *, owner_user_id, conversation_id):
            return SimpleNamespace(
                id=conv_id,
                owner_user_id=user_id,
                status=ConversationStatus.ACTIVE,
                active_leaf_message_id=None,
            )

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, *, owner_user_id, conversation_id):
            return EffectiveChatContext(
                conversation_id=conv_id,
                custom_instructions="Be concise.",
                pinned_document_ids=[cit_doc_id],
                effective_model="gpt-4o-mini",
            )

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def has_pending_hil(self, **kwargs):
            return False

        async def get_next_turn_index(self, **kwargs):
            return 1

        async def create_message(self, **kwargs):
            mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
            return SimpleNamespace(id=mid, **kwargs)

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=run_id, **kwargs)

        async def create_step(self, **kwargs):
            persisted_steps.append(kwargs)
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def update_message(self, *, message_id, updates):
            final_msg_updates.append({"message_id": message_id, **updates})

        async def bulk_create_citations(self, *, message_id, citations):
            persisted_citations.extend(citations)
            return [
                SimpleNamespace(
                    id=uuid4(),
                    citation_index=1,
                    citation_type="text_chunk",
                    document_id=cit_doc_id,
                    chunk_asset_id=None,
                    tabular_table_id=None,
                    qdrant_chunk_id=None,
                    page_number=None,
                    relevance_score=Decimal("0.9100"),
                    excerpt="HR Policy",
                )
            ]

        async def update_run(self, *, run_id, updates):
            final_run_updates.append(updates)

        async def update_conversation_after_turn(self, **kwargs):
            pass

        async def release_document_locks_for_run(self, **kwargs):
            pass

        async def get_run_by_id(self, *, owner_user_id, run_id):
            return SimpleNamespace(
                id=run_id,
                conversation_id=conv_id,
                owner_user_id=user_id,
                trigger_message_id=user_msg_id,
                response_message_id=assistant_msg_id,
                route=PipelineRoute.SINGLE_STEP,
                status=RunStatus.COMPLETED,
                router_reason="policy question",
                plan_json=None,
                model_name="gpt-4o-mini",
                prompt_tokens=6,
                completion_tokens=9,
                estimated_cost_usd=Decimal("0.000006"),
                latency_ms=42,
                error_message=None,
                started_at=_now(),
                completed_at=_now(),
                created_at=_now(),
            )

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=fake_router,
            memory_service=memory_svc,
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
        )

        handle, returned_run_id, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="What is our remote work policy?", stream=True),
        )
        assert returned_run_id == run_id

        # Client #1 reads first event (run_started; route_selected is suppressed from client SSE) then DISCONNECTS!
        seen_by_client_1: list[tuple[int, str]] = []
        sub = handle.subscribe(after_seq=0)
        async for ev in sub:
            seen_by_client_1.append((ev.seq, ev.event))
            if len(seen_by_client_1) == 1:
                await sub.aclose()  # Simulate HTTP client closing tab / switching chats!
                break

        assert [name for _, name in seen_by_client_1] == ["run_started"]

        # Unblock background worker — it MUST continue uninterrupted and finish!
        continue_gate.set()
        final_resp = await run_manager.await_completion(
            run_id=run_id,
            owner_user_id=user_id,
        )
        assert final_resp is not None
        assert final_resp.answer == "Remote work is 3 days/week [1]."
        assert len(persisted_steps) == 1
        assert len(persisted_citations) == 1
        assert final_msg_updates[-1]["status"] == MessageStatus.COMPLETED
        assert final_run_updates[-1]["status"] == RunStatus.COMPLETED
        assert final_run_updates[-1]["route"] == PipelineRoute.SINGLE_STEP
        assert isinstance(final_run_updates[-1]["estimated_cost_usd"], Decimal)

        # Verify every opened DB session was cleanly closed (never held open across stream)
        assert counts["count"] == counts["closed"]
        assert counts["count"] >= 3  # pre-run + step + finalization

        # Let background memory write task execute
        await asyncio.sleep(0.05)
        memory_svc.record_turn.assert_awaited_once()

        # Client #2 RE-ATTACHES with after_seq=1 and gets ONLY the missed events (never route_selected)!
        reattached_events = [
            frame
            async for frame in orch.stream_run_sse(
                owner_user_id=user_id,
                run_id=run_id,
                after_seq=1,
            )
        ]
        reattached_payloads = [
            json.loads(line[6:])
            for frame in reattached_events
            for line in frame.splitlines()
            if line.startswith("data: ")
        ]
        reattached_names = [payload["event"] for payload in reattached_payloads]
        assert reattached_names == [
            "step_completed",
            "token",
            "token",
            "citations",
            "done",
        ]
        assert all("route" not in payload for payload in reattached_payloads)


# =====================================================================
# 4. Explicit Cancel Releases Document Locks & Marks Run Cancelled
# =====================================================================


@pytest.mark.asyncio
async def test_explicit_cancel_stops_worker_and_releases_locks() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()

    session_factory, _ = _make_fake_session_factory()
    run_manager = AgentRunManager()
    released_locks: list[UUID] = []
    run_status_updates: list[RunStatus] = []

    async def _slow_router_stream(_req):
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.AGENTIC,
            data={"route": "agentic"},
        )
        await asyncio.sleep(30)  # Long-running agent thought

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, **kwargs):
            return SimpleNamespace(
                id=conv_id,
                owner_user_id=user_id,
                status=ConversationStatus.ACTIVE,
                active_leaf_message_id=None,
            )

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, **kwargs):
            return EffectiveChatContext(
                conversation_id=conv_id,
                effective_model="gpt-4o-mini",
            )

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def has_pending_hil(self, **kwargs):
            return False

        async def get_next_turn_index(self, **kwargs):
            return 1

        async def create_message(self, **kwargs):
            mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
            return SimpleNamespace(id=mid, **kwargs)

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=run_id, **kwargs)

        async def get_run_by_id(self, **kwargs):
            return SimpleNamespace(id=run_id, status=RunStatus.RUNNING)

        async def update_message(self, **kwargs):
            pass

        async def update_run(self, *, run_id, updates):
            if "status" in updates:
                run_status_updates.append(updates["status"])

        async def release_document_locks_for_run(self, *, run_id):
            released_locks.append(run_id)

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_slow_router_stream),
            memory_service=MagicMock(),
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=AsyncMock(return_value=None),
        )
        await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Run deep workflow", stream=True),
        )
        await asyncio.sleep(0.02)

        cancel_res = await orch.cancel_run(owner_user_id=user_id, run_id=run_id)
        assert cancel_res.cancelled is True
        assert cancel_res.status == RunStatus.CANCELLED
        assert RunStatus.CANCELLED in run_status_updates
        assert run_id in released_locks


# =====================================================================
# 5. Durable Error Checkpoint & Exact-Node Resume (POST /runs/{id}/resume)
# =====================================================================


@pytest.mark.asyncio
async def test_error_mid_run_saves_resumable_checkpoint_and_resume_run_continues_cleanly() -> (
    None
):
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()

    session_factory, _ = _make_fake_session_factory()
    run_manager = AgentRunManager()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()
    mcp_resolver = AsyncMock(return_value=None)

    run_state: dict = {
        "id": run_id,
        "conversation_id": conv_id,
        "owner_user_id": user_id,
        "trigger_message_id": user_msg_id,
        "response_message_id": assistant_msg_id,
        "route": PipelineRoute.MULTI_STEP,
        "status": RunStatus.RUNNING,
        "router_reason": "multi_doc_investigation",
        "plan_json": None,
        "checkpoint_state": None,
        "model_name": "gpt-4o-mini",
        "prompt_tokens": 5,
        "completion_tokens": 0,
        "estimated_cost_usd": Decimal("0.000000"),
        "latency_ms": None,
        "error_message": None,
        "started_at": _now(),
        "completed_at": None,
        "created_at": _now(),
    }
    released_locks: list[UUID] = []
    resume_calls: list[dict] = []

    async def _failing_initial_stream(req):
        assert req.graph_thread_id == str(run_id)
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.MULTI_STEP,
            data={"route": "multi_step", "reason": "multi_doc_investigation"},
        )
        yield RouterStreamEvent(
            event="step_completed",
            route=PipelineRoute.MULTI_STEP,
            data={"step": "retrieval", "chunk_count": 2, "latency_ms": 10.0},
        )
        raise ConnectionError("External MCP outage")

    async def _resumed_stream(*, route, request):
        resume_calls.append({"route": route, "request": request})
        yield RouterStreamEvent(
            event="route_selected",
            route=route,
            data={"route": route.value, "reason": "checkpoint_resume"},
        )
        yield RouterStreamEvent(
            event="token",
            route=route,
            data={"delta": "Resumed and completed cleanly."},
        )
        yield RouterStreamEvent(
            event="done",
            route=route,
            data={
                "model_answer": "Resumed and completed cleanly.",
                "model_name": "gpt-4o-mini",
            },
        )

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, **kwargs):
            return SimpleNamespace(
                id=conv_id,
                owner_user_id=user_id,
                status=ConversationStatus.ACTIVE,
                active_leaf_message_id=None,
            )

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, **kwargs):
            return EffectiveChatContext(
                conversation_id=conv_id,
                effective_model="gpt-4o-mini",
            )

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def has_pending_hil(self, **kwargs):
            return False

        async def get_next_turn_index(self, **kwargs):
            return 1

        async def create_message(self, **kwargs):
            mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
            return SimpleNamespace(id=mid, **kwargs)

        async def get_message_by_id(self, **kwargs):
            return SimpleNamespace(
                id=user_msg_id,
                content="Compare Q3 and Q4",
                turn_index=1,
                token_count=5,
            )

        async def create_run(self, **kwargs):
            return SimpleNamespace(**run_state)

        async def get_run_by_id(self, **kwargs):
            return SimpleNamespace(**run_state)

        async def create_step(self, **kwargs):
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def update_message(self, **kwargs):
            pass

        async def update_run(self, *, run_id, updates):
            run_state.update(updates)

        async def update_conversation_after_turn(self, **kwargs):
            pass

        async def release_document_locks_for_run(self, *, run_id):
            released_locks.append(run_id)

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(
                stream=_failing_initial_stream,
                stream_resume=_resumed_stream,
            ),
            memory_service=memory_svc,
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=mcp_resolver,
        )

        # 1. Initial run fails mid-flight -> saves resumable checkpoint metadata & releases locks
        handle1, _, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Compare Q3 and Q4", stream=True),
        )
        res1 = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)
        assert res1 is None
        assert run_state["status"] == RunStatus.FAILED
        assert run_state["checkpoint_state"] is not None
        assert run_state["checkpoint_state"]["resumable"] is True
        assert run_state["checkpoint_state"]["langgraph_thread_id"] == str(run_id)
        assert run_state["checkpoint_state"]["pause_reason"] == "error"
        assert run_id in released_locks
        assert mcp_resolver.await_count == 1
        memory_svc.record_turn.assert_not_awaited()

        # Verify error SSE event flagged resumable=True
        replayed = [ev async for ev in handle1.subscribe(after_seq=0)]
        err_events = [ev for ev in replayed if ev.event == "error"]
        assert len(err_events) == 1
        assert err_events[0].data["resumable"] is True

        # 2. Outage resolved -> resume run from exact checkpoint!
        await orch.start_resume_run(
            owner_user_id=user_id,
            run_id=run_id,
            payload=ResumeRunRequest(stream=True),
        )
        res2 = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)
        assert res2 is not None
        assert res2.answer == "Resumed and completed cleanly."
        assert run_state["status"] == RunStatus.COMPLETED
        # Live RBAC tools were re-resolved on resume!
        assert mcp_resolver.await_count == 2
        assert len(resume_calls) == 1
        assert resume_calls[0]["route"] == PipelineRoute.MULTI_STEP
        assert resume_calls[0]["request"].graph_thread_id == str(run_id)
        assert resume_calls[0]["request"].resume_from_checkpoint is True

        await asyncio.sleep(0.05)
        memory_svc.record_turn.assert_awaited_once()
