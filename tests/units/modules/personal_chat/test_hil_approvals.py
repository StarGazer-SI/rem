import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi import FastAPI
import pytest

from exceptions.app_exception import ConflictException, ForbiddenException
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.personal_chat.agent.hil_service import (
    HILApprovalService,
    parse_natural_language_hil_decision,
)
from modules.personal_chat.agent.model import HILStatus, RunStatus, StepStatus
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.router import router as personal_chat_agent_router
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import (
    DecideHILRequest,
    SendChatMessageRequest,
)
from modules.personal_chat.chat.model import (
    ConversationStatus,
    MessageRole,
)
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.router.shared.schema import RouterStreamEvent
from shares.route_enums import PipelineRoute


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_fake_session_factory():
    @asynccontextmanager
    async def _cm():
        db = MagicMock()
        db.commit = AsyncMock()
        db.rollback = AsyncMock()
        db.flush = AsyncMock()
        yield db

    return lambda: _cm()


def test_hil_routes_openapi_and_natural_language_parser() -> None:
    app = FastAPI()
    app.include_router(personal_chat_agent_router)
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    assert {
        "/api/private/chat/hil/pending",
        "/api/private/chat/hil/{approval_id}",
        "/api/private/chat/hil/{approval_id}/decide",
    }.issubset(paths)

    hil_props = set(
        schema["components"]["schemas"]["HILApprovalResponse"]["properties"].keys()
    )
    assert {
        "runId",
        "stepId",
        "conversationId",
        "actionSummary",
        "proposedPayload",
        "userFeedback",
        "expiresAt",
        "decidedAt",
    }.issubset(hil_props)

    # Natural language parser handles approvals, rejections & leaves normal questions alone
    assert parse_natural_language_hil_decision("I approved. Proceed.") == "approved"
    assert parse_natural_language_hil_decision("ok") == "approved"
    assert parse_natural_language_hil_decision("Yes, go ahead!") == "approved"
    assert parse_natural_language_hil_decision("reject") == "rejected"
    assert parse_natural_language_hil_decision("No, cancel please") == "rejected"
    assert parse_natural_language_hil_decision("What is our travel budget?") is None


@pytest.mark.asyncio
async def test_hil_pause_persists_approval_then_approve_resumes_and_blocks_double_click() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()
    approval_id = uuid4()

    session_factory = _make_fake_session_factory()
    run_manager = AgentRunManager()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()

    # Live RBAC resolver returns `send_email` as authorized
    live_tools = SimpleNamespace(
        tools=[
            ToolCatalogItem(
                tool_id=str(uuid4()),
                tool_name="send_email",
                description="Send email",
                input_schema={"type": "object", "properties": {}},
                requires_approval=True,
            )
        ],
        allowed_tool_names={"send_email"},
        approval_required_tools={"send_email"},
    )
    mcp_resolver = AsyncMock(return_value=live_tools)

    conv_state = {"status": ConversationStatus.ACTIVE}
    run_state: dict = {
        "id": run_id,
        "conversation_id": conv_id,
        "owner_user_id": user_id,
        "trigger_message_id": user_msg_id,
        "response_message_id": assistant_msg_id,
        "route": PipelineRoute.AGENTIC,
        "status": RunStatus.RUNNING,
        "router_reason": "external_email_action",
        "plan_json": None,
        "checkpoint_state": None,
        "model_name": "gpt-4o-mini",
        "prompt_tokens": 8,
        "completion_tokens": 0,
        "estimated_cost_usd": Decimal("0.000000"),
        "latency_ms": None,
        "error_message": None,
        "started_at": _now(),
        "completed_at": None,
        "created_at": _now(),
    }
    approval_store: dict[UUID, SimpleNamespace] = {}
    created_steps: list[dict] = []
    resume_invocations: list[dict] = []

    async def _pausing_stream(_req):
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.AGENTIC,
            data={"route": "agentic", "reason": "external_email_action"},
        )
        yield RouterStreamEvent(
            event="hil_required",
            route=PipelineRoute.AGENTIC,
            data={
                "type": "hil_approval",
                "action_type": "mcp_tool_call",
                "task_id": "t_email",
                "tool_name": "send_email",
                "proposed_payload": {"to": "cfo@corp.local", "api_key": "SUPER_SECRET"},
                "action_summary": "Email Q3 summary to CFO",
            },
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.AGENTIC,
            data={
                "status": "waiting_hil",
                "model_answer": "Approval required before running `send_email`.",
                "model_name": "gpt-4o-mini",
            },
        )

    async def _resumed_stream(*, route, request):
        resume_invocations.append({"route": route, "request": request})
        yield RouterStreamEvent(
            event="token",
            route=route,
            data={"delta": "Email sent to CFO after approval."},
        )
        yield RouterStreamEvent(
            event="done",
            route=route,
            data={
                "status": "completed",
                "model_answer": "Email sent to CFO after approval.",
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
                status=conv_state["status"],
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
            return any(
                a.status == HILStatus.PENDING and a.expires_at > _now()
                for a in approval_store.values()
            )

        async def get_next_turn_index(self, **kwargs):
            return 1

        async def create_message(self, **kwargs):
            mid = user_msg_id if kwargs["role"] == MessageRole.USER else assistant_msg_id
            return SimpleNamespace(id=mid, **kwargs)

        async def get_message_by_id(self, **kwargs):
            return SimpleNamespace(
                id=user_msg_id,
                content="Email Q3 summary to CFO",
                turn_index=1,
                token_count=8,
            )

        async def create_run(self, **kwargs):
            return SimpleNamespace(**run_state)

        async def get_run_by_id(self, **kwargs):
            return SimpleNamespace(**run_state)

        async def create_step(self, **kwargs):
            created_steps.append(kwargs)
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def create_hil_approval(self, **kwargs):
            row = SimpleNamespace(
                id=approval_id,
                status=HILStatus.PENDING,
                user_feedback=None,
                decided_at=None,
                expires_at=_now() + timedelta(hours=1),
                created_at=_now(),
                **kwargs,
            )
            approval_store[approval_id] = row
            return row

        async def claim_pending_hil_approval(
            self, *, owner_user_id, approval_id, target_status, user_feedback=None
        ):
            row = approval_store.get(approval_id)
            if (
                row is None
                or row.owner_user_id != owner_user_id
                or row.status != HILStatus.PENDING
                or row.expires_at <= _now()
            ):
                return None
            row.status = target_status
            row.user_feedback = user_feedback
            row.decided_at = _now()
            return row

        async def get_hil_approval_by_id(self, *, owner_user_id, approval_id):
            row = approval_store.get(approval_id)
            if row is not None and row.owner_user_id == owner_user_id:
                return row
            return None

        async def update_message(self, **kwargs):
            pass

        async def update_run(self, *, run_id, updates):
            run_state.update(updates)

        async def update_conversation_after_turn(self, *, status, **kwargs):
            conv_state["status"] = status

        async def update_conversation_status(self, *, conversation_id, status):
            conv_state["status"] = status

        async def release_document_locks_for_run(self, **kwargs):
            pass

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
        patch("modules.personal_chat.agent.hil_service.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.hil_service.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.hil_service.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(
                stream=_pausing_stream,
                stream_resume=_resumed_stream,
            ),
            memory_service=memory_svc,
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=mcp_resolver,
        )
        hil_svc = HILApprovalService(orchestrator=orch)

        # 1. Start turn -> pauses at HIL gate & persists HILApproval (redacting secrets!)
        await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Email Q3 summary to CFO", stream=True),
        )
        pause_resp = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)
        assert pause_resp is not None
        assert run_state["status"] == RunStatus.WAITING_HIL
        assert conv_state["status"] == ConversationStatus.WAITING_HIL
        assert approval_id in approval_store
        assert approval_store[approval_id].proposed_payload["arguments"]["api_key"] == "[REDACTED]"
        assert any(s["status"] == StepStatus.WAITING_HIL for s in created_steps)
        # Memory MUST NOT be recorded while paused at HIL!
        await asyncio.sleep(0.03)
        memory_svc.record_turn.assert_not_awaited()

        # 2. Approve via HILApprovalService -> claims atomically & resumes LangGraph!
        await hil_svc.decide_and_resume(
            owner_user_id=user_id,
            approval_id=approval_id,
            payload=DecideHILRequest(decision="approved", user_feedback="Looks good"),
        )
        final_resp = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)
        assert final_resp is not None
        assert final_resp.answer == "Email sent to CFO after approval."
        assert run_state["status"] == RunStatus.COMPLETED
        assert conv_state["status"] == ConversationStatus.ACTIVE
        assert len(resume_invocations) == 1
        assert resume_invocations[0]["request"].resume_command == {
            "approved": True,
            "user_feedback": "Looks good",
        }
        await asyncio.sleep(0.05)
        memory_svc.record_turn.assert_awaited_once()

        # 3. Concurrent / duplicate click -> 409 Conflict (NEVER executes twice!)
        with pytest.raises(ConflictException) as exc_info:
            await hil_svc.decide_and_resume(
                owner_user_id=user_id,
                approval_id=approval_id,
                payload=DecideHILRequest(decision="approved"),
            )
        assert exc_info.value.error_code == "HIL_APPROVAL_ALREADY_DECIDED"
        assert len(resume_invocations) == 1


@pytest.mark.asyncio
async def test_hil_reject_expired_revoked_rbac_and_natural_language_chat_resume() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    user_msg_id = uuid4()
    assistant_msg_id = uuid4()
    run_id = uuid4()
    approval_expired_id = uuid4()
    approval_revoked_id = uuid4()
    approval_nl_id = uuid4()

    session_factory = _make_fake_session_factory()
    run_manager = AgentRunManager()
    released_locks: list[UUID] = []
    conv_statuses: list[ConversationStatus] = []
    run_statuses: list[RunStatus] = []
    resumed_payloads: list[dict] = []

    approvals: dict[UUID, SimpleNamespace] = {
        approval_expired_id: SimpleNamespace(
            id=approval_expired_id,
            run_id=run_id,
            step_id=None,
            conversation_id=conv_id,
            owner_user_id=user_id,
            action_type="mcp_tool_call",
            action_summary="Expired email",
            proposed_payload={"tool_name": "send_email", "arguments": {}},
            status=HILStatus.PENDING,
            user_feedback=None,
            decided_at=None,
            expires_at=_now() - timedelta(minutes=5),  # EXPIRED!
            created_at=_now() - timedelta(hours=2),
        ),
        approval_revoked_id: SimpleNamespace(
            id=approval_revoked_id,
            run_id=run_id,
            step_id=None,
            conversation_id=conv_id,
            owner_user_id=user_id,
            action_type="mcp_tool_call",
            action_summary="Send email (permission later revoked)",
            proposed_payload={"tool_name": "send_email", "arguments": {}},
            status=HILStatus.PENDING,
            user_feedback=None,
            decided_at=None,
            expires_at=_now() + timedelta(hours=1),
            created_at=_now(),
        ),
        approval_nl_id: SimpleNamespace(
            id=approval_nl_id,
            run_id=run_id,
            step_id=None,
            conversation_id=conv_id,
            owner_user_id=user_id,
            action_type="mcp_tool_call",
            action_summary="Create ticket",
            proposed_payload={"tool_name": "create_ticket", "arguments": {}},
            status=HILStatus.PENDING,
            user_feedback=None,
            decided_at=None,
            expires_at=_now() + timedelta(hours=1),
            created_at=_now(),
        ),
    }

    # Live RBAC only grants `create_ticket` — `send_email` has been REVOKED!
    mcp_resolver = AsyncMock(
        return_value=SimpleNamespace(
            tools=[
                ToolCatalogItem(
                    tool_id=str(uuid4()),
                    tool_name="create_ticket",
                    description="Create support ticket",
                    input_schema={"type": "object", "properties": {}},
                    requires_approval=True,
                )
            ],
            allowed_tool_names={"create_ticket"},
            approval_required_tools={"create_ticket"},
        )
    )

    async def _resumed_stream(*, route, request):
        resumed_payloads.append(dict(request.resume_command or {}))
        yield RouterStreamEvent(
            event="token",
            route=route,
            data={"delta": "Resumed cleanly."},
        )
        yield RouterStreamEvent(
            event="done",
            route=route,
            data={"status": "completed", "model_answer": "Resumed cleanly.", "model_name": "gpt-4o-mini"},
        )

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, **kwargs):
            return SimpleNamespace(
                id=conv_id,
                owner_user_id=user_id,
                status=ConversationStatus.WAITING_HIL,
                active_leaf_message_id=None,
            )

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, **kwargs):
            return EffectiveChatContext(conversation_id=conv_id, effective_model="gpt-4o-mini")

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def get_hil_approval_by_id(self, *, owner_user_id, approval_id):
            row = approvals.get(approval_id)
            return row if (row and row.owner_user_id == owner_user_id) else None

        async def expire_stale_hil_approvals(self, *, owner_user_id, conversation_id=None):
            expired = []
            for row in approvals.values():
                if (
                    row.owner_user_id == owner_user_id
                    and row.status == HILStatus.PENDING
                    and row.expires_at <= _now()
                ):
                    row.status = HILStatus.EXPIRED
                    row.decided_at = _now()
                    expired.append(row)
            return expired

        async def has_pending_hil(self, **kwargs):
            return any(
                r.status == HILStatus.PENDING and r.expires_at > _now()
                for r in approvals.values()
            )

        async def get_active_pending_hil_for_conversation(self, **kwargs):
            row = approvals.get(approval_nl_id)
            if row and row.status == HILStatus.PENDING and row.expires_at > _now():
                return row
            return None

        async def claim_pending_hil_approval(
            self, *, owner_user_id, approval_id, target_status, user_feedback=None
        ):
            row = approvals.get(approval_id)
            if (
                row is None
                or row.owner_user_id != owner_user_id
                or row.status != HILStatus.PENDING
                or row.expires_at <= _now()
            ):
                return None
            row.status = target_status
            row.user_feedback = user_feedback
            row.decided_at = _now()
            return row

        async def get_run_by_id(self, **kwargs):
            return SimpleNamespace(
                id=run_id,
                conversation_id=conv_id,
                owner_user_id=user_id,
                trigger_message_id=user_msg_id,
                response_message_id=assistant_msg_id,
                route=PipelineRoute.AGENTIC,
                status=RunStatus.WAITING_HIL,
                router_reason="hil",
                plan_json=None,
                checkpoint_state={"langgraph_thread_id": str(run_id), "resumable": True},
                model_name="gpt-4o-mini",
                prompt_tokens=5,
                completion_tokens=0,
                estimated_cost_usd=Decimal("0.000000"),
                latency_ms=10,
                error_message=None,
                started_at=_now(),
                completed_at=None,
                created_at=_now(),
            )

        async def get_message_by_id(self, **kwargs):
            return SimpleNamespace(id=user_msg_id, content="Do action", turn_index=1, token_count=4)

        async def update_run(self, *, run_id, updates):
            if "status" in updates:
                run_statuses.append(updates["status"])

        async def update_message(self, **kwargs):
            pass

        async def update_conversation_status(self, *, conversation_id, status):
            conv_statuses.append(status)

        async def update_conversation_after_turn(self, *, status, **kwargs):
            conv_statuses.append(status)

        async def release_document_locks_for_run(self, *, run_id):
            released_locks.append(run_id)

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
        patch("modules.personal_chat.agent.hil_service.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.hil_service.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.hil_service.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream_resume=_resumed_stream),
            memory_service=MagicMock(record_turn=AsyncMock()),
            run_manager=run_manager,
            session_factory_provider=lambda: session_factory,
            mcp_tools_resolver=mcp_resolver,
        )
        hil_svc = HILApprovalService(orchestrator=orch)

        # 1. Expired approval -> 409 HIL_APPROVAL_EXPIRED, swept to EXPIRED, locks released
        with pytest.raises(ConflictException) as exp_exc:
            await hil_svc.decide_and_resume(
                owner_user_id=user_id,
                approval_id=approval_expired_id,
                payload=DecideHILRequest(decision="approved"),
            )
        assert exp_exc.value.error_code == "HIL_APPROVAL_EXPIRED"
        assert approvals[approval_expired_id].status == HILStatus.EXPIRED
        assert run_id in released_locks

        # 2. Revoked RBAC on resume -> 403 MCP_TOOL_PERMISSION_REVOKED, NEVER calls stream_resume!
        with pytest.raises(ForbiddenException) as rbac_exc:
            await hil_svc.decide_and_resume(
                owner_user_id=user_id,
                approval_id=approval_revoked_id,
                payload=DecideHILRequest(decision="approved"),
            )
        assert rbac_exc.value.error_code == "MCP_TOOL_PERMISSION_REVOKED"
        assert ConversationStatus.ACTIVE in conv_statuses
        assert RunStatus.FAILED in run_statuses
        assert resumed_payloads == []

        # 3. Natural-language chat reply ("No, cancel please") on WAITING_HIL conv ->
        #    bypasses snapshot greetings and cleanly rejects + resumes!
        await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="No, cancel please", stream=True),
        )
        rej_resp = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)
        assert rej_resp is not None
        assert approvals[approval_nl_id].status == HILStatus.REJECTED
        assert resumed_payloads == [{"approved": False, "user_feedback": "No, cancel please"}]
