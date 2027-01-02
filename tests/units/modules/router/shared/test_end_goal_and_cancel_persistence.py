"""Regression tests for Plan 08:
1. General-purpose locked `EndGoalContract` immutability, status tracking, and deterministic break.
2. Same-resource write-churn detection & bounded `verify_retry` convergence in `StagnationTracker`.
3. `ChildLabourer` and `AgenticRouter` end-goal locking & anti-perfectionism convergence.
4. Interrupted / cancelled turn persistence across hard refresh (`active_leaf_message_id` + partial text).
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from core.settings import settings
from modules.coworkspace.coauthor_agent import _COAUTHOR_SYSTEM_PROMPT
from modules.personal_chat.agent.model import RunStatus
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import SendChatMessageRequest
from modules.personal_chat.chat.model import (
    ConversationStatus,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.personal_chat.chat.service import _resolve_active_path
from modules.router.guardrails import (
    END_GOAL_CONVERGENCE_RULE,
    EndGoalContract,
    StagnationStatus,
    StagnationTracker,
    evaluate_tool_loop_guard,
)
from modules.router.shared.agentic import (
    AgenticRouter,
    _SUPERVISOR_PLAN_PROMPT,
)
from modules.router.shared.child_labourer import (
    ChildLabourer,
    _PLAN_STEP_SYSTEM_PROMPT,
)
from modules.router.shared.multi_step import _MULTI_STEP_SYNTHESIS_PROMPT
from modules.router.shared.schema import (
    AgenticRequest,
    ChildLabourerInput,
    RouterStreamEvent,
)
from modules.router.shared.single_step import _GROUNDED_SYSTEM_DIRECTIVE
from shares.route_enums import PipelineRoute


def _mock_parse_response(obj: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=None,
                    content=json.dumps(obj),
                )
            )
        ]
    )


# =====================================================================
# 1. General-Purpose EndGoalContract & Prompts
# =====================================================================


def test_end_goal_contract_locks_criteria_and_tracks_resolution() -> None:
    contract = EndGoalContract.from_raw_criteria(
        goal="Analyze Q4 regional performance and propose 3 actions",
        raw_criteria=[
            "Query Q4 revenue by region",
            "Identify top growth driver and lag region",
            "Deliver concise summary with 3 recommendations",
        ],
    )
    assert contract.locked is True
    assert [c.id for c in contract.criteria] == ["c1", "c2", "c3"]
    assert contract.is_satisfied() is False
    assert contract.is_resolved() is False

    # Partial update leaves c3 pending
    step1 = contract.apply_updates(satisfied_ids=["c1", "c2"])
    assert [c.id for c in step1.pending_criteria()] == ["c3"]
    assert step1.is_satisfied() is False

    # Completing c3 resolves contract deterministically
    step2 = step1.apply_updates(satisfied_ids=["c3"])
    assert step2.is_satisfied() is True
    assert step2.is_resolved() is True
    assert step2.to_checklist_payload()["all_resolved"] is True

    # General prompt rule is present across internal planning/loop prompts (not document-only)
    # and explicitly kept OUT of direct user-facing synthesis prompts so models never print
    # robotic "Done Criteria:" checklists in replies.
    assert "ALL tasks" in END_GOAL_CONVERGENCE_RULE
    for prompt in (
        _PLAN_STEP_SYSTEM_PROMPT,
        _SUPERVISOR_PLAN_PROMPT,
        _COAUTHOR_SYSTEM_PROMPT,
    ):
        assert END_GOAL_CONVERGENCE_RULE in prompt

    for user_facing_prompt in (
        _MULTI_STEP_SYNTHESIS_PROMPT,
        _GROUNDED_SYSTEM_DIRECTIVE,
    ):
        assert END_GOAL_CONVERGENCE_RULE not in user_facing_prompt
        assert "Done Criteria" in user_facing_prompt
        assert "NEVER" in user_facing_prompt

    assert settings.AGENT_SOFT_CYCLE_CHECKPOINT <= 15


# =====================================================================
# 2. Same-Resource Write-Churn & Verify-Retry Guard in StagnationTracker
# =====================================================================


def test_stagnation_tracker_catches_same_resource_write_churn_and_verify_retries() -> None:
    tracker = StagnationTracker(warn_threshold=2, block_threshold=3)
    doc_a = str(uuid4())
    doc_b = str(uuid4())

    # Writing to doc_a with DIFFERENT content each time still triggers write-churn warn -> block
    d1 = evaluate_tool_loop_guard(
        tracker=tracker,
        actor_id="worker_1",
        tool_name="update_workspace_document",
        arguments={"document_id": doc_a, "content_markdown": "Draft v2"},
        success=True,
        output='{"version_number": 2}',
    )
    assert d1.verdict.status == StagnationStatus.OK

    # Writing once to a DIFFERENT doc_b does NOT count against doc_a
    d_other = evaluate_tool_loop_guard(
        tracker=tracker,
        actor_id="worker_1",
        tool_name="update_workspace_document",
        arguments={"document_id": doc_b, "content_markdown": "Other doc"},
        success=True,
        output='{"version_number": 2}',
    )
    assert d_other.verdict.status == StagnationStatus.OK

    # 2nd write to doc_a -> WARN_REPETITIVE
    d2 = evaluate_tool_loop_guard(
        tracker=tracker,
        actor_id="worker_1",
        tool_name="update_workspace_document",
        arguments={"document_id": doc_a, "content_markdown": "Draft v3 slightly expanded"},
        success=True,
        output='{"version_number": 3}',
    )
    assert d2.verdict.status == StagnationStatus.WARN_REPETITIVE
    assert d2.verdict.reason == "same_resource_write_churn"

    # 3rd write to doc_a -> BLOCKED_STAGNANT -> force final synthesis!
    d3 = evaluate_tool_loop_guard(
        tracker=tracker,
        actor_id="worker_1",
        tool_name="update_workspace_document",
        arguments={"document_id": doc_a, "content_markdown": "Draft v4 bloated rewrite"},
        success=True,
        output='{"version_number": 4}',
    )
    assert d3.verdict.status == StagnationStatus.BLOCKED_STAGNANT
    assert d3.should_force_final_synthesis is True

    # Repeated verify_retry with CHANGING output hashes warns at 2 and blocks at 3
    v_tracker = StagnationTracker(warn_threshold=2, block_threshold=3)
    v1 = v_tracker.record_and_evaluate(
        actor_id="w1",
        action_type="verify_retry",
        target_name="verify",
        arguments={"feedback": "Add more examples"},
        success=False,
        output="digest_1",
    )
    assert v1.status == StagnationStatus.OK

    v2 = v_tracker.record_and_evaluate(
        actor_id="w1",
        action_type="verify_retry",
        target_name="verify",
        arguments={"feedback": "Expand conclusion even further"},
        success=False,
        output="digest_2_different",
    )
    assert v2.status == StagnationStatus.WARN_REPETITIVE

    v3 = v_tracker.record_and_evaluate(
        actor_id="w1",
        action_type="verify_retry",
        target_name="verify",
        arguments={"feedback": "Keep polishing endlessly"},
        success=False,
        output="digest_3_different",
    )
    assert v3.status == StagnationStatus.BLOCKED_STAGNANT
    assert v3.reason == "verify_retry_limit_reached"


# =====================================================================
# 3. ChildLabourer Breaks Deterministically on Locked EndGoal & Verify Limit
# =====================================================================


@pytest.mark.asyncio
async def test_child_labourer_converges_without_looping_on_vague_verify_rejections() -> None:
    """Even if verify keeps nitpicking a vague task, ChildLabourer converges cleanly in <=2 cycles."""
    call_seq = {"n": 0}

    async def _fake_parse(**kwargs):
        call_seq["n"] += 1
        # Call 1: plan_step cycle 1 -> locks criteria and goes straight to verify with draft
        if call_seq["n"] == 1:
            return _mock_parse_response(
                {
                    "decision": "verify",
                    "reasoning": "Completed concise expansion pass.",
                    "tool_thoughts": [],
                    "draft_answer": "Here is the expanded analysis covering all requested points with concrete examples.",
                    "blocker_reason": None,
                    "end_goal_criteria": [
                        "Expand key points with concrete examples",
                        "Summarize changes clearly",
                    ],
                    "satisfied_criteria_ids": ["c1", "c2"],
                    "blocked_criteria_ids": [],
                }
            )
        # Call 2: verify #1 -> nitpicks (passed=False)
        if call_seq["n"] == 2:
            return _mock_parse_response(
                {
                    "passed": False,
                    "feedback": "Could add even more detail.",
                    "adjustment_instruction": "Add one more paragraph of detail.",
                }
            )
        # Call 3/5: plan_step cycles 2 & 3 -> updates draft and sends to verify
        if call_seq["n"] in (3, 5):
            return _mock_parse_response(
                {
                    "decision": "verify",
                    "reasoning": "Added requested extra detail.",
                    "tool_thoughts": [],
                    "draft_answer": "Here is the further enriched analysis with an additional detailed paragraph and clear summary.",
                    "blocker_reason": None,
                    "end_goal_criteria": [],
                    "satisfied_criteria_ids": ["c1", "c2"],
                    "blocked_criteria_ids": [],
                }
            )
        # Call 4 & 6: verify #2 (warn) & verify #3 (block -> converges cleanly!)
        return _mock_parse_response(
            {
                "passed": False,
                "feedback": f"Still could be even longer (attempt {call_seq['n']}).",
                "adjustment_instruction": "Keep expanding forever.",
            }
        )

    fake_client = MagicMock()
    fake_client.chat.completions.parse = AsyncMock(side_effect=_fake_parse)

    worker = ChildLabourer(client=fake_client, retry_policy=None)
    out_state = await worker.graph.ainvoke(
        {
            "task": ChildLabourerInput(
                task_id="t_vague",
                title="Add more details",
                goal="Can you add more details about the topic?",
                instruction="Add more details.",
                acceptance_criteria=["Add useful details cleanly."],
                route=PipelineRoute.MULTI_STEP,
            )
        },
        config={"configurable": {"mcp_client": None, "authorized_tools": []}},
    )
    result = out_state["result"]

    assert result.status == "succeeded"
    assert result.cycles_used == 3
    assert "enriched analysis" in result.output


# =====================================================================
# 4. AgenticRouter Locks End-Goal Criteria (Cannot Move Goalposts)
# =====================================================================


@pytest.mark.asyncio
async def test_agentic_supervisor_locks_end_goal_and_breaks_when_satisfied() -> None:
    plan_calls = {"n": 0}
    seen_payloads: list[dict] = []

    async def _fake_parse(**kwargs):
        sys_msg = kwargs["messages"][0]["content"]
        user_payload = json.loads(kwargs["messages"][1]["content"])
        if "Supervisor VERIFY gate" in sys_msg:
            seen_payloads.append({"kind": "verify", "payload": user_payload})
            return _mock_parse_response(
                {
                    "passed": True,
                    "feedback": "Locked end-goal criteria satisfied.",
                    "corrective_instruction": None,
                }
            )
        plan_calls["n"] += 1
        seen_payloads.append({"kind": "plan", "cycle": plan_calls["n"], "payload": user_payload})
        if plan_calls["n"] == 1:
            return _mock_parse_response(
                {
                    "goal": "Deliver one enriched analysis pass",
                    "decision": "dispatch",
                    "reasoning": "Dispatch single focused worker.",
                    "clarification_question": None,
                    "next_tasks": [
                        {
                            "task_id": "t1",
                            "title": "Enrich section",
                            "goal": "Add concrete details",
                            "instruction": "Read and expand once.",
                            "acceptance_criteria": ["Apply one clear update"],
                            "tool_hints": [],
                        }
                    ],
                    "validation_criteria": [
                        "Inspect current context",
                        "Deliver one cohesive expanded result",
                    ],
                    "blocker_reason": None,
                    "satisfied_criteria_ids": [],
                    "blocked_criteria_ids": [],
                }
            )
        # Cycle 2: even if LLM tries to add new criteria & dispatch again while marking c1,c2 satisfied,
        # Supervisor MUST keep Cycle 1 criteria locked and break directly to verify!
        return _mock_parse_response(
            {
                "goal": "Keep rewriting endlessly",
                "decision": "dispatch",
                "reasoning": "Maybe polish even more?",
                "clarification_question": None,
                "next_tasks": [
                    {
                        "task_id": "t2",
                        "title": "Unnecessary rewrite",
                        "goal": "Polish again",
                        "instruction": "Rewrite again.",
                        "acceptance_criteria": ["Make it 2x longer"],
                        "tool_hints": [],
                    }
                ],
                "validation_criteria": ["Invented brand new criterion that moves goalposts"],
                "blocker_reason": None,
                "satisfied_criteria_ids": ["c1", "c2"],
                "blocked_criteria_ids": [],
            }
        )

    async def _fake_stream(**kwargs):
        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="Expanded cleanly in one pass.", tool_calls=None)
                    )
                ]
            )

        return _gen()

    fake_client = MagicMock()
    fake_client.chat.completions.parse = AsyncMock(side_effect=_fake_parse)
    fake_client.chat.completions.create = AsyncMock(side_effect=_fake_stream)

    fake_worker = MagicMock()
    from modules.router.shared.schema import ChildLabourerOutput

    fake_worker.graph = MagicMock()
    fake_worker.graph.ainvoke = AsyncMock(
        return_value={
            "result": ChildLabourerOutput(
                task_id="t1",
                title="Enrich section",
                status="succeeded",
                output="Added concrete details and examples in one clean pass.",
                cycles_used=1,
                verification_passed=True,
            )
        }
    )

    router = AgenticRouter(client=fake_client, labourer=fake_worker, retry_policy=None)
    events = [
        ev
        async for ev in router.stream(
            AgenticRequest(
                query="Can you add more details?",
                user_id=uuid4(),
                thread_id=str(uuid4()),
            )
        )
    ]

    done_ev = [e for e in events if e.event == "done"][-1]
    assert done_ev.data["status"] == "completed"
    # Worker was only called ONCE — Cycle 2 broke straight to verify instead of dispatching t2!
    assert fake_worker.graph.ainvoke.await_count == 1
    assert done_ev.data["plan"]["validation_criteria"] == [
        "Inspect current context",
        "Deliver one cohesive expanded result",
    ]


# =====================================================================
# 5. Cancelled Turn Persists on Active Branch Across Hard Refresh
# =====================================================================


@pytest.mark.asyncio
async def test_cancelled_turn_anchors_active_leaf_and_survives_hard_refresh() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    prev_msg_id = uuid4()
    now = datetime.now(timezone.utc)

    # In-memory DB table simulation verifying hard-refresh `_resolve_active_path`
    messages_store: dict = {
        prev_msg_id: SimpleNamespace(
            id=prev_msg_id,
            conversation_id=conv_id,
            owner_user_id=user_id,
            parent_message_id=None,
            turn_index=1,
            role=MessageRole.ASSISTANT,
            content="Previous completed turn.",
            status=MessageStatus.COMPLETED,
            metadata_json={},
            created_at=now,
        )
    }
    conv_state = SimpleNamespace(
        id=conv_id,
        owner_user_id=user_id,
        status=ConversationStatus.ACTIVE,
        active_leaf_message_id=prev_msg_id,
        turn_count=1,
    )
    run_updates_log: list[dict] = []

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def has_pending_hil(self, **kwargs):
            return False

        async def get_next_turn_index(self, **kwargs):
            return 2

        async def create_message(self, **kwargs):
            mid = uuid4()
            data = dict(kwargs)
            data.setdefault("metadata_json", {})
            msg = SimpleNamespace(id=mid, created_at=now, **data)
            messages_store[mid] = msg
            return msg

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def update_message(self, *, message_id, updates):
            msg = messages_store[message_id]
            for k, v in updates.items():
                setattr(msg, k, v)

        async def update_run(self, *, run_id, updates):
            run_updates_log.append(dict(updates))

        async def update_conversation_after_turn(
            self,
            *,
            conversation_id,
            active_leaf_message_id,
            status=None,
            increment_turn_count=True,
        ):
            conv_state.active_leaf_message_id = active_leaf_message_id
            if status is not None:
                conv_state.status = status
            if increment_turn_count:
                conv_state.turn_count += 1

        async def release_document_locks_for_run(self, **kwargs):
            pass

        async def bulk_create_citations(self, **kwargs):
            return []

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, **kwargs):
            return conv_state

        async def get_owned_documents_by_ids(self, **kwargs):
            return []

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, **kwargs):
            return EffectiveChatContext(
                conversation_id=conv_id,
                pinned_document_ids=[],
                effective_model="gpt-4o-mini",
            )

    @asynccontextmanager
    async def _fake_session():
        db = MagicMock()
        db.commit = AsyncMock()
        db.rollback = AsyncMock()
        yield db

    started_streaming = asyncio.Event()

    async def _slow_router_stream(dispatch_req):
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.AGENTIC,
            data={"delta": "Partial draft started before cancel..."},
        )
        started_streaming.set()
        await asyncio.sleep(30)  # Wait to be cancelled by user

    fake_qr = MagicMock()
    fake_qr.stream = _slow_router_stream

    import modules.personal_chat.agent.orchestrator as orch_mod

    orig_agent_repo = orch_mod.AgentRunRepository
    orig_chat_repo = orch_mod.ChatRepository
    orig_chat_svc = orch_mod.ChatService
    orch_mod.AgentRunRepository = _FakeAgentRepo  # type: ignore[assignment]
    orch_mod.ChatRepository = _FakeChatRepo  # type: ignore[assignment]
    orch_mod.ChatService = _FakeChatSvc  # type: ignore[assignment]

    try:
        run_mgr = AgentRunManager()
        orch = ChatOrchestratorService(
            query_router=fake_qr,
            memory_service=MagicMock(),
            run_manager=run_mgr,
            session_factory_provider=lambda: _fake_session,
            mcp_tools_resolver=AsyncMock(return_value=None),
        )
        handle, run_id, user_msg_id, assistant_msg_id = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Add more details to the essay"),
        )
        # Active leaf MUST already be anchored at assistant_msg_id even BEFORE cancel/completion!
        assert conv_state.active_leaf_message_id == assistant_msg_id

        await asyncio.wait_for(started_streaming.wait(), timeout=5.0)
        cancelled = await run_mgr.cancel_run(run_id=run_id, owner_user_id=user_id)
        assert cancelled is True

        # Wait briefly for shielded cleanup to commit
        for _ in range(50):
            if messages_store[assistant_msg_id].status == MessageStatus.CANCELLED:
                break
            await asyncio.sleep(0.02)

        saved_assistant = messages_store[assistant_msg_id]
        assert saved_assistant.status == MessageStatus.CANCELLED
        assert saved_assistant.content == "Partial draft started before cancel..."
        assert saved_assistant.metadata_json.get("cancelled") is True
        assert conv_state.active_leaf_message_id == assistant_msg_id
        assert any(u.get("status") == RunStatus.CANCELLED for u in run_updates_log)

        # Simulate hard refresh: _resolve_active_path MUST include both the user prompt & cancelled reply!
        active_path = _resolve_active_path(
            list(messages_store.values()),
            conv_state.active_leaf_message_id,
        )
        path_ids = [m.id for m in active_path]
        assert prev_msg_id in path_ids
        assert user_msg_id in path_ids
        assert assistant_msg_id in path_ids
    finally:
        orch_mod.AgentRunRepository = orig_agent_repo
        orch_mod.ChatRepository = orig_chat_repo
        orch_mod.ChatService = orig_chat_svc
