import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from modules.mcp_server.server import mcp
from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.router.shared.agentic import (
    AgenticRouter,
    _SupervisorPlanWire,
    _SupervisorTaskWire,
    _SupervisorVerifyWire,
)
from modules.router.shared.child_labourer import (
    _PlanStepWire,
    _VerifyWorkWire,
)
from modules.router.shared.schema import (
    AgenticRequest,
    HILResumeDecision,
)
from shares.route_enums import PipelineRoute


def _make_text_stream(*pieces: str):
    async def _gen():
        for piece in pieces:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
            )

    return _gen()


def _make_parsed(wire_obj) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=wire_obj,
                    content=wire_obj.model_dump_json(),
                )
            )
        ]
    )


def _make_tool_call_completion(tool_id: str, name: str, arguments: dict) -> SimpleNamespace:
    tc = SimpleNamespace(
        id=tool_id,
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments),
        ),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]))]
    )


def _offline_tool_retriever() -> AdaptiveToolRetriever:
    store = MagicMock()
    store.search_tools = AsyncMock(side_effect=RuntimeError("offline-test"))
    return AdaptiveToolRetriever(vector_store=store, bypass_threshold=3)


@pytest.mark.asyncio
async def test_agentic_clarification_stops_early_without_running_labourers() -> None:
    client = MagicMock()
    plan_wire = _SupervisorPlanWire(
        goal="Send Q4 report",
        decision="clarify",
        reasoning="Missing recipient addresses.",
        clarification_question="Which email recipients should receive the Q4 report?",
        next_tasks=[],
        validation_criteria=[],
        blocker_reason=None,
    )
    client.chat.completions.parse = AsyncMock(return_value=_make_parsed(plan_wire))
    client.chat.completions.create = AsyncMock()

    router = AgenticRouter(
        client=client,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )
    assert {
        "supervisor_plan",
        "finalize_clarification",
        "run_labourer",
        "supervisor_observe",
        "pause_supervisor_checkpoint",
        "supervisor_verify",
        "synthesize_final",
    }.issubset(set(router.graph.nodes.keys()))

    res = await router.run(
        AgenticRequest(query="Send the Q4 report", user_id=uuid4())
    )

    assert res.route == PipelineRoute.AGENTIC
    assert res.status == "clarification_needed"
    assert "recipients" in res.model_answer
    assert res.task_results == []
    client.chat.completions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_agentic_supervisor_send_parallel_labourers_replan_and_verify() -> None:
    """Supervisor fans out 2 parallel ChildLabourers via Send(), observes, replans on verify failure, and completes."""
    supervisor_client = MagicMock()
    supervisor_client.chat.completions.parse = AsyncMock(
        side_effect=[
            # Supervisor cycle 1 -> dispatch 2 parallel dynamic tasks via Send()
            _make_parsed(
                _SupervisorPlanWire(
                    goal="Research travel rules and draft guide",
                    decision="dispatch",
                    reasoning="Fan out hotel and flight policy checks in parallel.",
                    clarification_question=None,
                    next_tasks=[
                        _SupervisorTaskWire(
                            task_id="t1",
                            title="Check hotel cap",
                            goal="Find hotel nightly cap",
                            instruction="Look up hotel nightly limit.",
                            acceptance_criteria=["Exact USD nightly cap"],
                            tool_hints=["search travel policy"],
                        ),
                        _SupervisorTaskWire(
                            task_id="t2",
                            title="Check flight policy",
                            goal="Find flight booking class rule",
                            instruction="Look up flight class requirement.",
                            acceptance_criteria=["Cabin class rule"],
                            tool_hints=["search travel policy"],
                        ),
                    ],
                    validation_criteria=["Must include hotel cap, flight class, and receipt deadline."],
                    blocker_reason=None,
                )
            ),
            # Supervisor cycle 2 (after observing t1 & t2) -> move to verify
            _make_parsed(
                _SupervisorPlanWire(
                    goal="Research travel rules and draft guide",
                    decision="verify",
                    reasoning="Both parallel tasks completed; check validation criteria.",
                    clarification_question=None,
                    next_tasks=[],
                    validation_criteria=["Must include hotel cap, flight class, and receipt deadline."],
                    blocker_reason=None,
                )
            ),
            # Supervisor verify #1 -> FAIL (missing receipt deadline) -> loop back to supervisor_plan!
            _make_parsed(
                _SupervisorVerifyWire(
                    passed=False,
                    feedback="Missing receipt submission deadline.",
                    corrective_instruction="Dispatch a worker to check receipt submission deadline.",
                )
            ),
            # Supervisor cycle 3 -> dispatch corrective task t3
            _make_parsed(
                _SupervisorPlanWire(
                    goal="Research travel rules and draft guide",
                    decision="dispatch",
                    reasoning="Dispatching corrective receipt deadline check.",
                    clarification_question=None,
                    next_tasks=[
                        _SupervisorTaskWire(
                            task_id="t3",
                            title="Check receipt deadline",
                            goal="Find receipt submission window",
                            instruction="Find how many days after travel receipts are due.",
                            acceptance_criteria=["Exact days window"],
                            tool_hints=["search expense policy"],
                        ),
                    ],
                    validation_criteria=["Must include hotel cap, flight class, and receipt deadline."],
                    blocker_reason=None,
                )
            ),
            # Supervisor cycle 4 -> verify
            _make_parsed(
                _SupervisorPlanWire(
                    goal="Research travel rules and draft guide",
                    decision="verify",
                    reasoning="All three findings gathered.",
                    clarification_question=None,
                    next_tasks=[],
                    validation_criteria=["Must include hotel cap, flight class, and receipt deadline."],
                    blocker_reason=None,
                )
            ),
            # Supervisor verify #2 -> PASS
            _make_parsed(
                _SupervisorVerifyWire(
                    passed=True,
                    feedback="All criteria satisfied.",
                    corrective_instruction=None,
                )
            ),
        ]
    )
    supervisor_client.chat.completions.create = AsyncMock(
        return_value=_make_text_stream(
            "Travel Guide 2024: ", "Hotel $200/night, Economy flights, receipts due in 14 days."
        )
    )

    # Dedicated worker LLM client handling t1, t2 (parallel) and t3 (corrective) dynamically!
    async def _worker_parse(**kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        if "draft_answer" in payload:
            # Verify call
            return _make_parsed(
                _VerifyWorkWire(passed=True, feedback="Verified.", adjustment_instruction=None)
            )
        tid = payload["task_id"]
        answers = {
            "t1": "Hotel cap is $200/night.",
            "t2": "Economy class required for all domestic flights.",
            "t3": "Receipts must be submitted within 14 days.",
        }
        return _make_parsed(
            _PlanStepWire(
                decision="verify",
                reasoning=f"Completed {tid}.",
                tool_thoughts=[],
                draft_answer=answers[tid],
                blocker_reason=None,
            )
        )

    worker_client = MagicMock()
    worker_client.chat.completions.parse = AsyncMock(side_effect=_worker_parse)
    worker_client.chat.completions.create = AsyncMock()

    router = AgenticRouter(
        client=supervisor_client,
        worker_client=worker_client,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )

    res = await router.run(
        AgenticRequest(
            query="Research our travel rules and draft a travel guide",
            user_id=uuid4(),
        )
    )

    assert res.status == "completed"
    assert res.validation_passed is True
    assert res.validation_retries == 1
    assert {r.task_id for r in res.task_results} == {"t1", "t2", "t3"}
    assert "Travel Guide 2024" in res.model_answer


@pytest.mark.asyncio
async def test_agentic_native_hil_interrupt_and_resume_preserves_parallel_branch(
    mock_redis_client: SimpleNamespace,
) -> None:
    """HIL tool inside a ChildLabourer triggers native interrupt(); resume executes tool without re-running completed work."""
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_id = str(uuid4())
    mock_redis_client.store[f"thread:{thread_id}:turn:{turn_id}"] = json.dumps(
        {
            "turn_id": turn_id,
            "turn_index": 2,
            "user_query": "Approve external sync?",
            "assistant_answer": "External sync payload verified.",
        }
    )

    def _build_router_pair():
        sup_client = MagicMock()
        sup_client.chat.completions.parse = AsyncMock(
            side_effect=[
                # Supervisor dispatches 2 parallel ChildLabourers: t_read (no HIL) & t_gated (HIL tool)
                _make_parsed(
                    _SupervisorPlanWire(
                        goal="Gather context and run audited turn inspection",
                        decision="dispatch",
                        reasoning="Dispatch parallel read and gated inspection tasks.",
                        clarification_question=None,
                        next_tasks=[
                            _SupervisorTaskWire(
                                task_id="t_read",
                                title="Read context",
                                goal="Summarize context",
                                instruction="Summarize known context.",
                                acceptance_criteria=["Short summary"],
                                tool_hints=[],
                            ),
                            _SupervisorTaskWire(
                                task_id="t_gated",
                                title="Inspect audited turn",
                                goal="Fetch Turn #2 details via inspect_prev_turns",
                                instruction="Call inspect_prev_turns for Turn #2.",
                                acceptance_criteria=["Exact Turn #2 wording"],
                                tool_hints=["inspect previous turns"],
                            ),
                        ],
                        validation_criteria=["Include audited turn outcome."],
                        blocker_reason=None,
                    )
                ),
                _make_parsed(
                    _SupervisorPlanWire(
                        goal="Gather context and run audited turn inspection",
                        decision="verify",
                        reasoning="Both workers completed.",
                        clarification_question=None,
                        next_tasks=[],
                        validation_criteria=["Include audited turn outcome."],
                        blocker_reason=None,
                    )
                ),
                _make_parsed(
                    _SupervisorVerifyWire(
                        passed=True,
                        feedback="Verified.",
                        corrective_instruction=None,
                    )
                ),
            ]
        )
        sup_client.chat.completions.create = AsyncMock(
            return_value=_make_text_stream("Audit workflow completed.")
        )

        read_branch_calls = {"count": 0}

        async def _worker_parse(**kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            if "draft_answer" in payload:
                return _make_parsed(
                    _VerifyWorkWire(passed=True, feedback="OK", adjustment_instruction=None)
                )
            tid = payload["task_id"]
            if tid == "t_read":
                read_branch_calls["count"] += 1
                return _make_parsed(
                    _PlanStepWire(
                        decision="verify",
                        reasoning="Context ready.",
                        tool_thoughts=[],
                        draft_answer="Background context ready.",
                        blocker_reason=None,
                    )
                )
            # t_gated: cycle 1 -> act (call HIL-gated inspect_prev_turns); cycle 2 -> verify
            if payload["cycle"] == 1:
                return _make_parsed(
                    _PlanStepWire(
                        decision="act",
                        reasoning="Need inspect_prev_turns.",
                        tool_thoughts=["inspect previous turns"],
                        draft_answer=None,
                        blocker_reason=None,
                    )
                )
            return _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Observed tool outcome.",
                    tool_thoughts=[],
                    draft_answer=f"Observed: {payload['observations'][:300]}",
                    blocker_reason=None,
                )
            )

        w_client = MagicMock()
        w_client.chat.completions.parse = AsyncMock(side_effect=_worker_parse)
        w_client.chat.completions.create = AsyncMock(
            return_value=_make_tool_call_completion(
                "gated_tc_1",
                "inspect_prev_turns",
                {"turn_ids": [turn_id]},
            )
        )

        router = AgenticRouter(
            client=sup_client,
            worker_client=w_client,
            mcp_server=mcp,
            tool_retriever=_offline_tool_retriever(),
            checkpointer=InMemorySaver(),
            retry_policy=None,
        )
        return router, read_branch_calls

    # --- Approve flow ---
    router_ok, read_calls = _build_router_pair()
    graph_tid = f"ag-hil-ok-{uuid4()}"
    pause_events = [
        ev
        async for ev in router_ok.stream(
            AgenticRequest(
                query="Run the gated turn audit",
                user_id=user_id,
                thread_id=thread_id,
                graph_thread_id=graph_tid,
                allowed_tool_names={"inspect_prev_turns"},
                approval_required_tools={"inspect_prev_turns"},
            )
        )
    ]

    hil_events = [ev for ev in pause_events if ev.event == "hil_required"]
    assert len(hil_events) == 1
    assert hil_events[0].data["tool_name"] == "inspect_prev_turns"
    assert pause_events[-1].event == "done"
    assert pause_events[-1].data["status"] == "waiting_hil"
    assert pause_events[-1].data["pending_hil"]["langgraph_thread_id"] == graph_tid
    assert read_calls["count"] == 1

    # Resume with approved=True -> t_read MUST NOT re-run; t_gated runs inspect_prev_turns!
    resumed_ok = await router_ok.run(
        AgenticRequest(
            query="Proceed",
            user_id=user_id,
            thread_id=thread_id,
            graph_thread_id=graph_tid,
            allowed_tool_names={"inspect_prev_turns"},
            approval_required_tools={"inspect_prev_turns"},
            hil_decision=HILResumeDecision(approved=True),
        )
    )
    assert resumed_ok.status == "completed"
    assert read_calls["count"] == 1  # Parallel sibling NEVER re-ran!
    assert len(resumed_ok.tool_calls) == 1
    assert resumed_ok.tool_calls[0].tool_name == "inspect_prev_turns"
    assert resumed_ok.tool_calls[0].success is True

    # --- Reject flow ---
    router_rej, _ = _build_router_pair()
    graph_tid_rej = f"ag-hil-rej-{uuid4()}"
    paused_rej = await router_rej.run(
        AgenticRequest(
            query="Run the gated turn audit",
            user_id=user_id,
            thread_id=thread_id,
            graph_thread_id=graph_tid_rej,
            allowed_tool_names={"inspect_prev_turns"},
            approval_required_tools={"inspect_prev_turns"},
        )
    )
    assert paused_rej.status == "waiting_hil"

    resumed_rej = await router_rej.run(
        AgenticRequest(
            query="No",
            user_id=user_id,
            thread_id=thread_id,
            graph_thread_id=graph_tid_rej,
            allowed_tool_names={"inspect_prev_turns"},
            approval_required_tools={"inspect_prev_turns"},
            hil_decision=HILResumeDecision(approved=False, user_feedback="Do not inspect."),
        )
    )
    assert resumed_rej.status == "completed"
    assert resumed_rej.tool_calls == []  # Rejected tool NEVER executed!


@pytest.mark.asyncio
async def test_agentic_supervisor_stagnation_warns_and_blocks_repetitive_dispatches() -> None:
    """Supervisor StagnationTracker injects STAGNATION ALERT on 2x identical failing waves and blocks at 3x."""
    seen_sup_alerts: list[str] = []

    async def _sup_parse(**kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        if "stagnation_alert" in payload:
            seen_sup_alerts.append(payload["stagnation_alert"])
        return _make_parsed(
            _SupervisorPlanWire(
                goal="Pull unreachable CRM data",
                decision="dispatch",
                reasoning="Dispatch CRM fetch again.",
                clarification_question=None,
                next_tasks=[
                    _SupervisorTaskWire(
                        task_id="crm_fetch",
                        title="Fetch CRM deals",
                        goal="Fetch open deals from CRM",
                        instruction="Query CRM API for open deals.",
                        acceptance_criteria=["Deal list"],
                        tool_hints=["crm"],
                    )
                ],
                validation_criteria=[],
                blocker_reason=None,
            )
        )

    sup_client = MagicMock()
    sup_client.chat.completions.parse = AsyncMock(side_effect=_sup_parse)
    sup_client.chat.completions.create = AsyncMock(
        return_value=_make_text_stream("Blocked: unable to fetch CRM deals after repeated attempts.")
    )

    worker_client = MagicMock()
    worker_client.chat.completions.parse = AsyncMock(
        return_value=_make_parsed(
            _PlanStepWire(
                decision="blocked",
                reasoning="No CRM tool connected.",
                tool_thoughts=[],
                draft_answer=None,
                blocker_reason="CRM MCP server is not connected.",
            )
        )
    )
    worker_client.chat.completions.create = AsyncMock()

    router = AgenticRouter(
        client=sup_client,
        worker_client=worker_client,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )

    res = await router.run(
        AgenticRequest(
            query="Pull open CRM deals",
            user_id=uuid4(),
            resolved_tools=[
                ToolCatalogItem(
                    tool_id=str(uuid4()),
                    tool_name="search_document_chunks",
                    description="Search internal docs.",
                    input_schema={"type": "object", "properties": {}},
                )
            ],
        )
    )

    assert res.status == "blocked"
    assert res.blocker_reason is not None
    assert "infinite loop" in res.blocker_reason.lower()
    # Supervisor received its own STAGNATION ALERT after 2nd identical blocked dispatch!
    assert len(seen_sup_alerts) == 1
    assert "STAGNATION ALERT [supervisor]" in seen_sup_alerts[0]
