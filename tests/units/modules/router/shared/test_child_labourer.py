import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
import pytest

from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.router.shared.child_labourer import (
    ChildLabourer,
    _PlanStepWire,
    _VerifyWorkWire,
)
from modules.router.shared.schema import ChildLabourerInput
from shares.route_enums import PipelineRoute


def _make_catalog() -> list[ToolCatalogItem]:
    """5 plug-and-play MCP tools (> 3 bypass threshold) spanning unrelated domains."""
    return [
        ToolCatalogItem(
            tool_id=str(uuid4()),
            tool_name="search_document_chunks",
            description="Search internal PDF and policy document chunks using hybrid semantic retrieval.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        ),
        ToolCatalogItem(
            tool_id=str(uuid4()),
            tool_name="run_duckdb_sql",
            description="Execute read-only SQL aggregation queries over spreadsheet and sales tables in DuckDB.",
            input_schema={
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        ),
        ToolCatalogItem(
            tool_id=str(uuid4()),
            tool_name="inspect_image",
            description="Inspect charts, screenshots, and architecture diagram images via vision model.",
            input_schema={
                "type": "object",
                "properties": {"asset_id": {"type": "string"}},
                "required": ["asset_id"],
            },
        ),
        ToolCatalogItem(
            tool_id=str(uuid4()),
            tool_name="create_workspace_document",
            description="Create a new co-authored markdown workspace report document in the conversation.",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content_markdown": {"type": "string"},
                },
                "required": ["title", "content_markdown"],
            },
        ),
        ToolCatalogItem(
            tool_id=str(uuid4()),
            tool_name="send_email",
            description="Send an external email notification to stakeholders via SMTP/Gmail.",
            input_schema={
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
            requires_approval=True,
        ),
    ]


def _make_tool_call_response(
    tool_name: str,
    arguments: dict,
    *,
    call_id: str = "tc_1",
) -> SimpleNamespace:
    tc = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(
            name=tool_name,
            arguments=json.dumps(arguments),
        ),
    )
    msg = SimpleNamespace(content=None, tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_parsed_response(wire_obj) -> SimpleNamespace:
    msg = SimpleNamespace(parsed=wire_obj, content=wire_obj.model_dump_json())
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _offline_tool_retriever() -> AdaptiveToolRetriever:
    """Offline lexical retriever (no live Qdrant needed) with bypass_threshold=3."""
    store = MagicMock()
    store.search_tools = AsyncMock(side_effect=RuntimeError("offline-test"))
    return AdaptiveToolRetriever(vector_store=store, bypass_threshold=3)


def test_child_labourer_graph_topology_registered() -> None:
    worker = ChildLabourer(client=MagicMock(), retry_policy=None)
    expected_nodes = {
        "plan_step",
        "discover_tools",
        "propose_action",
        "hil_gate",
        "execute_actions",
        "observe",
        "pause_checkpoint",
        "verify",
        "finalize_worker",
    }
    assert expected_nodes.issubset(set(worker.graph.nodes.keys()))


@pytest.mark.asyncio
async def test_child_labourer_dynamic_mid_loop_discovery_verify_adjustment_and_doc_event() -> None:
    """One universal ChildLabourer dynamically shifts from SQL -> Verify(fail) -> Workspace Doc -> Verify(pass)."""
    catalog = _make_catalog()
    discovered_tools_per_act: list[list[str]] = []

    parse_responses = [
        # Cycle 1 plan -> act (SQL thought)
        _make_parsed_response(
            _PlanStepWire(
                decision="act",
                reasoning="Query Q3 sales revenue from DuckDB table.",
                tool_thoughts=["run SQL aggregation on sales spreadsheet table"],
                draft_answer=None,
                blocker_reason=None,
            )
        ),
        # Cycle 2 plan -> verify (draft without doc yet)
        _make_parsed_response(
            _PlanStepWire(
                decision="verify",
                reasoning="Have Q3 revenue figure; ready to check completeness.",
                tool_thoughts=[],
                draft_answer="Q3 sales revenue is $125,000.",
                blocker_reason=None,
            )
        ),
        # Cycle 2 verify -> FAIL, ask to create workspace report document
        _make_parsed_response(
            _VerifyWorkWire(
                passed=False,
                feedback="Missing required workspace report document.",
                adjustment_instruction="Create a workspace markdown report containing the Q3 revenue figure.",
            )
        ),
        # Cycle 3 plan -> act (Workspace document thought!)
        _make_parsed_response(
            _PlanStepWire(
                decision="act",
                reasoning="Create the co-authored workspace markdown report.",
                tool_thoughts=["create co-authored markdown workspace report document"],
                draft_answer=None,
                blocker_reason=None,
            )
        ),
        # Cycle 4 plan -> verify (complete)
        _make_parsed_response(
            _PlanStepWire(
                decision="verify",
                reasoning="Both SQL aggregation and workspace report are complete.",
                tool_thoughts=[],
                draft_answer="Q3 sales revenue is $125,000 and saved to Workspace Report 'Q3 Sales'.",
                blocker_reason=None,
            )
        ),
        # Cycle 4 verify -> PASS
        _make_parsed_response(
            _VerifyWorkWire(
                passed=True,
                feedback="All acceptance criteria met.",
                adjustment_instruction=None,
            )
        ),
    ]

    act_responses = [
        _make_tool_call_response("run_duckdb_sql", {"sql": "SELECT SUM(rev) FROM q3_sales"}, call_id="c1"),
        _make_tool_call_response(
            "create_workspace_document",
            {"title": "Q3 Sales", "content_markdown": "# Q3 Sales\nRevenue: $125,000"},
            call_id="c3",
        ),
    ]

    async def _fake_parse(**kwargs):
        return parse_responses.pop(0)

    async def _fake_create(**kwargs):
        tool_names = [t["function"]["name"] for t in (kwargs.get("tools") or [])]
        discovered_tools_per_act.append(tool_names)
        return act_responses.pop(0)

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(side_effect=_fake_parse)
    client.chat.completions.create = AsyncMock(side_effect=_fake_create)

    doc_id = str(uuid4())
    mcp_client = MagicMock()
    mcp_client.call_tool = AsyncMock(
        side_effect=[
            SimpleNamespace(structured_content={"rows": [{"sum_rev": 125000}]}),
            SimpleNamespace(
                structured_content={
                    "document_id": doc_id,
                    "title": "Q3 Sales",
                    "version_number": 1,
                }
            ),
        ]
    )

    worker = ChildLabourer(
        client=client,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )
    task = ChildLabourerInput(
        task_id="labourer_q3",
        title="Analyze Q3 sales and draft report",
        goal="Compute Q3 revenue and create a workspace markdown report.",
        instruction="Run SQL on Q3 sales and save the findings as a workspace report.",
        acceptance_criteria=[
            "Exact Q3 sales revenue from SQL",
            "Saved workspace markdown report",
        ],
        route=PipelineRoute.AGENTIC,
    )

    events = []
    async for ev in worker.graph.astream(
        {"task": task},
        config={
            "configurable": {
                "thread_id": "thread-dynamic-discovery",
                "mcp_client": mcp_client,
                "authorized_tools": catalog,
            }
        },
        stream_mode="custom",
    ):
        events.append(ev)

    snapshot = await worker.graph.aget_state(
        {"configurable": {"thread_id": "thread-dynamic-discovery"}}
    )
    result = snapshot.values["result"]

    assert result.status == "succeeded"
    assert result.verification_passed is True
    assert result.cycles_used == 4
    assert [tc.tool_name for tc in result.tool_calls] == [
        "run_duckdb_sql",
        "create_workspace_document",
    ]
    # Prove mid-loop discovery shifted dynamically between SQL and Workspace Doc tools!
    assert "run_duckdb_sql" in discovered_tools_per_act[0]
    assert "create_workspace_document" in discovered_tools_per_act[1]
    # Prove document_updated event emitted automatically without any hardcoded doc worker!
    doc_events = [e for e in events if e.event == "document_updated"]
    assert len(doc_events) == 1
    assert doc_events[0].data["document_id"] == doc_id


@pytest.mark.asyncio
async def test_child_labourer_stagnation_warning_injection_and_block() -> None:
    """Repeating identical failing calls injects STAGNATION ALERT on cycle 3 and blocks at 3x."""
    catalog = _make_catalog()[:2]  # <= 3 tools -> 0ms bypass
    seen_stagnation_alerts: list[str] = []

    async def _fake_parse(**kwargs):
        user_json = json.loads(kwargs["messages"][1]["content"])
        if "stagnation_alert" in user_json:
            seen_stagnation_alerts.append(user_json["stagnation_alert"])
        return _make_parsed_response(
            _PlanStepWire(
                decision="act",
                reasoning="Try SQL query again.",
                tool_thoughts=["run SQL"],
                draft_answer=None,
                blocker_reason=None,
            )
        )

    async def _fake_create(**kwargs):
        return _make_tool_call_response("run_duckdb_sql", {"sql": "SELECT * FROM bad_table"})

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(side_effect=_fake_parse)
    client.chat.completions.create = AsyncMock(side_effect=_fake_create)

    mcp_client = MagicMock()
    mcp_client.call_tool = AsyncMock(side_effect=ValueError("Table bad_table not found"))

    worker = ChildLabourer(
        client=client,
        tool_retriever=_offline_tool_retriever(),
        retry_policy=None,
    )
    task = ChildLabourerInput(
        task_id="labourer_stuck",
        title="Query bad table",
        goal="Query bad_table",
        instruction="Select rows from bad_table",
    )

    result = await worker.run(
        task,
        config={
            "configurable": {
                "mcp_client": mcp_client,
                "authorized_tools": catalog,
            }
        },
    )

    assert result.status == "blocked"
    assert result.blocker_reason is not None
    assert "infinite loop" in result.blocker_reason.lower()
    # Alert MUST have been injected into the stateless LLM after the 2nd identical repeat!
    assert len(seen_stagnation_alerts) == 1
    assert "STAGNATION ALERT" in seen_stagnation_alerts[0]
    assert mcp_client.call_tool.await_count == 3


@pytest.mark.asyncio
async def test_child_labourer_native_hil_interrupt_approve_reject_and_revoked_rbac() -> None:
    """HIL-gated tool pauses via native LangGraph interrupt() without re-calling propose LLM on resume."""
    catalog = _make_catalog()
    checkpointer = InMemorySaver()

    def _build_worker_and_mocks():
        parse_seq = [
            _make_parsed_response(
                _PlanStepWire(
                    decision="act",
                    reasoning="Send status email to CFO.",
                    tool_thoughts=["send external email notification"],
                    draft_answer=None,
                    blocker_reason=None,
                )
            ),
            _make_parsed_response(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Report email outcome.",
                    tool_thoughts=[],
                    draft_answer="Email workflow finished.",
                    blocker_reason=None,
                )
            ),
            _make_parsed_response(
                _VerifyWorkWire(
                    passed=True,
                    feedback="Verified.",
                    adjustment_instruction=None,
                )
            ),
        ]
        client = MagicMock()
        client.chat.completions.parse = AsyncMock(side_effect=parse_seq)
        client.chat.completions.create = AsyncMock(
            return_value=_make_tool_call_response(
                "send_email",
                {"to": "cfo@corp.local", "subject": "Q3", "body": "Ready"},
                call_id="email_1",
            )
        )
        mcp_client = MagicMock()
        mcp_client.call_tool = AsyncMock(
            return_value=SimpleNamespace(structured_content={"sent": True})
        )
        worker = ChildLabourer(
            client=client,
            tool_retriever=_offline_tool_retriever(),
            checkpointer=checkpointer,
            retry_policy=None,
        )
        return worker, client, mcp_client

    task = ChildLabourerInput(
        task_id="labourer_email",
        title="Email CFO",
        goal="Send Q3 summary email to CFO",
        instruction="Email cfo@corp.local with Q3 summary.",
        enable_hil=True,
        approval_required_tools={"send_email"},
    )

    # --- Case 1: Approved ---
    worker1, client1, mcp1 = _build_worker_and_mocks()
    cfg1 = {
        "configurable": {
            "thread_id": "hil-approve-1",
            "mcp_client": mcp1,
            "authorized_tools": catalog,
        }
    }
    paused1 = await worker1.graph.ainvoke({"task": task}, config=cfg1)
    assert "__interrupt__" in paused1
    assert mcp1.call_tool.await_count == 0
    assert client1.chat.completions.create.await_count == 1

    resumed1 = await worker1.graph.ainvoke(
        Command(resume={"approved": True}),
        config=cfg1,
    )
    assert resumed1["result"].status == "succeeded"
    # propose_action LLM was NEVER re-called on resume!
    assert client1.chat.completions.create.await_count == 1
    mcp1.call_tool.assert_awaited_once_with(
        "send_email",
        {"to": "cfo@corp.local", "subject": "Q3", "body": "Ready"},
    )

    # --- Case 2: Rejected ---
    worker2, _client2, mcp2 = _build_worker_and_mocks()
    cfg2 = {
        "configurable": {
            "thread_id": "hil-reject-2",
            "mcp_client": mcp2,
            "authorized_tools": catalog,
        }
    }
    paused2 = await worker2.graph.ainvoke({"task": task}, config=cfg2)
    assert "__interrupt__" in paused2
    resumed2 = await worker2.graph.ainvoke(
        Command(resume={"approved": False, "user_feedback": "Wrong recipient"}),
        config=cfg2,
    )
    assert mcp2.call_tool.await_count == 0
    assert any(
        o.action_type == "hil_rejected" and o.error == "Wrong recipient"
        for o in resumed2["result"].observations
    )

    # --- Case 3: RBAC revoked while paused ---
    worker3, _client3, mcp3 = _build_worker_and_mocks()
    cfg3_pause = {
        "configurable": {
            "thread_id": "hil-revoked-3",
            "mcp_client": mcp3,
            "authorized_tools": catalog,
        }
    }
    paused3 = await worker3.graph.ainvoke({"task": task}, config=cfg3_pause)
    assert "__interrupt__" in paused3
    # On resume, send_email is REMOVED from live authorized_tools!
    cfg3_resume = {
        "configurable": {
            "thread_id": "hil-revoked-3",
            "mcp_client": mcp3,
            "authorized_tools": [t for t in catalog if t.tool_name != "send_email"],
        }
    }
    resumed3 = await worker3.graph.ainvoke(
        Command(resume={"approved": True}),
        config=cfg3_resume,
    )
    assert mcp3.call_tool.await_count == 0
    assert any(
        not o.success and "not in the live authorized tool catalog" in (o.error or "")
        for o in resumed3["result"].observations
    )


@pytest.mark.asyncio
async def test_child_labourer_resumes_exact_node_after_mcp_connection_outage() -> None:
    """When execute_actions hits ConnectionError, resuming picks up at execute_actions without re-running cycle 1."""
    catalog = _make_catalog()[:2]
    checkpointer = InMemorySaver()

    parse_seq = [
        # Cycle 1: search docs
        _make_parsed_response(
            _PlanStepWire(
                decision="act",
                reasoning="Search docs first.",
                tool_thoughts=["search documents"],
                draft_answer=None,
                blocker_reason=None,
            )
        ),
        # Cycle 2: query SQL (will crash with ConnectionError first, succeed on resume)
        _make_parsed_response(
            _PlanStepWire(
                decision="act",
                reasoning="Now run SQL aggregation.",
                tool_thoughts=["run SQL"],
                draft_answer=None,
                blocker_reason=None,
            )
        ),
        # Cycle 3: verify
        _make_parsed_response(
            _PlanStepWire(
                decision="verify",
                reasoning="Done.",
                tool_thoughts=[],
                draft_answer="Combined policy and SQL totals verified.",
                blocker_reason=None,
            )
        ),
        _make_parsed_response(
            _VerifyWorkWire(
                passed=True,
                feedback="Complete.",
                adjustment_instruction=None,
            )
        ),
    ]
    act_seq = [
        _make_tool_call_response("search_document_chunks", {"query": "policy"}, call_id="c1"),
        _make_tool_call_response("run_duckdb_sql", {"sql": "SELECT 42"}, call_id="c2"),
    ]

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(side_effect=parse_seq)
    client.chat.completions.create = AsyncMock(side_effect=act_seq)

    sql_attempts = {"count": 0}
    search_attempts = {"count": 0}

    async def _call_tool(name: str, args: dict):
        if name == "search_document_chunks":
            search_attempts["count"] += 1
            return SimpleNamespace(structured_content={"chunks": ["Policy text"]})
        sql_attempts["count"] += 1
        if sql_attempts["count"] == 1:
            raise ConnectionError("External MCP server temporarily unreachable")
        return SimpleNamespace(structured_content={"rows": [{"val": 42}]})

    mcp_client = MagicMock()
    mcp_client.call_tool = AsyncMock(side_effect=_call_tool)

    worker = ChildLabourer(
        client=client,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=checkpointer,
        retry_policy=None,
    )
    task = ChildLabourerInput(
        task_id="labourer_resume",
        title="Multi-tool resilient task",
        goal="Search docs then run SQL.",
        instruction="Check policy and compute SQL total.",
        raise_on_connection_error=True,
    )
    cfg = {
        "configurable": {
            "thread_id": "resume-after-outage-1",
            "mcp_client": mcp_client,
            "authorized_tools": catalog,
        }
    }

    # First run: Cycle 1 succeeds, Cycle 2 execute_actions crashes with ConnectionError
    with pytest.raises(ConnectionError, match="temporarily unreachable"):
        await worker.graph.ainvoke({"task": task}, config=cfg)

    assert search_attempts["count"] == 1
    assert sql_attempts["count"] == 1
    assert client.chat.completions.create.await_count == 2

    # Outage resolved -> resume from exact checkpointed node (None input)!
    final_state = await worker.graph.ainvoke(None, config=cfg)
    result = final_state["result"]

    assert result.status == "succeeded"
    assert result.verification_passed is True
    # Cycle 1 search was NEVER re-executed, and Cycle 2 propose LLM was NEVER re-called!
    assert search_attempts["count"] == 1
    assert sql_attempts["count"] == 2
    assert client.chat.completions.create.await_count == 2
