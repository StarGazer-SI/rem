import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from modules.mcp_server.server import mcp
from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryTurnPointer,
    TopicBrief,
)
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.child_labourer import (
    _PlanStepWire,
    _VerifyWorkWire,
)
from modules.router.personal_chat.multi_step import MultiStepRouter, _SubQueryPlanWire
from modules.router.personal_chat.schema import MultiStepRequest
from shares.route_enums import PipelineRoute


def _make_text_stream(*pieces: str):
    async def _gen():
        for piece in pieces:
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=piece, tool_calls=None)
                    )
                ]
            )

    return _gen()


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


def _offline_tool_retriever() -> AdaptiveToolRetriever:
    store = MagicMock()
    store.search_tools = AsyncMock(side_effect=RuntimeError("offline-test"))
    return AdaptiveToolRetriever(vector_store=store, bypass_threshold=3)


@pytest.mark.asyncio
async def test_multi_step_plans_subqueries_deduplicates_retrieval_verifies_and_streams() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_2022 = uuid4()
    doc_2024 = uuid4()
    chunk_2022_id = uuid4()
    chunk_2024_id = uuid4()

    c_2022_low = RetrievedChunk(
        chunk_id=chunk_2022_id,
        document_id=doc_2022,
        score=0.55,
        chunk_type="text",
        content="2022 policy allowed 2 remote days per week.",
        source="policy_2022.pdf",
    )
    c_2022_high = c_2022_low.model_copy(update={"score": 0.85})
    c_2024 = RetrievedChunk(
        chunk_id=chunk_2024_id,
        document_id=doc_2024,
        score=0.91,
        chunk_type="text",
        content="2024 policy increased remote work to 3 days per week.",
        source="policy_2024.pdf",
    )

    retriever = SimpleNamespace(
        retrieve=AsyncMock(side_effect=[[c_2022_low], [c_2022_high, c_2024]])
    )
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[c_2024, c_2022_high]))
    hydrator = SimpleNamespace(hydrate=AsyncMock(return_value=[c_2024, c_2022_high]))

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(
        side_effect=[
            # 1. plan_subqueries
            _make_parsed(
                _SubQueryPlanWire(
                    sub_queries=[
                        "2022 remote work policy",
                        "2024 remote work policy",
                    ]
                )
            ),
            # 2. ChildLabourer plan_step -> ready to verify from grounded chunks
            _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Both 2022 and 2024 policy chunks are present.",
                    tool_thoughts=[],
                    draft_answer="Remote work increased from 2 days [2] to 3 days [1].",
                    blocker_reason=None,
                )
            ),
            # 3. ChildLabourer verify -> pass
            _make_parsed(
                _VerifyWorkWire(
                    passed=True,
                    feedback="Both policies compared accurately.",
                    adjustment_instruction=None,
                )
            ),
        ]
    )
    client.chat.completions.create = AsyncMock(
        return_value=_make_text_stream(
            "Remote days increased ", "from 2 [2] to 3 [1]."
        )
    )

    router = MultiStepRouter(
        client=client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )
    assert {
        "plan_subqueries",
        "retrieve_all",
        "run_labourer",
        "stream_final",
    }.issubset(set(router.graph.nodes.keys()))

    memory_ctx = MemoryReadContext(
        route=PipelineRoute.MULTI_STEP,
        topic_briefs=[
            TopicBrief(
                id=uuid4(),
                conversation_id=conv_id,
                title="HR Policy Comparison",
                summary_brief="Turn #1: Reviewing policy changes.",
            )
        ],
        relevant_turns=[
            MemoryTurnPointer(turn_id=str(uuid4()), turn_index=1, summary="Turn #1")
        ],
    )

    events = [
        ev
        async for ev in router.stream(
            MultiStepRequest(
                query="Compare the 2022 and 2024 remote work policies",
                user_id=user_id,
                thread_id=str(conv_id),
                document_ids=[doc_2022, doc_2024],
                memory_context=memory_ctx,
                allowed_tool_names=set(),
            )
        )
    ]

    token_text = "".join(ev.data["delta"] for ev in events if ev.event == "token")
    assert token_text == "Remote days increased from 2 [2] to 3 [1]."
    assert events[-1].event == "done"
    done = events[-1].data
    assert done["route"] == "multi_step"
    assert done["status"] == "completed"
    assert done["grounded"] is True
    assert done["verification_passed"] is True
    assert done["sub_queries"] == ["2022 remote work policy", "2024 remote work policy"]
    assert len(done["citations"]) == 2

    # Deduplicated chunk_2022_id kept highest score (0.85) before reranking
    rerank_docs = reranker.rerank.await_args.kwargs["documents"]
    assert len(rerank_docs) == 2
    by_id = {c.chunk_id: c.score for c in rerank_docs}
    assert by_id[chunk_2022_id] == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_multi_step_cyclical_react_verify_adjustment_with_real_fastmcp_tool(
    mock_redis_client: SimpleNamespace,
) -> None:
    """Multi-step loops Plan -> Act -> Observe -> Verify -> Adjust -> Act -> Verify without low hard caps."""
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_id = str(uuid4())
    mock_redis_client.store[f"thread:{thread_id}:turn:{turn_id}"] = json.dumps(
        {
            "turn_id": turn_id,
            "turn_index": 3,
            "user_query": "What was the 2022 cap?",
            "assistant_answer": "2022 travel cap was $150/night.",
            "summary": "2022 travel cap $150/night.",
        }
    )

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(
        side_effect=[
            # 1. plan_subqueries fails -> graceful fallback to [query]
            RuntimeError("planner timeout"),
            # 2. Cycle 1 plan_step -> tries to verify too early
            _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Drafting from memory.",
                    tool_thoughts=[],
                    draft_answer="Maybe $120/night.",
                    blocker_reason=None,
                )
            ),
            # 3. Cycle 1 verify -> FAIL, instruct to inspect Turn #3!
            _make_parsed(
                _VerifyWorkWire(
                    passed=False,
                    feedback="Unverified estimate.",
                    adjustment_instruction="Call inspect_prev_turns to fetch exact Turn #3 travel cap.",
                )
            ),
            # 4. Cycle 2 plan_step -> act (discover inspect_prev_turns)
            _make_parsed(
                _PlanStepWire(
                    decision="act",
                    reasoning="Inspect exact Turn #3 wording.",
                    tool_thoughts=["inspect previous conversation turns"],
                    draft_answer=None,
                    blocker_reason=None,
                )
            ),
            # 5. Cycle 3 plan_step -> verify with real tool output
            _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Verified exact cap from Turn #3.",
                    tool_thoughts=[],
                    draft_answer="In Turn #3 we recorded the 2022 travel cap at $150/night.",
                    blocker_reason=None,
                )
            ),
            # 6. Cycle 3 verify -> PASS
            _make_parsed(
                _VerifyWorkWire(
                    passed=True,
                    feedback="Verified directly against Turn #3.",
                    adjustment_instruction=None,
                )
            ),
        ]
    )
    client.chat.completions.create = AsyncMock(
        side_effect=[
            # ChildLabourer propose_action tool call
            _make_tool_call_completion("ms_1", "inspect_prev_turns", {"turn_ids": [turn_id]}),
            # Final verified stream
            _make_text_stream("In Turn #3 we recorded the 2022 cap at $150/night."),
        ]
    )

    router = MultiStepRouter(
        client=client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )

    res = await router.run(
        MultiStepRequest(
            query="Cross-check Turn #3 travel cap",
            user_id=user_id,
            thread_id=thread_id,
            allowed_tool_names={"inspect_prev_turns"},
        )
    )

    assert res.route == PipelineRoute.MULTI_STEP
    assert res.status == "completed"
    assert res.verification_passed is True
    assert res.cycles_used == 3
    assert "$150/night" in res.model_answer
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].tool_name == "inspect_prev_turns"
    assert res.tool_calls[0].success is True


@pytest.mark.asyncio
async def test_multi_step_recovers_from_tool_failure_via_observe_cycle(
    mock_redis_client: SimpleNamespace,
) -> None:
    client = MagicMock()
    client.chat.completions.parse = AsyncMock(
        side_effect=[
            # Cycle 1: act with invalid empty turn_ids -> triggers tool error
            _make_parsed(
                _PlanStepWire(
                    decision="act",
                    reasoning="Inspect previous turn.",
                    tool_thoughts=["inspect previous turns"],
                    draft_answer=None,
                    blocker_reason=None,
                )
            ),
            # Cycle 2: observes error and falls back cleanly to grounded chunk
            _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="Tool errored; answer transparently from grounded chunk.",
                    tool_thoughts=[],
                    draft_answer="Recovered cleanly after tool error using pre-hydrated chunk.",
                    blocker_reason=None,
                )
            ),
            _make_parsed(
                _VerifyWorkWire(
                    passed=True,
                    feedback="Honest recovery.",
                    adjustment_instruction=None,
                )
            ),
        ]
    )
    client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_tool_call_completion("ms_err", "inspect_prev_turns", {"turn_ids": []}),
            _make_text_stream("Recovered cleanly after tool error."),
        ]
    )

    router = MultiStepRouter(
        client=client,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )

    res = await router.run(
        MultiStepRequest(
            query="Check earlier turn",
            user_id=uuid4(),
            thread_id=str(uuid4()),
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid4(),
                    score=0.9,
                    chunk_type="text",
                    content="Pre-hydrated chunk.",
                )
            ],
            allowed_tool_names={"inspect_prev_turns"},
        )
    )

    assert res.status == "completed"
    assert res.model_answer == "Recovered cleanly after tool error."
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].success is False
    assert res.tool_calls[0].error is not None


@pytest.mark.asyncio
async def test_multi_step_resumes_exact_node_after_mcp_connection_error() -> None:
    """When ChildLabourer hits ConnectionError inside MultiStepRouter, resume skips retrieve_all."""
    user_id = uuid4()
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        score=0.92,
        chunk_type="text",
        content="Q3 target is $1M.",
        source="targets.pdf",
    )
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[chunk]))
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[chunk]))
    hydrator = SimpleNamespace(hydrate=AsyncMock(return_value=[chunk]))

    client = MagicMock()
    client.chat.completions.parse = AsyncMock(
        side_effect=[
            _make_parsed(_SubQueryPlanWire(sub_queries=["Q3 target"])),
            _make_parsed(
                _PlanStepWire(
                    decision="act",
                    reasoning="Inspect past turn to compare.",
                    tool_thoughts=["inspect past turns"],
                    draft_answer=None,
                    blocker_reason=None,
                )
            ),
            _make_parsed(
                _PlanStepWire(
                    decision="verify",
                    reasoning="All data gathered after recovery.",
                    tool_thoughts=[],
                    draft_answer="Q3 target $1M confirmed [1].",
                    blocker_reason=None,
                )
            ),
            _make_parsed(
                _VerifyWorkWire(
                    passed=True,
                    feedback="Verified.",
                    adjustment_instruction=None,
                )
            ),
        ]
    )
    client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_tool_call_completion("c1", "inspect_prev_turns", {"turn_ids": ["t1"]}),
            _make_text_stream("Q3 target $1M confirmed [1]."),
        ]
    )

    # Mock MCP server via custom client patch: fail first call with ConnectionError, succeed on resume!
    attempts = {"count": 0}

    class _FlakyMCPClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def list_tools(self):
            return [
                SimpleNamespace(
                    name="inspect_prev_turns",
                    description="Inspect previous turns.",
                    inputSchema={
                        "type": "object",
                        "properties": {"turn_ids": {"type": "array"}},
                    },
                    tags={"multi_step"},
                )
            ]

        async def call_tool(self, name: str, args: dict):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionError("Temporary MCP outage")
            return SimpleNamespace(structured_content={"turns": [{"summary": "Q3 target $1M"}]})

    checkpointer = InMemorySaver()
    router = MultiStepRouter(
        client=client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=checkpointer,
        retry_policy=None,
    )

    from unittest.mock import patch

    graph_tid = f"ms-resume-{uuid4()}"
    doc_id = uuid4()
    with patch("modules.router.personal_chat.multi_step.Client", return_value=_FlakyMCPClient()):
        with pytest.raises(ConnectionError, match="Temporary MCP outage"):
            await router.run(
                MultiStepRequest(
                    query="Compare Q3 target",
                    user_id=user_id,
                    graph_thread_id=graph_tid,
                    document_ids=[doc_id],
                )
            )

        assert retriever.retrieve.await_count == 1
        assert attempts["count"] == 1

        # Outage resolved -> resume exact checkpointed node!
        resumed = await router.run(
            MultiStepRequest(
                query="Compare Q3 target",
                user_id=user_id,
                graph_thread_id=graph_tid,
                document_ids=[doc_id],
                resume_from_checkpoint=True,
            )
        )

    assert resumed.status == "completed"
    assert "Q3 target $1M" in resumed.model_answer
    # retrieve_all was NEVER re-executed!
    assert retriever.retrieve.await_count == 1
    assert attempts["count"] == 2


@pytest.mark.asyncio
async def test_multi_step_returns_empty_without_retrieving_when_unpinned() -> None:
    """Convo 2 with 0 pinned docs must not retrieve chunks from Convo 1's docs."""
    retriever = SimpleNamespace(retrieve=AsyncMock())
    router = MultiStepRouter(
        client=MagicMock(),
        retriever=retriever,
        reranker=SimpleNamespace(rerank=AsyncMock()),
        hydrator=SimpleNamespace(hydrate=AsyncMock()),
        mcp_server=mcp,
        tool_retriever=_offline_tool_retriever(),
        checkpointer=InMemorySaver(),
        retry_policy=None,
    )
    chunks = await router._retrieve_across_subqueries(
        MultiStepRequest(query="what is policy about x?", user_id=uuid4(), document_ids=None),
        ["policy about x"],
    )
    assert chunks == []
    retriever.retrieve.assert_not_awaited()
