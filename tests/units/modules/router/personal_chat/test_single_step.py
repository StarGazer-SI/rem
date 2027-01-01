import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from tenacity import wait_none

from modules.mcp_server.server import mcp
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryTurnPointer,
    MemoryTurnSummary,
    TopicBrief,
)
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.schema import SingleStepRequest
from modules.router.personal_chat.single_step import (
    _ZERO_CHUNK_HONESTY_ADDENDUM,
    SingleStepRouter,
)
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


def _make_tool_call_stream(tool_id: str, name: str, arguments_json: str):
    async def _gen():
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=tool_id,
                                function=SimpleNamespace(
                                    name=name,
                                    arguments=arguments_json[:10],
                                ),
                            )
                        ],
                    )
                )
            ]
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(
                                    name=None,
                                    arguments=arguments_json[10:],
                                ),
                            )
                        ],
                    )
                )
            ]
        )

    return _gen()


def _make_openai_mock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(SingleStepRouter._create_stream.retry, "wait", wait_none())
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock()))
    )


@pytest.mark.anyio
async def test_single_step_streams_retrieval_tokens_citations_and_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    topic_id = uuid4()

    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.88,
        chunk_type="text",
        content="Remote work is permitted up to 3 days per week.",
        source="hr_policy.pdf",
        page=4,
        path="HR > Remote Work",
    )
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[chunk]))
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[chunk]))
    hydrator = SimpleNamespace(hydrate=AsyncMock(return_value=[chunk]))
    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.create.return_value = _make_text_stream(
        "Employees may work remotely ", "up to 3 days/week [1]."
    )

    memory_ctx = MemoryReadContext(
        route=PipelineRoute.SINGLE_STEP,
        topic_briefs=[
            TopicBrief(
                id=topic_id,
                conversation_id=conv_id,
                title="HR Policy Review",
                summary_brief="Turn #2: User asked about hybrid work rules.",
            )
        ],
        recent_turns=[
            MemoryTurnSummary(
                turn_id=str(uuid4()),
                turn_index=3,
                summary="Confirmed Q4 handbook version.",
                user_query="Is Q4 handbook latest?",
                assistant_answer="Yes.",
            )
        ],
        relevant_turns=[
            MemoryTurnPointer(
                turn_id=str(uuid4()),
                turn_index=1,
                summary="Turn #1 listed office locations.",
            )
        ],
    )

    router = SingleStepRouter(
        client=openai_client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=mcp,
    )
    assert {"retrieve_and_hydrate", "generate", "execute_tools", "finalize"}.issubset(
        set(router.graph.nodes.keys())
    )

    events = [
        ev
        async for ev in router.stream(
            SingleStepRequest(
                query="How many remote days are allowed?",
                user_id=user_id,
                thread_id=str(conv_id),
                document_ids=[doc_id],
                memory_context=memory_ctx,
                custom_instructions="Respond in crisp bullet points.",
                allowed_tool_names=set(),
            )
        )
    ]

    event_names = [ev.event for ev in events]
    assert event_names == [
        "step_started",
        "step_completed",
        "token",
        "token",
        "citations",
        "done",
    ]
    done = events[-1].data
    assert done["grounded"] is True
    assert done["model_answer"] == "Employees may work remotely up to 3 days/week [1]."
    assert len(done["citations"]) == 1
    assert done["citations"][0]["chunk_id"] == str(chunk_id)

    # Verify 3-Zone KV-cache layout:
    # Zone 1 (messages[0]) = static directive + custom_instructions + frozen primary topic summary_brief
    # Zone 3 (messages[-1]) = dynamic retrieved chunks + current user query (never mutating Zone 1!)
    sent_messages = openai_client.chat.completions.create.await_args.kwargs["messages"]
    sys_msg = sent_messages[0]["content"]
    user_msg = sent_messages[-1]["content"]
    assert "Respond in crisp bullet points." in sys_msg
    assert "HR Policy Review" in sys_msg
    assert "User asked about hybrid work rules." in sys_msg
    assert "Turn #2:" not in sys_msg
    assert str(chunk_id) not in sys_msg
    assert str(chunk_id) not in user_msg
    assert "Remote work is permitted up to 3 days per week." in user_msg
    assert "Remote work is permitted up to 3 days per week." not in sys_msg
    assert _ZERO_CHUNK_HONESTY_ADDENDUM not in sys_msg
    assert _ZERO_CHUNK_HONESTY_ADDENDUM not in user_msg


@pytest.mark.anyio
async def test_single_step_zero_chunks_injects_honesty_rule_and_marks_ungrounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[]))
    hydrator = SimpleNamespace(hydrate=AsyncMock(return_value=[]))
    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.create.return_value = _make_text_stream(
        "No internal document matched this question."
    )

    router = SingleStepRouter(
        client=openai_client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=mcp,
    )
    assert {"retrieve_and_hydrate", "generate", "execute_tools", "finalize"}.issubset(
        set(router.graph.nodes.keys())
    )
    res = await router.run(
        SingleStepRequest(
            query="What is our Mars colonization policy?",
            user_id=uuid4(),
            allowed_tool_names=set(),
        )
    )

    assert res.grounded is False
    assert res.citations == []
    assert "No internal document matched" in res.model_answer
    sent_messages = openai_client.chat.completions.create.await_args.kwargs["messages"]
    user_msg = sent_messages[-1]["content"]
    assert _ZERO_CHUNK_HONESTY_ADDENDUM in user_msg
    # Zero-chunk addendum stays in Zone 3 so Zone 1 remains KV-cache stable
    assert _ZERO_CHUNK_HONESTY_ADDENDUM not in sent_messages[0]["content"]


@pytest.mark.anyio
async def test_single_step_executes_real_fastmcp_tool_and_stops_autonomously(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_uuid = str(uuid4())

    mock_redis_client.store[f"thread:{thread_id}:turn:{turn_uuid}"] = json.dumps(
        {
            "turn_id": turn_uuid,
            "turn_index": 2,
            "user_query": "What was the Redis lock TTL?",
            "assistant_answer": "Redis lock TTL is 90 seconds.",
            "summary": "Set Redis lock TTL to 90s.",
        }
    )

    openai_client = _make_openai_mock(monkeypatch)
    # Round 1 requests inspect_prev_turns; Round 2 autonomously decides to stop and answer
    openai_client.chat.completions.create.side_effect = [
        _make_tool_call_stream(
            "call_1",
            "inspect_prev_turns",
            json.dumps({"turn_ids": [turn_uuid]}),
        ),
        _make_text_stream("Earlier we set the Redis lock TTL to 90 seconds."),
    ]

    router = SingleStepRouter(
        client=openai_client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=mcp,
    )

    events = [
        ev
        async for ev in router.stream(
            SingleStepRequest(
                query="Remind me of the exact Redis lock TTL from earlier?",
                user_id=user_id,
                thread_id=thread_id,
                allowed_tool_names={"inspect_prev_turns"},
            )
        )
    ]

    tool_started = [
        ev for ev in events if ev.event == "step_started" and ev.data.get("step") == "tool_call"
    ]
    tool_completed = [
        ev for ev in events if ev.event == "step_completed" and ev.data.get("step") == "tool_call"
    ]
    assert len(tool_started) == 1
    assert tool_started[0].data["tool_name"] == "inspect_prev_turns"
    assert len(tool_completed) == 1
    assert tool_completed[0].data["success"] is True

    done = events[-1].data
    assert "90 seconds" in done["model_answer"]
    assert len(done["tool_calls"]) == 1
    assert done["tool_calls"][0]["tool_name"] == "inspect_prev_turns"
    assert done["tool_calls"][0]["success"] is True

    # Both Round 1 and Round 2 keep tools available (no fixed cap); model chose to stop
    first_call_kwargs = openai_client.chat.completions.create.call_args_list[0].kwargs
    second_call_kwargs = openai_client.chat.completions.create.call_args_list[1].kwargs
    assert len(first_call_kwargs["tools"]) == 1
    assert first_call_kwargs["tools"][0]["function"]["name"] == "inspect_prev_turns"
    assert len(second_call_kwargs["tools"]) == 1

    # Verify tool response message injected into round 2 contains Redis content
    tool_messages = [
        m for m in second_call_kwargs["messages"] if m.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    assert "Redis lock TTL is 90 seconds." in tool_messages[0]["content"]


@pytest.mark.anyio
async def test_single_step_allows_six_distinct_productive_tool_calls_without_cap(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    turn_ids = [str(uuid4()) for _ in range(6)]
    for idx, tid in enumerate(turn_ids, start=1):
        mock_redis_client.store[f"thread:{thread_id}:turn:{tid}"] = json.dumps(
            {
                "turn_id": tid,
                "turn_index": idx,
                "user_query": f"Q{idx}",
                "assistant_answer": f"Fact #{idx} verified.",
                "summary": f"Summary {idx}",
            }
        )

    openai_client = _make_openai_mock(monkeypatch)
    # 6 distinct tool calls (> old max_tool_calls=3 / le=5), then autonomous final answer
    openai_client.chat.completions.create.side_effect = [
        *[
            _make_tool_call_stream(
                f"call_{i}",
                "inspect_prev_turns",
                json.dumps({"turn_ids": [tid]}),
            )
            for i, tid in enumerate(turn_ids, start=1)
        ],
        _make_text_stream("All 6 facts verified and synthesized."),
    ]

    router = SingleStepRouter(
        client=openai_client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=mcp,
    )
    res = await router.run(
        SingleStepRequest(
            query="Cross-check all 6 earlier facts.",
            user_id=user_id,
            thread_id=thread_id,
            allowed_tool_names={"inspect_prev_turns"},
        )
    )
    assert len(res.tool_calls) == 6
    assert "All 6 facts verified" in res.model_answer


@pytest.mark.anyio
async def test_single_step_stagnation_guard_warns_then_forces_graceful_final_report(
    monkeypatch: pytest.MonkeyPatch,
    mock_redis_client: SimpleNamespace,
) -> None:
    user_id = uuid4()
    thread_id = str(uuid4())
    same_turn = str(uuid4())
    mock_redis_client.store[f"thread:{thread_id}:turn:{same_turn}"] = json.dumps(
        {
            "turn_id": same_turn,
            "turn_index": 1,
            "user_query": "Q1",
            "assistant_answer": "Unchanged detail.",
            "summary": "S1",
        }
    )

    openai_client = _make_openai_mock(monkeypatch)
    # Model stubbornly repeats exact same call 3 times -> warn on 2nd, block on 3rd -> 4th synthesizes cleanly
    same_args = json.dumps({"turn_ids": [same_turn]})
    openai_client.chat.completions.create.side_effect = [
        _make_tool_call_stream("call_1", "inspect_prev_turns", same_args),
        _make_tool_call_stream("call_2", "inspect_prev_turns", same_args),
        _make_tool_call_stream("call_3", "inspect_prev_turns", same_args),
        _make_text_stream("I found the detail and stopped repeating further lookups."),
    ]

    router = SingleStepRouter(
        client=openai_client,
        retriever=SimpleNamespace(retrieve=AsyncMock(return_value=[])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[])),
        hydrator=SimpleNamespace(hydrate=AsyncMock(return_value=[])),
        mcp_server=mcp,
    )
    res = await router.run(
        SingleStepRequest(
            query="Check turn 1",
            user_id=user_id,
            thread_id=thread_id,
            allowed_tool_names={"inspect_prev_turns"},
        )
    )

    assert len(res.tool_calls) == 3
    assert "stopped repeating" in res.model_answer

    # After 2nd identical call -> STAGNATION ALERT system nudge injected for Round 3
    round3_msgs = openai_client.chat.completions.create.call_args_list[2].kwargs["messages"]
    assert any(
        m.get("role") == "system" and "STAGNATION ALERT" in str(m.get("content"))
        for m in round3_msgs
    )
    # After 3rd identical call -> tools withdrawn on Round 4 and final blocker report prompt injected
    round4_kwargs = openai_client.chat.completions.create.call_args_list[3].kwargs
    assert "tools" not in round4_kwargs
    assert any(
        m.get("role") == "system" and "Tool execution has been halted" in str(m.get("content"))
        for m in round4_kwargs["messages"]
    )


@pytest.mark.anyio
async def test_single_step_applies_adaptive_tool_retrieval_when_more_than_three_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock
    from modules.mcp_server.tool_retrieval.retriever import AdaptiveToolRetriever
    from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore
    from modules.rag.chunkings.schema import AssetMetadata

    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False
    tool_retriever = AdaptiveToolRetriever(
        vector_store=disabled_store,
        bypass_threshold=3,
        max_k=3,
    )

    openai_client = _make_openai_mock(monkeypatch)
    openai_client.chat.completions.create.return_value = _make_text_stream(
        "The diagram shows 3 microservices."
    )

    router = SingleStepRouter(
        client=openai_client,
        mcp_server=mcp,
        tool_retriever=tool_retriever,
    )
    res = await router.run(
        SingleStepRequest(
            query="What does the architecture diagram image show?",
            user_id=uuid4(),
            chunks=[
                RetrievedChunk(
                    chunk_id=uuid4(),
                    score=0.92,
                    chunk_type="image",
                    content="Architecture diagram figure",
                    asset_metadata=AssetMetadata(
                        asset_id=str(uuid4()),
                        asset_key="s3://bucket/diagram.png",
                    ),
                )
            ],
        )
    )

    assert "3 microservices" in res.model_answer
    sent_tools = openai_client.chat.completions.create.await_args.kwargs["tools"]
    # mcp has 5 tools (> 3), so adaptive retriever pruned tools to <= 3 including inspect_image
    assert 1 <= len(sent_tools) <= 3
    sent_names = [t["function"]["name"] for t in sent_tools]
    assert "inspect_image" in sent_names


@pytest.mark.asyncio
async def test_single_step_returns_empty_without_retrieving_when_unpinned() -> None:
    """Convo 2 with 0 pinned docs must not retrieve chunks from Convo 1's docs."""
    retriever = SimpleNamespace(retrieve=AsyncMock())
    reranker = SimpleNamespace(rerank=AsyncMock())
    hydrator = SimpleNamespace(hydrate=AsyncMock())
    router = SingleStepRouter(
        client=SimpleNamespace(),
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        mcp_server=mcp,
    )
    chunks = await router._retrieve_and_hydrate(
        SingleStepRequest(query="what is policy about x?", user_id=uuid4(), document_ids=None)
    )
    assert chunks == []
    retriever.retrieve.assert_not_awaited()
    reranker.rerank.assert_not_awaited()
    hydrator.hydrate.assert_not_awaited()
