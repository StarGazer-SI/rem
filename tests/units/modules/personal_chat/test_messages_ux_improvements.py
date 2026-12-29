from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from exceptions.app_exception import NotFoundException
from modules.model_memory.personal_chat.schema import MemoryTurnSummary
from modules.personal_chat.agent.orchestrator import (
    _sanitize_done_payload_for_client,
    format_client_step_event,
)
from modules.personal_chat.agent.run_manager import BufferedRunEvent
from modules.personal_chat.chat.service import ChatService
from modules.router.personal_chat import agentic, child_labourer, multi_step, single_step, snapshot


def test_buffered_run_event_omits_route_when_none() -> None:
    ev = BufferedRunEvent(seq=1, event="token", route=None, data={"delta": "hi"})
    wire = ev.to_wire_payload()
    assert wire == {"seq": 1, "event": "token", "data": {"delta": "hi"}}
    assert "route" not in wire


def test_format_client_step_event_hides_raw_tool_names() -> None:
    started = format_client_step_event(
        "step_started",
        {"tool_name": "run_duckdb_sql", "arguments": {"sql": "SELECT * FROM t"}},
    )
    assert started == {"label": "Reading table..."}
    assert "run_duckdb_sql" not in str(started)
    assert "SELECT" not in str(started)

    completed = format_client_step_event(
        "step_completed",
        {"tool_name": "run_duckdb_sql", "success": True, "latency_ms": 42.5},
    )
    assert completed == {
        "label": "Finished reading table",
        "success": True,
        "latency_ms": 42.5,
    }
    assert "run_duckdb_sql" not in str(completed)

    assert format_client_step_event("step_started", {"tool_name": "inspect_image"}) == {
        "label": "Inspecting image..."
    }
    assert format_client_step_event(
        "step_started", {"tool_name": "search_document_chunks"}
    ) == {"label": "Searching documents..."}
    assert format_client_step_event(
        "step_started", {"tool_name": "inspect_prev_turns"}
    ) == {"label": "Reviewing earlier conversation..."}
    assert format_client_step_event(
        "step_started", {"tool_name": "custom_jira_fetch_issue"}
    ) == {"label": "Using connected tool..."}


def test_sanitize_done_payload_includes_timestamps_and_strips_route() -> None:
    u_ts = datetime(2026, 12, 21, 2, 30, 0, tzinfo=timezone.utc)
    a_ts = datetime(2026, 12, 21, 2, 30, 3, tzinfo=timezone.utc)
    out = _sanitize_done_payload_for_client(
        {
            "route": "single_step",
            "router_reason": "doc lookup",
            "tool_traces": [{"tool_name": "run_duckdb_sql"}],
            "plan": {"steps": []},
            "sub_queries": ["q1"],
            "status": "completed",
            "grounded": True,
        },
        run_id=uuid4(),
        conversation_id=uuid4(),
        user_message_id=uuid4(),
        assistant_message_id=uuid4(),
        user_message_created_at=u_ts,
        assistant_message_created_at=a_ts,
        final_answer="Done.",
    )
    assert "route" not in out
    assert "router_reason" not in out
    assert "tool_traces" not in out
    assert "plan" not in out
    assert "sub_queries" not in out
    assert out["user_message_created_at"] == u_ts.isoformat()
    assert out["assistant_message_created_at"] == a_ts.isoformat()
    assert out["created_at"] == a_ts.isoformat()
    assert out["model_answer"] == "Done."
    assert out["grounded"] is True


def test_prompts_enforce_internal_non_disclosure_and_snapshot_hides_turn_numbers() -> None:
    history = snapshot.SnapshotRouter._build_history(
        prev_turn_summaries=None,
        conversation_summary=None,
        recent_turns=[
            MemoryTurnSummary(
                turn_id=str(uuid4()),
                turn_index=1,
                summary="User introduced themselves as Alex.",
                user_query="Hi, my name is Alex",
                assistant_answer="Nice to meet you, Alex!",
            )
        ],
    )
    assert history is not None
    assert "Turn #1" not in history
    assert "User: Hi, my name is Alex" in history

    assert "Turn #1" in snapshot._BASE_INSTRUCTION and "NEVER" in snapshot._BASE_INSTRUCTION
    assert "single_step" not in single_step._GROUNDED_SYSTEM_DIRECTIVE
    assert "INTERNAL NON-DISCLOSURE" in single_step._GROUNDED_SYSTEM_DIRECTIVE
    assert "multi_step" not in multi_step._MULTI_STEP_SYNTHESIS_PROMPT
    assert "INTERNAL NON-DISCLOSURE" in multi_step._MULTI_STEP_SYNTHESIS_PROMPT
    assert "agentic workflow" not in agentic._SYNTHESIS_SYSTEM_PROMPT
    assert "INTERNAL NON-DISCLOSURE" in agentic._SYNTHESIS_SYSTEM_PROMPT
    assert "run_duckdb_sql" in child_labourer._PLAN_STEP_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_get_message_outline_truncates_and_preserves_order() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    m1, m2 = uuid4(), uuid4()
    t1 = datetime(2026, 12, 21, 1, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 21, 1, 5, 0, tzinfo=timezone.utc)

    repo = MagicMock()
    repo.get_conversation_by_id = AsyncMock(
        return_value=SimpleNamespace(id=conv_id, active_leaf_message_id=m2)
    )
    repo.list_active_branch_user_outline = AsyncMock(
        return_value=[
            (m1, 1, "  First   question   about   policy  ", t1),
            (m2, 2, "A" * 50, t2),
        ]
    )

    service = ChatService(repo=repo)
    res = await service.get_message_outline(
        owner_user_id=user_id,
        conversation_id=conv_id,
        limit=50,
        preview_chars=25,
    )

    assert res.conversation_id == conv_id
    assert len(res.items) == 2
    assert res.items[0].id == m1
    assert res.items[0].turn_index == 1
    assert res.items[0].preview == "First question about pol…"
    assert len(res.items[0].preview) == 25
    assert res.items[0].created_at == t1
    assert res.items[1].id == m2
    assert res.items[1].preview.endswith("…")
    assert len(res.items[1].preview) <= 25


@pytest.mark.asyncio
async def test_list_messages_around_message_id_raises_404_when_missing() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    target_id = uuid4()

    repo = MagicMock()
    repo.get_conversation_by_id = AsyncMock(
        return_value=SimpleNamespace(id=conv_id, active_leaf_message_id=uuid4())
    )
    repo.list_active_branch_messages_page = AsyncMock(return_value=([], {}, False))

    service = ChatService(repo=repo)
    with pytest.raises(NotFoundException) as exc_info:
        await service.list_messages(
            owner_user_id=user_id,
            conversation_id=conv_id,
            around_message_id=target_id,
        )
    assert exc_info.value.error_code == "MESSAGE_NOT_FOUND"
    repo.list_active_branch_messages_page.assert_awaited_once()
    assert (
        repo.list_active_branch_messages_page.await_args.kwargs["around_message_id"]
        == target_id
    )


def test_chat_request_schemas_remove_max_tool_calls_and_max_steps_but_ignore_legacy_keys() -> None:
    from modules.personal_chat.agent.schema import (
        RegenerateMessageRequest,
        SendChatMessageRequest,
    )
    from modules.router.personal_chat.schema import (
        MultiStepRequest,
        RouterDispatchRequest,
        SingleStepRequest,
    )

    for cls in (
        SendChatMessageRequest,
        RegenerateMessageRequest,
        SingleStepRequest,
        MultiStepRequest,
        RouterDispatchRequest,
    ):
        assert "max_tool_calls" not in cls.model_fields
        assert "max_steps" not in cls.model_fields

    # Stale clients still sending camelCase legacy fields during rollout must not fail validation
    parsed_send = SendChatMessageRequest.model_validate(
        {"content": "Hello", "stream": True, "maxToolCalls": 3, "maxSteps": 6}
    )
    assert parsed_send.content == "Hello"
    assert not hasattr(parsed_send, "max_tool_calls")
    assert not hasattr(parsed_send, "max_steps")

    parsed_regen = RegenerateMessageRequest.model_validate(
        {"stream": False, "maxToolCalls": 2, "maxSteps": 4}
    )
    assert parsed_regen.stream is False


def test_all_user_facing_prompts_enforce_strict_non_disclosure_and_strip_internal_ids_in_synthesis() -> None:
    from modules.coworkspace.coauthor_agent import _COAUTHOR_SYSTEM_PROMPT
    from modules.model_memory.personal_chat.schema import (
        MemoryReadContext,
        MemoryTurnPointer,
        TopicBrief,
    )
    from modules.rag.corrective_retrieval.schema import (
        CoWorkDraftSummary,
        DocumentManifestEntry,
        SourceManifest,
        SourceTableSummary,
    )
    from modules.rag.chunkings.schema import AssetMetadata, TabularTableMeta
    from modules.rag.retriever.schema import RetrievedChunk
    from modules.router.guardrails import INTERNAL_NON_DISCLOSURE_RULE
    from modules.router.personal_chat.schema import ChildLabourerOutput, SingleStepRequest
    from shares.route_enums import PipelineRoute

    # 1. Every user-facing prompt embeds the canonical INTERNAL_NON_DISCLOSURE_RULE
    for prompt in (
        snapshot._BASE_INSTRUCTION,
        single_step._GROUNDED_SYSTEM_DIRECTIVE,
        multi_step._MULTI_STEP_SYNTHESIS_PROMPT,
        agentic._SYNTHESIS_SYSTEM_PROMPT,
        agentic._SUPERVISOR_PLAN_PROMPT,
        child_labourer._PLAN_STEP_SYSTEM_PROMPT,
        child_labourer._ACT_SYSTEM_PROMPT,
        _COAUTHOR_SYSTEM_PROMPT,
    ):
        assert INTERNAL_NON_DISCLOSURE_RULE in prompt

    # ChildLabourer must NEVER instruct the model to preserve raw system IDs in draft_answer
    assert "preserving exact numbers, dates, IDs" not in child_labourer._PLAN_STEP_SYSTEM_PROMPT
    # Verify prompts explicitly reject internal leaks
    assert "document_id" in child_labourer._VERIFY_SYSTEM_PROMPT
    assert "leak internal backend IDs" in agentic._SUPERVISOR_VERIFY_PROMPT

    # 2. Snapshot history strips 'Turn #N:' prefixes and turn labels from summaries
    snap_hist = snapshot.SnapshotRouter._build_history(
        prev_turn_summaries=["Turn #2: User prefers bullet points."],
        conversation_summary="Turn #1: Budget is $50k. Turn #2: Approved by CFO.",
        recent_turns=None,
    )
    assert snap_hist is not None
    assert "Turn #1" not in snap_hist
    assert "Turn #2" not in snap_hist
    assert "Last turn:" not in snap_hist
    assert "Budget is $50k." in snap_hist

    # 3. SourceManifest strips document_id and raw duckdb_table_name when include_internal_ids=False
    doc_id = uuid4()
    draft_id = uuid4()
    manifest = SourceManifest(
        documents=[
            DocumentManifestEntry(
                document_id=doc_id,
                filename="Q4_Budget.xlsx",
                file_type="xlsx",
                tables=[
                    SourceTableSummary(
                        sheet_name="Revenue",
                        duckdb_table_name="tbl_q4_secret_123",
                        row_count=42,
                        columns=["region", "amount"],
                    )
                ],
            )
        ],
        cowork_drafts=[
            CoWorkDraftSummary(
                document_id=draft_id,
                title="Executive Summary",
                status="draft",
                current_version=2,
            )
        ],
    )
    public_manifest = manifest.to_prompt_block(include_internal_ids=False)
    assert "Q4_Budget.xlsx" in public_manifest
    assert "Revenue" in public_manifest
    assert "Executive Summary" in public_manifest
    assert str(doc_id) not in public_manifest
    assert str(draft_id) not in public_manifest
    assert "document_id=" not in public_manifest
    assert "tbl_q4_secret_123" not in public_manifest

    # 4. SingleStep memory & chunk formatters omit Turn #N, UUIDs, duckdb_table, s3_asset_key when include_internal_ids=False
    turn_uuid = str(uuid4())
    chunk_uuid = uuid4()
    req = SingleStepRequest(
        query="Summarize budget",
        memory_context=MemoryReadContext(
            route=PipelineRoute.SINGLE_STEP,
            topic_briefs=[
                TopicBrief(
                    id=uuid4(),
                    conversation_id=uuid4(),
                    title="Budget",
                    summary_brief="Turn #1: Target is $1M.",
                )
            ],
            recent_turns=[
                MemoryTurnSummary(
                    turn_id=turn_uuid,
                    turn_index=3,
                    summary="Turn #3: Confirmed target.",
                    user_query="Confirm target",
                    assistant_answer="Confirmed $1M.",
                )
            ],
            relevant_turns=[
                MemoryTurnPointer(
                    turn_id=turn_uuid,
                    turn_index=1,
                    summary="Turn #1: Initial target set.",
                )
            ],
        ),
    )
    public_mem = single_step.SingleStepRouter._format_memory_section(
        req, include_internal_ids=False
    )
    assert turn_uuid not in public_mem
    assert "Turn #1" not in public_mem
    assert "Turn #3" not in public_mem
    assert "inspect_prev_turns" not in public_mem
    assert "Target is $1M." in public_mem

    chunk = RetrievedChunk(
        chunk_id=chunk_uuid,
        document_id=doc_id,
        score=0.92,
        content="Revenue reached $1.2M.",
        embed_text="Revenue reached $1.2M.",
        chunk_type="table",
        source="Q4_Budget.xlsx",
        page=1,
        tabular_schema=TabularTableMeta(
            duckdb_table_name="tbl_q4_secret_123",
            columns_schema=[{"name": "region"}, {"name": "amount"}],
        ),
        asset_metadata=AssetMetadata(
            asset_id="chart_1",
            asset_key="s3://bucket/private/chart_1.png",
        ),
    )
    public_chunks = single_step.SingleStepRouter._format_chunks_section(
        [chunk], include_internal_ids=False
    )
    assert str(chunk_uuid) not in public_chunks
    assert "chunk_id=" not in public_chunks
    assert "tbl_q4_secret_123" not in public_chunks
    assert "s3://bucket/private/chart_1.png" not in public_chunks
    assert "Revenue reached $1.2M." in public_chunks

    # 5. Agentic worker summary strips task_id / status / cycles when include_internal_ids=False
    worker_out = ChildLabourerOutput(
        task_id="t1_research_secret",
        title="Financial Analysis",
        status="succeeded",
        output="Revenue rose 18%.",
        cycles_used=3,
        verification_passed=True,
    )
    public_workers = agentic._format_worker_results_summary(
        {"t1_research_secret": worker_out},
        include_internal_ids=False,
    )
    assert "t1_research_secret" not in public_workers
    assert "cycles=" not in public_workers
    assert "Financial Analysis" in public_workers
    assert "Revenue rose 18%." in public_workers
