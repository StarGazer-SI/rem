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
