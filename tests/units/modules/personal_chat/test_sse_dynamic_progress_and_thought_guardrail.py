from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from openai import BadRequestError
import pytest

from clients import openai_client
from clients.openai_client import (
    create_chat_stream_with_fallback,
    extract_reasoning_delta,
)
from modules.personal_chat.agent.orchestrator import format_client_step_event
from modules.personal_chat.agent.thought_sanitizer import (
    StreamingThoughtSanitizer,
    sanitize_thought_text,
    sanitize_user_intent,
)


def _make_bad_request_error(msg: str = "Unsupported parameter: thinking_config") -> BadRequestError:
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    resp = httpx.Response(400, request=req, json={"error": {"message": msg}})
    return BadRequestError(msg, response=resp, body={"error": {"message": msg}})


class TestStreamingThoughtSanitizer:
    def test_redacts_uuid_split_across_multiple_stream_chunks(self) -> None:
        sanitizer = StreamingThoughtSanitizer()
        out = ""
        # UUID and key split across 4 arbitrary SSE chunks
        chunks = [
            "Checking docum",
            "ent_id=550e8400-e29b-",
            "41d4-a716-446655440000 ",
            "for Q3 revenue figures.\n",
        ]
        for chunk in chunks:
            out += sanitizer.feed(chunk)
        out += sanitizer.flush()

        assert "550e8400" not in out
        assert "446655440000" not in out
        assert "document_id" not in out.lower()
        assert "ID" in out
        assert "Q3 revenue figures" in out

    def test_humanizes_internal_tools_sql_and_paths(self) -> None:
        raw = (
            "I should call run_duckdb_sql with `SELECT sum(rev) FROM tbl_9f8a7b6c` "
            "and check s3://bucket/uploads/abc12345/report.pdf using search_document_chunks."
        )
        cleaned = sanitize_thought_text(raw)

        assert "run_duckdb_sql" not in cleaned
        assert "SELECT" not in cleaned
        assert "tbl_9f8a7b6c" not in cleaned
        assert "s3://" not in cleaned
        assert "search_document_chunks" not in cleaned
        assert "analyzing the spreadsheet" in cleaned
        assert "searching your documents" in cleaned

    def test_drops_meta_prompt_leak_sentences_while_keeping_clean_neighbors(self) -> None:
        raw = (
            "The system prompt says I must not reveal internal IDs or EndGoalContract criteria. "
            "Let me compare Q3 operating margin against Q2 targets. "
            "ChildLabourer needs to satisfy validation_criteria via LangGraph checkpointer."
        )
        cleaned = sanitize_thought_text(raw)

        assert "system prompt" not in cleaned.lower()
        assert "endgoalcontract" not in cleaned.lower()
        assert "childlabourer" not in cleaned.lower()
        assert "langgraph" not in cleaned.lower()
        assert "compare Q3 operating margin against Q2 targets" in cleaned

    def test_enforces_max_total_chars_budget(self) -> None:
        sanitizer = StreamingThoughtSanitizer(max_total_chars=80)
        emitted = ""
        for idx in range(20):
            emitted += sanitizer.feed(f"Comparing revenue metric number {idx} across reports. ")
        emitted += sanitizer.flush()

        assert len(emitted) <= 80
        assert sanitizer.exhausted is True

    def test_sanitize_user_intent_falls_back_to_none_on_pure_leak(self) -> None:
        assert (
            sanitize_user_intent(
                "Following system prompt EndGoalContract via LangGraph checkpointer"
            )
            is None
        )
        clean = sanitize_user_intent("Comparing Q3 margins in report.pdf")
        assert clean == "Comparing Q3 margins in report.pdf"


class TestFormatClientStepEvent:
    def test_retrieval_step_shows_files_and_match_summary_instead_of_working(self) -> None:
        started = format_client_step_event(
            "step_started",
            {
                "step": "retrieval",
                "doc_filenames": ["Q3_Report.pdf", "Budget.xlsx"],
                "doc_count": 3,
                "sub_query_count": 2,
            },
        )
        assert "Working" not in started["label"]
        assert "Q3_Report.pdf" in started["label"]
        assert started["detail"] == "Running 2 focused lookups"
        assert started["sources"] == ["Q3_Report.pdf", "Budget.xlsx"]

        completed = format_client_step_event(
            "step_completed",
            {
                "step": "retrieval",
                "chunk_count": 6,
                "source_filenames": ["Q3_Report.pdf"],
                "pages": [11, 4],
                "latency_ms": 420.5,
            },
        )
        assert completed["label"] == "Found 6 relevant passages in Q3_Report.pdf"
        assert completed["detail"] == "Pages 4, 11"
        assert completed["latency_ms"] == 420.5

    def test_planner_uses_sanitized_intent_and_falls_back_cleanly(self) -> None:
        with_intent = format_client_step_event(
            "step_completed",
            {
                "step": "supervisor_plan",
                "cycle": 1,
                "decision": "dispatch",
                "user_facing_intent": "Checking Q3 revenue variance and drafting the summary",
                "task_titles": ["Q3 Revenue Check"],
            },
        )
        assert with_intent["label"] == "Checking Q3 revenue variance and drafting the summary"
        assert with_intent["detail"] == "Q3 Revenue Check"

        # If planner leaks system prompt talk in user_facing_intent, drop it & fall back to Option 1
        leaked = format_client_step_event(
            "step_completed",
            {
                "step": "supervisor_plan",
                "cycle": 1,
                "decision": "dispatch",
                "user_facing_intent": "Checking EndGoalContract validation_criteria via ChildLabourer",
                "task_titles": ["Review Q3 revenue"],
            },
        )
        assert "EndGoalContract" not in leaked["label"]
        assert "Review Q3 revenue" in leaked["label"]

    def test_tool_call_enriches_query_without_leaking_ids(self) -> None:
        ev = format_client_step_event(
            "step_started",
            {
                "step": "tool_call",
                "tool_name": "web_search",
                "arguments": {"query": "IFRS 16 lease accounting"},
            },
        )
        assert ev["label"] == 'Searching the web for "IFRS 16 lease accounting"…'


class TestThinkingStreamFallbackAndExtraction:
    @pytest.mark.asyncio
    async def test_falls_back_cleanly_on_bad_request_and_caches_unsupported_model(self) -> None:
        openai_client._UNSUPPORTED_THINKING_STREAM_MODELS.clear()
        sentinel_stream = object()
        create_mock = AsyncMock(
            side_effect=[_make_bad_request_error(), sentinel_stream, sentinel_stream]
        )
        fake_client = SimpleNamespace(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)),
        )

        # First call attempts extra_body thinking_config, catches BadRequestError, retries cleanly.
        res1 = await create_chat_stream_with_fallback(
            fake_client,  # type: ignore[arg-type]
            model="gemini-2.0-flash-lite",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.2,
            max_tokens=512,
            timeout=10.0,
            enable_thinking=True,
        )
        assert res1 is sentinel_stream
        assert create_mock.await_count == 2
        assert "extra_body" in create_mock.await_args_list[0].kwargs
        assert "extra_body" not in create_mock.await_args_list[1].kwargs

        # Second call for the same (base_url, model) skips thinking kwargs immediately (only 1 call).
        res2 = await create_chat_stream_with_fallback(
            fake_client,  # type: ignore[arg-type]
            model="gemini-2.0-flash-lite",
            messages=[{"role": "user", "content": "hi again"}],
            temperature=0.2,
            max_tokens=512,
            timeout=10.0,
            enable_thinking=True,
        )
        assert res2 is sentinel_stream
        assert create_mock.await_count == 3
        assert "extra_body" not in create_mock.await_args_list[2].kwargs

        openai_client._UNSUPPORTED_THINKING_STREAM_MODELS.clear()

    def test_extract_reasoning_delta_handles_all_provider_shapes_safely(self) -> None:
        assert extract_reasoning_delta(None) is None
        assert extract_reasoning_delta(SimpleNamespace(reasoning_content="step A")) == "step A"
        assert extract_reasoning_delta(SimpleNamespace(reasoning="step B")) == "step B"
        assert (
            extract_reasoning_delta(
                SimpleNamespace(model_extra={"reasoning_content": "step C"})
            )
            == "step C"
        )
        assert (
            extract_reasoning_delta(
                SimpleNamespace(
                    model_extra={
                        "reasoning_details": [
                            {"type": "reasoning.summary", "summary": "part 1 "},
                            {"type": "reasoning.text", "text": "part 2"},
                        ]
                    }
                )
            )
            == "part 1 part 2"
        )
