from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from pydantic import ValidationError
from tenacity import wait_none

import modules.router.personal_chat.snapshot as snapshot_mod
from modules.model_memory.personal_chat.schema import MemoryTurnSummary
from modules.router.personal_chat.query_router import QueryRouter
from modules.router.personal_chat.schema import PipelineRoute, SnapshotRequest, SnapshotResponse
from modules.router.personal_chat.snapshot import _BASE_INSTRUCTION, _FALLBACK_REPLY, SnapshotRouter


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_completion(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def make_timeout_error() -> APITimeoutError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return APITimeoutError(request=req)


def make_rate_limit_error() -> RateLimitError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return RateLimitError("429", response=httpx.Response(429, request=req), body=None)


def make_server_error() -> InternalServerError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return InternalServerError("503", response=httpx.Response(503, request=req), body=None)


def make_connection_error() -> APIConnectionError:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return APIConnectionError(request=req)


@pytest.fixture
def mock_openai_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    create_mock = AsyncMock()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock))
    )
    monkeypatch.setattr(SnapshotRouter._chat.retry, "wait", wait_none())
    monkeypatch.setattr(SnapshotRouter._chat_stream.retry, "wait", wait_none())
    return client


@pytest.fixture
def snapshot_router(mock_openai_client: SimpleNamespace) -> SnapshotRouter:
    return SnapshotRouter(client=mock_openai_client)


# ---------------------------------------------------------------------------
# Schema Validation
# ---------------------------------------------------------------------------


class TestSnapshotSchemas:
    def test_clean_query_handles_none_blank_and_whitespace(self) -> None:
        assert SnapshotRequest().query is None
        assert SnapshotRequest(query="   \n\t ").query is None
        assert SnapshotRequest(query="  Hello!  ").query == "Hello!"

    def test_prev_turn_summaries_allows_up_to_three_and_rejects_four(self) -> None:
        valid = SnapshotRequest(query="hi", prev_turn_summaries=["t1", "t2", "t3"])
        assert len(valid.prev_turn_summaries) == 3
        with pytest.raises(ValidationError):
            SnapshotRequest(query="hi", prev_turn_summaries=["t1", "t2", "t3", "t4"])


# ---------------------------------------------------------------------------
# SnapshotRouter Core Behavior
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestSnapshotRouter:
    def test_default_constructor_reuses_shared_model_client_and_valid_temperature(
        self, mock_model_client
    ) -> None:
        router = SnapshotRouter()
        assert router.client is mock_model_client
        assert 0.0 <= router.temperature <= 2.0

    def test_query_router_reuses_shared_llm_client_without_duplication(
        self, mock_model_client
    ) -> None:
        qr = QueryRouter()
        assert qr.client is mock_model_client

    async def test_happy_turn_one_without_history_omits_history_block(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
    ) -> None:
        mock_openai_client.chat.completions.create.return_value = make_completion(
            "Good morning! How can I help?"
        )

        res = await snapshot_router.snapshot(SnapshotRequest(query="Good morning!"))

        assert isinstance(res, SnapshotResponse)
        assert res.route is PipelineRoute.SNAPSHOT
        assert res.model_answer == "Good morning! How can I help?"
        assert res.latency_ms >= 0.0

        kwargs = mock_openai_client.chat.completions.create.await_args.kwargs
        assert kwargs["messages"][0]["content"] == _BASE_INSTRUCTION
        assert kwargs["messages"][1] == {"role": "user", "content": "Good morning!"}
        assert kwargs["temperature"] == snapshot_router.temperature
        assert kwargs["max_tokens"] == snapshot_router.max_tokens

    async def test_happy_handles_one_turn_two_turns_and_conversation_summary(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
    ) -> None:
        mock_openai_client.chat.completions.create.return_value = make_completion("Sure!")

        # 1 previous turn (Turn 2 — must not raise IndexError)
        await snapshot_router.snapshot(
            SnapshotRequest(
                query="Thanks!",
                prev_turn_summaries=["Discussed remote work policy."],
            )
        )
        sys_msg_1 = mock_openai_client.chat.completions.create.await_args.kwargs[
            "messages"
        ][0]["content"]
        assert "Earlier Topic Context:\n- Discussed remote work policy." in sys_msg_1
        assert "Last turn:" not in sys_msg_1
        assert "Previous turn:" not in sys_msg_1

        # 2 previous turns + conversation summary
        await snapshot_router.snapshot(
            SnapshotRequest(
                query="Good afternoon!",
                conversation_summary="User is updating HR travel policy docs.",
                prev_turn_summaries=["Asked about hotel limits.", "Reviewed flight rules."],
            )
        )
        sys_msg_2 = mock_openai_client.chat.completions.create.await_args.kwargs[
            "messages"
        ][0]["content"]
        assert "Earlier context summary: User is updating HR travel policy docs." in sys_msg_2
        assert "- Asked about hotel limits." in sys_msg_2
        assert "- Reviewed flight rules." in sys_msg_2

    @pytest.mark.parametrize("empty_query", [None, "", "   "])
    async def test_edge_empty_query_returns_fallback_without_calling_api(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
        empty_query: str | None,
    ) -> None:
        res = await snapshot_router.snapshot(SnapshotRequest(query=empty_query))

        assert res.route is PipelineRoute.SNAPSHOT
        assert res.model_answer == _FALLBACK_REPLY
        mock_openai_client.chat.completions.create.assert_not_awaited()

    async def test_retries_transient_errors_and_recovers(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
    ) -> None:
        mock_openai_client.chat.completions.create.side_effect = [
            make_timeout_error(),
            make_rate_limit_error(),
            make_server_error(),
            make_completion("Hi there!"),
        ]

        res = await snapshot_router.snapshot(SnapshotRequest(query="Hi"))

        assert res.model_answer == "Hi there!"
        assert mock_openai_client.chat.completions.create.await_count == 4

    async def test_sad_exhausted_retries_or_empty_choices_returns_fallback_reply(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
    ) -> None:
        mock_openai_client.chat.completions.create.side_effect = make_connection_error()
        res_err = await snapshot_router.snapshot(SnapshotRequest(query="Hello"))
        assert mock_openai_client.chat.completions.create.await_count == 4
        assert res_err.model_answer == _FALLBACK_REPLY

        mock_openai_client.chat.completions.create.side_effect = None
        mock_openai_client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        res_empty = await snapshot_router.snapshot(SnapshotRequest(query="Hello"))
        assert res_empty.model_answer == _FALLBACK_REPLY


    async def test_three_recent_turns_and_custom_instructions_in_stream_snapshot(
        self,
        snapshot_router: SnapshotRouter,
        mock_openai_client: SimpleNamespace,
    ) -> None:
        async def _fake_stream():
            for piece in ["Hello ", "from ", "stream!"]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
                )

        mock_openai_client.chat.completions.create.return_value = _fake_stream()
        turns = [
            MemoryTurnSummary(
                turn_id=f"t-{i}",
                turn_index=i,
                summary=f"Turn {i} summary",
                user_query=f"Q{i}",
                assistant_answer=f"A{i}",
            )
            for i in (1, 2, 3)
        ]

        events = [
            ev
            async for ev in snapshot_router.stream_snapshot(
                SnapshotRequest(
                    query="Quick recap?",
                    recent_turns=turns,
                    custom_instructions="Keep answers under 1 sentence.",
                )
            )
        ]

        token_deltas = [ev.data["delta"] for ev in events if ev.event == "token"]
        assert token_deltas == ["Hello ", "from ", "stream!"]
        assert events[-1].event == "done"
        assert events[-1].data["model_answer"] == "Hello from stream!"

        sent_messages = mock_openai_client.chat.completions.create.await_args.kwargs[
            "messages"
        ]
        sys_prompt = sent_messages[0]["content"]
        assert "Keep answers under 1 sentence." in sys_prompt
        assert "Turn #1:" not in sys_prompt
        # Zone 2: raw turns emitted as append-only alternating user/assistant messages for KV-cache hits
        assert sent_messages[1] == {"role": "user", "content": "Q1"}
        assert sent_messages[2] == {"role": "assistant", "content": "A1"}
        assert sent_messages[5] == {"role": "user", "content": "Q3"}
        assert sent_messages[6] == {"role": "assistant", "content": "A3"}
        assert sent_messages[7] == {"role": "user", "content": "Quick recap?"}
