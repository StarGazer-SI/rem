from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import AsyncOpenAI, BadRequestError, LengthFinishReasonError, OpenAIError
from pydantic import BaseModel, SecretStr

import clients.openai_client as openai_module
from clients.openai_client import (
    LOCAL_NO_AUTH_API_KEY,
    VisionCapabilityError,
    close_model_connection,
    create_llm_client,
    get_llm_client,
    init_model_clients,
    is_known_cloud_endpoint,
    probe_model_vision_support,
)
from core.settings import settings


# =======================================================
# Fixture-Backed Unified Multimodal OpenAI Client Tests
# =======================================================


@pytest.mark.anyio
class TestMockedOpenAIClient:
    async def test_happy_fixture_replaces_module_client(self, mock_model_client: MagicMock) -> None:
        assert openai_module.model_client is mock_model_client
        assert get_llm_client() is mock_model_client

    async def test_happy_default_text_completion(self, mock_model_client: MagicMock) -> None:
        messages = [{"role": "user", "content": "Hello"}]

        response = await get_llm_client().chat.completions.create(
            model=settings.MAIN_LLM_MODEL_NAME,
            messages=messages,
        )

        message = response.choices[0].message
        assert message.content == "Send a greeting."
        assert message.tool_calls is None
        mock_model_client.chat.completions.create.assert_awaited_once_with(
            model=settings.MAIN_LLM_MODEL_NAME,
            messages=messages,
        )

    async def test_sad_completion_raises_openai_error(self, mock_model_client: MagicMock) -> None:
        mock_model_client.chat.completions.create.side_effect = OpenAIError("Provider unavailable")

        with pytest.raises(OpenAIError, match="Provider unavailable"):
            await get_llm_client().chat.completions.create(
                model=settings.MAIN_LLM_MODEL_NAME,
                messages=[{"role": "user", "content": "Trigger failure"}],
            )


# =======================================================
# Client Initialization, Auth & Vision Probe Tests
# =======================================================


@pytest.mark.anyio
class TestOpenAIClientConfig:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://openrouter.ai/api/v1", True),
            ("https://api.openai.com/v1", True),
            ("https://my-org.openai.azure.com/openai/v1", True),
            ("http://localhost:11434/v1", False),
            ("http://host.docker.internal:11434/v1", False),
            ("http://ollama:11434/v1", False),
            ("http://192.168.1.50:8000/v1", False),
            ("https://llm.internal.corp/v1", False),
        ],
    )
    def test_cloud_endpoint_detection(self, url: str, expected: bool) -> None:
        assert is_known_cloud_endpoint(url) is expected

    async def test_happy_initializes_with_configured_url_and_secret_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", SecretStr("test-secret-key"))
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)

        try:
            await init_model_clients()
            llm = get_llm_client()
            assert isinstance(llm, AsyncOpenAI)
            assert str(llm.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
            assert llm.api_key == "test-secret-key"
        finally:
            await close_model_connection()

    async def test_edge_local_endpoint_uses_sentinel_when_api_key_is_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "http://localhost:11434/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)

        try:
            await init_model_clients()
            llm = get_llm_client()
            assert isinstance(llm, AsyncOpenAI)
            assert str(llm.base_url).rstrip("/") == "http://localhost:11434/v1"
            assert llm.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await close_model_connection()

    async def test_sad_cloud_endpoint_without_api_key_fails_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", None)
        monkeypatch.setattr(openai_module, "model_client", None)

        with pytest.raises(ValueError, match="LLM_API_KEY is required"):
            await init_model_clients()

        assert openai_module.model_client is None

    async def test_explicit_auth_required_overrides_url_detection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "http://localhost:11434/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", True)
        with pytest.raises(ValueError, match="LLM_API_KEY is required"):
            create_llm_client()

        monkeypatch.setattr(settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setattr(settings, "LLM_API_KEY", None)
        monkeypatch.setattr(settings, "LLM_AUTH_REQUIRED", False)
        client = create_llm_client()
        try:
            assert client.api_key == LOCAL_NO_AUTH_API_KEY
        finally:
            await client.close()

    async def test_vision_probe_passes_and_rejects_text_only_model(self) -> None:
        ok_client = MagicMock()
        ok_client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(choices=[]))
        await probe_model_vision_support("qwen2.5vl:7b", client=ok_client)
        ok_client.chat.completions.create.assert_awaited_once()
        sent_messages = ok_client.chat.completions.create.await_args.kwargs["messages"]
        assert sent_messages[0]["content"][1]["type"] == "image_url"

        bad_client = MagicMock()
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        bad_client.chat.completions.create = AsyncMock(
            side_effect=BadRequestError(
                "model does not support image input",
                response=httpx.Response(400, request=req),
                body={"error": "no vision"},
            )
        )
        with pytest.raises(VisionCapabilityError, match="does not support vision"):
            await probe_model_vision_support("llama3.1:8b", client=bad_client)


class TestStructuredCompletionRecovery:
    """Model-agnostic structured output recovery (reasoning models + json_object fallback)."""

    def test_optional_reasoning_kwargs_and_resolved_router_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", None)
        assert openai_module.optional_reasoning_kwargs() == {}

        monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", "low")
        assert openai_module.optional_reasoning_kwargs() == {"reasoning_effort": "low"}
        assert openai_module.optional_reasoning_kwargs("none") == {"reasoning_effort": "none"}

        monkeypatch.setattr(settings, "MAIN_LLM_MODEL_NAME", "main-model")
        monkeypatch.setattr(settings, "ROUTER_LLM_MODEL_NAME", None)
        assert settings.resolved_router_model_name == "main-model"

        monkeypatch.setattr(settings, "ROUTER_LLM_MODEL_NAME", "fast-router-model")
        assert settings.resolved_router_model_name == "fast-router-model"

    @pytest.mark.asyncio
    async def test_parse_structured_recovers_from_length_finish_reason_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _SampleWire(BaseModel):
            answer: str

        monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", None)
        monkeypatch.setattr(settings, "LLM_STRUCTURED_MAX_TOKENS_CAP", 4096)

        truncated_completion = MagicMock()
        parsed_ok = _SampleWire(answer="ok")
        ok_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed_ok, content='{"answer":"ok"}'))]
        )

        mock_client = MagicMock()
        mock_client.chat.completions.parse = AsyncMock(
            side_effect=[
                LengthFinishReasonError(completion=truncated_completion),
                ok_resp,
            ]
        )

        parsed, _ = await openai_module.parse_structured_completion(
            mock_client,
            model="any-reasoning-model",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            response_format=_SampleWire,
            fallback_system_instruction="sys json",
            max_tokens=512,
        )
        assert parsed == parsed_ok
        assert mock_client.chat.completions.parse.await_count == 2
        first_call = mock_client.chat.completions.parse.await_args_list[0].kwargs
        second_call = mock_client.chat.completions.parse.await_args_list[1].kwargs
        assert first_call["max_tokens"] == 512
        assert second_call["max_tokens"] == 2048
        assert "reasoning_effort" not in first_call

    @pytest.mark.asyncio
    async def test_parse_structured_strips_rejected_reasoning_effort_and_falls_back_to_json_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _SampleWire(BaseModel):
            answer: str

        monkeypatch.setattr(settings, "LLM_REASONING_EFFORT", "none")
        req = httpx.Request("POST", "https://example.test/v1/chat/completions")
        bad_req = BadRequestError(
            "unsupported param",
            response=httpx.Response(400, request=req),
            body={"error": "unsupported"},
        )

        mock_client = MagicMock()
        mock_client.chat.completions.parse = AsyncMock(side_effect=[bad_req, bad_req])
        mock_client.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"answer":"fallback-ok"}'),
                    )
                ]
            )
        )

        parsed, raw = await openai_module.parse_structured_completion(
            mock_client,
            model="local-llama",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            response_format=_SampleWire,
            fallback_system_instruction="sys json",
            max_tokens=1024,
        )
        assert parsed is None
        assert raw == '{"answer":"fallback-ok"}'
        assert mock_client.chat.completions.parse.await_args_list[0].kwargs["reasoning_effort"] == "none"
        assert "reasoning_effort" not in mock_client.chat.completions.parse.await_args_list[1].kwargs
        assert mock_client.chat.completions.create.await_count == 1
