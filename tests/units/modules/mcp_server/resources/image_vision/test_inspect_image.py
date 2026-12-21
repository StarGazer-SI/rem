import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from tenacity import wait_none

import modules.mcp_server.resources.image_vision.repository as repo_mod
from database.s3_service import S3StorageService
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.resources.image_vision import (
    ImageVisionRepository,
    ImageVisionService,
    InspectImageResponse,
    VisionGuardrail,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp


def _make_vlm_completion(text: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


@pytest.mark.anyio
class TestVLMImageDeliveryResolution:
    @pytest.mark.parametrize(
        ("url", "expected_private"),
        [
            (None, False),
            ("", False),
            ("https://example.storage.supabase.co/storage/v1/s3", False),
            ("https://storage.mycompany.com", False),
            ("https://52.216.10.1/bucket", False),
            ("http://localhost:9000", True),
            ("http://127.0.0.1:9000", True),
            ("http://0.0.0.0:9000", True),
            ("http://[::1]:9000", True),
            ("http://minio:9000", True),
            ("http://supabase-storage:5000/s3", True),
            ("http://host.docker.internal:9000", True),
            ("http://192.168.1.50:9000", True),
            ("http://10.0.0.12:9000", True),
            ("http://172.16.5.10:9000", True),
            ("http://100.64.0.10:9000", True),
            ("http://minio.default.svc.cluster.local:9000", True),
            ("http://nas.local:9000", True),
        ],
    )
    async def test_is_private_or_local_url_classification(
        self, url: str | None, expected_private: bool
    ) -> None:
        assert repo_mod.is_private_or_local_url(url) is expected_private

    async def test_auto_mode_handles_mixed_local_cloud_and_vpc_topologies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "auto")
        monkeypatch.setattr(
            repo_mod.settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1"
        )
        monkeypatch.setattr(repo_mod.settings, "VLM_PROVIDER_URL", None)

        # LAN/Docker MinIO + Cloud VLM -> inline base64
        for private_s3 in (
            "http://host.docker.internal:9000",
            "http://192.168.1.50:9000",
            "http://supabase-storage:5000/s3",
        ):
            monkeypatch.setattr(repo_mod.settings, "S3_ENDPOINT_URL", private_s3)
            monkeypatch.setattr(repo_mod.settings, "S3_PUBLIC_ENDPOINT_URL", None)
            assert repo_mod.should_inline_vlm_image() is True

        # Internal MinIO + public S3_PUBLIC_ENDPOINT_URL + Cloud VLM -> presigned URL
        monkeypatch.setattr(repo_mod.settings, "S3_ENDPOINT_URL", "http://minio:9000")
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_PUBLIC_ENDPOINT_URL",
            "https://storage.mycompany.com",
        )
        assert repo_mod.should_inline_vlm_image() is False

        # Native AWS S3 (None endpoint) + Cloud VLM -> presigned URL
        monkeypatch.setattr(repo_mod.settings, "S3_ENDPOINT_URL", None)
        monkeypatch.setattr(repo_mod.settings, "S3_PUBLIC_ENDPOINT_URL", None)
        assert repo_mod.should_inline_vlm_image() is False

        # Local/self-hosted inference servers (Ollama, llama.cpp, VPC vLLM) ALWAYS inline base64 in auto mode
        # regardless of whether S3 is local MinIO or public cloud S3 (works air-gapped & avoids URL fetch errors)
        for local_vlm in (
            "http://localhost:11434/v1",
            "http://127.0.0.1:8080/v1",
            "http://host.docker.internal:11434/v1",
            "http://vllm.corp.internal:8000/v1",
        ):
            monkeypatch.setattr(repo_mod.settings, "VLM_PROVIDER_URL", local_vlm)
            monkeypatch.setattr(
                repo_mod.settings, "S3_ENDPOINT_URL", "http://minio.corp.internal:9000"
            )
            assert repo_mod.should_inline_vlm_image() is True

            monkeypatch.setattr(
                repo_mod.settings,
                "S3_ENDPOINT_URL",
                "https://example.storage.supabase.co/storage/v1/s3",
            )
            assert repo_mod.should_inline_vlm_image() is True

        # Explicit overrides always win regardless of URLs
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "base64")
        monkeypatch.setattr(repo_mod.settings, "S3_ENDPOINT_URL", None)
        assert repo_mod.should_inline_vlm_image() is True

        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "presigned_url")
        monkeypatch.setattr(repo_mod.settings, "S3_ENDPOINT_URL", "http://127.0.0.1:9000")
        monkeypatch.setattr(repo_mod.settings, "VLM_PROVIDER_URL", None)
        assert repo_mod.should_inline_vlm_image() is False


@pytest.mark.anyio
class TestInspectImageService:
    async def test_cloud_mode_uses_presigned_url_and_returns_analysis(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "auto")
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        monkeypatch.setattr(repo_mod.settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(
            repo_mod.settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1"
        )
        monkeypatch.setattr(repo_mod.settings, "VLM_PROVIDER_URL", None)
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Bar Q3 is 42.5M and Q4 is 51.0M.")
        )

        asset_key = "s3://project-storage/docs/report/fig1.png"
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id, allowed_asset_keys={asset_key}
        )
        service = ImageVisionService(
            repo=ImageVisionRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
            scope=scope,
        )

        res = await service.inspect_image(
            asset_key=asset_key,
            question="Read the exact Q3 and Q4 bar values.",
        )

        assert isinstance(res, InspectImageResponse)
        assert res.asset_key == asset_key
        assert res.analysis == "Bar Q3 is 42.5M and Q4 is 51.0M."
        mock_s3_client.generate_presigned_url.assert_awaited_once()

        call_kwargs = mock_model_client.chat.completions.create.call_args.kwargs
        user_content = call_kwargs["messages"][1]["content"]
        assert user_content[1]["image_url"]["url"] == (
            "https://s3.example.test/project-storage/test-key"
        )

    async def test_local_mode_inlines_base64_data_uri(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "base64")
        png_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=png_bytes)
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "image/png"}
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Legend shows APAC in blue.")
        )

        asset_key = "s3://project-storage/docs/local_chart.png"
        service = ImageVisionService(
            repo=ImageVisionRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )

        res = await service.inspect_image(
            asset_key=asset_key,
            question="What color represents APAC?",
        )

        assert res.analysis == "Legend shows APAC in blue."
        expected_b64 = base64.b64encode(png_bytes).decode("ascii")
        call_kwargs = mock_model_client.chat.completions.create.call_args.kwargs
        sent_url = call_kwargs["messages"][1]["content"][1]["image_url"]["url"]
        assert sent_url == f"data:image/png;base64,{expected_b64}"

    async def test_local_mode_rejects_oversized_image(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "base64")
        monkeypatch.setattr(repo_mod, "_MAX_IMAGE_BYTES", 10)
        mock_body = MagicMock()
        mock_body.read = AsyncMock(return_value=b"0123456789ABCDEF")
        mock_s3_client.get_object = AsyncMock(
            return_value={"Body": mock_body, "ContentType": "image/png"}
        )

        service = ImageVisionService(
            repo=ImageVisionRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )

        with pytest.raises(ValueError, match="exceeds maximum size"):
            await service.inspect_image(
                asset_key="s3://project-storage/docs/huge.png",
                question="Describe it.",
            )

    async def test_blocks_unlisted_asset_key_in_active_scope(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
    ) -> None:
        user_id = uuid4()
        scope = ToolRequestScope(
            user_id=user_id,
            allowed_asset_keys={"s3://project-storage/docs/allowed.png"},
        )
        service = ImageVisionService(
            repo=ImageVisionRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
            scope=scope,
        )

        with pytest.raises(GuardrailError, match="active retrieved chunks"):
            await service.inspect_image(
                asset_key="s3://project-storage/docs/other.png",
                question="Read this chart.",
            )

    async def test_empty_vlm_reply_returns_safe_fallback(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "presigned_url")
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        monkeypatch.setattr(
            ImageVisionRepository.analyze_image_with_vlm.retry, "wait", wait_none()
        )
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("   ")
        )

        service = ImageVisionService(
            repo=ImageVisionRepository(
                s3_service=S3StorageService(),
                vlm_client=mock_model_client,
            ),
            vision_guardrail=VisionGuardrail(),
        )
        res = await service.inspect_image(
            asset_key="s3://project-storage/docs/blank.png",
            question="Any text?",
        )
        assert "No readable visual details" in res.analysis


@pytest.mark.anyio
class TestInspectImageMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(repo_mod.settings, "VLM_IMAGE_DELIVERY", "auto")
        monkeypatch.setattr(
            repo_mod.settings,
            "S3_ENDPOINT_URL",
            "https://example.storage.supabase.co/storage/v1/s3",
        )
        monkeypatch.setattr(repo_mod.settings, "S3_PUBLIC_ENDPOINT_URL", None)
        monkeypatch.setattr(
            repo_mod.settings, "LLM_PROVIDER_URL", "https://openrouter.ai/api/v1"
        )
        monkeypatch.setattr(repo_mod.settings, "VLM_PROVIDER_URL", None)
        mock_model_client.chat.completions.create = AsyncMock(
            return_value=_make_vlm_completion("Architecture diagram shows 3 layers.")
        )

        asset_key = "s3://project-storage/docs/arch.png"
        user_id = uuid4()
        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "inspect_image" in tools
            tool = tools["inspect_image"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, allowed_asset_keys={asset_key})
            ):
                result = await client.call_tool(
                    "inspect_image",
                    {
                        "asset_key": asset_key,
                        "question": "How many layers are shown?",
                    },
                )

        parsed = InspectImageResponse.model_validate(result.structured_content)
        assert parsed.asset_key == asset_key
        assert parsed.analysis == "Architecture diagram shows 3 layers."

    async def test_tool_blocks_unauthorized_asset_key(
        self,
        mock_s3_client: MagicMock,
        mock_model_client: MagicMock,
    ) -> None:
        user_id = uuid4()
        async with Client(mcp) as client:
            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, allowed_asset_keys={"s3://project-storage/docs/a.png"})
            ):
                with pytest.raises(ToolError, match="active retrieved chunks"):
                    await client.call_tool(
                        "inspect_image",
                        {
                            "asset_key": "s3://project-storage/docs/b.png",
                            "question": "Read it.",
                        },
                    )
