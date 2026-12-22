from fastmcp.dependencies import Depends, Shared
from openai import AsyncOpenAI

from core.runtime_config import get_runtime_config
from database.s3_service import S3StorageService
from modules.mcp_server.dependencies import (
    get_llm_client,
    get_s3_service,
    get_tool_request_scope,
    get_vision_guardrail,
)
from modules.mcp_server.resources.image_vision.guardrail import VisionGuardrail
from modules.mcp_server.resources.image_vision.repository import ImageVisionRepository
from modules.mcp_server.resources.image_vision.schema import InspectImageResponse
from modules.mcp_server.schema import ToolRequestScope


class ImageVisionService:
    """Business logic and guardrail enforcement layer for S3 image inspection."""

    def __init__(
        self,
        repo: ImageVisionRepository,
        vision_guardrail: VisionGuardrail | None = None,
        scope: ToolRequestScope | None = None,
    ):
        self._repo = repo
        self._vision_guardrail = vision_guardrail
        self._scope = scope

    async def inspect_image(
        self,
        asset_key: str,
        question: str,
    ) -> InspectImageResponse:
        """Validate image asset scope, fetch/sign from S3, and inspect with the VLM."""
        guardrail = self._vision_guardrail or VisionGuardrail()
        params = guardrail.validate(
            asset_key=asset_key,
            question=question,
            scope=self._scope,
        )

        image_source = await self._repo.resolve_image_for_vlm(params.object_key)
        model_name = get_runtime_config().models_active.main_llm_model
        analysis = await self._repo.analyze_image_with_vlm(
            image_url=image_source,
            question=params.question,
            model_name=model_name,
        )

        return InspectImageResponse(
            asset_key=params.asset_key,
            question=params.question,
            analysis=analysis,
            model_name=model_name,
        )


def get_vision_service(
    s3_service: S3StorageService = Shared(get_s3_service),
    llm_client: AsyncOpenAI = Shared(get_llm_client),
    vision_guardrail: VisionGuardrail = Shared(get_vision_guardrail),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> ImageVisionService:
    """DI provider wiring ImageVisionService for multimodal inspection of S3 image assets."""
    repo = ImageVisionRepository(s3_service=s3_service, llm_client=llm_client)
    return ImageVisionService(
        repo=repo,
        vision_guardrail=vision_guardrail,
        scope=scope,
    )
