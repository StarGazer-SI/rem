import base64
import mimetypes

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import VisionCapabilityError, is_vision_unsupported_error
from core.runtime_config import get_runtime_config
from core.settings import settings
from database.s3_service import S3StorageService
from utils.network import is_private_or_local_url, requires_base64_image_delivery

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap for inline base64 images
_VISION_SYSTEM_INSTRUCTION = (
    "Inspect the provided image and answer the question strictly from what is "
    "visibly present. Be concise and factual. Never guess or fabricate unreadable "
    "text, numbers, or labels."
)


def should_inline_image(
    provider_url: str | None = None,
    *,
    delivery_mode: str | None = None,
) -> bool:
    """Resolve whether images should be sent as inline base64 or presigned URLs.

    - ``"base64"``: always inline.
    - ``"presigned_url"``: always send presigned URLs.
    - ``"auto"``: environment- and provider-agnostic resolution — inline base64 whenever:
      1. The target provider requires data URIs (e.g., Google Gemini, Vertex AI, Anthropic),
      2. The target provider is local/self-hosted/private (e.g., Ollama, llama.cpp, LM Studio,
         local vLLM — avoids outbound HTTP fetches and works air-gapped), OR
      3. The external S3 endpoint is private/local (unreachable from cloud providers).
      Only public S3 + public URL-capable cloud providers (e.g., OpenAI/OpenRouter) use presigned URLs.
    """
    mode = (
        delivery_mode
        if delivery_mode is not None
        else get_runtime_config().models_active.llm_image_delivery
    )
    if mode == "base64":
        return True
    if mode == "presigned_url":
        return False

    external_s3_url = settings.resolved_s3_public_endpoint_url
    target_provider_url = provider_url or settings.LLM_PROVIDER_URL
    return (
        requires_base64_image_delivery(target_provider_url)
        or is_private_or_local_url(target_provider_url)
        or is_private_or_local_url(external_s3_url)
    )


class ImageVisionRepository:
    """S3 image resolution and unified multimodal LLM inference access layer."""

    def __init__(
        self,
        s3_service: S3StorageService | None = None,
        llm_client: AsyncOpenAI | None = None,
    ):
        self._s3_service = s3_service
        self._llm_client = llm_client

    async def resolve_image_for_vlm(
        self,
        object_key: str,
        *,
        delivery_mode: str | None = None,
    ) -> str:
        """Return an image URL or inline base64 data URI reachable by the LLM provider."""
        if self._s3_service is None:
            raise RuntimeError("S3StorageService was not provided to ImageVisionRepository.")

        if should_inline_image(delivery_mode=delivery_mode):
            raw_bytes, content_type = await self._s3_service.download_bytes(object_key)
            if not raw_bytes:
                raise ValueError(f"Image asset '{object_key}' is empty.")
            max_bytes = min(
                _MAX_IMAGE_BYTES,
                get_runtime_config().mcp_guardrails.vision_max_image_bytes,
            )
            if len(raw_bytes) > max_bytes:
                raise ValueError(
                    f"Image asset '{object_key}' exceeds maximum size of {max_bytes} bytes."
                )
            guessed_mime, _ = mimetypes.guess_type(object_key)
            mime = (
                content_type
                if content_type and content_type.startswith("image/")
                else (guessed_mime if guessed_mime and guessed_mime.startswith("image/") else "image/png")
            )
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return f"data:{mime};base64,{b64}"

        return await self._s3_service.generate_download_url(
            object_key=object_key,
            expires_in=min(settings.EXPIRES_IN, 300),
        )

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def analyze_image_with_vlm(
        self,
        image_url: str,
        question: str,
        model_name: str | None = None,
    ) -> str:
        """Send an image URL or data URI to the unified multimodal LLM for focused inspection."""
        if self._llm_client is None:
            raise RuntimeError("AsyncOpenAI client was not provided to ImageVisionRepository.")

        resolved_model = (
            model_name
            if model_name is not None
            else get_runtime_config().models_active.main_llm_model
        )
        vision_cfg = get_runtime_config().mcp_guardrails
        try:
            response = await self._llm_client.chat.completions.create(
                model=resolved_model,
                temperature=0.0,
                max_tokens=vision_cfg.vision_max_tokens,
                timeout=vision_cfg.vision_timeout_sec,
                messages=[
                    {"role": "system", "content": _VISION_SYSTEM_INSTRUCTION},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                ],
            )
        except BadRequestError as exc:
            if is_vision_unsupported_error(exc):
                raise VisionCapabilityError(
                    f"Active model '{resolved_model}' does not support image inputs. "
                    "Configure a vision-capable multimodal model as the primary LLM."
                ) from exc
            raise
        content = (response.choices[0].message.content or "").strip()
        return content or "No readable visual details could be extracted from the image."
