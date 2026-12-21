import base64
import ipaddress
import mimetypes
from urllib.parse import urlparse

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from core.settings import settings
from database.s3_service import S3StorageService

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap for inline VLM base64
_PRIVATE_DNS_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".lan",
    ".home",
    ".arpa",
    ".corp",
    ".intranet",
    ".svc",
    ".cluster.local",
)
_VLM_SYSTEM_INSTRUCTION = (
    "Inspect the provided image and answer the question strictly from what is "
    "visibly present. Be concise and factual. Never guess or fabricate unreadable "
    "text, numbers, or labels."
)


def is_private_or_local_url(endpoint_url: str | None) -> bool:
    """Return True when ``endpoint_url`` targets loopback, private/RFC1918 IPs,
    single-label container hostnames, or internal DNS suffixes.

    ``None`` or blank returns False (e.g., native public AWS S3).
    """
    cleaned = (endpoint_url or "").strip()
    if not cleaned:
        return False

    parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return True

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return not ip.ipv4_mapped.is_global
        return not ip.is_global

    if "." not in host:
        return True

    return any(host.endswith(suffix) for suffix in _PRIVATE_DNS_SUFFIXES)


_BASE64_REQUIRED_PROVIDER_HOSTS: tuple[str, ...] = (
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "api.anthropic.com",
)


def requires_base64_image_delivery(provider_url: str | None) -> bool:
    """Return True for LLM/VLM endpoints whose OpenAI-compatible API requires inline data URIs."""
    cleaned = (provider_url or "").strip()
    if not cleaned:
        return False
    parsed = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return any(
        host == h or host.endswith(f".{h}") for h in _BASE64_REQUIRED_PROVIDER_HOSTS
    )


def should_inline_vlm_image(provider_url: str | None = None) -> bool:
    """Resolve whether VLM images should be sent as inline base64 or presigned URLs.

    - ``"base64"``: always inline.
    - ``"presigned_url"``: always send presigned URLs.
    - ``"auto"``: environment- and provider-agnostic resolution — inline base64 whenever:
      1. The target provider requires data URIs (e.g., Google Gemini, Vertex AI, Anthropic),
      2. The target provider is local/self-hosted/private (e.g., Ollama, llama.cpp, LM Studio,
         local vLLM — avoids outbound HTTP fetches and works air-gapped), OR
      3. The external S3 endpoint is private/local (unreachable from cloud providers).
      Only public S3 + public URL-capable cloud providers (e.g., OpenAI/OpenRouter) use presigned URLs.
    """
    mode = settings.VLM_IMAGE_DELIVERY
    if mode == "base64":
        return True
    if mode == "presigned_url":
        return False

    external_s3_url = settings.resolved_s3_public_endpoint_url
    target_provider_url = provider_url or settings.resolved_vlm_provider_url
    return (
        requires_base64_image_delivery(target_provider_url)
        or is_private_or_local_url(target_provider_url)
        or is_private_or_local_url(external_s3_url)
    )


class ImageVisionRepository:
    """S3 image resolution and VLM inference access layer for image inspection tools."""

    def __init__(
        self,
        s3_service: S3StorageService | None = None,
        vlm_client: AsyncOpenAI | None = None,
    ):
        self._s3_service = s3_service
        self._vlm_client = vlm_client

    async def resolve_image_for_vlm(self, object_key: str) -> str:
        """Return an image URL or inline base64 data URI reachable by the VLM provider."""
        if self._s3_service is None:
            raise RuntimeError("S3StorageService was not provided to ImageVisionRepository.")

        if should_inline_vlm_image():
            raw_bytes, content_type = await self._s3_service.download_bytes(object_key)
            if not raw_bytes:
                raise ValueError(f"Image asset '{object_key}' is empty.")
            if len(raw_bytes) > _MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image asset '{object_key}' exceeds maximum size of {_MAX_IMAGE_BYTES} bytes."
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
        """Send an image URL or data URI to the configured VLM for focused inspection."""
        if self._vlm_client is None:
            raise RuntimeError("VLM AsyncOpenAI client was not provided to ImageVisionRepository.")

        resolved_model = model_name if model_name is not None else settings.VLM_MODEL_NAME
        response = await self._vlm_client.chat.completions.create(
            model=resolved_model,
            temperature=0.0,
            max_tokens=500,
            timeout=30.0,
            messages=[
                {"role": "system", "content": _VLM_SYSTEM_INSTRUCTION},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        )
        content = (response.choices[0].message.content or "").strip()
        return content or "No readable visual details could be extracted from the image."
