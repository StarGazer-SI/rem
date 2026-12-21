from typing import Any

from openai import AsyncOpenAI

from clients.openai_client import get_vlm_client
from core.settings import settings
from modules.router.personal_chat.schema import (
    InlineDocumentAttachment,
    InlineImageAttachment,
)

DEFAULT_ATTACHMENT_PROMPT = "Please inspect and analyze the attached file(s)."


def format_inline_documents_section(
    inline_documents: list[InlineDocumentAttachment] | None,
) -> str:
    """Format fast-extracted attached / in-flight document previews for LLM prompts.

    Never exposes internal storage keys, UUIDs, or pipeline names.
    """
    if not inline_documents:
        return ""

    blocks: list[str] = ["### Attached File Content"]
    for doc in inline_documents:
        header = f"[Attached File: {doc.filename}]"
        parts: list[str] = [header]
        if doc.note:
            parts.append(f"Note: {doc.note}")
        if doc.content_text.strip():
            parts.append(doc.content_text.strip())
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)


def build_multimodal_user_content(
    text: str,
    inline_images: list[InlineImageAttachment] | None,
) -> str | list[dict[str, Any]]:
    """Build OpenAI-standard user content: plain string if text-only, or multimodal blocks."""
    cleaned_text = (text or "").strip()
    if not inline_images:
        return cleaned_text or DEFAULT_ATTACHMENT_PROMPT

    prompt_text = cleaned_text or DEFAULT_ATTACHMENT_PROMPT
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for img in inline_images:
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": img.image_url},
            }
        )
    return blocks


def select_multimodal_client_and_model(
    default_client: AsyncOpenAI,
    default_model: str,
    *,
    has_images: bool,
) -> tuple[AsyncOpenAI, str]:
    """Use the active model when vision-capable, or fall back transparently to VLM_MODEL_NAME."""
    if has_images and not settings.MAIN_LLM_SUPPORTS_VISION:
        return get_vlm_client(), settings.VLM_MODEL_NAME
    return default_client, default_model
