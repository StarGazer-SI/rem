import asyncio
import base64
from io import BytesIO
from typing import Any

from loguru import logger
from PIL import Image

from modules.mcp_server.resources.image_vision.repository import should_inline_image
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.schema import (
    InlineDocumentAttachment,
    InlineImageAttachment,
)

DEFAULT_ATTACHMENT_PROMPT = "Please inspect and analyze the attached file(s)."
_MAX_RETRIEVED_VISUAL_IMAGES = 3
_MAX_RETRIEVED_IMAGE_DIM = 1536
_RETRIEVED_JPEG_QUALITY = 85


def _extract_s3_object_key(asset_key: str | None) -> str | None:
    if not asset_key or not asset_key.startswith("s3://"):
        return None
    remainder = asset_key[5:]
    if "/" not in remainder:
        return None
    _, object_key = remainder.split("/", 1)
    return object_key or None


def _encode_image_bytes_to_data_uri(raw_bytes: bytes, mime_type: str | None = None) -> tuple[str, str]:
    """Resize oversized retrieved figure bytes safely and encode as base64 data URI."""
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            w, h = img.size
            out_format = "PNG" if img.mode in ("RGBA", "LA", "P") else "JPEG"
            out_mime = "image/png" if out_format == "PNG" else "image/jpeg"
            if max(w, h) > _MAX_RETRIEVED_IMAGE_DIM:
                img.thumbnail(
                    (_MAX_RETRIEVED_IMAGE_DIM, _MAX_RETRIEVED_IMAGE_DIM),
                    Image.Resampling.LANCZOS,
                )
            if out_format == "JPEG" and img.mode != "RGB":
                img = img.convert("RGB")
            buf = BytesIO()
            save_kwargs = {"format": out_format, "optimize": True}
            if out_format == "JPEG":
                save_kwargs["quality"] = _RETRIEVED_JPEG_QUALITY
            img.save(buf, **save_kwargs)
            raw_bytes = buf.getvalue()
            mime_type = out_mime
    except Exception:
        mime_type = mime_type or "image/png"

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return mime_type, f"data:{mime_type};base64,{b64}"


async def resolve_retrieved_chunk_images(
    chunks: list[RetrievedChunk] | None,
    *,
    existing_images: list[InlineImageAttachment] | None = None,
    max_images: int = _MAX_RETRIEVED_VISUAL_IMAGES,
    s3_service: Any | None = None,
) -> list[InlineImageAttachment]:
    """Build multimodal image attachments for top retrieved document image chunks.

    Ensures the model can visually read retrieved document figures alongside their
    transcribed text—automatically inlining base64 data URIs when the active LLM
    provider (e.g., Gemini OpenAI-compat or private MinIO S3) cannot fetch presigned URLs.
    """
    if not chunks or max_images <= 0:
        return []

    already_attached_urls = {img.image_url for img in (existing_images or []) if img.image_url}
    candidates: list[tuple[int, RetrievedChunk, str | None]] = []
    for idx, ch in enumerate(chunks, start=1):
        if ch.chunk_type != "image":
            continue
        asset_key = ch.asset_metadata.asset_key if ch.asset_metadata is not None else None
        s3_obj_key = _extract_s3_object_key(asset_key)
        if not s3_obj_key and not ch.image_url:
            continue
        candidates.append((idx, ch, s3_obj_key))
        if len(candidates) >= max_images:
            break

    if not candidates:
        return []

    need_inline = should_inline_image()
    resolved_s3 = s3_service
    if need_inline and resolved_s3 is None:
        try:
            from database.s3_service import S3StorageService

            resolved_s3 = S3StorageService()
        except Exception as exc:
            logger.warning(
                "Could not initialize S3StorageService for retrieved image inlining ({}: {}).",
                type(exc).__name__,
                exc,
            )
            resolved_s3 = None

    async def _resolve_one(
        cit_idx: int,
        chunk: RetrievedChunk,
        s3_obj_key: str | None,
    ) -> InlineImageAttachment | None:
        label = f"Retrieved Document Figure [{cit_idx}]"
        if chunk.source:
            label += f" ({chunk.source}"
            if chunk.page is not None:
                label += f", page {chunk.page}"
            label += ")"

        if need_inline and s3_obj_key and resolved_s3 is not None:
            try:
                raw_bytes, mime = await resolved_s3.download_bytes(object_key=s3_obj_key)
                out_mime, data_uri = await asyncio.to_thread(
                    _encode_image_bytes_to_data_uri, raw_bytes, mime
                )
                if data_uri in already_attached_urls:
                    return None
                return InlineImageAttachment(
                    document_id=chunk.document_id,
                    filename=label,
                    mime_type=out_mime,
                    image_url=data_uri,
                )
            except Exception as exc:
                logger.warning(
                    "Retrieved image base64 inlining failed for '{}' ({}: {}); falling back to URL if public.",
                    s3_obj_key,
                    type(exc).__name__,
                    exc,
                )
                return None

        if not need_inline and chunk.image_url and chunk.image_url not in already_attached_urls:
            return InlineImageAttachment(
                document_id=chunk.document_id,
                filename=label,
                mime_type="image/png",
                image_url=chunk.image_url,
            )
        return None

    results = await asyncio.gather(
        *(_resolve_one(idx, ch, key) for idx, ch, key in candidates)
    )
    return [img for img in results if img is not None]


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
