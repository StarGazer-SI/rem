import asyncio
import base64
import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
from typing import Any
from uuid import UUID

from loguru import logger
from PIL import Image

from core.settings import settings
from database.s3_service import S3StorageService
from modules.mcp_server.resources.image_vision.repository import should_inline_image
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.rag.ingestion_pipeline.schema import is_image_mime_type
from modules.router.personal_chat.schema import (
    InlineDocumentAttachment,
    InlineImageAttachment,
)
from utils.maintain_cache_key import MaintainCacheKeyUtils
from utils.tokenizer import count_tokens

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety ceiling
_MAX_IMAGE_DIMENSION = 2048
_SCANNED_PDF_MIN_CHARS = 40
_SCANNED_PDF_MAX_PREVIEW_PAGES = 3
_CSV_PREVIEW_MAX_ROWS = 30
_CSV_FULL_MAX_ROWS = 80
_XLSX_PREVIEW_MAX_ROWS = 25
_XLSX_MAX_SHEETS = 4
_TEXT_FILE_TYPES = frozenset(
    {
        "txt",
        "text",
        "log",
        "md",
        "markdown",
        "py",
        "js",
        "ts",
        "tsx",
        "jsx",
        "java",
        "go",
        "rs",
        "sql",
        "sh",
        "bash",
        "json",
        "yaml",
        "yml",
        "toml",
        "xml",
        "html",
        "css",
    }
)
_TABULAR_CSV_TYPES = frozenset({"csv", "tsv"})
_TABULAR_EXCEL_TYPES = frozenset({"xlsx", "xlsm", "xls"})
_IN_FLIGHT_STATUSES = frozenset(
    {
        IngestionStatus.PENDING,
        IngestionStatus.CHUNKING,
        IngestionStatus.ENRICHING,
        IngestionStatus.EMBEDDING,
        IngestionStatus.INDEXING,
    }
)


@dataclass(slots=True)
class AttachmentCandidate:
    """Lightweight detached-worker descriptor for an attached or in-flight document."""

    document_id: UUID
    filename: str
    file_type: str
    mime_type: str | None
    storage_key: str | None
    status: IngestionStatus
    file_size_bytes: int | None = None
    explicitly_attached: bool = False


def is_in_flight_status(status: IngestionStatus | str) -> bool:
    """Return True while background RAG ingestion has not reached COMPLETED or FAILED."""
    try:
        resolved = status if isinstance(status, IngestionStatus) else IngestionStatus(str(status))
    except ValueError:
        return False
    return resolved in _IN_FLIGHT_STATUSES


def _resize_and_encode_image(
    raw_bytes: bytes,
    mime_type: str | None,
    *,
    max_dim: int = _MAX_IMAGE_DIMENSION,
) -> tuple[str, str]:
    """Safely downscale oversized images and return ``(resolved_mime, data_uri)``."""
    resolved_mime = (
        mime_type.lower().strip()
        if mime_type and mime_type.lower().strip().startswith("image/")
        else "image/png"
    )
    out_bytes = raw_bytes

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            w, h = img.size
            if max(w, h) > max_dim or len(raw_bytes) > _MAX_IMAGE_BYTES:
                img_copy = img.copy()
                img_copy.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = BytesIO()
                if resolved_mime == "image/png" and img_copy.mode in ("RGBA", "LA", "P"):
                    img_copy.save(buf, format="PNG", optimize=True)
                else:
                    if img_copy.mode != "RGB":
                        img_copy = img_copy.convert("RGB")
                    img_copy.save(buf, format="JPEG", quality=85, optimize=True)
                    resolved_mime = "image/jpeg"
                out_bytes = buf.getvalue()
    except Exception as exc:
        logger.warning("Image resize skipped (%s: %s); using original bytes.", type(exc).__name__, exc)

    if len(out_bytes) > _MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds {_MAX_IMAGE_BYTES} byte limit even after resizing.")

    b64 = base64.b64encode(out_bytes).decode("ascii")
    return resolved_mime, f"data:{resolved_mime};base64,{b64}"


def _truncate_text_to_tokens(text: str, max_tokens: int) -> tuple[str, bool]:
    """Clip ``text`` cleanly to ``max_tokens`` using head+tail preservation when large."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    if max_tokens <= 0:
        return "", True
    tok_count = count_tokens(cleaned)
    if tok_count <= max_tokens:
        return cleaned, False

    # Approximate character budget (~3.6 chars/token conservative), refine cleanly
    char_budget = max(400, int(max_tokens * 3.4))
    head_chars = int(char_budget * 0.78)
    tail_chars = max(120, char_budget - head_chars)
    clipped = (
        cleaned[:head_chars].rstrip()
        + "\n\n[... middle omitted for brevity ...]\n\n"
        + cleaned[-tail_chars:].lstrip()
    )
    # Tight trim if dense code/CJK exceeded token budget
    while count_tokens(clipped) > max_tokens and head_chars > 200:
        head_chars = int(head_chars * 0.8)
        tail_chars = max(80, int(tail_chars * 0.8))
        clipped = (
            cleaned[:head_chars].rstrip()
            + "\n\n[... middle omitted for brevity ...]\n\n"
            + cleaned[-tail_chars:].lstrip()
        )
    return clipped, True


def _extract_pdf_sync(
    raw_bytes: bytes,
    filename: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Fast PyMuPDF extraction: digital text or first 1-3 rendered pages for scanned PDFs."""
    import pymupdf

    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    try:
        total_pages = len(doc)
        if total_pages == 0:
            return {"content_text": "", "truncated": False, "note": "Empty PDF.", "page_images": []}

        page_texts: list[str] = []
        image_page_indices: list[int] = []
        total_chars = 0
        used_tokens = 0
        truncated = False
        pages_included = 0

        for idx in range(total_pages):
            page = doc[idx]
            if page.get_images(full=True) and len(image_page_indices) < _SCANNED_PDF_MAX_PREVIEW_PAGES:
                image_page_indices.append(idx)
            txt = (page.get_text("text") or "").strip()
            total_chars += len(txt)
            if not txt:
                continue
            block = f"[Page {idx + 1}]\n{txt}"
            block_tokens = count_tokens(block)
            if used_tokens + block_tokens > max_tokens:
                remaining = max_tokens - used_tokens
                if remaining >= 150:
                    partial, _ = _truncate_text_to_tokens(block, remaining)
                    if partial:
                        page_texts.append(partial)
                        pages_included = idx + 1
                truncated = True
                break
            page_texts.append(block)
            used_tokens += block_tokens
            pages_included = idx + 1

        # Scanned / image-only PDF fallback: render first 1-3 pages as JPEGs for direct vision
        if total_chars < _SCANNED_PDF_MIN_CHARS:
            rendered_pages: list[dict[str, str]] = []
            preview_count = min(total_pages, _SCANNED_PDF_MAX_PREVIEW_PAGES)
            matrix = pymupdf.Matrix(1.5, 1.5)
            for idx in range(preview_count):
                pix = doc[idx].get_pixmap(matrix=matrix, alpha=False)
                jpeg_bytes = pix.tobytes("jpeg")
                mime, data_uri = _resize_and_encode_image(jpeg_bytes, "image/jpeg")
                rendered_pages.append(
                    {
                        "filename": f"{filename} (Page {idx + 1} of {total_pages})",
                        "mime_type": mime,
                        "image_url": data_uri,
                    }
                )
            note = (
                f"Scanned PDF ({total_pages} pages): showing first {preview_count} page(s) visually "
                f"while full document indexing completes in the background."
                if total_pages > preview_count
                else f"Scanned PDF ({total_pages} page(s)): provided visually."
            )
            return {
                "content_text": "",
                "truncated": total_pages > preview_count,
                "note": note,
                "page_images": rendered_pages,
            }

        # Digital PDF containing embedded images: also render up to 3 image-bearing pages
        # so the model can read charts/figures immediately while full ingestion is in flight.
        rendered_image_pages: list[dict[str, str]] = []
        if image_page_indices:
            matrix = pymupdf.Matrix(1.5, 1.5)
            for idx in image_page_indices:
                pix = doc[idx].get_pixmap(matrix=matrix, alpha=False)
                jpeg_bytes = pix.tobytes("jpeg")
                mime, data_uri = _resize_and_encode_image(jpeg_bytes, "image/jpeg")
                rendered_image_pages.append(
                    {
                        "filename": f"{filename} (Page {idx + 1} of {total_pages})",
                        "mime_type": mime,
                        "image_url": data_uri,
                    }
                )

        note = (
            f"Showing {pages_included} of {total_pages} pages (remaining pages are still being indexed)."
            if truncated or pages_included < total_pages
            else None
        )
        return {
            "content_text": "\n\n".join(page_texts),
            "truncated": truncated,
            "note": note,
            "page_images": rendered_image_pages,
        }
    finally:
        doc.close()


def _extract_csv_sync(
    raw_bytes: bytes,
    delimiter: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Fast CSV/TSV schema + sample rows preview."""
    text = raw_bytes.decode("utf-8", errors="replace")
    rows = list(csv.reader(StringIO(text), delimiter=delimiter))
    if not rows:
        return {"content_text": "", "truncated": False, "note": "Empty spreadsheet.", "page_images": []}

    headers = rows[0]
    data_rows = rows[1:]
    total_rows = len(data_rows)
    show_all = total_rows <= _CSV_FULL_MAX_ROWS
    sample = data_rows if show_all else data_rows[:_CSV_PREVIEW_MAX_ROWS]

    lines = [
        f"Columns ({len(headers)}): {', '.join(headers)}",
        f"Total data rows: {total_rows}",
        "",
        "| " + " | ".join(h.replace("|", "\\|") for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in sample:
        padded = row + [""] * max(0, len(headers) - len(row))
        cells = [str(c).replace("\n", " ").replace("|", "\\|")[:120] for c in padded[: len(headers)]]
        lines.append("| " + " | ".join(cells) + " |")

    raw_preview = "\n".join(lines)
    clipped, clipped_flag = _truncate_text_to_tokens(raw_preview, max_tokens)
    truncated = (not show_all) or clipped_flag
    note = (
        f"Showing first {len(sample)} of {total_rows} rows while full table indexing finishes."
        if truncated
        else None
    )
    return {
        "content_text": clipped,
        "truncated": truncated,
        "note": note,
        "page_images": [],
    }


def _extract_excel_sync(
    raw_bytes: bytes,
    max_tokens: int,
) -> dict[str, Any]:
    """Fast openpyxl read-only preview of sheet names, columns, row counts, and sample rows."""
    import openpyxl

    wb = openpyxl.load_workbook(BytesIO(raw_bytes), read_only=True, data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        sections: list[str] = [f"Sheets ({len(sheet_names)}): {', '.join(sheet_names)}"]
        truncated = len(sheet_names) > _XLSX_MAX_SHEETS

        for name in sheet_names[:_XLSX_MAX_SHEETS]:
            ws = wb[name]
            rows_iter = ws.iter_rows(values_only=True)
            collected: list[list[str]] = []
            total_rows = 0
            for idx, row in enumerate(rows_iter):
                if row is None or all(cell is None for cell in row):
                    continue
                total_rows += 1
                if len(collected) <= _XLSX_PREVIEW_MAX_ROWS:
                    collected.append(["" if c is None else str(c).strip() for c in row])
            if not collected:
                sections.append(f"\n### Sheet: {name}\n(empty)")
                continue
            headers = collected[0]
            data_sample = collected[1:]
            data_count = max(0, total_rows - 1)
            if data_count > len(data_sample):
                truncated = True
            sheet_lines = [
                f"\n### Sheet: {name} ({data_count} rows, {len(headers)} columns)",
                "| " + " | ".join(h.replace("|", "\\|")[:80] for h in headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
            ]
            for r in data_sample:
                padded = r + [""] * max(0, len(headers) - len(r))
                cells = [c.replace("\n", " ").replace("|", "\\|")[:100] for c in padded[: len(headers)]]
                sheet_lines.append("| " + " | ".join(cells) + " |")
            sections.append("\n".join(sheet_lines))

        clipped, clipped_flag = _truncate_text_to_tokens("\n".join(sections), max_tokens)
        truncated = truncated or clipped_flag
        note = (
            "Preview of workbook sheets while full tabular SQL indexing completes in the background."
            if truncated
            else None
        )
        return {
            "content_text": clipped,
            "truncated": truncated,
            "note": note,
            "page_images": [],
        }
    finally:
        wb.close()


def _extract_document_bytes_sync(
    raw_bytes: bytes,
    *,
    filename: str,
    file_type: str,
    mime_type: str | None,
    max_tokens: int,
) -> dict[str, Any]:
    """Dispatch fast synchronous extraction by file type."""
    ext = (file_type or "").lower().lstrip(".")
    mime = (mime_type or "").lower().strip()

    if ext == "pdf" or mime == "application/pdf":
        return _extract_pdf_sync(raw_bytes, filename=filename, max_tokens=max_tokens)
    if ext in _TABULAR_CSV_TYPES or mime in {"text/csv", "application/csv", "text/tab-separated-values"}:
        delim = "\t" if (ext == "tsv" or mime == "text/tab-separated-values") else ","
        return _extract_csv_sync(raw_bytes, delimiter=delim, max_tokens=max_tokens)
    if ext in _TABULAR_EXCEL_TYPES or "spreadsheetml" in mime or "ms-excel" in mime:
        return _extract_excel_sync(raw_bytes, max_tokens=max_tokens)
    if ext in _TEXT_FILE_TYPES or mime.startswith("text/") or mime in {
        "application/json",
        "application/yaml",
        "application/x-yaml",
        "application/sql",
        "application/javascript",
        "application/typescript",
        "application/x-python-code",
        "application/x-sh",
    }:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        clipped, truncated = _truncate_text_to_tokens(decoded, max_tokens)
        note = "Clipped to preview budget while full indexing completes." if truncated else None
        return {
            "content_text": clipped,
            "truncated": truncated,
            "note": note,
            "page_images": [],
        }

    # Unknown text-like fallback
    decoded = raw_bytes.decode("utf-8", errors="replace")
    clipped, truncated = _truncate_text_to_tokens(decoded, max_tokens)
    return {
        "content_text": clipped,
        "truncated": truncated,
        "note": "Fast preview extracted while full indexing completes." if truncated else None,
        "page_images": [],
    }


class AttachmentContextLoader:
    """Resolve direct multimodal images and fast-extracted previews for attached or in-flight docs.

    Design guarantees:
    1. Standalone chat images (`image/*`) are resolved straight into OpenAI multimodal
       `image_url` blocks (auto base64 vs presigned URL via `should_inline_image()`).
    2. Documents still ingesting (`pending`..`indexing`) — whether explicitly attached on
       Turn 1 OR pinned to the conversation on Turn 2+ — stay injected via fast extraction
       + Redis ephemeral preview cache (`chat:attach_preview:{doc_id}`, TTL 900s) until
       background RAG reaches `COMPLETED`.
    3. Explicitly attached small `COMPLETED` docs (<= `ATTACHMENT_SMALL_DOC_INLINE_MAX_TOKENS`)
       are also inlined for exact full-file accuracy; large `COMPLETED` docs skip inline
       injection so Qdrant Hybrid RAG / DuckDB handles them without wasting prompt tokens.
    """

    def __init__(
        self,
        *,
        s3_service: S3StorageService | None = None,
        cache_utils: MaintainCacheKeyUtils | None = None,
        max_total_tokens: int | None = None,
        small_doc_max_tokens: int | None = None,
    ) -> None:
        self._s3_service = s3_service
        self._cache_utils = cache_utils
        self._max_total_tokens = (
            max_total_tokens
            if max_total_tokens is not None
            else int(settings.ATTACHMENT_INLINE_MAX_TOKENS)
        )
        self._small_doc_max_tokens = (
            small_doc_max_tokens
            if small_doc_max_tokens is not None
            else int(settings.ATTACHMENT_SMALL_DOC_INLINE_MAX_TOKENS)
        )

    def _get_s3(self) -> S3StorageService | None:
        if self._s3_service is not None:
            return self._s3_service
        if not settings.ENABLE_S3:
            return None
        self._s3_service = S3StorageService()
        return self._s3_service

    def _get_cache(self) -> MaintainCacheKeyUtils | None:
        if self._cache_utils is not None:
            return self._cache_utils
        if not settings.ENABLE_REDIS:
            return None
        self._cache_utils = MaintainCacheKeyUtils()
        return self._cache_utils

    async def _resolve_direct_image(
        self,
        candidate: AttachmentCandidate,
    ) -> InlineImageAttachment | None:
        if not candidate.storage_key:
            return None
        s3 = self._get_s3()
        if s3 is None:
            return None

        try:
            if should_inline_image(provider_url=settings.LLM_PROVIDER_URL):
                raw_bytes, content_type = await s3.download_bytes(candidate.storage_key)
                if not raw_bytes:
                    return None
                mime, data_uri = await asyncio.to_thread(
                    _resize_and_encode_image,
                    raw_bytes,
                    content_type or candidate.mime_type,
                )
                return InlineImageAttachment(
                    document_id=candidate.document_id,
                    filename=candidate.filename,
                    mime_type=mime,
                    image_url=data_uri,
                )
            url = await s3.generate_download_url(
                object_key=candidate.storage_key,
                expires_in=min(settings.EXPIRES_IN, 300),
            )
            return InlineImageAttachment(
                document_id=candidate.document_id,
                filename=candidate.filename,
                mime_type=candidate.mime_type or "image/png",
                image_url=url,
            )
        except Exception as exc:
            logger.warning(
                "Failed to load direct image attachment doc={} ({}: {}).",
                candidate.document_id,
                type(exc).__name__,
                exc,
            )
            return None

    async def load(
        self,
        candidates: list[AttachmentCandidate],
    ) -> tuple[list[InlineImageAttachment], list[InlineDocumentAttachment]]:
        """Resolve all direct images and inline document previews within per-turn token limits."""
        if not candidates:
            return [], []

        inline_images: list[InlineImageAttachment] = []
        inline_docs: list[InlineDocumentAttachment] = []

        # 1. Resolve explicitly attached standalone images in parallel
        image_candidates = [
            c
            for c in candidates
            if c.explicitly_attached and is_image_mime_type(c.mime_type)
        ]
        if image_candidates:
            resolved_imgs = await asyncio.gather(
                *(self._resolve_direct_image(c) for c in image_candidates)
            )
            inline_images.extend(img for img in resolved_imgs if img is not None)

        # 2. Resolve non-image documents eligible for fast inline reading:
        #    - Any in-flight document (Turn 1 OR carried over from pinned_document_ids on Turn 2+)
        #    - Explicitly attached COMPLETED small document (skipped if large -> use RAG/DuckDB)
        doc_candidates: list[AttachmentCandidate] = []
        for c in candidates:
            if is_image_mime_type(c.mime_type):
                continue
            if is_in_flight_status(c.status):
                doc_candidates.append(c)
            elif c.explicitly_attached and c.status == IngestionStatus.COMPLETED:
                # Skip obviously huge already-indexed files (> 128 KB raw) to save S3 I/O
                if c.file_size_bytes is None or c.file_size_bytes <= 128 * 1024:
                    doc_candidates.append(c)

        if not doc_candidates:
            return inline_images, inline_docs

        remaining_tokens = max(500, self._max_total_tokens)
        per_doc_cap = max(600, remaining_tokens // max(1, len(doc_candidates)))
        cache = self._get_cache()
        s3 = self._get_s3()

        for cand in doc_candidates:
            if remaining_tokens < 200:
                break

            in_flight = is_in_flight_status(cand.status)
            doc_budget = min(
                remaining_tokens,
                per_doc_cap if len(doc_candidates) > 1 else remaining_tokens,
            )
            if not in_flight:
                doc_budget = min(doc_budget, self._small_doc_max_tokens)

            extracted: dict[str, Any] | None = None
            if in_flight and cache is not None:
                extracted = await cache.get_attachment_preview_cache(cand.document_id)

            if extracted is None:
                if not cand.storage_key or s3 is None:
                    continue
                try:
                    raw_bytes, _ = await s3.download_bytes(cand.storage_key)
                    if not raw_bytes:
                        continue
                    extracted = await asyncio.to_thread(
                        _extract_document_bytes_sync,
                        raw_bytes,
                        filename=cand.filename,
                        file_type=cand.file_type,
                        mime_type=cand.mime_type,
                        max_tokens=doc_budget,
                    )
                except Exception as exc:
                    logger.warning(
                        "Fast attachment extraction failed for doc={} ({}: {}).",
                        cand.document_id,
                        type(exc).__name__,
                        exc,
                    )
                    continue

                if in_flight and cache is not None and extracted:
                    await cache.set_attachment_preview_cache(cand.document_id, extracted)

            content_text = str(extracted.get("content_text") or "").strip()
            truncated = bool(extracted.get("truncated", False))
            note = extracted.get("note")
            page_images = extracted.get("page_images") or []

            # For already-COMPLETED docs: only inline if it actually fits small-doc threshold
            # without truncation; otherwise let Qdrant Hybrid RAG / DuckDB handle it cleanly.
            if not in_flight:
                if truncated or page_images or not content_text:
                    continue
                if count_tokens(content_text) > self._small_doc_max_tokens:
                    continue

            if content_text:
                used = count_tokens(content_text)
                if used > remaining_tokens:
                    content_text, extra_trunc = _truncate_text_to_tokens(
                        content_text, remaining_tokens
                    )
                    truncated = truncated or extra_trunc
                    used = count_tokens(content_text)
                remaining_tokens = max(0, remaining_tokens - used)

            for p_img in page_images:
                if isinstance(p_img, dict) and p_img.get("image_url"):
                    inline_images.append(
                        InlineImageAttachment(
                            document_id=cand.document_id,
                            filename=str(p_img.get("filename") or cand.filename),
                            mime_type=str(p_img.get("mime_type") or "image/jpeg"),
                            image_url=str(p_img["image_url"]),
                        )
                    )

            if content_text or note:
                inline_docs.append(
                    InlineDocumentAttachment(
                        document_id=cand.document_id,
                        filename=cand.filename,
                        file_type=cand.file_type,
                        status=cand.status.value,
                        content_text=content_text,
                        truncated=truncated,
                        note=str(note) if note else None,
                    )
                )

        return inline_images, inline_docs
