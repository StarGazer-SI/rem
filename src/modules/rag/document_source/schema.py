from datetime import datetime
import re
from typing import Any
from uuid import UUID

from pydantic import Field

from base.schema import BaseSchema
from modules.rag.ingestion_pipeline.model import AssetType, IngestionStatus
from utils.schema_response import SchemaResponseDetails

_CITATION_BRACKET_RE = re.compile(r"\[(\d{1,3})\]")
_MULTI_SPACE_RE = re.compile(r"\s+")


# =====================================================================
# Reusable Citation Anchor & Highlight Utilities (Phase 1 & Phase 2+)
# =====================================================================


def extract_cited_indices(text: str | None) -> set[int]:
    """Return all positive 1-based ``[N]`` citation indices present in ``text``."""
    if not text:
        return set()
    indices: set[int] = set()
    for match in _CITATION_BRACKET_RE.finditer(text):
        try:
            idx = int(match.group(1))
        except ValueError:
            continue
        if idx >= 1:
            indices.add(idx)
    return indices


def strip_invalid_citation_markers(
    text: str,
    valid_indices: set[int],
) -> str:
    """Remove out-of-range or ungrounded ``[N]`` bracket markers from an AI reply.

    Preserves valid ``[N]`` markers (which the client replaces with interactive Source Pills)
    and collapses double spaces left behind when an invalid marker is removed.
    """
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        try:
            idx = int(match.group(1))
        except ValueError:
            return match.group(0)
        return match.group(0) if idx in valid_indices else ""

    cleaned = _CITATION_BRACKET_RE.sub(_replace, text)
    # Clean stray horizontal spaces before punctuation without flattening newlines
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def build_highlight_snippet(content: str | None, *, max_chars: int = 240) -> str | None:
    """Extract a clean verbatim snippet suitable for PDF.js text-layer search & popovers."""
    if not content:
        return None
    normalized = _MULTI_SPACE_RE.sub(" ", content).strip()
    if not normalized:
        return None
    if len(normalized) <= max_chars:
        return normalized
    clipped = normalized[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped or normalized[:max_chars]


class TextHighlightLocation(BaseSchema):
    """Exact character & 1-based line offsets locating a cited passage in a text file."""

    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    matched_text: str


def locate_text_highlight(
    document_text: str,
    target_content: str | None,
) -> TextHighlightLocation | None:
    """Locate ``target_content`` inside ``document_text`` and return exact char/line offsets.

    Uses a 3-stage deterministic match:
    1. Exact substring match.
    2. Case-insensitive exact substring match.
    3. Leading anchor window (first 120 chars / first non-empty line) fallback for
       chunks whose whitespace or markdown formatting was normalized during chunking.
    """
    if not document_text or not target_content:
        return None

    target = target_content.strip()
    if not target:
        return None

    start_idx = document_text.find(target)
    match_len = len(target)

    if start_idx == -1:
        lower_doc = document_text.lower()
        lower_target = target.lower()
        start_idx = lower_doc.find(lower_target)
        match_len = len(target)

    if start_idx == -1:
        # Try first meaningful line (>= 20 chars) or leading 120-char anchor
        lines = [ln.strip() for ln in target.splitlines() if len(ln.strip()) >= 20]
        anchors: list[str] = []
        if lines:
            anchors.append(lines[0][:140])
        anchors.append(target[:120])
        lower_doc = document_text.lower()
        for anchor in anchors:
            pos = lower_doc.find(anchor.lower())
            if pos != -1:
                start_idx = pos
                match_len = min(len(target), len(document_text) - pos)
                break

    if start_idx == -1:
        return None

    end_idx = min(len(document_text), start_idx + max(1, match_len))
    start_line = document_text.count("\n", 0, start_idx) + 1
    end_line = document_text.count("\n", 0, end_idx) + 1
    return TextHighlightLocation(
        start_char=start_idx,
        end_char=end_idx,
        start_line=start_line,
        end_line=end_line,
        matched_text=document_text[start_idx:end_idx],
    )


# =====================================================================
# Document Source Modal Response DTOs (BaseSchema -> camelCase JSON)
# =====================================================================


class SourceChunkItem(BaseSchema):
    """Exact verbatim chunk (or adjacent neighbor) retrieved from Qdrant for modal rendering."""

    chunk_id: UUID
    chunk_type: str = "text"
    page_number: int | None = None
    section_path: str | None = None
    content: str
    bbox: list[int] | None = None


class SourceTabularPreview(BaseSchema):
    """Structured table metadata & optional preview rows for spreadsheet/CSV source modals."""

    tabular_table_id: UUID
    sheet_name: str | None = None
    table_title: str | None = None
    duckdb_table_name: str
    row_count: int = 0
    column_count: int = 0
    columns_schema: list[dict[str, Any]] = Field(default_factory=list)
    preview_markdown: str | None = None


class SourceAssetPreview(BaseSchema):
    """Extracted visual asset (image/chart/scanned table) metadata & presigned URL."""

    chunk_asset_id: UUID
    asset_type: AssetType
    mime_type: str
    page_number: int | None = None
    width: int | None = None
    height: int | None = None
    bbox: list[int] | None = None
    vlm_description: str | None = None
    image_url: str | None = None


class DocumentSourceViewResponse(BaseSchema):
    """Complete source-inspection payload for opening a cited document at the exact statement."""

    document_id: UUID
    filename: str
    file_type: str
    mime_type: str | None = None
    file_size_bytes: int | None = None
    status: IngestionStatus
    created_at: datetime | None = None
    document_url: str | None = Field(
        default=None,
        description="Short-lived presigned S3 GET URL to render or download the actual original file.",
    )
    page_number: int | None = Field(
        default=None,
        description="Resolved 1-based page number to scroll the PDF viewer to.",
    )
    section_path: str | None = Field(
        default=None,
        description="Optional section breadcrumb hierarchy (e.g. 'Section 1 > Remote Work').",
    )
    highlight_text: str | None = Field(
        default=None,
        description="Clean verbatim text snippet for PDF.js text-layer search & highlighting.",
    )
    target_chunk: SourceChunkItem | None = None
    prev_chunk: SourceChunkItem | None = None
    next_chunk: SourceChunkItem | None = None
    document_text: str | None = Field(
        default=None,
        description="Actual file text returned directly for text/markdown/code files (<= 512 KB).",
    )
    text_highlight: TextHighlightLocation | None = Field(
        default=None,
        description="Exact character and 1-based line highlight offsets inside `documentText`.",
    )
    tabular_preview: SourceTabularPreview | None = None
    asset_preview: SourceAssetPreview | None = None
    response_details: SchemaResponseDetails
