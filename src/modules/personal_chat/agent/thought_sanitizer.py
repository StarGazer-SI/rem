"""Clause-buffered SSE thought sanitizer & user-facing status intent guardrail.

Prevents reasoning streams (`thought_delta`) and piggybacked planner intents
(`user_facing_intent`) from leaking internal backend identifiers, UUIDs, raw
SQL queries, internal tool/node names, S3/storage keys, or system-prompt
meta-commentary to clients.
"""

from __future__ import annotations

import re

# Default max sanitized thought characters emitted per run (keeps SSE replay compact).
DEFAULT_MAX_THOUGHT_CHARS = 4_000

# Natural clause boundary or hard wrap ceiling for buffered thought streaming.
_CLAUSE_BOUNDARY_RE = re.compile(r"(?:\n+|(?<=[.!?;])\s+|(?<=—)\s+)")
_SOFT_FLUSH_CHARS = 96

# UUIDs (v1-v7 / generic 8-4-4-4-12) and prefixed internal IDs.
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_LONG_HEX_ID_RE = re.compile(r"\b(?:0x)?[0-9a-f]{24,64}\b", re.IGNORECASE)

# Explicit internal ID labels + values, e.g. `document_id=abc...`, `chunk_id: "123"`, `turn_id (uuid)`.
_ID_KV_RE = re.compile(
    r"\b(?:document_id|doc_id|chunk_id|qdrant_chunk_id|chunk_asset_id|asset_id|"
    r"tabular_table_id|table_id|turn_id|run_id|step_id|thread_id|graph_thread_id|"
    r"conversation_id|conv_id|message_id|parent_message_id|user_id|owner_user_id|"
    r"folder_id|task_id|actor_id|tool_call_id|approval_id|session_id|s3_key|avatar_s3_key)"
    r"(?:\s*(?:=|:|is|of)\s*['\"`]?[A-Za-z0-9_.:/-]{1,80}['\"`]?)?",
    re.IGNORECASE,
)

# Standalone `Turn #12` / `turn 12` references.
_TURN_NUMBER_RE = re.compile(r"\bturn\s*#?\s*\d+\b", re.IGNORECASE)

# Secrets / credentials / S3 & storage paths.
_BEARER_OR_JWT_RE = re.compile(
    r"\b(?:Bearer\s+[A-Za-z0-9._-]{12,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{6,})\b"
)
_STORAGE_PATH_RE = re.compile(
    r"\b(?:s3://[^\s,'\"`)]+|(?:uploads|avatars|documents|workspace_docs)/[A-Za-z0-9_./-]{6,})\b",
    re.IGNORECASE,
)

# Raw SQL clauses that occasionally appear in analytical model thoughts.
_SQL_BLOCK_RE = re.compile(
    r"```sql[\s\S]*?```|`\s*(?:SELECT|WITH|PRAGMA|DESCRIBE|EXPLAIN)\b[^`]{6,}`|"
    r"\b(?:SELECT\s+.{3,160}?\s+FROM\s+[A-Za-z0-9_.\"']+)",
    re.IGNORECASE,
)

# DuckDB / internal generated table names like `tbl_abc12345` or `doc_9f8a7b_sheet1`.
_INTERNAL_TABLE_RE = re.compile(
    r"\b(?:tbl|table|doc|chunk|asset|run)_[0-9a-f]{6,}[A-Za-z0-9_]*\b",
    re.IGNORECASE,
)

# Prefixed external MCP tool names like `mcp__github__list_issues`.
_MCP_TOOL_RE = re.compile(r"\bmcp__[a-zA-Z0-9_.-]+\b")

# Sentences discussing internal prompt rules, contracts, or orchestration internals are dropped whole.
_META_LEAK_SENTENCE_RE = re.compile(
    r"(?:"
    r"\bsystem\s+prompt\b|"
    r"\bdeveloper\s+instructions?\b|"
    r"\binternal\s+non[- ]?disclosure\b|"
    r"\bend[_\s]?goal[_\s]?contract\b|"
    r"\bchild[_\s]?labourer\b|"
    r"\bstagnation(?:_|\s+)(?:tracker|alert|guard)\b|"
    r"\bpipeline[_\s]?route\b|"
    r"\blanggraph\b|"
    r"\bcheckpointer\b|"
    r"\bjson_schema\b|"
    r"\bauthorized_tools?\b|"
    r"\btool_hints?\b|"
    r"\bacceptance_criteria\b|"
    r"\bvalidation_criteria\b|"
    r"\bsatisfied_criteria_ids?\b|"
    r"\bblocked_criteria_ids?\b|"
    r"\bmcp_client\b|"
    r"\bhil_decision\b|"
    r"\brouter_reason\b|"
    r"\bdo\s+not\s+(?:reveal|expose|mention|disclose)\s+(?:internal|backend|ids?|tool\s+names?)\b"
    r")",
    re.IGNORECASE,
)

# Clean human-friendly rewrites for known internal tool & pipeline identifiers.
_INTERNAL_TERM_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brun_duckdb_sql\b", re.IGNORECASE), "analyzing the spreadsheet"),
    (re.compile(r"\blist_tabular_tables\b", re.IGNORECASE), "checking available tables"),
    (re.compile(r"\bget_table_schema\b", re.IGNORECASE), "checking table columns"),
    (re.compile(r"\bsearch_document_chunks\b", re.IGNORECASE), "searching your documents"),
    (re.compile(r"\bretrieve_documents\b", re.IGNORECASE), "searching your documents"),
    (re.compile(r"\bexpand_chunk_context\b", re.IGNORECASE), "reading surrounding context"),
    (re.compile(r"\bbrowse_document_outline\b", re.IGNORECASE), "reviewing the document outline"),
    (re.compile(r"\bread_document_section\b", re.IGNORECASE), "reading a document section"),
    (re.compile(r"\binspect_image\b", re.IGNORECASE), "inspecting the image"),
    (re.compile(r"\binspect_prev_turns\b", re.IGNORECASE), "checking an earlier message"),
    (re.compile(r"\bcreate_workspace_document\b", re.IGNORECASE), "drafting the document"),
    (re.compile(r"\bupdate_workspace_document\b", re.IGNORECASE), "updating the document"),
    (re.compile(r"\bread_workspace_document\b", re.IGNORECASE), "reading the document"),
    (re.compile(r"\blist_workspace_documents\b", re.IGNORECASE), "checking your drafts"),
    (re.compile(r"\bapply_document_edit\b", re.IGNORECASE), "updating the document"),
    (re.compile(r"\bembed_existing_image\b", re.IGNORECASE), "embedding the image"),
    (re.compile(r"\bgenerate_chart_image\b", re.IGNORECASE), "generating a chart"),
    (re.compile(r"\bweb_search\b", re.IGNORECASE), "searching the web"),
    (re.compile(r"\bscrape_webpage\b", re.IGNORECASE), "reading the webpage"),
    (re.compile(r"\b(?:supervisor_plan|plan_subqueries|plan_step)\b", re.IGNORECASE), "planning"),
    (re.compile(r"\b(?:supervisor_verify)\b", re.IGNORECASE), "verifying"),
    (re.compile(r"\b(?:crag_rewrite)\b", re.IGNORECASE), "refining the search"),
    (re.compile(r"\b(?:single_step|multi_step)\b", re.IGNORECASE), "lookup"),
    (re.compile(r"\b(?:qdrant|duckdb|fastmcp|postgres(?:ql)?|redis)\b", re.IGNORECASE), "the workspace"),
)

_EMPTY_WRAPPER_RE = re.compile(r"\(\s*\)|\[\s*\]|``+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")


def _clean_single_segment(segment: str) -> str:
    """Sanitize one thought sentence/clause, returning '' if it should be dropped."""
    if not segment or not segment.strip():
        return ""
    if _META_LEAK_SENTENCE_RE.search(segment):
        return ""

    text = segment
    text = _BEARER_OR_JWT_RE.sub("", text)
    text = _SQL_BLOCK_RE.sub("querying the table data", text)
    text = _STORAGE_PATH_RE.sub("the file", text)
    text = _ID_KV_RE.sub("ID", text)
    text = _UUID_RE.sub("ID", text)
    text = _LONG_HEX_ID_RE.sub("ID", text)
    text = _INTERNAL_TABLE_RE.sub("the table", text)
    text = _MCP_TOOL_RE.sub("a connected tool", text)
    text = _TURN_NUMBER_RE.sub("an earlier message", text)

    for pattern, replacement in _INTERNAL_TERM_REWRITES:
        text = pattern.sub(replacement, text)

    # Collapse repeated adjacent "ID ID" or "`ID`" noise cleanly.
    text = re.sub(r"`\s*ID\s*`", "ID", text)
    text = re.sub(r"\bID(?:\s*[,/:=-]?\s*ID)+\b", "ID", text)
    text = _EMPTY_WRAPPER_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = text.strip()

    # Drop degenerate remnants that are only punctuation or a lone "ID".
    if not text or re.fullmatch(r"[\W_]+|ID[.!?,;:]*", text):
        return ""
    return text


def sanitize_thought_text(text: str) -> str:
    """Sanitize a complete thought chunk across sentence/newline boundaries."""
    if not text or not text.strip():
        return ""

    out_lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        # Split line on sentence ends so we can drop individual meta-leak sentences
        # without throwing away clean neighbor sentences.
        parts = re.split(r"(?<=[.!?])\s+", raw_line.strip())
        cleaned_parts: list[str] = []
        for part in parts:
            cleaned = _clean_single_segment(part)
            if cleaned:
                cleaned_parts.append(cleaned)
        if cleaned_parts:
            out_lines.append(" ".join(cleaned_parts))

    return "\n".join(out_lines)


def sanitize_user_intent(raw: str | None, *, max_len: int = 120) -> str | None:
    """Sanitize a short user-facing status/intent string (Option 3a / Option 1 detail).

    Returns ``None`` if the input is empty or collapses after guardrail scrubbing,
    allowing callers to cleanly fall back to deterministic Option 1 labels.
    """
    if not raw or not isinstance(raw, str):
        return None
    cleaned = sanitize_thought_text(raw)
    if not cleaned:
        return None
    single_line = re.sub(r"\s+", " ", cleaned).strip().strip("\"'")
    if len(single_line) < 4:
        return None
    if len(single_line) > max_len:
        truncated = single_line[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
        single_line = f"{truncated or single_line[: max_len - 1]}…"
    return single_line


class StreamingThoughtSanitizer:
    """Stateful clause-buffered sanitizer for live `thought_delta` SSE streaming.

    Buffering until natural sentence/clause boundaries guarantees that sensitive
    tokens split across multiple LLM chunks (such as UUIDs, SQL queries, or raw
    internal tool identifiers) are scrubbed before leaving the server.
    """

    def __init__(self, *, max_total_chars: int = DEFAULT_MAX_THOUGHT_CHARS) -> None:
        self._buffer = ""
        self._emitted_chars = 0
        self._max_total_chars = max(0, int(max_total_chars))

    @property
    def emitted_chars(self) -> int:
        return self._emitted_chars

    @property
    def exhausted(self) -> bool:
        return self._max_total_chars > 0 and self._emitted_chars >= self._max_total_chars

    def _emit_clamped(self, raw_chunk: str, *, preserve_trailing_space: bool) -> str:
        if self.exhausted:
            return ""
        cleaned = sanitize_thought_text(raw_chunk)
        if not cleaned:
            return ""
        if self._emitted_chars > 0:
            prefix = "\n" if "\n" in raw_chunk else " "
        else:
            prefix = ""
        piece = f"{prefix}{cleaned}"
        if preserve_trailing_space and not piece.endswith(("\n", " ")):
            piece += ""

        if self._max_total_chars > 0:
            remaining = self._max_total_chars - self._emitted_chars
            if remaining <= 0:
                return ""
            if len(piece) > remaining:
                piece = piece[:remaining].rstrip()
        self._emitted_chars += len(piece)
        return piece

    def feed(self, delta: str | None) -> str:
        """Ingest a raw reasoning delta and return any newly-safe clause text to emit."""
        if not delta or self.exhausted:
            return ""
        self._buffer += delta

        # Check for a natural clause/sentence/newline boundary first.
        last_boundary_end = 0
        for match in _CLAUSE_BOUNDARY_RE.finditer(self._buffer):
            last_boundary_end = match.end()

        if last_boundary_end > 0:
            ready = self._buffer[:last_boundary_end]
            self._buffer = self._buffer[last_boundary_end:]
            return self._emit_clamped(ready, preserve_trailing_space=True)

        # If a long clause exceeds the soft flush threshold, split at the last safe
        # whitespace boundary (leaving the trailing partial token buffered so a split
        # UUID or snake_case tool name can never cross the boundary!).
        if len(self._buffer) >= _SOFT_FLUSH_CHARS:
            split_idx = self._buffer.rfind(" ")
            if split_idx > 24:
                ready = self._buffer[:split_idx]
                self._buffer = self._buffer[split_idx + 1 :]
                return self._emit_clamped(ready, preserve_trailing_space=True)

        return ""

    def flush(self) -> str:
        """Flush and sanitize any remaining buffered thought text."""
        if not self._buffer:
            return ""
        rem = self._buffer
        self._buffer = ""
        return self._emit_clamped(rem, preserve_trailing_space=False)


def extract_safe_chunk_sources(
    chunks: list[Any],
    manifest: Any | None = None,
    *,
    max_files: int = 3,
    max_pages: int = 4,
) -> tuple[list[str], list[int]]:
    """Extract clean, non-ID document filenames and page numbers from retrieved chunks."""
    manifest_map: dict[str, str] = {}
    if manifest is not None:
        for entry in getattr(manifest, "documents", None) or []:
            doc_id = getattr(entry, "document_id", None)
            fname = getattr(entry, "filename", None)
            if doc_id and fname:
                manifest_map[str(doc_id)] = str(fname).strip()

    filenames: list[str] = []
    seen_files: set[str] = set()
    pages: list[int] = []
    seen_pages: set[int] = set()

    for chunk in chunks or []:
        doc_id = getattr(chunk, "document_id", None)
        fname = manifest_map.get(str(doc_id)) if doc_id else None
        if not fname:
            raw_src = getattr(chunk, "source", None)
            if isinstance(raw_src, str) and raw_src.strip():
                candidate = raw_src.strip().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                # Skip raw UUIDs or storage prefixes if no filename exists
                if candidate and not _UUID_RE.fullmatch(candidate):
                    fname = candidate
        if fname and fname not in seen_files and len(filenames) < max_files:
            seen_files.add(fname)
            filenames.append(fname)

        page = getattr(chunk, "page", None)
        if isinstance(page, int) and page > 0 and page not in seen_pages and len(pages) < max_pages:
            seen_pages.add(page)
            pages.append(page)

    pages.sort()
    return filenames, pages


def extract_manifest_filenames(
    manifest: Any | None,
    inline_documents: list[Any] | None = None,
    *,
    max_files: int = 3,
) -> list[str]:
    """Extract up to ``max_files`` clean filenames from a SourceManifest / inline docs."""
    names: list[str] = []
    seen: set[str] = set()
    for entry in (getattr(manifest, "documents", None) or []):
        fname = getattr(entry, "filename", None)
        if isinstance(fname, str) and fname.strip() and fname.strip() not in seen:
            seen.add(fname.strip())
            names.append(fname.strip())
            if len(names) >= max_files:
                return names
    for doc in (inline_documents or []):
        fname = getattr(doc, "filename", None)
        if isinstance(fname, str) and fname.strip() and fname.strip() not in seen:
            seen.add(fname.strip())
            names.append(fname.strip())
            if len(names) >= max_files:
                return names
    return names

