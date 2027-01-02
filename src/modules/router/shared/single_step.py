from collections.abc import AsyncIterator
import json
import re
import time
from typing import Any, Literal, TypedDict
from uuid import UUID

from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from loguru import logger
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

from clients.openai_client import (
    build_prompt_cache_key,
    create_chat_stream_with_fallback,
    extract_reasoning_delta,
    get_llm_client,
    log_prompt_cache_usage,
)
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.router.guardrails.thought_sanitizer import (
    StreamingThoughtSanitizer,
    extract_manifest_filenames,
    extract_safe_chunk_sources,
)
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.dispatcher import MultiServerMCPClient
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    build_authorized_catalog,
    select_route_tools,
)
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.rag.corrective_retrieval import (
    CorrectiveRetriever,
    SourceManifest,
)
from modules.rag.document_source.schema import extract_cited_indices
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.document_retriever import DocumentRetriever
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.guardrails import (
    AUTONOMOUS_TOPIC_CONTINUITY_RULE,
    COMPLETION_FIRST_STOPPING_RULE,
    INTERNAL_NON_DISCLOSURE_RULE,
    SOURCE_PRIORITY_RULE,
    StagnationTracker,
    StreamToolCallAccumulator,
    evaluate_tool_loop_guard,
    filter_active_openai_tools,
)
from modules.router.shared.multimodal import (
    build_multimodal_user_content,
    format_inline_documents_section,
    resolve_retrieved_chunk_images,
)
from modules.router.shared.schema import (
    Citation,
    RouterStreamEvent,
    SingleStepRequest,
    SingleStepResponse,
    ToolCallTrace,
)
from shares.route_enums import PipelineRoute

_SINGLE_STEP_TAG = "single_step"
_TURN_PREFIX_RE = re.compile(r"\bTurn\s*#\d+\s*:\s*", re.IGNORECASE)
_MAX_TOOL_RESULT_CHARS = 12_000
_NO_EVIDENCE_FALLBACK_ANSWER = (
    "I couldn't find strong supporting evidence in your internal documents for this question. "
    "Please verify the relevant files are uploaded or share more details so I can help."
)
_GENERATION_ERROR_FALLBACK_ANSWER = (
    "I ran into an error while generating a response. Please try again, or verify your "
    "model and attachment settings."
)
_RATE_LIMIT_ERROR_FALLBACK_ANSWER = (
    "The AI provider is temporarily rate-limited. Please wait a moment and try again."
)

_GROUNDED_SYSTEM_DIRECTIVE = (
    "You are Rem, a helpful and accurate AI assistant.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    "Rules:\n"
    "- Write naturally, directly, and conversationally—like a knowledgeable teammate. "
    "Jump straight into answering the user's question without robotic preambles, internal "
    "checklists, or meta-headings such as 'Done Criteria', 'Analysis & Response', or 'Response:'.\n"
    "- Ground factual claims in the provided document excerpts, figure transcripts/images, and earlier conversation context.\n"
    "- Cite document excerpts and figures using bracket numbers like [1], [2] when answering from documents; "
    "citing a document figure with its bracket number [N] automatically displays that figure image to the user "
    "(NEVER write Markdown image tags like `![alt](url)` or paste raw image URLs or storage keys).\n"
    "- Use read-only precision tools only when needed (exact calculations on listed tables, "
    "visual inspection of listed document figures, browsing document outlines/sections when search misses, "
    "expanding neighboring passages, targeted follow-up search, recalling exact earlier wording when needed, "
    "or web search / webpage reading ONLY for current external updates or user-provided URLs when "
    "higher-priority sources do not already answer).\n"
    f"- {COMPLETION_FIRST_STOPPING_RULE}\n"
    "- For spreadsheets and charts, ALWAYS report actual resolved labels and numeric values; "
    "NEVER reply with raw Excel cell ranges or formulas like `$B$1:$BC` or `=SUM(...)`.\n"
    "- Never fabricate numbers, policies, citations, or file contents.\n"
    f"- {INTERNAL_NON_DISCLOSURE_RULE}"
)

_TOPIC_SHIFT_AUTONOMY_NOTE = (
    "Note: The user's message below appears unrelated to the earlier topic. "
    "Answer the new question directly and naturally, and optionally offer to either connect it "
    "to the earlier topic or explore this new topic further."
)

_ZERO_CHUNK_HONESTY_ADDENDUM = (
    "IMPORTANT: No strongly matching passages were found in the user's documents for this question. "
    "Unless earlier conversation context directly answers it, be transparent that no matching "
    "information was found in the available documents, respond cautiously without guessing facts, "
    "and invite the user to check or upload relevant files."
)

_MANIFEST_INSPECTION_ADDENDUM = (
    "NOTE: Initial search did not find a high-confidence match, but files are listed under "
    "Available Sources above. Before concluding that the answer is absent, inspect the relevant "
    "source directly using available tools (e.g., browse the document outline, read relevant "
    "sections/pages, refine search terms using exact headings, or query a listed table). "
    "If none of the listed files cover the user's topic, say so transparently without mentioning "
    "internal IDs or internal table names."
)


class SingleStepState(TypedDict, total=False):
    """Typed LangGraph state flowing through the Single-Step RAG + FastMCP pipeline."""

    request: SingleStepRequest
    route_start: float
    chunks: list[RetrievedChunk]
    selected_openai_tools: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    stagnation: StagnationTracker
    force_final_synthesis: bool
    tool_traces: list[ToolCallTrace]
    answer_parts: list[str]
    generation_error: str | None
    response: SingleStepResponse


def _serialize_tool_result(result: Any) -> str:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        raw = json.dumps(structured, ensure_ascii=False, default=str)
    else:
        content = getattr(result, "content", None)
        if isinstance(content, list):
            parts = [
                getattr(block, "text", None) or str(block)
                for block in content
            ]
            raw = "\n".join(parts)
        else:
            raw = str(result)

    if len(raw) > _MAX_TOOL_RESULT_CHARS:
        return f"{raw[:_MAX_TOOL_RESULT_CHARS]}... [truncated]"
    return raw


def _chunks_to_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    seen: set[UUID] = set()
    citations: list[Citation] = []
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)
        verbatim = (chunk.content or chunk.embed_text or "").strip()
        excerpt = verbatim[:2000] if verbatim else None
        bbox = (
            list(chunk.asset_metadata.bbox)
            if (chunk.asset_metadata is not None and chunk.asset_metadata.bbox)
            else None
        )
        if chunk.chunk_type == "image":
            cit_type = "image_asset"
        elif chunk.chunk_type == "table" and chunk.tabular_schema is not None:
            cit_type = "tabular_sql"
        else:
            cit_type = "text_chunk"
        citations.append(
            Citation(
                citation_index=len(citations) + 1,
                citation_type=cit_type,
                chunk_id=chunk.chunk_id,
                image_url=chunk.image_url,
                document_id=chunk.document_id,
                source=chunk.source,
                page=chunk.page,
                path=chunk.path,
                section_path=chunk.path,
                excerpt=excerpt,
                bbox=bbox,
                chunk_type=chunk.chunk_type,
                score=chunk.score,
            )
        )
    return citations


def _merge_web_citations(
    base_citations: list[Citation],
    scope: ToolRequestScope | None,
) -> list[Citation]:
    """Append deduplicated `external_url` citations captured on `ToolRequestScope`."""
    if scope is None or not getattr(scope, "web_citations", None):
        return base_citations
    merged = list(base_citations)
    seen_urls: set[str] = {
        str(c.external_url or "").rstrip("/").lower()
        for c in merged
        if c.external_url
    }
    for entry in scope.web_citations:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("external_url") or "").strip()
        if not url:
            continue
        norm = url.rstrip("/").lower()
        if norm in seen_urls:
            continue
        seen_urls.add(norm)
        title = str(entry.get("source_title") or url).strip()[:240]
        excerpt = str(entry.get("excerpt") or "").strip()[:800] or None
        merged.append(
            Citation(
                citation_index=len(merged) + 1,
                citation_type="external_url",
                chunk_id=None,
                document_id=None,
                source=url,
                external_url=url,
                source_title=title,
                excerpt=excerpt,
                chunk_type="external_url",
            )
        )
    return merged


def _sync_web_disabled_flag(
    serialized_output: str,
    scope: ToolRequestScope | None,
) -> None:
    """Propagate `web_disabled: true` from tool output onto `scope` so web tools vanish immediately."""
    if scope is None or not serialized_output or "web_disabled" not in serialized_output:
        return
    try:
        parsed = json.loads(serialized_output)
        if isinstance(parsed, dict) and parsed.get("web_disabled") is True:
            scope.web_tools_disabled = True
    except json.JSONDecodeError:
        pass


_WORKSPACE_DOC_WRITE_TOOLS: frozenset[str] = frozenset(
    {"create_workspace_document", "update_workspace_document"}
)


def _maybe_extract_document_event(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    serialized_output: str,
    task_id: str,
) -> dict[str, Any] | None:
    if tool_name not in _WORKSPACE_DOC_WRITE_TOOLS:
        return None
    payload: dict[str, Any] = {
        "task_id": task_id,
        "tool_name": tool_name,
        "title": arguments.get("title"),
        "document_id": arguments.get("document_id"),
    }
    try:
        parsed = json.loads(serialized_output)
        if isinstance(parsed, dict):
            for key in ("document_id", "title", "version_number", "revision_id", "status"):
                if key in parsed and parsed[key] is not None:
                    payload[key] = parsed[key]
    except json.JSONDecodeError:
        pass
    return payload


class SingleStepRouter:
    """LangGraph-orchestrated single-step Hybrid RAG + MemoryReadContext + FastMCP router.

    Compiled 4-node StateGraph topology:
        START -> retrieve_and_hydrate -> generate
                   ├── [pending_tool_calls] -> execute_tools -> generate
                   └── [done / budget hit]  -> finalize      -> END

    Every node emits typed ``RouterStreamEvent`` payloads via LangGraph's
    ``get_stream_writer()`` consumed with ``stream_mode="custom"``.
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        retriever: DocumentRetriever | None = None,
        reranker: DocumentReranker | None = None,
        hydrator: AssetHydrator | None = None,
        mcp_server: Any | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        corrective_retriever: CorrectiveRetriever | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retrieve_top_k: int | None = None,
        rerank_max_k: int | None = None,
        rerank_token_budget: int | None = None,
    ) -> None:
        cfg = get_runtime_config()
        ss_cfg = cfg.router_execution.single_step
        self.client = client if client is not None else get_llm_client()
        self._retriever = retriever
        self._reranker = reranker
        self._hydrator = hydrator
        self._mcp_server = mcp_server
        self._tool_retriever = tool_retriever
        self._corrective_retriever = corrective_retriever
        self.model_name = (
            model_name if model_name is not None else cfg.models_active.main_llm_model
        )
        self.temperature = temperature if temperature is not None else ss_cfg.temperature
        self.max_tokens = max_tokens if max_tokens is not None else ss_cfg.max_tokens
        self.timeout = timeout if timeout is not None else ss_cfg.timeout_sec
        self.retrieve_top_k = (
            retrieve_top_k if retrieve_top_k is not None else ss_cfg.retrieve_top_k
        )
        self.rerank_max_k = (
            rerank_max_k if rerank_max_k is not None else ss_cfg.rerank_max_k
        )
        self.rerank_token_budget = (
            rerank_token_budget
            if rerank_token_budget is not None
            else ss_cfg.rerank_token_budget
        )
        self.graph = self._build_graph()

    def _get_retriever(self) -> DocumentRetriever:
        if self._retriever is None:
            self._retriever = DocumentRetriever()
        return self._retriever

    def _get_reranker(self) -> DocumentReranker:
        if self._reranker is None:
            self._reranker = DocumentReranker()
        return self._reranker

    def _get_hydrator(self) -> AssetHydrator:
        if self._hydrator is None:
            self._hydrator = AssetHydrator()
        return self._hydrator

    def _get_mcp_server(self) -> Any:
        if self._mcp_server is None:
            from modules.mcp_server.server import mcp

            self._mcp_server = mcp
        return self._mcp_server

    def _get_tool_retriever(self) -> AdaptiveToolRetriever:
        if self._tool_retriever is None:
            self._tool_retriever = AdaptiveToolRetriever()
        return self._tool_retriever

    def _get_corrective_retriever(self) -> CorrectiveRetriever:
        if self._corrective_retriever is None:
            self._corrective_retriever = CorrectiveRetriever(client=self.client)
        return self._corrective_retriever

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _create_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        has_images: bool = False,
        model_name: str | None = None,
        prompt_cache_key: str | None = None,
    ) -> Any:
        return await create_chat_stream_with_fallback(
            self.client,
            model=model_name or self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=messages,
            tools=tools,
            enable_thinking=True,
            prompt_cache_key=prompt_cache_key,
        )

    async def _retrieve_and_hydrate(
        self,
        request: SingleStepRequest,
    ) -> list[RetrievedChunk]:
        # Fail-closed conversation scoping: unpinned chats must not search other chats' documents.
        if (request.user_id is None and request.workspace_id is None) or not request.document_ids:
            return []

        if request.rag_collection_name:
            collection_name = request.rag_collection_name
        elif request.workspace_id is not None:
            collection_name = settings.workspace_collection_name(request.workspace_id)
        else:
            assert request.user_id is not None
            collection_name = settings.user_collection_name(request.user_id)
        candidates = await self._get_retriever().retrieve(
            query=request.query,
            top_k=self.retrieve_top_k,
            document_ids=request.document_ids,
            collection_name=collection_name,
        )
        if not candidates:
            return []

        reranked = await self._get_reranker().rerank(
            query=request.query,
            documents=candidates,
            max_k=self.rerank_max_k,
            token_budget=self.rerank_token_budget,
        )
        if not reranked:
            return []

        return await self._get_hydrator().hydrate(reranked)

    @staticmethod
    def _format_memory_section(
        request: SingleStepRequest,
        *,
        include_internal_ids: bool = True,
    ) -> str:
        """Render Topic Bucket v2 memory as flat text (used by ChildLabourer & fallback helpers)."""
        lines: list[str] = []
        mem = request.memory_context

        if mem is not None:
            primary = getattr(mem, "primary_topic", None)
            secondary = list(getattr(mem, "secondary_topics", None) or [])
            briefs_to_render = []
            if primary is not None:
                briefs_to_render.append(primary)
            briefs_to_render.extend(secondary)
            if not briefs_to_render and mem.topic_briefs:
                briefs_to_render = list(mem.topic_briefs)

            compacted_briefs = [
                b for b in briefs_to_render if (getattr(b, "summary_brief", "") or "").strip()
            ]
            if compacted_briefs:
                lines.append("### Relevant Earlier Topics")
                for brief in compacted_briefs:
                    summary = (
                        brief.summary_brief
                        if include_internal_ids
                        else _TURN_PREFIX_RE.sub("", brief.summary_brief)
                    )
                    lines.append(f"- **{brief.title}**: {summary}")

            raw_turns = (
                list(primary.uncompacted_turns)
                if (primary is not None and primary.uncompacted_turns)
                else list(mem.recent_turns)
            )
            if raw_turns:
                lines.append("### Recent Conversation Context")
                for turn in raw_turns:
                    q = (turn.user_query or "").strip()
                    a = (turn.assistant_answer or "").strip()
                    if q or a:
                        if include_internal_ids:
                            lines.append(
                                f"- Turn #{turn.turn_index} (id={turn.turn_id}): "
                                f"User: {q} | Assistant: {a}"
                            )
                        else:
                            lines.append(f"- User: {q} | Assistant: {a}")
                    elif turn.summary:
                        if include_internal_ids:
                            lines.append(
                                f"- Turn #{turn.turn_index} (id={turn.turn_id}): {turn.summary}"
                            )
                        else:
                            lines.append(
                                f"- {_TURN_PREFIX_RE.sub('', turn.summary).strip()}"
                            )
            if getattr(mem, "topic_shift_suspected", False):
                lines.append(_TOPIC_SHIFT_AUTONOMY_NOTE)
            return "\n".join(lines)

        if request.conversation_summary and request.conversation_summary.strip():
            convo = (
                request.conversation_summary.strip()
                if include_internal_ids
                else _TURN_PREFIX_RE.sub("", request.conversation_summary).strip()
            )
            lines.append(f"Conversation summary: {convo}")
        for idx, turn_sum in enumerate(request.prev_turn_summaries, start=1):
            if turn_sum and turn_sum.strip():
                if include_internal_ids:
                    lines.append(f"Recent turn {idx}: {turn_sum.strip()}")
                else:
                    lines.append(
                        f"- {_TURN_PREFIX_RE.sub('', turn_sum).strip()}"
                    )
        if request.relevant_turns:
            if include_internal_ids:
                lines.append("Relevant past turn pointers (internal tool lookup only):")
                for ptr in request.relevant_turns:
                    lines.append(f"- (turn_id={ptr.turn_id}): {ptr.summary}")
            else:
                lines.append("Earlier relevant context:")
                for ptr in request.relevant_turns:
                    lines.append(f"- {_TURN_PREFIX_RE.sub('', ptr.summary).strip()}")
        return "\n".join(lines)

    @staticmethod
    def _format_chunks_section(
        chunks: list[RetrievedChunk],
        *,
        include_internal_ids: bool = True,
    ) -> str:
        if not chunks:
            return ""
        blocks: list[str] = ["### Retrieved Document Context"]
        for idx, chunk in enumerate(chunks, start=1):
            meta_bits: list[str] = []
            if include_internal_ids:
                meta_bits.append(f"chunk_id={chunk.chunk_id}")
                meta_bits.append(f"type={chunk.chunk_type}")
            elif chunk.chunk_type == "image":
                meta_bits.append("Figure/Image transcript")
            elif chunk.chunk_type == "table":
                meta_bits.append("Table")
            if chunk.source:
                meta_bits.append(f"source={chunk.source}")
            if chunk.page is not None:
                meta_bits.append(f"page={chunk.page}")
            if chunk.path:
                meta_bits.append(f"path={chunk.path}")
            if include_internal_ids and chunk.tabular_schema is not None:
                cols = ", ".join(chunk.tabular_schema.columns[:20])
                meta_bits.append(
                    f"duckdb_table={chunk.tabular_schema.table_name}({cols})"
                )
            if (
                include_internal_ids
                and chunk.asset_metadata is not None
                and chunk.asset_metadata.asset_key
                and chunk.asset_metadata.asset_key.startswith("s3://")
            ):
                meta_bits.append(f"s3_asset_key={chunk.asset_metadata.asset_key}")

            header = f"[{idx}] ({', '.join(meta_bits)})" if meta_bits else f"[{idx}]"
            body = (chunk.content or chunk.embed_text or "").strip()
            if chunk.chunk_type == "image" and body:
                body = f"[Transcribed text & visual description of figure]\n{body}"
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks)

    @classmethod
    def build_kv_messages(
        cls,
        *,
        base_directive: str,
        user_query_text: str,
        memory_context: Any | None = None,
        custom_instructions: str | None = None,
        manifest_block: str = "",
        chunks: list[RetrievedChunk] = (),  # type: ignore[assignment]
        inline_documents: list[Any] = (),  # type: ignore[assignment]
        inline_images: list[Any] = (),  # type: ignore[assignment]
        retrieved_images: list[Any] = (),  # type: ignore[assignment]
        include_internal_ids: bool = True,
        include_zero_chunk_addendum: bool = True,
        legacy_conversation_summary: str | None = None,
        legacy_prev_turn_summaries: list[str] | None = None,
        legacy_relevant_turns: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Build KV-cache-friendly 3-zone messages list shared across working routes.

        - **Zone 1 (`messages[0]`, system)**: Static directive + custom instructions + static
          source manifest + primary topic's frozen `summary_brief` (mutates ONLY on 4k compaction).
        - **Zone 2 (`messages[1..k]`, alternating user/assistant)**: Append-only uncompacted raw
          turns belonging to the primary topic (or recent turns when no primary topic exists).
        - **Zone 3 (trailing user message)**: All per-turn dynamic context (secondary retrieved
          topic briefs, topic-shift autonomy note, image/zero-chunk addenda, inline docs,
          retrieved RAG chunks, and the current user query + vision images).
        """
        # -------- ZONE 1: Frozen / Static System Prefix --------
        zone1_sections: list[str] = [base_directive]

        custom = (custom_instructions or "").strip()
        if custom:
            zone1_sections.append(f"### Custom Instructions\n{custom}")

        if manifest_block:
            zone1_sections.append(manifest_block)

        primary_topic = getattr(memory_context, "primary_topic", None) if memory_context is not None else None
        secondary_topics = (
            list(getattr(memory_context, "secondary_topics", None) or [])
            if memory_context is not None
            else []
        )
        if primary_topic is None and memory_context is not None and getattr(memory_context, "topic_briefs", None):
            primary_topic = memory_context.topic_briefs[0]
            if not secondary_topics and len(memory_context.topic_briefs) > 1:
                secondary_topics = list(memory_context.topic_briefs[1:])

        if primary_topic is not None:
            raw_brief = (getattr(primary_topic, "summary_brief", "") or "").strip()
            if raw_brief:
                brief_text = (
                    raw_brief
                    if include_internal_ids
                    else _TURN_PREFIX_RE.sub("", raw_brief)
                )
                zone1_sections.append(
                    f"## Earlier In This Conversation — Topic Summary: {primary_topic.title}\n{brief_text}"
                )
        elif memory_context is None:
            legacy_lines: list[str] = []
            if legacy_conversation_summary and legacy_conversation_summary.strip():
                convo = (
                    legacy_conversation_summary.strip()
                    if include_internal_ids
                    else _TURN_PREFIX_RE.sub("", legacy_conversation_summary).strip()
                )
                legacy_lines.append(f"Conversation summary: {convo}")
            for idx, turn_sum in enumerate(legacy_prev_turn_summaries or [], start=1):
                if turn_sum and turn_sum.strip():
                    if include_internal_ids:
                        legacy_lines.append(f"Recent turn {idx}: {turn_sum.strip()}")
                    else:
                        legacy_lines.append(f"- {_TURN_PREFIX_RE.sub('', turn_sum).strip()}")
            if legacy_relevant_turns:
                if include_internal_ids:
                    legacy_lines.append("Relevant past turn pointers (internal tool lookup only):")
                    for ptr in legacy_relevant_turns:
                        legacy_lines.append(f"- (turn_id={ptr.turn_id}): {ptr.summary}")
                else:
                    legacy_lines.append("Earlier relevant context:")
                    for ptr in legacy_relevant_turns:
                        legacy_lines.append(f"- {_TURN_PREFIX_RE.sub('', ptr.summary).strip()}")
            if legacy_lines:
                zone1_sections.append("## Earlier Conversation Context\n" + "\n".join(legacy_lines))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "\n\n".join(zone1_sections)}
        ]

        # -------- ZONE 2: Append-Only Uncompacted Raw Turns --------
        zone2_turns = []
        if primary_topic is not None and getattr(primary_topic, "uncompacted_turns", None):
            zone2_turns = list(primary_topic.uncompacted_turns)
        elif memory_context is not None and getattr(memory_context, "recent_turns", None):
            zone2_turns = list(memory_context.recent_turns)

        for turn in zone2_turns:
            speaker_type = getattr(turn, "speaker_type", "paired")
            sender_name = (getattr(turn, "sender_name", None) or "").strip()
            q = (getattr(turn, "user_query", "") or "").strip()
            a = (getattr(turn, "assistant_answer", "") or "").strip()
            if speaker_type == "human" and q:
                messages.append(
                    {"role": "user", "content": f"[{sender_name}]: {q}" if sender_name else q}
                )
            elif speaker_type == "assistant" and a:
                messages.append({"role": "assistant", "content": a})
            else:
                if q:
                    messages.append({"role": "user", "content": q})
                if a:
                    messages.append({"role": "assistant", "content": a})

        # -------- ZONE 3: Dynamic Per-Turn Suffix (Trailing User Message) --------
        zone3_sections: list[str] = []

        # Chronological short-term continuity: if the latest 1-3 active turns belong to a
        # different topic than primary_topic (or were just compacted out of Zone 2), inject
        # only the missing turns here in Zone 3 so Zone 1+2 KV cache stays intact while the
        # model never loses awareness of what the user literally just said.
        if memory_context is not None and getattr(memory_context, "recent_turns", None):
            zone2_ids = {
                str(getattr(t, "turn_id", ""))
                for t in zone2_turns
                if getattr(t, "turn_id", None)
            }
            zone2_indices = {
                int(getattr(t, "turn_index", -1))
                for t in zone2_turns
                if getattr(t, "turn_index", None) is not None
            }
            missing_recent = [
                rt
                for rt in list(memory_context.recent_turns)
                if (
                    (getattr(rt, "turn_id", None) and str(rt.turn_id) not in zone2_ids)
                    or (
                        not getattr(rt, "turn_id", None)
                        and getattr(rt, "turn_index", None) not in zone2_indices
                    )
                )
            ]
            if missing_recent:
                recent_lines = ["### Most Recent Turns In This Chat (Chronological)"]
                for rt in missing_recent:
                    rq = (getattr(rt, "user_query", "") or "").strip()
                    ra = (getattr(rt, "assistant_answer", "") or "").strip()
                    if rq or ra:
                        parts: list[str] = []
                        if rq:
                            parts.append(f"User: {rq}")
                        if ra:
                            parts.append(f"Assistant: {ra[:600]}")
                        recent_lines.append("- " + "\n  ".join(parts))
                if len(recent_lines) > 1:
                    zone3_sections.append("\n".join(recent_lines))

        if secondary_topics:
            sec_lines = ["### Related Earlier Topic Context"]
            for sec in secondary_topics:
                sec_brief = (getattr(sec, "summary_brief", "") or "").strip()
                if sec_brief:
                    cleaned = (
                        sec_brief
                        if include_internal_ids
                        else _TURN_PREFIX_RE.sub("", sec_brief)
                    )
                    sec_lines.append(f"- **{sec.title}**: {cleaned}")
                for st in list(getattr(sec, "uncompacted_turns", None) or [])[-3:]:
                    sq = (getattr(st, "user_query", "") or "").strip()
                    sa = (getattr(st, "assistant_answer", "") or "").strip()
                    if sq or sa:
                        sec_lines.append(f"  - User: {sq} | Assistant: {sa[:400]}")
            if len(sec_lines) > 1:
                zone3_sections.append("\n".join(sec_lines))

        if memory_context is not None and getattr(memory_context, "topic_shift_suspected", False):
            zone3_sections.append(_TOPIC_SHIFT_AUTONOMY_NOTE)

        if inline_images:
            img_names = ", ".join(img.filename for img in list(inline_images)[:5])
            zone3_sections.append(
                "### Directly Attached Image(s)\n"
                f"The user attached image(s) directly in this message ({img_names}). "
                "They are ALREADY visible in your current vision input—do NOT call image inspection "
                "tools for directly attached images. Ignore any background document excerpts that "
                "are unrelated to the user's question, and do NOT cite them."
            )

        if retrieved_images:
            fig_labels = ", ".join(img.filename for img in retrieved_images)
            zone3_sections.append(
                "### Retrieved Document Figure Image(s)\n"
                f"The following retrieved document figure(s) are also attached visually in your "
                f"current vision input ({fig_labels}). Read them directly alongside their "
                "transcribed text below, and cite their bracket numbers [N] when referencing them."
            )

        has_inline_evidence = bool(inline_documents or inline_images)
        if include_zero_chunk_addendum and not chunks and not has_inline_evidence:
            if manifest_block:
                zone3_sections.append(_MANIFEST_INSPECTION_ADDENDUM)
            else:
                zone3_sections.append(_ZERO_CHUNK_HONESTY_ADDENDUM)

        inline_docs_block = format_inline_documents_section(list(inline_documents))
        if inline_docs_block:
            zone3_sections.append(inline_docs_block)

        chunks_block = cls._format_chunks_section(
            list(chunks),
            include_internal_ids=include_internal_ids,
        )
        if chunks_block:
            zone3_sections.append(chunks_block)

        zone3_sections.append(user_query_text)
        combined_user_text = "\n\n".join(zone3_sections)
        combined_images = [*list(inline_images), *list(retrieved_images)]
        messages.append(
            {
                "role": "user",
                "content": build_multimodal_user_content(
                    combined_user_text,
                    combined_images,
                ),
            }
        )
        return messages

    def _build_system_prompt(
        self,
        request: SingleStepRequest,
        chunks: list[RetrievedChunk],
        *,
        manifest_block: str = "",
        include_internal_ids: bool = True,
    ) -> str:
        """Legacy flat-prompt builder retained for backward compatibility with helper callers/tests."""
        sections: list[str] = [_GROUNDED_SYSTEM_DIRECTIVE]

        has_inline_evidence = bool(request.inline_documents or request.inline_images)
        if request.inline_images:
            img_names = ", ".join(img.filename for img in request.inline_images[:5])
            sections.append(
                "### Directly Attached Image(s)\n"
                f"The user attached image(s) directly in this message ({img_names}). "
                "They are ALREADY visible in your current vision input—do NOT call image inspection "
                "tools for directly attached images. Ignore any background document excerpts that "
                "are unrelated to the user's question, and do NOT cite them."
            )
        if not chunks and not has_inline_evidence:
            if manifest_block:
                sections.append(_MANIFEST_INSPECTION_ADDENDUM)
            else:
                sections.append(_ZERO_CHUNK_HONESTY_ADDENDUM)

        custom = (request.custom_instructions or "").strip()
        if custom:
            sections.append(f"### Custom Instructions\n{custom}")

        memory_block = self._format_memory_section(
            request,
            include_internal_ids=include_internal_ids,
        )
        if memory_block:
            sections.append(f"## Earlier Conversation Context\n{memory_block}")

        if manifest_block:
            sections.append(manifest_block)

        inline_docs_block = format_inline_documents_section(request.inline_documents)
        if inline_docs_block:
            sections.append(inline_docs_block)

        chunks_block = self._format_chunks_section(
            chunks,
            include_internal_ids=include_internal_ids,
        )
        if chunks_block:
            sections.append(chunks_block)

        return "\n\n".join(sections)

    def _build_graph(self) -> Any:
        router = self

        async def retrieve_and_hydrate(
            state: SingleStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")

            resolved_collection: str | None = None
            if req.rag_collection_name:
                resolved_collection = req.rag_collection_name
            elif req.workspace_id is not None:
                resolved_collection = settings.workspace_collection_name(req.workspace_id)
            elif req.user_id is not None:
                resolved_collection = settings.user_collection_name(req.user_id)

            manifest = SourceManifest()
            conv_uuid: UUID | None = None
            if req.thread_id:
                try:
                    conv_uuid = UUID(req.thread_id)
                except (ValueError, TypeError):
                    conv_uuid = None
            if (req.user_id is not None or req.workspace_id is not None) and (
                req.document_ids or conv_uuid is not None
            ):
                try:
                    manifest = await router._get_corrective_retriever().manifest_builder.build(
                        user_id=req.user_id,
                        document_ids=req.document_ids,
                        collection_name=resolved_collection,
                        conversation_id=conv_uuid,
                        workspace_id=req.workspace_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Single-step source manifest build skipped (%s: %s).",
                        type(exc).__name__,
                        exc,
                    )

            chunks: list[RetrievedChunk] = list(req.chunks)
            if not chunks and (req.user_id is not None or req.workspace_id is not None):
                retrieval_start = time.perf_counter()
                doc_filenames = extract_manifest_filenames(manifest, req.inline_documents)
                writer(
                    RouterStreamEvent(
                        event="step_started",
                        route=PipelineRoute.SINGLE_STEP,
                        data={
                            "step": "retrieval",
                            "doc_filenames": doc_filenames,
                            "doc_count": len(manifest.documents) or len(req.document_ids or []),
                        },
                    )
                )
                try:
                    chunks = await router._retrieve_and_hydrate(req)
                    source_filenames, pages = extract_safe_chunk_sources(chunks, manifest)
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.SINGLE_STEP,
                            data={
                                "step": "retrieval",
                                "chunk_count": len(chunks),
                                "source_filenames": source_filenames,
                                "pages": pages,
                                "latency_ms": (time.perf_counter() - retrieval_start)
                                * 1000,
                            },
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Single-step retrieval failed (%s: %s); continuing with zero chunks.",
                        type(exc).__name__,
                        exc,
                    )
                    chunks = []
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.SINGLE_STEP,
                            data={
                                "step": "retrieval",
                                "chunk_count": 0,
                                "error": type(exc).__name__,
                                "latency_ms": (time.perf_counter() - retrieval_start)
                                * 1000,
                            },
                        )
                    )

                # Bounded CRAG correction (CRAG_MAX_REWRITES=1) when docs exist but retrieval was empty/weak
                corrector = router._get_corrective_retriever()
                if (
                    req.document_ids
                    and settings.CRAG_ENABLED
                    and corrector.needs_correction(chunks)
                ):
                    crag_start = time.perf_counter()
                    writer(
                        RouterStreamEvent(
                            event="step_started",
                            route=PipelineRoute.SINGLE_STEP,
                            data={"step": "crag_rewrite"},
                        )
                    )
                    recent_hints = (
                        [
                            (t.user_query or t.summary or "").strip()[:160]
                            for t in req.memory_context.recent_turns[-3:]
                            if (t.user_query or t.summary or "").strip()
                        ]
                        if req.memory_context is not None
                        else list(req.prev_turn_summaries[-3:])
                    )
                    try:
                        crag_res = await corrector.evaluate_and_correct(
                            query=req.query,
                            initial_chunks=chunks,
                            user_id=req.user_id,
                            document_ids=req.document_ids,
                            retriever=router._get_retriever(),
                            reranker=router._get_reranker(),
                            hydrator=router._get_hydrator(),
                            manifest=manifest,
                            recent_turn_hints=recent_hints,
                            collection_name=resolved_collection,
                            workspace_id=req.workspace_id,
                            retrieve_top_k=router.retrieve_top_k,
                            rerank_max_k=router.rerank_max_k,
                            rerank_token_budget=router.rerank_token_budget,
                        )
                        chunks = crag_res.chunks
                        manifest = crag_res.manifest
                        writer(
                            RouterStreamEvent(
                                event="step_completed",
                                route=PipelineRoute.SINGLE_STEP,
                                data={
                                    "step": "crag_rewrite",
                                    "grade": crag_res.grade,
                                    "chunk_count": len(chunks),
                                    "latency_ms": (time.perf_counter() - crag_start) * 1000,
                                },
                            )
                        )
                    except Exception as exc:
                        logger.warning(
                            "Single-step CRAG pass failed (%s: %s); proceeding with initial chunks.",
                            type(exc).__name__,
                            exc,
                        )
                        writer(
                            RouterStreamEvent(
                                event="step_completed",
                                route=PipelineRoute.SINGLE_STEP,
                                data={
                                    "step": "crag_rewrite",
                                    "error": type(exc).__name__,
                                    "chunk_count": len(chunks),
                                    "latency_ms": (time.perf_counter() - crag_start) * 1000,
                                },
                            )
                        )

            if scope is not None:
                scope.register_chunks(chunks)

            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            selected_openai_tools: list[dict[str, Any]] = []
            if authorized_tools:
                tool_sel = await select_route_tools(
                    retriever=router._get_tool_retriever(),
                    authorized_tools=authorized_tools,
                    thoughts=[req.query],
                    chunks=chunks,
                    memory_context=req.memory_context,
                    max_total=settings.MCP_TOOL_RETRIEVAL_MAX_K,
                )
                selected_openai_tools = [
                    t.to_openai_tool_schema() for t in tool_sel.tools
                ]

            has_tools = bool(selected_openai_tools)
            manifest_block = manifest.to_prompt_block(include_internal_ids=has_tools)
            retrieved_images = await resolve_retrieved_chunk_images(
                chunks,
                existing_images=req.inline_images,
            )
            messages = router.build_kv_messages(
                base_directive=_GROUNDED_SYSTEM_DIRECTIVE,
                user_query_text=req.query,
                memory_context=req.memory_context,
                custom_instructions=req.custom_instructions,
                manifest_block=manifest_block,
                chunks=chunks,
                inline_documents=req.inline_documents,
                inline_images=req.inline_images,
                retrieved_images=retrieved_images,
                include_internal_ids=has_tools,
                include_zero_chunk_addendum=True,
                legacy_conversation_summary=req.conversation_summary,
                legacy_prev_turn_summaries=req.prev_turn_summaries,
                legacy_relevant_turns=req.relevant_turns,
            )
            return {
                "chunks": chunks,
                "selected_openai_tools": selected_openai_tools,
                "messages": messages,
                "pending_tool_calls": [],
                "stagnation": StagnationTracker(),
                "force_final_synthesis": False,
                "tool_traces": [],
                "answer_parts": [],
            }

        async def generate(
            state: SingleStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            scope: ToolRequestScope | None = configurable.get("scope")
            openai_tools: list[dict[str, Any]] = filter_active_openai_tools(
                state.get("selected_openai_tools")
                if state.get("selected_openai_tools") is not None
                else (configurable.get("openai_tools") or []),
                scope,
            )

            messages = list(state.get("messages") or [])
            answer_parts = list(state.get("answer_parts") or [])
            force_final = bool(state.get("force_final_synthesis", False))
            active_tools = (
                openai_tools
                if (not force_final and mcp_client is not None and openai_tools)
                else None
            )

            round_text: list[str] = []
            tool_acc = StreamToolCallAccumulator()
            thought_sanitizer = StreamingThoughtSanitizer()

            try:
                cache_key = build_prompt_cache_key(
                    "single_step",
                    getattr(req, "user_id", None),
                    getattr(req, "conversation_id", None),
                )
                stream = await router._create_stream(
                    messages=messages,
                    tools=active_tools,
                    has_images=bool(req.inline_images)
                    or any(c.chunk_type == "image" for c in (state.get("chunks") or [])),
                    model_name=req.model_name,
                    prompt_cache_key=cache_key,
                )
                async for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        log_prompt_cache_usage(
                            route="single_step",
                            model=req.model_name or router.model_name,
                            usage=chunk_usage,
                        )
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue

                    reasoning_raw = extract_reasoning_delta(delta)
                    if reasoning_raw:
                        safe_thought = thought_sanitizer.feed(reasoning_raw)
                        if safe_thought:
                            writer(
                                RouterStreamEvent(
                                    event="thought_delta",
                                    route=PipelineRoute.SINGLE_STEP,
                                    data={"delta": safe_thought},
                                )
                            )

                    content_delta = getattr(delta, "content", None)
                    if content_delta:
                        tail_thought = thought_sanitizer.flush()
                        if tail_thought:
                            writer(
                                RouterStreamEvent(
                                    event="thought_delta",
                                    route=PipelineRoute.SINGLE_STEP,
                                    data={"delta": tail_thought},
                                )
                            )
                        round_text.append(content_delta)
                        answer_parts.append(content_delta)
                        writer(
                            RouterStreamEvent(
                                event="token",
                                route=PipelineRoute.SINGLE_STEP,
                                data={"delta": content_delta},
                            )
                        )

                    tool_acc.feed(getattr(delta, "tool_calls", None))

                tail_thought = thought_sanitizer.flush()
                if tail_thought:
                    writer(
                        RouterStreamEvent(
                            event="thought_delta",
                            route=PipelineRoute.SINGLE_STEP,
                            data={"delta": tail_thought},
                        )
                    )
            except Exception as exc:
                logger.error(
                    "Single-step generation round failed ({}: {}).",
                    type(exc).__name__,
                    exc,
                )
                writer(
                    RouterStreamEvent(
                        event="error",
                        route=PipelineRoute.SINGLE_STEP,
                        data={"message": f"Generation error: {type(exc).__name__}"},
                    )
                )
                return {
                    "messages": messages,
                    "answer_parts": answer_parts,
                    "pending_tool_calls": [],
                    "generation_error": f"{type(exc).__name__}: {exc}",
                }

            if not tool_acc.has_calls() or mcp_client is None or force_final:
                return {
                    "messages": messages,
                    "answer_parts": answer_parts,
                    "pending_tool_calls": [],
                }

            prior_count = len(state.get("tool_traces") or [])
            assistant_tool_calls_payload = tool_acc.to_openai_tool_calls(
                id_prefix="call",
                start_offset=prior_count,
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text) or None,
                    "tool_calls": assistant_tool_calls_payload,
                }
            )
            return {
                "messages": messages,
                "answer_parts": answer_parts,
                "pending_tool_calls": assistant_tool_calls_payload,
            }

        def route_after_generate(
            state: SingleStepState,
        ) -> Literal["execute_tools", "finalize"]:
            if state.get("pending_tool_calls"):
                return "execute_tools"
            return "finalize"

        async def execute_tools(
            state: SingleStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            scope: ToolRequestScope | None = configurable.get("scope")

            messages = list(state.get("messages") or [])
            tool_traces = list(state.get("tool_traces") or [])
            stagnation = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker()
            )
            force_final = bool(state.get("force_final_synthesis", False))
            pending = list(state.get("pending_tool_calls") or [])

            for tc_payload in pending:
                tool_name = tc_payload["function"]["name"]
                raw_args = tc_payload["function"]["arguments"]
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}

                writer(
                    RouterStreamEvent(
                        event="step_started",
                        route=PipelineRoute.SINGLE_STEP,
                        data={
                            "step": "tool_call",
                            "tool_name": tool_name,
                            "arguments": parsed_args,
                        },
                    )
                )

                tc_start = time.perf_counter()
                call_success = True
                call_error: str | None = None
                try:
                    call_res = await mcp_client.call_tool(tool_name, parsed_args)
                    serialized = _serialize_tool_result(call_res)
                    _sync_web_disabled_flag(serialized, scope)
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=True,
                            latency_ms=tc_latency,
                        )
                    )
                    doc_event = _maybe_extract_document_event(
                        tool_name=tool_name,
                        arguments=parsed_args,
                        serialized_output=serialized,
                        task_id="single_step",
                    )
                    if doc_event is not None:
                        writer(
                            RouterStreamEvent(
                                event="document_updated",
                                route=PipelineRoute.SINGLE_STEP,
                                data=doc_event,
                            )
                        )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.SINGLE_STEP,
                            data={
                                "step": "tool_call",
                                "tool_name": tool_name,
                                "success": True,
                                "latency_ms": tc_latency,
                            },
                        )
                    )
                except Exception as exc:
                    call_success = False
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    err_msg = str(exc) or type(exc).__name__
                    call_error = err_msg
                    serialized = json.dumps({"error": err_msg})
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=False,
                            latency_ms=tc_latency,
                            error=err_msg,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.SINGLE_STEP,
                            data={
                                "step": "tool_call",
                                "tool_name": tool_name,
                                "success": False,
                                "error": err_msg,
                                "latency_ms": tc_latency,
                            },
                        )
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_payload["id"],
                        "name": tool_name,
                        "content": serialized,
                    }
                )

                directive = evaluate_tool_loop_guard(
                    tracker=stagnation,
                    actor_id=_SINGLE_STEP_TAG,
                    tool_name=tool_name,
                    arguments=parsed_args,
                    success=call_success,
                    output=serialized,
                    error=call_error,
                )
                if directive.observer_message:
                    messages.append(
                        {
                            "role": "system",
                            "content": directive.observer_message,
                        }
                    )
                if directive.should_force_final_synthesis:
                    force_final = True

            merged_chunks: list[RetrievedChunk] = list(state.get("chunks") or [])
            if scope is not None and scope.registered_chunks:
                seen_cids = {c.chunk_id for c in merged_chunks}
                for rc in scope.registered_chunks:
                    if rc.chunk_id not in seen_cids:
                        merged_chunks.append(rc)
                        seen_cids.add(rc.chunk_id)

            updated_tools = filter_active_openai_tools(
                state.get("selected_openai_tools"), scope
            )
            if scope is not None and scope.allowed_asset_keys:
                present_tool_names = {
                    str((t.get("function") or {}).get("name") or "")
                    for t in updated_tools
                }
                if "inspect_image" not in present_tool_names:
                    authorized_tools: list[ToolCatalogItem] = (
                        configurable.get("authorized_tools") or []
                    )
                    inspect_item = next(
                        (t for t in authorized_tools if t.tool_name == "inspect_image"),
                        None,
                    )
                    if inspect_item is not None:
                        updated_tools = [*updated_tools, inspect_item.to_openai_tool_schema()]

            return {
                "chunks": merged_chunks,
                "messages": messages,
                "selected_openai_tools": updated_tools,
                "tool_traces": tool_traces,
                "stagnation": stagnation,
                "force_final_synthesis": force_final,
                "pending_tool_calls": [],
            }

        def finalize(
            state: SingleStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            chunks = list(state.get("chunks") or [])
            answer_parts = list(state.get("answer_parts") or [])
            tool_traces = list(state.get("tool_traces") or [])
            generation_error = state.get("generation_error")
            route_start = float(state.get("route_start") or time.perf_counter())

            final_answer = "".join(answer_parts).strip()

            if generation_error and not final_answer:
                citations: list[Citation] = []
                is_rate_limit = "RateLimitError" in generation_error or "429" in generation_error
                final_answer = (
                    _RATE_LIMIT_ERROR_FALLBACK_ANSWER
                    if is_rate_limit
                    else _GENERATION_ERROR_FALLBACK_ANSWER
                )
                writer(
                    RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.SINGLE_STEP,
                        data={"delta": final_answer},
                    )
                )
            else:
                if req.inline_images and chunks and final_answer and not extract_cited_indices(final_answer):
                    # User attached image(s) directly and the model answered purely from them
                    # without citing background RAG chunks; omit unrelated document citations.
                    citations = _merge_web_citations([], scope)
                else:
                    citations = _merge_web_citations(_chunks_to_citations(chunks), scope)

                if citations:
                    writer(
                        RouterStreamEvent(
                            event="citations",
                            route=PipelineRoute.SINGLE_STEP,
                            data={
                                "citations": [c.model_dump(mode="json") for c in citations]
                            },
                        )
                    )

                if not final_answer:
                    final_answer = _NO_EVIDENCE_FALLBACK_ANSWER
                    writer(
                        RouterStreamEvent(
                            event="token",
                            route=PipelineRoute.SINGLE_STEP,
                            data={"delta": final_answer},
                        )
                    )

            response = SingleStepResponse(
                route=PipelineRoute.SINGLE_STEP,
                model_answer=final_answer,
                grounded=bool(citations) or bool(req.inline_images and not generation_error),
                citations=citations,
                tool_calls=tool_traces,
                model_name=req.model_name or router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.SINGLE_STEP,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        graph = StateGraph(SingleStepState)
        graph.add_node("retrieve_and_hydrate", retrieve_and_hydrate)
        graph.add_node("generate", generate)
        graph.add_node("execute_tools", execute_tools)
        graph.add_node("finalize", finalize)

        graph.add_edge(START, "retrieve_and_hydrate")
        graph.add_edge("retrieve_and_hydrate", "generate")
        graph.add_conditional_edges(
            "generate",
            route_after_generate,
            {
                "execute_tools": "execute_tools",
                "finalize": "finalize",
            },
        )
        graph.add_edge("execute_tools", "generate")
        graph.add_edge("finalize", END)

        return graph.compile()

    async def stream(
        self,
        request: SingleStepRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Run the compiled Single-Step LangGraph and yield typed `RouterStreamEvent` events."""
        route_start = time.perf_counter()
        scope = ToolRequestScope(
            scope_type="workspace" if request.workspace_id is not None else "personal",
            user_id=request.user_id,
            workspace_id=request.workspace_id,
            channel_id=request.channel_id,
            thread_id=request.thread_id,
            document_ids=request.document_ids,
        )
        clean_request = (
            request.model_copy(update={"server_credentials": {}})
            if request.server_credentials
            else request
        )
        initial_state: SingleStepState = {
            "request": clean_request,
            "route_start": route_start,
        }

        tools_disabled_by_policy = (
            request.allowed_tool_names is not None
            and len(request.allowed_tool_names) == 0
        )

        async with tool_request_scope(scope):
            if not tools_disabled_by_policy:
                async with MultiServerMCPClient(
                    internal_server=self._get_mcp_server(),
                    resolved_tools=request.resolved_tools,
                    server_credentials=request.server_credentials,
                    client_factory=Client,
                ) as mcp_client:
                    raw_tools = (
                        []
                        if request.resolved_tools is not None
                        else await mcp_client.list_tools()
                    )
                    authorized_tools = build_authorized_catalog(
                        resolved_tools=request.resolved_tools,
                        raw_mcp_tools=raw_tools,
                        route_tag=_SINGLE_STEP_TAG,
                        allowed_tool_names=request.allowed_tool_names,
                    )

                    async for event in self.graph.astream(
                        initial_state,
                        config={
                            "recursion_limit": settings.AGENT_GRAPH_RECURSION_LIMIT,
                            "configurable": {
                                "scope": scope,
                                "mcp_client": mcp_client,
                                "authorized_tools": authorized_tools,
                            },
                        },
                        stream_mode="custom",
                    ):
                        yield event
            else:
                async for event in self.graph.astream(
                    initial_state,
                    config={
                        "recursion_limit": settings.AGENT_GRAPH_RECURSION_LIMIT,
                        "configurable": {
                            "scope": scope,
                            "mcp_client": None,
                            "authorized_tools": [],
                        },
                    },
                    stream_mode="custom",
                ):
                    yield event

    async def run(self, request: SingleStepRequest) -> SingleStepResponse:
        """Non-streaming convenience wrapper consuming `stream(request)` into `SingleStepResponse`."""
        done_payload: dict[str, Any] | None = None
        async for event in self.stream(request):
            if event.event == "done":
                done_payload = event.data

        if done_payload is None:
            return SingleStepResponse(
                route=PipelineRoute.SINGLE_STEP,
                model_answer=_NO_EVIDENCE_FALLBACK_ANSWER,
                grounded=False,
                model_name=self.model_name,
                latency_ms=0.0,
            )
        return SingleStepResponse.model_validate(done_payload)


__all__ = ["SingleStepState", "SingleStepRouter"]
