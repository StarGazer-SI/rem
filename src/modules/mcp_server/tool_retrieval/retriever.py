import asyncio
from collections.abc import Sequence
import math
import re
from typing import Any
from uuid import NAMESPACE_OID, UUID, uuid5

from loguru import logger

from clients.web_search_client import WEB_TOOL_NAMES, is_web_search_available
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.mcp_server.model import MCPApprovalMode, MCPToolRisk, MCPTransport
from modules.mcp_server.registry.schema import ResolvedToolEntry
from modules.mcp_server.tool_retrieval.indexer import build_tool_retrieval_card
from modules.mcp_server.tool_retrieval.schema import (
    ToolCatalogItem,
    ToolRetrievalHit,
    ToolSelectionResult,
)
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.schema import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "need",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "use",
        "user",
        "with",
    }
)


def _extract_mcp_tags(tool: Any) -> set[str]:
    meta = getattr(tool, "meta", None) or {}
    fastmcp_meta = meta.get("fastmcp") if isinstance(meta, dict) else {}
    tags = fastmcp_meta.get("tags", []) if isinstance(fastmcp_meta, dict) else []
    if not tags:
        raw_tags = getattr(tool, "tags", None)
        if raw_tags:
            tags = list(raw_tags)
    return set(tags)


def _to_chunk_uuid(raw_id: str | UUID, index: int) -> UUID:
    if isinstance(raw_id, UUID):
        return raw_id
    try:
        return UUID(str(raw_id))
    except (ValueError, TypeError):
        return uuid5(NAMESPACE_OID, f"mcp-tool:{index}:{raw_id}")


def _tokenize(text: str) -> list[str]:
    return [
        tok
        for tok in _TOKEN_RE.findall((text or "").lower().replace("_", " "))
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def build_authorized_catalog(
    *,
    resolved_tools: Sequence[ToolCatalogItem | ResolvedToolEntry] | None = None,
    raw_mcp_tools: Sequence[Any] = (),
    route_tag: str | None = None,
    allowed_tool_names: set[str] | None = None,
    exclude_tool_names: set[str] | None = None,
    approval_required_tools: set[str] | None = None,
) -> list[ToolCatalogItem]:
    """Normalize either pre-resolved RBAC tool entries or raw FastMCP tools into `ToolCatalogItem`s.

    Shared by `SingleStepRouter`, `MultiStepRouter`, and `AgenticRouter` so route tag
    filtering, offline web-tool suppression, schema extraction, and HIL approval flags
    stay consistent across all tiers.
    """
    hil_set = approval_required_tools or set()
    excluded = set(exclude_tool_names or set())
    if not is_web_search_available():
        excluded.update(WEB_TOOL_NAMES)
    items: list[ToolCatalogItem] = []
    seen_ids: set[str] = set()

    if resolved_tools is not None:
        bare_counts: dict[str, int] = {}
        for entry in resolved_tools:
            tname = getattr(entry, "tool_name", "")
            if tname:
                bare_counts[tname] = bare_counts.get(tname, 0) + 1

        for entry in resolved_tools:
            if isinstance(entry, ToolCatalogItem):
                item = entry
                bare_name = entry.tool_name
            else:
                bare_name = entry.tool_name
                is_external = entry.transport != MCPTransport.IN_PROCESS
                dispatch_name = (
                    f"{entry.server_slug}__{bare_name}"
                    if (is_external and bare_counts.get(bare_name, 0) > 1)
                    else bare_name
                )
                item = ToolCatalogItem(
                    tool_id=str(entry.tool_id),
                    server_id=str(entry.server_id),
                    server_slug=entry.server_slug,
                    server_name=entry.server_name,
                    tool_name=dispatch_name,
                    display_name=entry.display_name,
                    description=(entry.description or "").strip() or bare_name,
                    input_schema=dict(
                        entry.input_schema or {"type": "object", "properties": {}}
                    ),
                    risk_level=entry.risk_level,
                    effective_approval_mode=entry.effective_approval_mode,
                    is_enabled_globally=True,
                )

            if item.tool_name in excluded or bare_name in excluded:
                continue
            if (
                allowed_tool_names is not None
                and item.tool_name not in allowed_tool_names
                and bare_name not in allowed_tool_names
            ):
                continue
            if (
                (item.tool_name in hil_set or bare_name in hil_set)
                and not item.requires_approval
            ):
                item = item.model_copy(
                    update={"effective_approval_mode": MCPApprovalMode.REQUIRE_HIL}
                )
            if item.tool_id in seen_ids:
                continue
            seen_ids.add(item.tool_id)
            items.append(item)
        return items

    for raw in raw_mcp_tools:
        if route_tag and route_tag not in _extract_mcp_tags(raw):
            continue
        tname = str(getattr(raw, "name", "") or "").strip()
        if not tname:
            continue
        if tname in excluded:
            continue
        if allowed_tool_names is not None and tname not in allowed_tool_names:
            continue

        tid = str(uuid5(NAMESPACE_OID, f"mcp-tool:{tname}"))
        if tid in seen_ids:
            continue
        seen_ids.add(tid)

        input_schema = (
            getattr(raw, "input_schema", None)
            or getattr(raw, "inputSchema", None)
            or {"type": "object", "properties": {}}
        )
        eff_mode = (
            MCPApprovalMode.REQUIRE_HIL
            if tname in hil_set
            else MCPApprovalMode.AUTO_APPROVE
        )
        items.append(
            ToolCatalogItem(
                tool_id=tid,
                server_id=None,
                server_slug="builtin-mcp",
                server_name="Built-in MCP Tools",
                tool_name=tname,
                display_name=getattr(raw, "title", None),
                description=(getattr(raw, "description", None) or "").strip() or tname,
                input_schema=dict(input_schema),
                risk_level=MCPToolRisk.READ_ONLY,
                effective_approval_mode=eff_mode,
                is_enabled_globally=True,
            )
        )

    return items


def _lexical_fallback_select(
    query: str,
    authorized_tools: list[ToolCatalogItem],
    *,
    max_k: int,
) -> list[ToolCatalogItem]:
    """Offline BM25-lite lexical scorer over Option-2 retrieval cards capped at `max_k`."""
    if not authorized_tools or max_k <= 0:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return authorized_tools[:max_k]

    doc_tokens_list: list[list[str]] = [
        _tokenize(build_tool_retrieval_card(item)) for item in authorized_tools
    ]
    n_docs = len(authorized_tools)
    df: dict[str, int] = {}
    for tokens in doc_tokens_list:
        for unique_tok in set(tokens):
            df[unique_tok] = df.get(unique_tok, 0) + 1

    scored: list[tuple[float, int, ToolCatalogItem]] = []
    q_set = set(query_tokens)
    for idx, (item, doc_tokens) in enumerate(zip(authorized_tools, doc_tokens_list)):
        if not doc_tokens:
            scored.append((0.0, idx, item))
            continue

        tf: dict[str, int] = {}
        for tok in doc_tokens:
            tf[tok] = tf.get(tok, 0) + 1

        score = 0.0
        name_tokens = set(_tokenize(item.tool_name))
        for q_tok in q_set:
            freq = tf.get(q_tok, 0)
            if freq > 0:
                idf = math.log((n_docs + 1.0) / (df.get(q_tok, 0) + 0.5)) + 1.0
                score += idf * (1.0 + math.log(freq))
                if q_tok in name_tokens:
                    score += 1.5
        scored.append((score, idx, item))

    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    positive = [item for score, _idx, item in scored if score > 0.0]
    if positive:
        return positive[:max_k]
    return [item for _score, _idx, item in scored[:max_k]]


class AdaptiveToolRetriever:
    """Post-RBAC adaptive MCP tool retriever with `<= bypass_threshold` bypass & Dynamic Top-K Pruning.

    Invariants:
    - Never retrieves tools outside the caller's post-ABAC/RBAC `authorized_tools` list.
    - When `len(authorized_tools) <= bypass_threshold` (default `12`), returns all authorized
      tools immediately at `0 ms` in deterministic alphabetical order (for KV-cache prefix
      stability) with zero Qdrant, embedding, or reranker calls.
    - When `len(authorized_tools) > bypass_threshold`, queries Qdrant with a strict
      `tool_id IN authorized_tool_ids` pre-filter, reranks via `DocumentReranker`
      (Two-Anchor calibration + Dynamic Top-K Pruning capped at `max_k = 3`), and hydrates
      full `ToolCatalogItem` specs strictly from the in-memory authorized map.
    - Degrades seamlessly to in-memory lexical fallback when Qdrant is disabled, empty,
      or transiently unreachable.
    """

    def __init__(
        self,
        *,
        vector_store: ToolCatalogVectorStore | None = None,
        reranker: DocumentReranker | None = None,
        bypass_threshold: int | None = None,
        max_k: int | None = None,
        min_score: float | None = None,
        relative_ratio: float | None = None,
        recall_top_k: int | None = None,
        token_budget: int | None = None,
    ) -> None:
        cfg = get_runtime_config()
        g_cfg = cfg.agent_guardrails
        self.vector_store = vector_store or ToolCatalogVectorStore()
        self.bypass_threshold = (
            bypass_threshold
            if bypass_threshold is not None
            else g_cfg.mcp_tool_bypass_threshold
        )
        self.max_k = max_k if max_k is not None else g_cfg.mcp_tool_retrieval_max_k
        self.min_score = (
            min_score
            if min_score is not None
            else g_cfg.mcp_tool_retrieval_min_score
        )
        self.relative_ratio = (
            relative_ratio
            if relative_ratio is not None
            else cfg.rag_reranker.relative_ratio
        )
        resolved_recall = (
            recall_top_k if recall_top_k is not None else g_cfg.mcp_tool_recall_top_k
        )
        resolved_budget = (
            token_budget if token_budget is not None else g_cfg.mcp_tool_token_budget
        )
        self.recall_top_k = max(1, resolved_recall)
        self.token_budget = max(256, resolved_budget)
        self.reranker = reranker or DocumentReranker(
            min_score=self.min_score,
            relative_ratio=self.relative_ratio,
        )

    @staticmethod
    def _deduplicate_authorized(
        authorized_tools: Sequence[ToolCatalogItem],
    ) -> tuple[list[ToolCatalogItem], dict[str, ToolCatalogItem]]:
        ordered: list[ToolCatalogItem] = []
        by_id: dict[str, ToolCatalogItem] = {}
        for item in authorized_tools:
            tid = str(item.tool_id)
            if tid in by_id:
                continue
            by_id[tid] = item
            ordered.append(item)
        return ordered, by_id

    async def _rerank_and_hydrate(
        self,
        *,
        query: str,
        hits: list[ToolRetrievalHit],
        authorized_map: dict[str, ToolCatalogItem],
        max_k: int,
    ) -> list[ToolCatalogItem]:
        chunks: list[RetrievedChunk] = []
        chunk_to_tool_id: dict[UUID, str] = {}

        for idx, hit in enumerate(hits):
            tid = str(hit.tool_id)
            tool_item = authorized_map.get(tid)
            if tool_item is None:
                # Defense-in-depth: drop any tool_id not present in caller's authorized set
                continue
            chunk_uuid = _to_chunk_uuid(tid, idx)
            if chunk_uuid in chunk_to_tool_id:
                continue
            chunk_to_tool_id[chunk_uuid] = tid
            body = (hit.retrieval_text or "").strip() or build_tool_retrieval_card(
                tool_item
            )
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_uuid,
                    score=float(hit.rrf_score or 0.0),
                    chunk_type="mcp_tool",
                    content=body,
                    path="",
                )
            )

        if not chunks:
            return []

        kept_chunks = await self.reranker.rerank(
            query=query,
            documents=chunks,
            max_k=max_k,
            token_budget=self.token_budget,
        )
        hydrated: list[ToolCatalogItem] = []
        for chunk in kept_chunks:
            tid = chunk_to_tool_id.get(chunk.chunk_id)
            if tid and tid in authorized_map:
                hydrated.append(authorized_map[tid])
        return hydrated[:max_k]

    async def select_tools(
        self,
        *,
        thought_query: str,
        authorized_tools: Sequence[ToolCatalogItem],
        max_k: int | None = None,
    ) -> ToolSelectionResult:
        """Select up to `max_k` (default 3) authorized tools matching the model's `thought_query`."""
        ordered, authorized_map = self._deduplicate_authorized(authorized_tools)
        if not ordered:
            return ToolSelectionResult()

        # Rule: if <= bypass_threshold (default 12) tools exist after ABAC/RBAC, return all at 0 ms
        # in deterministic alphabetical order so the provider's tool-definition KV prefix stays stable.
        if len(ordered) <= self.bypass_threshold:
            canonical = sorted(ordered, key=lambda t: (t.tool_name, t.tool_id))
            return ToolSelectionResult(
                tools=canonical,
                bypassed_retrieval=True,
                used_fallback=False,
                queries_run=[],
            )

        eff_max_k = max(1, min(max_k if max_k is not None else self.max_k, self.max_k))
        cleaned_query = (thought_query or "").strip()
        if not cleaned_query:
            return ToolSelectionResult(
                tools=ordered[:eff_max_k],
                bypassed_retrieval=False,
                used_fallback=True,
                queries_run=[],
            )

        hits: list[ToolRetrievalHit] = []
        qdrant_attempted = False
        if self.vector_store.is_available():
            qdrant_attempted = True
            try:
                raw_hits = await self.vector_store.hybrid_search_authorized(
                    query=cleaned_query,
                    authorized_tool_ids=list(authorized_map.keys()),
                    top_k=min(len(ordered), self.recall_top_k),
                )
                # Strict post-RBAC hydration guard
                hits = [h for h in raw_hits if str(h.tool_id) in authorized_map]
            except Exception as exc:
                logger.warning(
                    "Adaptive tool Qdrant retrieval failed ({}: {}); using lexical fallback.",
                    type(exc).__name__,
                    exc,
                )
                hits = []

        if not hits:
            if qdrant_attempted:
                logger.debug(
                    "No Qdrant tool hits matched authorized catalog; using lexical fallback."
                )
            fallback_tools = _lexical_fallback_select(
                cleaned_query,
                ordered,
                max_k=eff_max_k,
            )
            return ToolSelectionResult(
                tools=fallback_tools,
                bypassed_retrieval=False,
                used_fallback=True,
                queries_run=[cleaned_query],
            )

        hydrated = await self._rerank_and_hydrate(
            query=cleaned_query,
            hits=hits,
            authorized_map=authorized_map,
            max_k=eff_max_k,
        )
        return ToolSelectionResult(
            tools=hydrated,
            bypassed_retrieval=False,
            used_fallback=False,
            queries_run=[cleaned_query],
        )

    async def select_tools_for_thoughts(
        self,
        *,
        thoughts: Sequence[str],
        authorized_tools: Sequence[ToolCatalogItem],
        max_per_thought: int | None = None,
        max_total: int | None = None,
    ) -> ToolSelectionResult:
        """Run bounded concurrent tool lookups for multiple model thoughts and deduplicate by `tool_id`."""
        ordered, _ = self._deduplicate_authorized(authorized_tools)
        if not ordered:
            return ToolSelectionResult()

        if len(ordered) <= self.bypass_threshold:
            canonical = sorted(ordered, key=lambda t: (t.tool_name, t.tool_id))
            return ToolSelectionResult(
                tools=canonical,
                bypassed_retrieval=True,
                used_fallback=False,
                queries_run=[],
            )

        cleaned_thoughts: list[str] = []
        seen_q: set[str] = set()
        for raw in thoughts:
            q = (raw or "").strip()
            if not q:
                continue
            key = q.lower()
            if key in seen_q:
                continue
            seen_q.add(key)
            cleaned_thoughts.append(q)
            if len(cleaned_thoughts) >= 5:
                break

        if not cleaned_thoughts:
            cap = max_total if max_total is not None else self.max_k
            return ToolSelectionResult(
                tools=ordered[: max(1, cap)],
                bypassed_retrieval=False,
                used_fallback=True,
                queries_run=[],
            )

        sem = asyncio.Semaphore(3)

        async def _run_one(q: str) -> ToolSelectionResult:
            async with sem:
                return await self.select_tools(
                    thought_query=q,
                    authorized_tools=ordered,
                    max_k=max_per_thought,
                )

        per_thought_results = await asyncio.gather(
            *(_run_one(q) for q in cleaned_thoughts)
        )

        # Round-robin (rank-by-rank) merge so every thought's top match gets priority
        merged: list[ToolCatalogItem] = []
        seen_ids: set[str] = set()
        used_fallback = any(res.used_fallback for res in per_thought_results)
        max_rank = max((len(res.tools) for res in per_thought_results), default=0)
        for rank in range(max_rank):
            for res in per_thought_results:
                if rank >= len(res.tools):
                    continue
                tool = res.tools[rank]
                if tool.tool_id in seen_ids:
                    continue
                seen_ids.add(tool.tool_id)
                merged.append(tool)
                if max_total is not None and len(merged) >= max_total:
                    break
            if max_total is not None and len(merged) >= max_total:
                break

        return ToolSelectionResult(
            tools=merged,
            bypassed_retrieval=False,
            used_fallback=used_fallback,
            queries_run=cleaned_thoughts,
        )


def build_context_tool_cues(
    chunks: Sequence[Any] = (),
    memory_context: Any | None = None,
) -> list[str]:
    """Derive deterministic tool-capability cues from hydrated chunks and conversation memory."""
    cues: list[str] = []
    has_tabular = any(
        getattr(c, "tabular_schema", None) is not None
        or getattr(c, "chunk_type", None) == "table"
        for c in chunks
    )
    has_image = any(
        getattr(c, "asset_metadata", None) is not None
        and str(getattr(c.asset_metadata, "asset_key", "") or "").startswith("s3://")
        for c in chunks
    )
    if has_tabular:
        cues.append("tabular spreadsheet Excel CSV DuckDB SQL aggregation available")
    if has_image:
        cues.append("S3 image chart architecture diagram visual inspection available")
    if memory_context is not None:
        primary_topic = getattr(memory_context, "primary_topic", None)
        topic_briefs = getattr(memory_context, "topic_briefs", None) or []
        has_compacted_brief = bool(
            (primary_topic is not None and (getattr(primary_topic, "summary_brief", "") or "").strip())
            or any((getattr(b, "summary_brief", "") or "").strip() for b in topic_briefs)
        )
        if has_compacted_brief:
            cues.append("conversation memory inspect previous turns available")
    return cues


async def select_route_tools(
    *,
    retriever: AdaptiveToolRetriever,
    authorized_tools: Sequence[ToolCatalogItem],
    thoughts: Sequence[str],
    chunks: Sequence[Any] = (),
    memory_context: Any | None = None,
    max_per_thought: int | None = None,
    max_total: int | None = None,
) -> ToolSelectionResult:
    """Single reusable route-level tool selector shared by single_step, multi_step, and agentic.

    - Enforces `<= bypass_threshold` (3) zero-cost bypass automatically.
    - Augments model thoughts/queries with deterministic hydrated chunk/memory cues.
    - Delegates to `AdaptiveToolRetriever` (`max_k = 3` pruning + offline lexical fallback).
    """
    ordered = list(authorized_tools)
    if not ordered:
        return ToolSelectionResult()

    if len(ordered) <= retriever.bypass_threshold:
        return await retriever.select_tools(
            thought_query="",
            authorized_tools=ordered,
            max_k=max_total,
        )

    cleaned = [q.strip() for q in thoughts if (q or "").strip()]
    cues = build_context_tool_cues(chunks=chunks, memory_context=memory_context)
    cue_suffix = f" ({'; '.join(cues)})" if cues else ""

    if len(cleaned) <= 1:
        base_query = cleaned[0] if cleaned else ""
        enriched_query = f"{base_query}{cue_suffix}".strip()
        result = await retriever.select_tools(
            thought_query=enriched_query,
            authorized_tools=ordered,
            max_k=max_total,
        )
    else:
        enriched_thoughts = [f"{cleaned[0]}{cue_suffix}", *cleaned[1:]]
        result = await retriever.select_tools_for_thoughts(
            thoughts=enriched_thoughts,
            authorized_tools=ordered,
            max_per_thought=max_per_thought,
            max_total=max_total,
        )

    # Guarantee `inspect_image` is available whenever retrieved chunks include S3 image assets
    # OR the user's query explicitly asks to view/inspect/show an image, chart, diagram, or figure
    # so the model can always visually inspect images without being pruned by Top-K.
    has_s3_image_chunk = any(
        getattr(c, "chunk_type", None) == "image"
        and getattr(c, "asset_metadata", None) is not None
        and str(getattr(c.asset_metadata, "asset_key", "") or "").startswith("s3://")
        for c in chunks
    )
    _visual_keywords = {
        "image", "images", "picture", "pictures", "photo", "photos",
        "diagram", "diagrams", "chart", "charts", "graph", "graphs",
        "figure", "figures", "screenshot", "screenshots", "visual", "visually",
    }
    asks_visual = any(
        tok in _visual_keywords
        for q in cleaned
        for tok in _tokenize(q)
    )
    if has_s3_image_chunk or asks_visual:
        selected_names = {t.tool_name for t in result.tools}
        if "inspect_image" not in selected_names:
            inspect_tool = next(
                (t for t in ordered if t.tool_name == "inspect_image"),
                None,
            )
            if inspect_tool is not None:
                updated_tools = list(result.tools)
                cap = max_total if max_total is not None else retriever.max_k
                if cap and len(updated_tools) >= cap:
                    updated_tools[-1] = inspect_tool
                else:
                    updated_tools.append(inspect_tool)
                result = result.model_copy(update={"tools": updated_tools})

    return result


__all__ = [
    "AdaptiveToolRetriever",
    "build_authorized_catalog",
    "build_context_tool_cues",
    "select_route_tools",
]
