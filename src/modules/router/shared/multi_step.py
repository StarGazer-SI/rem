import asyncio
from collections.abc import AsyncIterator
import json
import re
import time
from typing import Any, TypedDict
from uuid import UUID, uuid4

from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy
from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field

from clients.langgraph_checkpointer import get_langgraph_checkpointer
from clients.openai_client import (
    build_prompt_cache_key,
    create_chat_stream_with_fallback,
    extract_reasoning_delta,
    get_llm_client,
    log_prompt_cache_usage,
    parse_structured_completion,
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
)
from modules.rag.corrective_retrieval import (
    CorrectiveRetriever,
    SourceManifest,
)
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.document_retriever import DocumentRetriever
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.guardrails import (
    AUTONOMOUS_TOPIC_CONTINUITY_RULE,
    INTERNAL_NON_DISCLOSURE_RULE,
    SOURCE_PRIORITY_RULE,
)
from modules.router.shared.child_labourer import ChildLabourer
from modules.router.shared.multimodal import (
    build_multimodal_user_content,
    format_inline_documents_section,
    resolve_retrieved_chunk_images,
)
from modules.router.shared.schema import (
    ChildLabourerInput,
    ChildLabourerOutput,
    MultiStepRequest,
    MultiStepResponse,
    MultiStepStepLog,
    RouterStreamEvent,
    SingleStepRequest,
)
from modules.router.shared.single_step import (
    SingleStepRouter,
    _NO_EVIDENCE_FALLBACK_ANSWER,
    _ZERO_CHUNK_HONESTY_ADDENDUM,
    _chunks_to_citations,
)
from shares.route_enums import PipelineRoute

_MULTI_STEP_TAG = "multi_step"
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRANSIENT_LLM_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

_SUBQUERY_SYSTEM_PROMPT = (
    "Decompose the user's complex office query into 1 to 3 concise, non-overlapping "
    "search sub-queries for hybrid document retrieval (dense + BM25). "
    "Preserve exact years, policy names, departments, numbers, and document titles. "
    "If the query is already focused on a single comparison target, return 1-2 queries. "
    "Also provide a crisp, natural 6-12 word `user_facing_intent` describing what you are "
    "about to look up for the user (e.g., 'Comparing Q3 operating margins across your financial reports'). "
    "Never mention internal tool names, IDs, or system terms in `user_facing_intent`."
)

_MULTI_STEP_SYNTHESIS_PROMPT = (
    "You are Rem, a helpful analytical AI assistant delivering a clear, natural final answer.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    "Rules:\n"
    "- Write directly and conversationally—jump straight into the answer without robotic "
    "meta-headings or internal checklists such as 'Done Criteria', 'Analysis & Response', "
    "'Verified Findings', or 'Response:'.\n"
    "- Present the verified findings clearly, concisely, and completely.\n"
    "- Cite retrieved document excerpts and figures inline with bracket numbers like [1], [2]; "
    "citing a figure [N] automatically renders its image below the message (NEVER write Markdown `![alt](url)` image tags).\n"
    "- For spreadsheets and charts, ALWAYS report actual resolved labels and numeric values; "
    "NEVER reply with raw Excel cell ranges or formulas like `$B$1:$BC` or `=SUM(...)`.\n"
    "- If the investigation hit a blocker or partial evidence gap, report it transparently in plain "
    "user-friendly language without fabricating facts.\n"
    "- Honor any Custom Instructions and earlier conversation context constraints.\n"
    f"- {INTERNAL_NON_DISCLOSURE_RULE}"
)


class _SubQueryPlanWire(BaseModel):
    """Strict OpenAI json_schema wire model for initial hybrid retrieval decomposition."""

    model_config = ConfigDict(extra="forbid")

    sub_queries: list[str] = Field(
        description="1 to 3 concise search queries covering distinct facets of the user question."
    )
    user_facing_intent: str | None = Field(
        default=None,
        description="Brief 6-12 word natural user-facing status describing what is being investigated (no internal terms/IDs).",
    )


class MultiStepState(TypedDict, total=False):
    """Serializable LangGraph state flowing through the cyclical Multi-Step ReAct pipeline."""

    request: MultiStepRequest
    route_start: float
    sub_queries: list[str]
    source_manifest: SourceManifest
    chunks: list[RetrievedChunk]
    step_logs: list[MultiStepStepLog]
    labourer_output: ChildLabourerOutput
    response: MultiStepResponse


def _extract_interrupt_payload(snapshot: Any) -> dict[str, Any] | None:
    """Inspect a LangGraph StateSnapshot (including nested subgraphs) for active interrupt payloads."""
    if snapshot is None:
        return None
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if interrupts:
        val = getattr(interrupts[0], "value", interrupts[0])
        return val if isinstance(val, dict) else {"value": val}
    for task in getattr(snapshot, "tasks", None) or ():
        task_ints = getattr(task, "interrupts", None) or ()
        if task_ints:
            val = getattr(task_ints[0], "value", task_ints[0])
            return val if isinstance(val, dict) else {"value": val}
        sub_state = getattr(task, "state", None)
        if sub_state is not None:
            nested = _extract_interrupt_payload(sub_state)
            if nested is not None:
                return nested
    return None


class MultiStepRouter:
    """Linear-but-cyclical single-agent ReAct router powered by a universal ``ChildLabourer``.

    Compiled LangGraph StateGraph topology (backed by durable Postgres/InMemory checkpointer):
        START -> plan_subqueries -> retrieve_all -> run_labourer (ChildLabourer ReAct loop) -> stream_final -> END

    Characteristics:
    - Cyclical ``Plan -> Discover Tools -> Act -> Observe -> Verify`` loop until task
      completion, structured blocker, or resumable checkpoint/error pause (no arbitrary low cap).
    - Linear single-worker scope: does NOT spawn parallel sub-workers, uses read/analysis
      ``multi_step``-tagged tools, and runs with ``enable_hil=False``.
    - Intermediate thoughts & tool drafts stay internal; only the verified final answer
      streams as user-facing ``token`` events.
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
        checkpointer: BaseCheckpointSaver | None = None,
        labourer: ChildLabourer | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retrieve_top_k_per_query: int | None = None,
        rerank_max_k: int | None = None,
        rerank_token_budget: int | None = None,
        max_sub_queries: int | None = None,
        retry_policy: RetryPolicy | None = ...,  # type: ignore[assignment]
    ) -> None:
        cfg = get_runtime_config()
        ms_cfg = cfg.router_execution.multi_step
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
        self.temperature = temperature if temperature is not None else ms_cfg.temperature
        self.max_tokens = max_tokens if max_tokens is not None else ms_cfg.max_tokens
        self.timeout = timeout if timeout is not None else ms_cfg.timeout_sec
        self.retrieve_top_k_per_query = (
            retrieve_top_k_per_query
            if retrieve_top_k_per_query is not None
            else ms_cfg.retrieve_top_k_per_query
        )
        self.rerank_max_k = (
            rerank_max_k if rerank_max_k is not None else ms_cfg.rerank_max_k
        )
        self.rerank_token_budget = (
            rerank_token_budget
            if rerank_token_budget is not None
            else ms_cfg.rerank_token_budget
        )
        resolved_max_sub = (
            max_sub_queries if max_sub_queries is not None else ms_cfg.max_sub_queries
        )
        self.max_sub_queries = max(1, min(10, resolved_max_sub))
        if retry_policy is ...:
            self._retry_policy: RetryPolicy | None = RetryPolicy(
                initial_interval=0.5,
                backoff_factor=2.0,
                max_interval=8.0,
                max_attempts=3,
                retry_on=_TRANSIENT_LLM_ERRORS,
            )
        else:
            self._retry_policy = retry_policy

        # ChildLabourer compiled WITHOUT its own checkpointer so parent checkpointer owns all inner nodes
        self._labourer = (
            labourer
            if labourer is not None
            else ChildLabourer(
                client=self.client,
                tool_retriever=self._tool_retriever,
                checkpointer=None,
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                retry_policy=self._retry_policy,
            )
        )
        self._checkpointer = (
            checkpointer if checkpointer is not None else get_langgraph_checkpointer()
        )
        self.graph = self._build_graph(checkpointer=self._checkpointer)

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

    async def _plan_subqueries_llm(
        self,
        query: str,
        *,
        manifest_block: str = "",
        model_name: str | None = None,
    ) -> tuple[list[str], str | None]:
        user_msg = (
            f"{query}\n\n{manifest_block}" if manifest_block else query
        )
        messages = [
            {"role": "system", "content": _SUBQUERY_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        fallback_prompt = (
            f"{_SUBQUERY_SYSTEM_PROMPT}\n"
            'Return ONLY JSON: {"sub_queries": ["..."], "user_facing_intent": "..."}.'
        )
        parsed, raw = await parse_structured_completion(
            self.client,
            model=model_name or self.model_name,
            messages=messages,
            response_format=_SubQueryPlanWire,
            fallback_system_instruction=fallback_prompt,
            temperature=0.0,
            max_tokens=1024,
            timeout=20.0,
        )
        if parsed is not None:
            return (
                list(parsed.sub_queries),  # type: ignore[attr-defined]
                getattr(parsed, "user_facing_intent", None),
            )
        return self._parse_subqueries_json(raw)

    @staticmethod
    def _parse_subqueries_json(raw: str) -> tuple[list[str], str | None]:
        cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
        if not cleaned:
            return [], None
        data = json.loads(cleaned)
        validated = _SubQueryPlanWire.model_validate(data)
        return list(validated.sub_queries), validated.user_facing_intent

    async def _stream_synthesis_llm(
        self,
        *,
        messages: list[dict[str, Any]],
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
            enable_thinking=True,
            prompt_cache_key=prompt_cache_key,
        )

    async def _retrieve_across_subqueries(
        self,
        request: MultiStepRequest,
        sub_queries: list[str],
    ) -> list[RetrievedChunk]:
        # Fail-closed conversation scoping: unpinned chats must not search other chats' documents.
        if (request.user_id is None and request.workspace_id is None) or not sub_queries or not request.document_ids:
            return []

        if request.rag_collection_name:
            collection_name = request.rag_collection_name
        elif request.workspace_id is not None:
            collection_name = settings.workspace_collection_name(request.workspace_id)
        else:
            assert request.user_id is not None
            collection_name = settings.user_collection_name(request.user_id)
        retriever = self._get_retriever()
        sem = asyncio.Semaphore(3)

        async def _run_one(q: str) -> list[RetrievedChunk]:
            async with sem:
                return await retriever.retrieve(
                    query=q,
                    top_k=self.retrieve_top_k_per_query,
                    document_ids=request.document_ids,
                    collection_name=collection_name,
                )

        batches = await asyncio.gather(
            *(_run_one(q) for q in sub_queries),
            return_exceptions=True,
        )

        best_by_id: dict[UUID, RetrievedChunk] = {}
        for batch in batches:
            if isinstance(batch, Exception):
                logger.warning(
                    "Sub-query retrieval failed (%s: %s).",
                    type(batch).__name__,
                    batch,
                )
                continue
            for chunk in batch:
                existing = best_by_id.get(chunk.chunk_id)
                if existing is None or (chunk.score or 0.0) > (existing.score or 0.0):
                    best_by_id[chunk.chunk_id] = chunk

        merged = sorted(
            best_by_id.values(),
            key=lambda c: c.score or 0.0,
            reverse=True,
        )
        if not merged:
            return []

        reranked = await self._get_reranker().rerank(
            query=request.query,
            documents=merged,
            max_k=self.rerank_max_k,
            token_budget=self.rerank_token_budget,
        )
        if not reranked:
            return []

        return await self._get_hydrator().hydrate(reranked)

    def _build_graph(self, *, checkpointer: BaseCheckpointSaver | None = None) -> Any:
        router = self

        async def plan_subqueries(state: MultiStepState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            step_logs: list[MultiStepStepLog] = []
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
                        "Multi-step source manifest build skipped (%s: %s).",
                        type(exc).__name__,
                        exc,
                    )

            if req.chunks or (req.user_id is None and req.workspace_id is None) or not req.query:
                return {
                    "sub_queries": [req.query] if req.query else [],
                    "source_manifest": manifest,
                    "step_logs": step_logs,
                }

            plan_start = time.perf_counter()
            doc_filenames = extract_manifest_filenames(manifest, req.inline_documents)
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.MULTI_STEP,
                    data={
                        "step": "plan_subqueries",
                        "doc_filenames": doc_filenames,
                    },
                )
            )
            try:
                plan_res = await router._plan_subqueries_llm(
                    req.query,
                    manifest_block=manifest.to_prompt_block(),
                    model_name=req.model_name,
                )
                if isinstance(plan_res, tuple):
                    raw_queries, user_facing_intent = plan_res
                else:
                    raw_queries, user_facing_intent = plan_res, None
                cleaned = list(
                    dict.fromkeys(
                        q.strip() for q in raw_queries if isinstance(q, str) and q.strip()
                    )
                )[: router.max_sub_queries]
                sub_queries = cleaned or [req.query]
                latency = (time.perf_counter() - plan_start) * 1000
                step_logs.append(
                    MultiStepStepLog(
                        step_number=1,
                        step_type="plan_subqueries",
                        detail=f"Planned {len(sub_queries)} search sub-queries.",
                        success=True,
                        latency_ms=latency,
                    )
                )
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "plan_subqueries",
                            "sub_queries": sub_queries,
                            "sub_query_count": len(sub_queries),
                            "user_facing_intent": user_facing_intent,
                            "latency_ms": latency,
                        },
                    )
                )
            except Exception as exc:
                latency = (time.perf_counter() - plan_start) * 1000
                logger.warning(
                    "Multi-step subquery planning failed (%s: %s); falling back to raw query.",
                    type(exc).__name__,
                    exc,
                )
                sub_queries = [req.query]
                step_logs.append(
                    MultiStepStepLog(
                        step_number=1,
                        step_type="plan_subqueries",
                        detail="Fallback to original user query.",
                        success=False,
                        latency_ms=latency,
                        error=type(exc).__name__,
                    )
                )
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "plan_subqueries",
                            "sub_queries": sub_queries,
                            "error": type(exc).__name__,
                            "latency_ms": latency,
                        },
                    )
                )

            return {
                "sub_queries": sub_queries,
                "source_manifest": manifest,
                "step_logs": step_logs,
            }

        async def retrieve_all(
            state: MultiStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            sub_queries = list(state.get("sub_queries") or ([req.query] if req.query else []))
            step_logs = list(state.get("step_logs") or [])
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")

            resolved_collection: str | None = None
            if req.rag_collection_name:
                resolved_collection = req.rag_collection_name
            elif req.workspace_id is not None:
                resolved_collection = settings.workspace_collection_name(req.workspace_id)
            elif req.user_id is not None:
                resolved_collection = settings.user_collection_name(req.user_id)

            chunks: list[RetrievedChunk] = list(req.chunks)
            if not chunks and (req.user_id is not None or req.workspace_id is not None) and sub_queries:
                ret_start = time.perf_counter()
                manifest_obj = state.get("source_manifest")
                doc_filenames = extract_manifest_filenames(
                    manifest_obj, req.inline_documents
                )
                writer(
                    RouterStreamEvent(
                        event="step_started",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "retrieval",
                            "sub_query_count": len(sub_queries),
                            "doc_filenames": doc_filenames,
                            "doc_count": len(getattr(manifest_obj, "documents", []) or [])
                            or len(req.document_ids or []),
                        },
                    )
                )
                try:
                    chunks = await router._retrieve_across_subqueries(req, sub_queries)
                    latency = (time.perf_counter() - ret_start) * 1000
                    source_filenames, pages = extract_safe_chunk_sources(
                        chunks, manifest_obj
                    )
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="retrieval",
                            detail=f"Retrieved {len(chunks)} hydrated chunks across {len(sub_queries)} sub-queries.",
                            success=True,
                            latency_ms=latency,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "retrieval",
                                "sub_query_count": len(sub_queries),
                                "chunk_count": len(chunks),
                                "source_filenames": source_filenames,
                                "pages": pages,
                                "latency_ms": latency,
                            },
                        )
                    )
                except Exception as exc:
                    latency = (time.perf_counter() - ret_start) * 1000
                    logger.warning(
                        "Multi-step retrieval failed (%s: %s); continuing with zero chunks.",
                        type(exc).__name__,
                        exc,
                    )
                    chunks = []
                    step_logs.append(
                        MultiStepStepLog(
                            step_number=len(step_logs) + 1,
                            step_type="retrieval",
                            detail="Multi-query retrieval failed.",
                            success=False,
                            latency_ms=latency,
                            error=type(exc).__name__,
                        )
                    )
                    writer(
                        RouterStreamEvent(
                            event="step_completed",
                            route=PipelineRoute.MULTI_STEP,
                            data={
                                "step": "retrieval",
                                "chunk_count": 0,
                                "error": type(exc).__name__,
                                "latency_ms": latency,
                            },
                        )
                    )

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
                            route=PipelineRoute.MULTI_STEP,
                            data={"step": "crag_rewrite"},
                        )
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
                            manifest=state.get("source_manifest"),
                            collection_name=resolved_collection,
                            workspace_id=req.workspace_id,
                            retrieve_top_k=router.retrieve_top_k_per_query,
                            rerank_max_k=router.rerank_max_k,
                            rerank_token_budget=router.rerank_token_budget,
                        )
                        chunks = crag_res.chunks
                        writer(
                            RouterStreamEvent(
                                event="step_completed",
                                route=PipelineRoute.MULTI_STEP,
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
                            "Multi-step CRAG pass failed (%s: %s).",
                            type(exc).__name__,
                            exc,
                        )

            if scope is not None and chunks:
                scope.register_chunks(chunks)

            return {
                "chunks": chunks,
                "step_logs": step_logs,
            }

        async def run_labourer(
            state: MultiStepState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            req = state["request"]
            chunks = list(state.get("chunks") or [])
            sub_queries = list(state.get("sub_queries") or [])
            step_logs = list(state.get("step_logs") or [])

            manifest_obj = state.get("source_manifest")
            manifest_prior = manifest_obj.to_prompt_block() if manifest_obj is not None else ""
            inline_docs_prior = format_inline_documents_section(req.inline_documents)
            combined_prior = "\n\n".join(
                p for p in (manifest_prior, inline_docs_prior) if p
            )
            task = ChildLabourerInput(
                task_id="multi_step",
                title="Multi-Step Analytical Investigation",
                goal=req.query or "Answer user query thoroughly",
                instruction=req.query or "Answer user query thoroughly",
                acceptance_criteria=[
                    "Directly and accurately answer every facet of the user query.",
                    "Ground claims in retrieved documents, tool outputs, or conversation memory.",
                    "Explicitly call out missing data or discrepancies instead of guessing.",
                ],
                tool_hints=sub_queries[:3],
                prior_context=combined_prior or None,
                route=PipelineRoute.MULTI_STEP,
                user_id=req.user_id,
                workspace_id=req.workspace_id,
                channel_id=req.channel_id,
                thread_id=req.thread_id,
                document_ids=req.document_ids,
                memory_context=req.memory_context,
                custom_instructions=req.custom_instructions,
                initial_chunks=chunks,
                inline_images=list(req.inline_images),
                inline_documents=list(req.inline_documents),
                model_name=req.model_name,
                enable_hil=False,  # Multi-step never requires HIL or spawns sub-workers
                per_step_timeout_sec=req.per_step_timeout_sec,
                soft_cycle_checkpoint=req.soft_cycle_checkpoint,
                raise_on_connection_error=req.raise_on_connection_error,
            )

            out_state = await router._labourer.graph.ainvoke(
                {"task": task},
                config=config,
            )
            labourer_out: ChildLabourerOutput = out_state["result"]

            for tc in labourer_out.tool_calls:
                step_logs.append(
                    MultiStepStepLog(
                        step_number=len(step_logs) + 1,
                        step_type="tool_call",
                        detail=f"Executed {tc.tool_name}.",
                        tool_name=tc.tool_name,
                        success=tc.success,
                        latency_ms=tc.latency_ms,
                        error=tc.error,
                    )
                )

            return {
                "labourer_output": labourer_out,
                "chunks": labourer_out.chunks or chunks,
                "step_logs": step_logs,
            }

        async def stream_final(state: MultiStepState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            chunks = list(state.get("chunks") or [])
            sub_queries = list(state.get("sub_queries") or [])
            step_logs = list(state.get("step_logs") or [])
            labourer_out = state["labourer_output"]
            route_start = float(state.get("route_start") or time.perf_counter())

            manifest_obj = state.get("source_manifest")
            manifest_block = (
                manifest_obj.to_prompt_block(include_internal_ids=False)
                if manifest_obj is not None
                else ""
            )

            verified_body = labourer_out.output or _NO_EVIDENCE_FALLBACK_ANSWER
            user_prompt = (
                f"User Query: {req.query}\n\n"
                f"Verified Findings:\n{verified_body}"
            )
            if labourer_out.blocker_reason:
                user_prompt += (
                    "\n\nInternal Blocker Context (paraphrase naturally for the user—NEVER quote "
                    f"internal IDs, actor names, or raw tool names):\n{labourer_out.blocker_reason}"
                )

            retrieved_images = await resolve_retrieved_chunk_images(
                chunks,
                existing_images=req.inline_images,
            )
            combined_images = [*req.inline_images, *retrieved_images]
            kv_messages = SingleStepRouter.build_kv_messages(
                base_directive=_MULTI_STEP_SYNTHESIS_PROMPT,
                user_query_text=user_prompt,
                memory_context=req.memory_context,
                custom_instructions=req.custom_instructions,
                manifest_block=manifest_block,
                chunks=chunks,
                inline_documents=req.inline_documents,
                inline_images=req.inline_images,
                retrieved_images=retrieved_images,
                include_internal_ids=False,
                include_zero_chunk_addendum=True,
            )

            answer_parts: list[str] = []
            thought_sanitizer = StreamingThoughtSanitizer()
            synth_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.MULTI_STEP,
                    data={"step": "synthesize"},
                )
            )
            try:
                cache_key = build_prompt_cache_key(
                    "multi_step",
                    getattr(req, "user_id", None),
                    getattr(req, "conversation_id", None),
                )
                stream = await router._stream_synthesis_llm(
                    messages=kv_messages,
                    has_images=bool(combined_images),
                    model_name=req.model_name,
                    prompt_cache_key=cache_key,
                )
                async for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        log_prompt_cache_usage(
                            route="multi_step",
                            model=req.model_name or router.model_name,
                            usage=chunk_usage,
                        )
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    reasoning_raw = extract_reasoning_delta(delta)
                    if reasoning_raw:
                        safe_thought = thought_sanitizer.feed(reasoning_raw)
                        if safe_thought:
                            writer(
                                RouterStreamEvent(
                                    event="thought_delta",
                                    route=PipelineRoute.MULTI_STEP,
                                    data={"delta": safe_thought},
                                )
                            )
                    content_delta = getattr(delta, "content", None) if delta else None
                    if content_delta:
                        tail_thought = thought_sanitizer.flush()
                        if tail_thought:
                            writer(
                                RouterStreamEvent(
                                    event="thought_delta",
                                    route=PipelineRoute.MULTI_STEP,
                                    data={"delta": tail_thought},
                                )
                            )
                        answer_parts.append(content_delta)
                        writer(
                            RouterStreamEvent(
                                event="token",
                                route=PipelineRoute.MULTI_STEP,
                                data={"delta": content_delta},
                            )
                        )
                tail_thought = thought_sanitizer.flush()
                if tail_thought:
                    writer(
                        RouterStreamEvent(
                            event="thought_delta",
                            route=PipelineRoute.MULTI_STEP,
                            data={"delta": tail_thought},
                        )
                    )
            except Exception as exc:
                logger.warning(
                    "Multi-step final streaming failed (%s: %s); falling back to verified output.",
                    type(exc).__name__,
                    exc,
                )
            finally:
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "step": "synthesize",
                            "latency_ms": (time.perf_counter() - synth_start) * 1000,
                        },
                    )
                )

            final_answer = "".join(answer_parts).strip()
            if not final_answer:
                final_answer = verified_body
                writer(
                    RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.MULTI_STEP,
                        data={"delta": final_answer},
                    )
                )

            citations = labourer_out.citations or _chunks_to_citations(chunks)
            if citations:
                writer(
                    RouterStreamEvent(
                        event="citations",
                        route=PipelineRoute.MULTI_STEP,
                        data={
                            "citations": [c.model_dump(mode="json") for c in citations]
                        },
                    )
                )

            final_status = "blocked" if labourer_out.status == "blocked" else "completed"
            response = MultiStepResponse(
                route=PipelineRoute.MULTI_STEP,
                status=final_status,
                model_answer=final_answer,
                grounded=bool(chunks or labourer_out.tool_calls),
                verification_passed=labourer_out.verification_passed,
                cycles_used=labourer_out.cycles_used,
                blocker_reason=labourer_out.blocker_reason,
                sub_queries=sub_queries,
                steps=step_logs,
                citations=citations,
                tool_calls=labourer_out.tool_calls,
                model_name=req.model_name or router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.MULTI_STEP,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        graph = StateGraph(MultiStepState)
        graph.add_node("plan_subqueries", plan_subqueries)
        graph.add_node("retrieve_all", retrieve_all)
        graph.add_node("run_labourer", run_labourer)
        graph.add_node("stream_final", stream_final, retry_policy=router._retry_policy)

        graph.add_edge(START, "plan_subqueries")
        graph.add_edge("plan_subqueries", "retrieve_all")
        graph.add_edge("retrieve_all", "run_labourer")
        graph.add_edge("run_labourer", "stream_final")
        graph.add_edge("stream_final", END)

        return graph.compile(checkpointer=checkpointer)

    async def stream(
        self,
        request: MultiStepRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Run or resume the compiled Multi-Step ReAct LangGraph and yield typed events."""
        route_start = time.perf_counter()
        scope = ToolRequestScope(
            scope_type="workspace" if request.workspace_id is not None else "personal",
            user_id=request.user_id,
            workspace_id=request.workspace_id,
            channel_id=request.channel_id,
            thread_id=request.thread_id,
            document_ids=request.document_ids,
        )
        scope.register_chunks(request.chunks)
        graph_thread_id = request.graph_thread_id or f"ms-{uuid4()}"

        async with tool_request_scope(scope):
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
                    route_tag=_MULTI_STEP_TAG,
                    allowed_tool_names=request.allowed_tool_names,
                )

                cfg: dict[str, Any] = {
                    "recursion_limit": settings.AGENT_GRAPH_RECURSION_LIMIT,
                    "configurable": {
                        "thread_id": graph_thread_id,
                        "scope": scope,
                        "mcp_client": mcp_client,
                        "authorized_tools": authorized_tools,
                        "tool_retriever": self._get_tool_retriever(),
                    },
                }

                # Never persist decrypted server_credentials inside LangGraph checkpoints
                clean_request = (
                    request.model_copy(update={"server_credentials": {}})
                    if request.server_credentials
                    else request
                )
                graph_input: Any
                if request.resume_command is not None:
                    graph_input = Command(resume=request.resume_command)
                elif request.resume_from_checkpoint:
                    graph_input = None
                else:
                    graph_input = {
                        "request": clean_request,
                        "route_start": route_start,
                    }

                saw_done = False
                async for _ns, event in self.graph.astream(
                    graph_input,
                    config=cfg,
                    stream_mode="custom",
                    subgraphs=True,
                ):
                    if isinstance(event, RouterStreamEvent):
                        if event.event == "done":
                            saw_done = True
                        yield event

                if not saw_done:
                    snapshot = await self.graph.aget_state(cfg, subgraphs=True)
                    int_payload = _extract_interrupt_payload(snapshot)
                    if int_payload is not None:
                        pause_msg = (
                            "I've paused here so you can review progress before continuing."
                        )
                        paused_resp = MultiStepResponse(
                            route=PipelineRoute.MULTI_STEP,
                            status="paused_checkpoint",
                            model_answer=pause_msg,
                            grounded=False,
                            verification_passed=False,
                            model_name=self.model_name,
                            latency_ms=(time.perf_counter() - route_start) * 1000,
                        )
                        yield RouterStreamEvent(
                            event="done",
                            route=PipelineRoute.MULTI_STEP,
                            data=paused_resp.model_dump(mode="json"),
                        )

    async def run(self, request: MultiStepRequest) -> MultiStepResponse:
        """Non-streaming convenience wrapper consuming `stream(request)` into `MultiStepResponse`."""
        done_payload: dict[str, Any] | None = None
        async for event in self.stream(request):
            if event.event == "done":
                done_payload = event.data

        if done_payload is None:
            return MultiStepResponse(
                route=PipelineRoute.MULTI_STEP,
                model_answer=_NO_EVIDENCE_FALLBACK_ANSWER,
                grounded=False,
                model_name=self.model_name,
                latency_ms=0.0,
            )
        return MultiStepResponse.model_validate(done_payload)


__all__ = ["MultiStepState", "MultiStepRouter"]
