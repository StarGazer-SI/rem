from collections.abc import AsyncIterator
import json
from pathlib import Path
import re
import time
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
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
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client, parse_structured_completion
from clients.web_search_client import is_web_search_available
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.shared.schema import (
    ConversationMemoryPort,
    MemoryReadContext,
    MemoryReadRequest,
    MemoryScopeType,
)
from modules.router.shared.agentic import AgenticRouter
from modules.router.shared.multi_step import MultiStepRouter
from modules.router.shared.schema import (
    AgenticRequest,
    MultiStepRequest,
    RouterDispatchRequest,
    RouterStreamEvent,
    RoutingDecision,
    RoutingRequest,
    SingleStepRequest,
    SnapshotRequest,
)
from modules.router.shared.single_step import SingleStepRouter
from modules.router.shared.snapshot import SnapshotRouter
from shares.route_enums import PipelineRoute

_PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "public" / "greetings.txt").exists()
        or (parent / "pyproject.toml").exists()
    ),
    Path(__file__).resolve().parents[4],
)
_PUNCT_STRIP_RE = re.compile(r"^[\s!?.:;,'\"-]+|[\s!?.:;,'\"-]+$")
_WHITESPACE_RE = re.compile(r"\s+")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_ADDRESS_VOCATIVE_RE = re.compile(
    r"^(?:(?:rem|ai|assistant|bot|there|everyone|all|team|buddy|friend)[,:\-\s]+)+"
    r"|(?:[,:\-\s]+(?:rem|ai|assistant|bot|there|everyone|all|team|buddy|friend))+$",
    re.IGNORECASE,
)
_TRIVIAL_PLEASANTRY_SET: frozenset[str] = frozenset(
    {
        "how are you",
        "how are you doing",
        "how r u",
        "how you doing",
        "how's it going",
        "hows it going",
        "how is it going",
        "how's your day",
        "hows your day",
        "nice to meet you",
        "good to see you",
        "thanks",
        "thank you",
        "thank you so much",
        "thanks a lot",
        "thanks so much",
        "thx",
        "ty",
        "ok thanks",
        "okay thanks",
        "cool thanks",
        "great thanks",
        "got it thanks",
        "good job",
        "well done",
        "bye",
        "goodbye",
        "good bye",
        "see you",
        "see ya",
        "later",
        "take care",
        "have a good day",
        "have a nice day",
    }
)

_ROUTER_SYSTEM_INSTRUCTION = (
    "Classify the user's chat query into the LIGHTEST capable route. Never over-complicate simple queries.\n"
    "Routes:\n"
    "- snapshot: greetings, pleasantries, thanks, small talk, simple everyday facts or timeless general knowledge "
    "(e.g., colors, capitals, basic science, common definitions/concepts, trivia), basic math, rephrasing, grammar, "
    "general writing/coding help needing no uploaded files or tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) when not cross-referencing uploaded documents.\n"
    "- single_step: direct question that specifically asks about uploaded/internal documents, policies, runbooks, tables, "
    "figures, or earlier thread specifics not answerable from general knowledge.\n"
    "- multi_step: ONLY when explicitly comparing/synthesizing MULTIPLE documents or revisions, or conducting iterative multi-tool investigation. "
    "NEVER choose multi_step for greetings, casual chat, or a single simple question.\n"
    "- agentic: ONLY for multi-deliverable workflows, creating/editing Canvas documents, or external side-effecting tool actions/HIL. "
    "NEVER choose agentic for greetings, casual chat, or simple Q&A.\n"
    "CRITICAL: Always choose `snapshot` with high confidence (>=0.9) for greetings, pleasantries, and generic/timeless general-knowledge questions "
    "(such as asking about colors, simple facts, definitions, or casual chat) — EVEN WHEN `has_pinned_documents=true` or recent turns discussed documents. "
    "Only use `recent_turn_hints` to keep ambiguous short follow-ups (e.g. 'what about Q3?', 'expand point 2') in the right tier."
)

_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB = (
    "Classify the user's chat query into the LIGHTEST capable route. Never over-complicate simple queries.\n"
    "Routes:\n"
    "- snapshot: greetings, pleasantries, thanks, small talk, simple everyday facts or timeless general knowledge "
    "(e.g., colors, capitals, basic science, common definitions/concepts, trivia), basic math, rephrasing, grammar, "
    "general writing/coding help needing no files/web/tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) when not cross-referencing uploaded documents.\n"
    "- single_step: direct question that specifically asks about uploaded/internal documents, policies, runbooks, tables, "
    "figures, earlier thread specifics, a pasted URL, OR strictly time-sensitive/live external info (today's news, current prices, live weather, recent releases).\n"
    "- multi_step: ONLY when explicitly comparing/synthesizing MULTIPLE documents or web sources, revisions, or conducting iterative multi-tool investigation. "
    "NEVER choose multi_step for greetings, casual chat, or a single simple question.\n"
    "- agentic: ONLY for multi-deliverable workflows, creating/editing Canvas documents, or external side-effecting tool actions/HIL. "
    "NEVER choose agentic for greetings, casual chat, or simple Q&A.\n"
    "CRITICAL: Always choose `snapshot` with high confidence (>=0.9) for greetings, pleasantries, and generic/timeless general-knowledge questions "
    "(such as asking about colors, simple facts, definitions, or casual chat) — EVEN WHEN `has_pinned_documents=true` or recent turns discussed documents. "
    "Only use `recent_turn_hints` to keep ambiguous short follow-ups (e.g. 'what about Q3?', 'expand point 2') in the right tier."
)


def _get_router_system_instruction() -> str:
    return (
        _ROUTER_SYSTEM_INSTRUCTION_WITH_WEB
        if is_web_search_available()
        else _ROUTER_SYSTEM_INSTRUCTION
    )


class _RoutingLLMResponse(BaseModel):
    """Strict OpenAI json_schema wire model for QueryRouter classification."""

    model_config = ConfigDict(extra="forbid")

    route: PipelineRoute = Field(description="Selected pipeline tier.")
    confidence: float = Field(description="Confidence in [0.0, 1.0].")
    reason: str = Field(description="Short 1-sentence reason for this route.")
    needs_clarification: bool = Field(
        description="True only if the request is too underspecified to execute without asking."
    )


class QueryRouterState(TypedDict, total=False):
    """Typed LangGraph state flowing through the top-level classify-and-dispatch router graph."""

    request: RouterDispatchRequest
    decision: RoutingDecision
    memory_context: MemoryReadContext | None
    done_payload: dict[str, Any] | None


def get_greetings_path() -> Path:
    """Resolve the greetings wordlist path (GREETINGS_FILE_PATH override or repo/public/greetings.txt)."""
    if settings.GREETINGS_FILE_PATH:
        return Path(settings.GREETINGS_FILE_PATH)
    return _PROJECT_ROOT / "public" / "greetings.txt"


def load_greetings(path: Path) -> set[str]:
    if not path.exists():
        logger.warning("Greetings file not found at %s; fast-path disabled.", path)
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


GREETINGS_SET: set[str] = load_greetings(get_greetings_path())


class QueryRouter:
    """Top-level Personal Chat orchestrator backed by a compiled LangGraph ``StateGraph``.

    Graph topology:
        START -> classify_query -> load_memory
                   ├── "snapshot"    -> run_snapshot    -> END
                   ├── "single_step" -> run_single_step -> END
                   ├── "multi_step"  -> run_multi_step  -> END
                   └── "agentic"     -> run_agentic     -> END
    """

    def __init__(
        self,
        model_name: str | None = None,
        execution_model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        min_snapshot_confidence: float | None = None,
        client: AsyncOpenAI | None = None,
        snapshot_router: SnapshotRouter | None = None,
        single_step_router: SingleStepRouter | None = None,
        multi_step_router: MultiStepRouter | None = None,
        agentic_router: AgenticRouter | None = None,
        memory_service: ConversationMemoryPort | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        enable_greeting_fast_path: bool = True,
        router_system_instruction: str | None = None,
    ):
        cfg = get_runtime_config()
        qr_cfg = cfg.router_execution.query_router
        # Classifier uses the fast router model; downstream execution routes MUST use
        # the primary multimodal LLM (unless explicitly overridden).
        self.model_name = model_name or cfg.models_active.resolved_router_model
        self.execution_model_name = (
            execution_model_name
            or model_name
            or cfg.models_active.main_llm_model
        )
        self.temperature = temperature if temperature is not None else qr_cfg.temperature
        self.max_tokens = max_tokens if max_tokens is not None else qr_cfg.max_tokens
        self.timeout = timeout if timeout is not None else qr_cfg.timeout_sec
        resolved_conf = (
            min_snapshot_confidence
            if min_snapshot_confidence is not None
            else qr_cfg.min_snapshot_confidence
        )
        self.min_snapshot_confidence = max(0.0, min(1.0, float(resolved_conf)))
        self.client = client if client is not None else get_llm_client()
        self._snapshot_router = snapshot_router
        self._single_step_router = single_step_router
        self._multi_step_router = multi_step_router
        self._agentic_router = agentic_router
        self._memory_service = memory_service
        self._checkpointer = checkpointer
        self.enable_greeting_fast_path = enable_greeting_fast_path
        self._router_system_instruction = router_system_instruction
        self.graph = self._build_graph()

    def _get_snapshot_router(self) -> SnapshotRouter:
        if self._snapshot_router is None:
            self._snapshot_router = SnapshotRouter(
                model_name=self.execution_model_name,
                client=self.client,
            )
        return self._snapshot_router

    def _get_single_step_router(self) -> SingleStepRouter:
        if self._single_step_router is None:
            self._single_step_router = SingleStepRouter(
                model_name=self.execution_model_name,
                client=self.client,
            )
        return self._single_step_router

    def _get_multi_step_router(self) -> MultiStepRouter:
        if self._multi_step_router is None:
            self._multi_step_router = MultiStepRouter(
                model_name=self.execution_model_name,
                client=self.client,
                checkpointer=self._checkpointer,
            )
        return self._multi_step_router

    def _get_agentic_router(self) -> AgenticRouter:
        if self._agentic_router is None:
            self._agentic_router = AgenticRouter(
                model_name=self.execution_model_name,
                client=self.client,
                checkpointer=self._checkpointer,
            )
        return self._agentic_router

    def _normalize_text(self, text: str) -> str:
        stripped = _PUNCT_STRIP_RE.sub("", text.strip().lower())
        return _WHITESPACE_RE.sub(" ", stripped)

    def _is_greeting_or_pleasantry(self, normalized: str) -> bool:
        if not normalized or len(normalized) > 64:
            return False
        if normalized in GREETINGS_SET or normalized in _TRIVIAL_PLEASANTRY_SET:
            return True
        # Handle greetings/pleasantries addressed directly to Rem (e.g. "hello rem", "hi there", "thanks rem")
        without_vocative = self._normalize_text(_ADDRESS_VOCATIVE_RE.sub("", normalized))
        if without_vocative and (
            without_vocative in GREETINGS_SET
            or without_vocative in _TRIVIAL_PLEASANTRY_SET
        ):
            return True
        return False

    @staticmethod
    def _build_user_payload(request: RoutingRequest) -> str:
        payload: dict[str, Any] = {"query": request.query}
        if request.focus_topic_title:
            payload["focus_topic_title"] = request.focus_topic_title
        if request.recent_turn_hints:
            payload["recent_turn_hints"] = request.recent_turn_hints
        if request.has_pinned_documents:
            payload["has_pinned_documents"] = True
        if request.has_inline_images:
            payload["has_inline_images"] = True
        if request.has_inline_documents:
            payload["has_inline_documents"] = True
        return json.dumps(payload, ensure_ascii=False)

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=6),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _classify_llm(self, request: RoutingRequest) -> _RoutingLLMResponse:
        system_instruction = (
            self._router_system_instruction or _get_router_system_instruction()
        )
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": self._build_user_payload(request)},
        ]

        fallback_instruction = (
            f"{system_instruction}\n"
            'Return ONLY JSON with keys: "route", "confidence", "reason", "needs_clarification".'
        )
        parsed, raw_content = await parse_structured_completion(
            self.client,
            model=self.model_name,
            messages=messages,
            response_format=_RoutingLLMResponse,
            fallback_system_instruction=fallback_instruction,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )
        if parsed is not None:
            return parsed  # type: ignore[return-value]
        return self._parse_raw_json(raw_content)

    @staticmethod
    def _parse_raw_json(raw_content: str) -> _RoutingLLMResponse:
        cleaned = _JSON_FENCE_RE.sub("", (raw_content or "").strip()).strip()
        if not cleaned:
            raise ValueError("Empty JSON content from router LLM.")
        data = json.loads(cleaned)
        return _RoutingLLMResponse.model_validate(data)

    async def classify(self, request: RoutingRequest | str) -> RoutingDecision:
        """Select the lightest capable PipelineRoute with HIL lock, greeting fast-path, and safe fallback."""
        start = time.perf_counter()
        req = (
            request
            if isinstance(request, RoutingRequest)
            else RoutingRequest(query=request)
        )

        # 1. Active HIL lock ALWAYS takes precedence over greetings ("ok", "proceed", etc.)
        if req.has_pending_hil:
            return RoutingDecision(
                route=PipelineRoute.AGENTIC,
                confidence=1.0,
                reason="active_hil_resume",
                needs_clarification=False,
                fallback_used=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 2. 0 ms deterministic fast-paths on idle threads
        normalized = self._normalize_text(req.query)
        is_greeting_hit = self.enable_greeting_fast_path and self._is_greeting_or_pleasantry(
            normalized
        )
        if not normalized or is_greeting_hit:
            # If user attached a document with no/minimal text, route to single_step to inspect it.
            if req.has_inline_documents:
                return RoutingDecision(
                    route=PipelineRoute.SINGLE_STEP,
                    confidence=1.0,
                    reason="attached_document_fast_path",
                    needs_clarification=False,
                    fallback_used=False,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            # If user attached only image(s) with no/minimal text, route straight to snapshot (direct vision).
            if req.has_inline_images and not req.has_pinned_documents:
                return RoutingDecision(
                    route=PipelineRoute.SNAPSHOT,
                    confidence=1.0,
                    reason="direct_image_fast_path",
                    needs_clarification=False,
                    fallback_used=False,
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            return RoutingDecision(
                route=PipelineRoute.SNAPSHOT,
                confidence=1.0,
                reason="greeting_or_empty_fast_path",
                needs_clarification=False,
                fallback_used=False,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # 3. Main LLM structured classification + asymmetric safety gate
        try:
            llm_out = await self._classify_llm(req)
            confidence = max(0.0, min(1.0, float(llm_out.confidence)))
            route = llm_out.route
            reason = (llm_out.reason or "").strip() or f"classified:{route.value}"
            fallback_used = False

            if (
                route == PipelineRoute.SNAPSHOT
                and confidence < self.min_snapshot_confidence
            ):
                route = PipelineRoute.SINGLE_STEP
                fallback_used = True
                reason = (
                    f"low_confidence_snapshot_escalated ({confidence:.2f}): {reason}"
                )

            return RoutingDecision(
                route=route,
                confidence=confidence,
                reason=reason,
                needs_clarification=bool(llm_out.needs_clarification),
                fallback_used=fallback_used,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as exc:
            logger.warning(
                "QueryRouter classification failed (%s: %s); falling back to single_step.",
                type(exc).__name__,
                exc,
            )
            return RoutingDecision(
                route=PipelineRoute.SINGLE_STEP,
                confidence=0.0,
                reason=f"router_error_fallback:{type(exc).__name__}",
                needs_clarification=False,
                fallback_used=True,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

    @staticmethod
    def to_stream_event(decision: RoutingDecision) -> RouterStreamEvent:
        """Convert a RoutingDecision into the initial SSE `route_selected` event."""
        return RouterStreamEvent(
            event="route_selected",
            route=decision.route,
            data=decision.model_dump(mode="json"),
        )

    # ------------------------------------------------------------------
    # Top-Level LangGraph Orchestrator (Classify -> Load Memory -> Dispatch)
    # ------------------------------------------------------------------

    def _build_graph(self) -> Any:
        router = self

        async def classify_query(
            state: QueryRouterState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]

            focus_topic_title = req.focus_topic_title
            recent_turn_hints = list(req.recent_turn_hints or [])

            # Fast (~2ms) Redis hot-cache hint lookup so short follow-ups ("what about Q3?",
            # "ok fine") stay in the right route tier even when callers didn't pre-populate hints.
            if (
                focus_topic_title is None
                and not recent_turn_hints
                and req.user_id is not None
                and req.thread_id
            ):
                configurable = (config or {}).get("configurable") or {}
                memory_svc: ConversationMemoryPort | None = (
                    configurable.get("memory_service") or router._memory_service
                )
                hint_fn = getattr(memory_svc, "get_hot_routing_hints", None)
                if callable(hint_fn):
                    try:
                        conv_uuid = UUID(req.thread_id)
                        hint_title, hint_turns = await hint_fn(
                            user_id=req.user_id,
                            conversation_id=conv_uuid,
                        )
                        if hint_title:
                            focus_topic_title = hint_title
                        if hint_turns:
                            recent_turn_hints = list(hint_turns)[:3]
                    except Exception as exc:
                        logger.debug(
                            "Hot routing hints skipped for thread={} ({}: {}).",
                            req.thread_id,
                            type(exc).__name__,
                            exc,
                        )

            routing_req = RoutingRequest(
                query=req.query,
                has_pending_hil=req.has_pending_hil,
                focus_topic_title=focus_topic_title,
                recent_turn_hints=recent_turn_hints,
                has_pinned_documents=bool(req.document_ids),
                has_inline_images=bool(req.inline_images),
                has_inline_documents=bool(req.inline_documents),
            )
            decision = await router.classify(routing_req)
            writer(router.to_stream_event(decision))
            return {"decision": decision}

        async def load_memory(
            state: QueryRouterState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            req = state["request"]
            if req.memory_context is not None:
                return {"memory_context": req.memory_context}

            configurable = (config or {}).get("configurable") or {}
            memory_svc: ConversationMemoryPort | None = (
                configurable.get("memory_service") or router._memory_service
            )
            if (
                memory_svc is None
                or (req.user_id is None and req.workspace_id is None)
                or not req.thread_id
            ):
                return {"memory_context": None}

            try:
                conv_uuid = UUID(req.thread_id)
            except ValueError:
                return {"memory_context": None}

            decision = state["decision"]
            try:
                mem_req = MemoryReadRequest(
                    user_id=req.user_id,
                    workspace_id=req.workspace_id,
                    scope_type=(
                        MemoryScopeType.WORKSPACE
                        if req.workspace_id is not None
                        else MemoryScopeType.PERSONAL
                    ),
                    conversation_id=conv_uuid,
                    query=req.query,
                    route=decision.route,
                )
                mem_ctx = await memory_svc.read_context(mem_req)
                return {"memory_context": mem_ctx}
            except Exception as exc:
                logger.warning(
                    "Route memory read failed for thread={} ({}: {}); continuing without memory.",
                    req.thread_id,
                    type(exc).__name__,
                    exc,
                )
                return {"memory_context": None}

        def select_route_node(
            state: QueryRouterState,
        ) -> Literal["snapshot", "single_step", "multi_step", "agentic"]:
            route = state["decision"].route
            if route == PipelineRoute.SNAPSHOT:
                return "snapshot"
            if route == PipelineRoute.MULTI_STEP:
                return "multi_step"
            if route == PipelineRoute.AGENTIC:
                return "agentic"
            return "single_step"

        async def run_snapshot(state: QueryRouterState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            mem = state.get("memory_context")

            # Snapshot strictly receives at most 3 recent turns (+ optional primary frozen brief)
            recent_turns = list(mem.recent_turns[-3:]) if mem is not None else []
            primary = getattr(mem, "primary_topic", None) if mem is not None else None
            convo_summary = (
                (primary.summary_brief or None)
                if primary is not None
                else (
                    (mem.topic_briefs[0].summary_brief or None)
                    if (mem is not None and mem.topic_briefs)
                    else None
                )
            )
            snap_req = SnapshotRequest(
                query=req.query or None,
                conversation_summary=convo_summary,
                recent_turns=recent_turns,
                custom_instructions=req.custom_instructions,
                inline_images=req.inline_images,
                inline_documents=req.inline_documents,
                model_name=req.model_name,
                workspace_id=req.workspace_id,
                sender_name=req.sender_name,
            )

            done_payload: dict[str, Any] | None = None
            async for event in router._get_snapshot_router().stream_snapshot(snap_req):
                writer(event)
                if event.event == "done":
                    done_payload = event.data
            return {"done_payload": done_payload}

        async def run_single_step(state: QueryRouterState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            ss_req = SingleStepRequest(
                query=req.query,
                user_id=req.user_id,
                workspace_id=req.workspace_id,
                channel_id=req.channel_id,
                rag_collection_name=req.rag_collection_name,
                sender_name=req.sender_name,
                thread_id=req.thread_id,
                chunks=req.chunks,
                memory_context=state.get("memory_context"),
                custom_instructions=req.custom_instructions,
                document_ids=req.document_ids,
                inline_images=req.inline_images,
                inline_documents=req.inline_documents,
                allowed_tool_names=req.allowed_tool_names,
                resolved_tools=req.resolved_tools,
                server_credentials=req.server_credentials,
                model_name=req.model_name,
            )

            done_payload: dict[str, Any] | None = None
            async for event in router._get_single_step_router().stream(ss_req):
                writer(event)
                if event.event == "done":
                    done_payload = event.data
            return {"done_payload": done_payload}

        async def run_multi_step(state: QueryRouterState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            ms_req = MultiStepRequest(
                query=req.query,
                user_id=req.user_id,
                workspace_id=req.workspace_id,
                channel_id=req.channel_id,
                rag_collection_name=req.rag_collection_name,
                sender_name=req.sender_name,
                thread_id=req.thread_id,
                graph_thread_id=req.graph_thread_id,
                resume_from_checkpoint=req.resume_from_checkpoint,
                resume_command=req.resume_command,
                chunks=req.chunks,
                memory_context=state.get("memory_context"),
                custom_instructions=req.custom_instructions,
                document_ids=req.document_ids,
                inline_images=req.inline_images,
                inline_documents=req.inline_documents,
                allowed_tool_names=req.allowed_tool_names,
                resolved_tools=req.resolved_tools,
                server_credentials=req.server_credentials,
                per_step_timeout_sec=req.per_step_timeout_sec,
                model_name=req.model_name,
            )

            done_payload: dict[str, Any] | None = None
            async for event in router._get_multi_step_router().stream(ms_req):
                writer(event)
                if event.event == "done":
                    done_payload = event.data
            return {"done_payload": done_payload}

        async def run_agentic(state: QueryRouterState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            ag_req = AgenticRequest(
                query=req.query,
                user_id=req.user_id,
                workspace_id=req.workspace_id,
                channel_id=req.channel_id,
                rag_collection_name=req.rag_collection_name,
                sender_name=req.sender_name,
                thread_id=req.thread_id,
                graph_thread_id=req.graph_thread_id,
                resume_from_checkpoint=req.resume_from_checkpoint,
                resume_command=req.resume_command,
                chunks=req.chunks,
                memory_context=state.get("memory_context"),
                custom_instructions=req.custom_instructions,
                document_ids=req.document_ids,
                inline_images=req.inline_images,
                inline_documents=req.inline_documents,
                allowed_tool_names=req.allowed_tool_names,
                resolved_tools=req.resolved_tools,
                server_credentials=req.server_credentials,
                approval_required_tools=req.approval_required_tools,
                checkpoint_state=req.checkpoint_state,
                hil_decision=req.hil_decision,
                per_step_timeout_sec=req.per_step_timeout_sec,
                model_name=req.model_name,
            )

            done_payload: dict[str, Any] | None = None
            async for event in router._get_agentic_router().stream(ag_req):
                writer(event)
                if event.event == "done":
                    done_payload = event.data
            return {"done_payload": done_payload}

        graph = StateGraph(QueryRouterState)
        graph.add_node("classify_query", classify_query)
        graph.add_node("load_memory", load_memory)
        graph.add_node("run_snapshot", run_snapshot)
        graph.add_node("run_single_step", run_single_step)
        graph.add_node("run_multi_step", run_multi_step)
        graph.add_node("run_agentic", run_agentic)

        graph.add_edge(START, "classify_query")
        graph.add_edge("classify_query", "load_memory")
        graph.add_conditional_edges(
            "load_memory",
            select_route_node,
            {
                "snapshot": "run_snapshot",
                "single_step": "run_single_step",
                "multi_step": "run_multi_step",
                "agentic": "run_agentic",
            },
        )
        graph.add_edge("run_snapshot", END)
        graph.add_edge("run_single_step", END)
        graph.add_edge("run_multi_step", END)
        graph.add_edge("run_agentic", END)

        return graph.compile()

    async def stream_route(
        self,
        request: RouterDispatchRequest,
        *,
        memory_service: ConversationMemoryPort | None = None,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Execute the compiled classify -> load_memory -> route graph as a typed SSE event stream."""
        initial_state: QueryRouterState = {"request": request}
        config: dict[str, Any] = {}
        if memory_service is not None:
            config["configurable"] = {"memory_service": memory_service}

        async for event in self.graph.astream(
            initial_state,
            config=config or None,
            stream_mode="custom",
        ):
            yield event

    async def stream(
        self,
        request: RouterDispatchRequest,
        *,
        memory_service: ConversationMemoryPort | None = None,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Alias for ``stream_route`` consumed by ChatOrchestratorService."""
        async for event in self.stream_route(request, memory_service=memory_service):
            yield event

    async def stream_resume(
        self,
        *,
        route: PipelineRoute,
        request: RouterDispatchRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Resume a checkpointed ``multi_step`` or ``agentic`` run directly without re-classifying."""
        yield RouterStreamEvent(
            event="route_selected",
            route=route,
            data={
                "route": route.value,
                "confidence": 1.0,
                "reason": "checkpoint_resume",
                "needs_clarification": False,
                "fallback_used": False,
                "latency_ms": 0.0,
            },
        )
        if route == PipelineRoute.MULTI_STEP:
            ms_req = MultiStepRequest(
                query=request.query,
                user_id=request.user_id,
                workspace_id=request.workspace_id,
                channel_id=request.channel_id,
                rag_collection_name=request.rag_collection_name,
                sender_name=request.sender_name,
                thread_id=request.thread_id,
                graph_thread_id=request.graph_thread_id,
                resume_from_checkpoint=request.resume_from_checkpoint,
                resume_command=request.resume_command,
                chunks=request.chunks,
                memory_context=request.memory_context,
                custom_instructions=request.custom_instructions,
                document_ids=request.document_ids,
                inline_images=request.inline_images,
                inline_documents=request.inline_documents,
                allowed_tool_names=request.allowed_tool_names,
                resolved_tools=request.resolved_tools,
                server_credentials=request.server_credentials,
                per_step_timeout_sec=request.per_step_timeout_sec,
                model_name=request.model_name,
            )
            async for event in self._get_multi_step_router().stream(ms_req):
                yield event
            return

        if route == PipelineRoute.AGENTIC:
            ag_req = AgenticRequest(
                query=request.query,
                user_id=request.user_id,
                workspace_id=request.workspace_id,
                channel_id=request.channel_id,
                rag_collection_name=request.rag_collection_name,
                sender_name=request.sender_name,
                thread_id=request.thread_id,
                graph_thread_id=request.graph_thread_id,
                resume_from_checkpoint=request.resume_from_checkpoint,
                resume_command=request.resume_command,
                chunks=request.chunks,
                memory_context=request.memory_context,
                custom_instructions=request.custom_instructions,
                document_ids=request.document_ids,
                inline_images=request.inline_images,
                inline_documents=request.inline_documents,
                allowed_tool_names=request.allowed_tool_names,
                resolved_tools=request.resolved_tools,
                server_credentials=request.server_credentials,
                approval_required_tools=request.approval_required_tools,
                checkpoint_state=request.checkpoint_state,
                hil_decision=request.hil_decision,
                per_step_timeout_sec=request.per_step_timeout_sec,
                model_name=request.model_name,
            )
            async for event in self._get_agentic_router().stream(ag_req):
                yield event
            return

        raise ValueError(f"Route '{route.value}' does not support checkpoint resume.")

    async def route(
        self,
        request: RouterDispatchRequest,
        *,
        memory_service: ConversationMemoryPort | None = None,
    ) -> tuple[RoutingDecision, dict[str, Any]]:
        """Non-streaming convenience wrapper returning ``(RoutingDecision, done_payload)``."""
        decision: RoutingDecision | None = None
        done_payload: dict[str, Any] = {}

        async for event in self.stream_route(request, memory_service=memory_service):
            if event.event == "route_selected":
                decision = RoutingDecision.model_validate(event.data)
            elif event.event == "done":
                done_payload = event.data

        if decision is None:
            decision = RoutingDecision(
                route=PipelineRoute.SINGLE_STEP,
                confidence=0.0,
                reason="missing_route_selected_event",
                fallback_used=True,
            )
        return decision, done_payload


__all__ = [
    "GREETINGS_SET",
    "QueryRouter",
    "QueryRouterState",
    "get_greetings_path",
    "load_greetings",
]
