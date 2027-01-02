import asyncio
import json
import re
import time
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt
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

from clients.openai_client import get_llm_client, parse_structured_completion
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.mcp_server.registry.service import humanize_tool_name
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    select_route_tools,
)
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.shared.multimodal import (
    build_multimodal_user_content,
    format_inline_documents_section,
    resolve_retrieved_chunk_images,
)
from modules.router.shared.schema import (
    ChildLabourerInput,
    ChildLabourerObservation,
    ChildLabourerOutput,
    RouterStreamEvent,
    SingleStepRequest,
    ToolCallTrace,
)
from modules.router.shared.single_step import (
    SingleStepRouter,
    _chunks_to_citations,
    _maybe_extract_document_event,
    _merge_web_citations,
    _serialize_tool_result,
    _sync_web_disabled_flag,
)
from modules.router.guardrails import (
    END_GOAL_CONVERGENCE_RULE,
    EndGoalContract,
    INTERNAL_NON_DISCLOSURE_RULE,
    SOURCE_PRIORITY_RULE,
    StagnationStatus,
    StagnationTracker,
    canonical_hash,
    filter_active_catalog_tools,
)
from shares.route_enums import PipelineRoute

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRANSIENT_LLM_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

_PLAN_STEP_SYSTEM_PROMPT = (
    "You are a universal ReAct task worker (`ChildLabourer`) operating in a "
    "Plan -> Discover Tools -> Act -> Observe -> Verify loop.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    f"{END_GOAL_CONVERGENCE_RULE}\n"
    "Rules:\n"
    "- On cycle 1, define 2-4 concrete, finite, observable `end_goal_criteria` that specify "
    "exactly what completes this task (never open-ended perfectionist loops). Once locked on "
    "cycle 1, do NOT move the goalposts on later cycles.\n"
    "- On every cycle, inspect `end_goal` checklist in the payload, list every criterion ID "
    "(e.g., 'c1', 'c2') already fulfilled by observed evidence in `satisfied_criteria_ids` (or "
    "`blocked_criteria_ids` if unrecoverably blocked), and check what remains PENDING.\n"
    "- Set decision='act' ONLY while at least one locked criterion is still PENDING and needs "
    "one or more tools. Provide 1-3 short, action-oriented `tool_thoughts` describing the "
    "exact capability needed right now.\n"
    "- Set decision='verify' IMMEDIATELY once all locked end-goal criteria are satisfied (or "
    "gathered evidence is sufficient); provide your complete, grounded `draft_answer` preserving "
    "exact domain numbers, dates, and business figures from the user's sources along with inline "
    "[1]/[2] citations, written naturally for the end user. For open-ended tasks, briefly mention "
    "1-2 optional follow-up directions the user can request next.\n"
    "- Set decision='blocked' ONLY if an unrecoverable blocker prevents completion (e.g., "
    "missing permissions, rejected approval with no alternative, or missing required "
    "source data); provide a clear, user-friendly `blocker_reason` with no internal jargon.\n"
    "- If a STAGNATION ALERT, CONVERGENCE WARNING, or VERIFICATION FEEDBACK is present, you MUST "
    "either converge immediately to `verify` (if the end-goal is met) or pivot strategy. NEVER "
    "repeat the same failing or redundant write/read call.\n"
    "- Also include a concise, natural 6-12 word `user_facing_intent` describing what you are "
    "doing next for the user (never mentioning internal tool names, IDs, or worker names).\n"
    f"- For `draft_answer`, `blocker_reason`, and `user_facing_intent`, strictly obey:\n{INTERNAL_NON_DISCLOSURE_RULE}"
)

_ACT_SYSTEM_PROMPT = (
    "You are executing the ACT step of a ReAct task worker.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    "Rules:\n"
    "- Use the provided authorized tools to execute the current reasoning step precisely.\n"
    "- You may call multiple independent tools in parallel when appropriate.\n"
    "- Follow each tool's JSON schema strictly and honor any STAGNATION ALERT.\n"
    "- If no tool is needed for this step, provide a concise factual finding directly.\n"
    f"- For any user-facing text output, strictly obey:\n{INTERNAL_NON_DISCLOSURE_RULE}"
)

_VERIFY_SYSTEM_PROMPT = (
    "You are the VERIFY gate of a ReAct task worker.\n"
    "Rules:\n"
    "- Judge STRICTLY against the locked `end_goal` criteria and factual grounding—NEVER invent "
    "new out-of-scope perfectionist requirements or ask for endless extra polish on open-ended tasks.\n"
    "- Set passed=false if `draft_answer` leaks ANY internal backend details or planning "
    "scaffolding to the user (such as document_id, chunk_id, turn_id, asset_id, UUIDs, 'Turn #N', "
    "raw tool names, DuckDB table names, S3 keys, pipeline/worker names, backend infrastructure, "
    "or meta-headings like 'Done Criteria:' / 'End-Goal Contract:' / 'Analysis & Response'), "
    "instructing it to remove them and write naturally.\n"
    "- Set passed=true as soon as `draft_answer` and observed evidence accurately, substantively, "
    "and honestly fulfill the locked end-goal criteria without leaking internal details.\n"
    "- Set passed=false ONLY when a concrete, verifiable locked criterion is clearly unmet, "
    "factually wrong, missing required evidence, or leaking internal details, and provide one "
    "concrete `adjustment_instruction`."
)


class _PlanStepWire(BaseModel):
    """Strict OpenAI json_schema wire model for the ChildLabourer Plan node."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["act", "verify", "blocked"]
    reasoning: str = Field(description="Concise internal reasoning for this step.")
    tool_thoughts: list[str] = Field(
        description="1 to 3 concise capability statements when decision='act', else []."
    )
    draft_answer: str | None = Field(
        description="Complete grounded answer/deliverable when decision='verify', else null."
    )
    blocker_reason: str | None = Field(
        description="Structured explanation when decision='blocked', else null."
    )
    end_goal_criteria: list[str] = Field(
        default_factory=list,
        description="Cycle 1 ONLY: 2-4 concrete, finite Done Criteria for this task; [] on cycle 2+.",
    )
    satisfied_criteria_ids: list[str] = Field(
        default_factory=list,
        description="IDs from locked end_goal.criteria (e.g. ['c1', 'c2']) now satisfied.",
    )
    blocked_criteria_ids: list[str] = Field(
        default_factory=list,
        description="IDs from locked end_goal.criteria that are unrecoverably blocked.",
    )
    user_facing_intent: str | None = Field(
        default=None,
        description="Brief 6-12 word natural user-facing status describing the next action (no internal terms/IDs).",
    )


class _VerifyWorkWire(BaseModel):
    """Strict OpenAI json_schema wire model for the ChildLabourer Verify node."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    feedback: str
    adjustment_instruction: str | None


class ChildLabourerState(TypedDict, total=False):
    """Serializable LangGraph state flowing through the universal `ChildLabourer` subgraph.

    NOTE: Live handles (`mcp_client`, `scope`, `authorized_tools`) MUST NEVER be stored
    here; they are injected per-call via ``config["configurable"]`` so every node
    transition checkpoints cleanly into PostgreSQL.
    """

    task: ChildLabourerInput
    started_at: float
    cycle_count: int
    end_goal: EndGoalContract
    decision: Literal["act", "verify", "blocked"]
    current_reasoning: str
    tool_thoughts: list[str]
    selected_tool_names: list[str]
    pending_tool_calls: list[dict[str, Any]]
    hil_decisions: dict[str, dict[str, Any]]
    propose_text: str
    draft_answer: str
    observations: list[ChildLabourerObservation]
    last_cycle_observations: list[ChildLabourerObservation]
    chunks: list[RetrievedChunk]
    tool_traces: list[ToolCallTrace]
    stagnation: StagnationTracker
    stagnation_warning: str | None
    verification_passed: bool
    verification_feedback: str | None
    next_after_observe: Literal["continue", "soft_checkpoint", "blocked"]
    next_after_verify: Literal["passed", "adjust", "blocked"]
    status: Literal["succeeded", "blocked", "failed"]
    blocker_reason: str | None
    result: ChildLabourerOutput


def _emit_event(event: RouterStreamEvent) -> None:
    """Safely emit a typed stream event when running under LangGraph custom streaming."""
    try:
        writer = get_stream_writer()
        writer(event)
    except Exception:
        # Running outside a streaming context (e.g., direct ainvoke in unit tests)
        pass


def _parse_json_args(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _parse_wire_json(raw: str, model_cls: type[BaseModel]) -> Any:
    cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        raise ValueError(f"Empty JSON content for {model_cls.__name__}.")
    return model_cls.model_validate(json.loads(cleaned))


def _format_observations_block(
    observations: list[ChildLabourerObservation],
    *,
    max_items: int = 12,
    max_chars_per_item: int = 2200,
) -> str:
    if not observations:
        return "(none yet)"
    recent = observations[-max_items:]
    lines: list[str] = []
    for obs in recent:
        header = (
            f"[Cycle {obs.cycle}] {obs.action_type}"
            f"{f' `{obs.tool_name}`' if obs.tool_name else ''}"
            f" ({'ok' if obs.success else 'failed'})"
        )
        if obs.arguments:
            args_str = json.dumps(obs.arguments, ensure_ascii=False, default=str)[:400]
            header += f" args={args_str}"
        body = (
            obs.output[:max_chars_per_item]
            if obs.output
            else (f"Error: {obs.error}" if obs.error else "(empty)")
        )
        lines.append(f"{header}\n{body}")
    return "\n\n".join(lines)


class ChildLabourer:
    """Universal, tool-agnostic LangGraph ReAct worker (`Plan -> Discover -> Act -> Observe -> Verify`).

    Designed to execute ANY task across 1 to 1,000+ plug-and-play MCP tools without
    hardcoding specialized worker classes:
    - Dynamically discovers the right RBAC-authorized tools per reasoning thought via
      ``AdaptiveToolRetriever`` (<=3 bypass, dynamic Top-K=3 per thought).
    - Runs native LLM tool calls with FastMCP, raising connection outages cleanly so
      PostgreSQL checkpoints enable exact-node resume once resolved.
    - Uses native LangGraph ``interrupt()`` when an HIL-gated tool is invoked.
    - Guards against stateless LLM repetition via ``StagnationTracker`` (injects explicit
      repetition alert prompts at 2x, stops cleanly at 3x, pauses cleanly at soft checkpoint).
    - Verifies task completion against acceptance criteria before finishing, looping back
      for targeted adjustments when gaps remain.
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retry_policy: RetryPolicy | None = ...,  # type: ignore[assignment]
    ) -> None:
        cfg = get_runtime_config()
        cl_cfg = cfg.router_execution.child_labourer
        self.client = client if client is not None else get_llm_client()
        self._tool_retriever = tool_retriever
        self.model_name = (
            model_name if model_name is not None else cfg.models_active.main_llm_model
        )
        self.temperature = temperature if temperature is not None else cl_cfg.temperature
        self.max_tokens = max_tokens if max_tokens is not None else cl_cfg.max_tokens
        self.timeout = timeout if timeout is not None else cl_cfg.timeout_sec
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
        self.graph = self._build_graph(checkpointer=checkpointer)

    def _get_tool_retriever(self) -> AdaptiveToolRetriever:
        if self._tool_retriever is None:
            self._tool_retriever = AdaptiveToolRetriever()
        return self._tool_retriever

    async def _structured_call(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        wire_cls: type[BaseModel],
        fallback_keys_hint: str,
        max_tokens: int = 1600,
        model_name: str | None = None,
    ) -> Any:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, default=str)},
        ]
        parsed, raw = await parse_structured_completion(
            self.client,
            model=model_name or self.model_name,
            messages=messages,
            response_format=wire_cls,
            fallback_system_instruction=(
                f"{system_prompt}\nReturn ONLY JSON matching keys: {fallback_keys_hint}."
            ),
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=self.timeout,
        )
        if parsed is not None:
            return parsed
        return _parse_wire_json(raw, wire_cls)

    async def _act_llm(
        self,
        *,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
        model_name: str | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model_name or self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "messages": messages,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools
            kwargs["tool_choice"] = "auto"
        return await self.client.chat.completions.create(**kwargs)

    @staticmethod
    def _build_context_sections(
        task: ChildLabourerInput,
        chunks: list[RetrievedChunk],
    ) -> str:
        sections: list[str] = []
        if task.custom_instructions and task.custom_instructions.strip():
            sections.append(f"### Custom Instructions\n{task.custom_instructions.strip()}")
        if task.inline_images:
            img_names = ", ".join(img.filename for img in task.inline_images[:5])
            sections.append(
                "### Directly Attached Image(s)\n"
                f"The user attached image(s) directly ({img_names}). They are attached visually "
                "during action execution—inspect them directly without calling image inspection tools on them."
            )
        inline_docs_block = format_inline_documents_section(task.inline_documents)
        if inline_docs_block:
            sections.append(inline_docs_block)
        if task.prior_context and task.prior_context.strip():
            sections.append(f"### Upstream Context\n{task.prior_context.strip()[:3000]}")
        proxy_req = SingleStepRequest(
            query=task.goal,
            memory_context=task.memory_context,
        )
        mem_block = SingleStepRouter._format_memory_section(proxy_req)
        if mem_block:
            sections.append(f"## Conversation Memory\n{mem_block}")
        chunks_block = SingleStepRouter._format_chunks_section(chunks)
        if chunks_block:
            sections.append(chunks_block)
        return "\n\n".join(sections)

    def _build_graph(self, *, checkpointer: BaseCheckpointSaver | None = None) -> Any:
        worker = self

        async def plan_step(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            task = state["task"]
            started_at = float(state.get("started_at") or time.perf_counter())
            cycle_count = int(state.get("cycle_count") or 0) + 1
            observations = list(state.get("observations") or [])
            chunks = (
                list(state["chunks"])
                if "chunks" in state
                else list(task.initial_chunks)
            )
            stagnation = state.get("stagnation") or StagnationTracker(
                soft_cycle_checkpoint=task.soft_cycle_checkpoint
            )
            stagnation_warning = state.get("stagnation_warning")
            verification_feedback = state.get("verification_feedback")

            configurable = (config or {}).get("configurable") or {}
            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )

            step_start = time.perf_counter()
            _emit_event(
                RouterStreamEvent(
                    event="step_started",
                    route=task.route,
                    data={
                        "step": "plan_step",
                        "actor_id": task.task_id,
                        "title": task.title,
                        "cycle": cycle_count,
                    },
                )
            )

            existing_end_goal: EndGoalContract | None = state.get("end_goal")
            payload: dict[str, Any] = {
                "task_id": task.task_id,
                "title": task.title,
                "goal": task.goal,
                "instruction": task.instruction,
                "acceptance_criteria": task.acceptance_criteria,
                "cycle": cycle_count,
                "has_authorized_tools": bool(authorized_tools),
                "authorized_tool_count": len(authorized_tools),
                "tool_hints": task.tool_hints if cycle_count == 1 else [],
                "context": worker._build_context_sections(task, chunks),
                "observations": _format_observations_block(observations),
            }
            if existing_end_goal is not None:
                payload["end_goal"] = existing_end_goal.to_checklist_payload()
            if stagnation_warning:
                payload["stagnation_alert"] = stagnation_warning
            if verification_feedback:
                payload["verification_feedback"] = verification_feedback

            wire: _PlanStepWire = await worker._structured_call(
                system_prompt=_PLAN_STEP_SYSTEM_PROMPT,
                user_payload=payload,
                wire_cls=_PlanStepWire,
                fallback_keys_hint=(
                    "decision, reasoning, tool_thoughts, draft_answer, blocker_reason, "
                    "end_goal_criteria, satisfied_criteria_ids, blocked_criteria_ids"
                ),
                max_tokens=900,
                model_name=task.model_name,
            )

            # Lock the EndGoalContract once on Cycle 1; later cycles only update checklist statuses
            if existing_end_goal is None:
                end_goal = EndGoalContract.from_raw_criteria(
                    goal=task.goal,
                    raw_criteria=wire.end_goal_criteria or task.acceptance_criteria,
                )
            else:
                end_goal = existing_end_goal
            end_goal = end_goal.apply_updates(
                satisfied_ids=wire.satisfied_criteria_ids,
                blocked_ids=wire.blocked_criteria_ids,
            )

            decision = wire.decision
            thoughts = [t.strip() for t in wire.tool_thoughts if t and t.strip()][:3]
            if decision == "act" and not thoughts:
                thoughts = list(task.tool_hints[:3]) or [wire.reasoning or task.instruction]

            draft_answer = (wire.draft_answer or "").strip() or state.get("draft_answer", "")
            blocker_reason = (wire.blocker_reason or "").strip() or None

            # Deterministic break: if all locked end-goal criteria are already satisfied, stop acting
            if decision == "act" and end_goal.is_satisfied() and (draft_answer or observations):
                decision = "verify"
                if not draft_answer and observations:
                    draft_answer = observations[-1].output[:2500]

            _emit_event(
                RouterStreamEvent(
                    event="step_completed",
                    route=task.route,
                    data={
                        "step": "plan_step",
                        "actor_id": task.task_id,
                        "title": task.title,
                        "cycle": cycle_count,
                        "decision": decision,
                        "user_facing_intent": wire.user_facing_intent,
                        "reasoning": wire.reasoning[:400],
                        "tool_thoughts": thoughts,
                        "end_goal_resolved": end_goal.is_resolved(),
                        "latency_ms": (time.perf_counter() - step_start) * 1000,
                    },
                )
            )

            return {
                "started_at": started_at,
                "cycle_count": cycle_count,
                "end_goal": end_goal,
                "decision": decision,
                "current_reasoning": wire.reasoning,
                "tool_thoughts": thoughts,
                "draft_answer": draft_answer,
                "chunks": chunks,
                "observations": observations,
                "tool_traces": list(state.get("tool_traces") or []),
                "stagnation": stagnation,
                "blocker_reason": blocker_reason,
                "status": "blocked" if decision == "blocked" else state.get("status", "succeeded"),
            }

        def route_after_plan(
            state: ChildLabourerState,
        ) -> Literal["discover_tools", "verify", "finalize_worker"]:
            decision = state.get("decision", "verify")
            if decision == "act":
                return "discover_tools"
            if decision == "blocked":
                return "finalize_worker"
            return "verify"

        async def discover_tools(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            task = state["task"]
            thoughts = list(state.get("tool_thoughts") or [])
            chunks = list(state.get("chunks") or [])
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            authorized_tools: list[ToolCatalogItem] = filter_active_catalog_tools(
                configurable.get("authorized_tools") or [],
                scope,
            )
            if not authorized_tools:
                return {"selected_tool_names": []}

            tool_retriever = (
                configurable.get("tool_retriever") or worker._get_tool_retriever()
            )
            if len(authorized_tools) <= tool_retriever.bypass_threshold:
                return {
                    "selected_tool_names": [t.tool_name for t in authorized_tools],
                }

            disc_start = time.perf_counter()
            _emit_event(
                RouterStreamEvent(
                    event="step_started",
                    route=task.route,
                    data={
                        "step": "discover_tools",
                        "actor_id": task.task_id,
                        "cycle": state.get("cycle_count", 1),
                    },
                )
            )
            selection = await select_route_tools(
                retriever=tool_retriever,
                authorized_tools=authorized_tools,
                thoughts=thoughts or [task.instruction],
                chunks=chunks,
                memory_context=task.memory_context,
                max_per_thought=settings.MCP_TOOL_RETRIEVAL_MAX_K,
                max_total=6,
            )
            selected_names = [t.tool_name for t in selection.tools]
            _emit_event(
                RouterStreamEvent(
                    event="step_completed",
                    route=task.route,
                    data={
                        "step": "discover_tools",
                        "actor_id": task.task_id,
                        "cycle": state.get("cycle_count", 1),
                        "thoughts": selection.queries_run,
                        "selected_tools": selected_names,
                        "bypassed": selection.bypassed_retrieval,
                        "used_fallback": selection.used_fallback,
                        "latency_ms": (time.perf_counter() - disc_start) * 1000,
                    },
                )
            )
            return {"selected_tool_names": selected_names}

        async def propose_action(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            """LLM tool-selection step (pure, side-effect-free so checkpoints never replay tools)."""
            task = state["task"]
            observations = list(state.get("observations") or [])
            chunks = list(state.get("chunks") or [])
            stagnation_warning = state.get("stagnation_warning")

            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            scope: ToolRequestScope | None = configurable.get("scope")
            authorized_tools: list[ToolCatalogItem] = filter_active_catalog_tools(
                configurable.get("authorized_tools") or [],
                scope,
            )
            authorized_map: dict[str, ToolCatalogItem] = {
                t.tool_name: t for t in authorized_tools
            }
            selected_names = list(state.get("selected_tool_names") or [])
            active_tools = [
                authorized_map[name]
                for name in selected_names
                if name in authorized_map
            ]
            openai_tools = [t.to_openai_tool_schema() for t in active_tools]

            sys_parts = [_ACT_SYSTEM_PROMPT]
            ctx_block = worker._build_context_sections(task, chunks)
            if ctx_block:
                sys_parts.append(ctx_block)
            if stagnation_warning:
                sys_parts.append(f"### CRITICAL WARNING\n{stagnation_warning}")

            user_prompt = (
                f"Goal: {task.goal}\n"
                f"Instruction: {task.instruction}\n"
                f"Current Step Focus: {state.get('current_reasoning') or task.instruction}\n\n"
                f"Prior Observations:\n{_format_observations_block(observations)}"
            )
            retrieved_images = await resolve_retrieved_chunk_images(
                chunks,
                existing_images=task.inline_images,
            )
            combined_images = [*task.inline_images, *retrieved_images]
            comp = await worker._act_llm(
                messages=[
                    {"role": "system", "content": "\n\n".join(sys_parts)},
                    {
                        "role": "user",
                        "content": build_multimodal_user_content(
                            user_prompt, combined_images
                        ),
                    },
                ],
                openai_tools=openai_tools if mcp_client is not None else [],
                model_name=task.model_name,
            )

            choices = getattr(comp, "choices", None) or []
            msg = getattr(choices[0], "message", None) if choices else None
            raw_tool_calls = getattr(msg, "tool_calls", None) or []
            text_content = (getattr(msg, "content", None) or "").strip() if msg else ""

            pending: list[dict[str, Any]] = []
            for idx, tc in enumerate(raw_tool_calls):
                fn = getattr(tc, "function", None)
                tool_name = (getattr(fn, "name", None) or "").strip() if fn else ""
                raw_args = getattr(fn, "arguments", None) if fn else "{}"
                tc_id = getattr(tc, "id", None) or f"{task.task_id}_c{state.get('cycle_count', 1)}_{idx}"
                pending.append(
                    {
                        "id": str(tc_id),
                        "tool_name": tool_name,
                        "arguments": _parse_json_args(raw_args),
                    }
                )

            return {
                "pending_tool_calls": pending,
                "hil_decisions": {},
                "propose_text": text_content,
            }

        def hil_gate(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            """Pause via native LangGraph ``interrupt()`` before any HIL-gated tool executes."""
            task = state["task"]
            pending = list(state.get("pending_tool_calls") or [])
            if not task.enable_hil or not pending:
                return {"hil_decisions": {}}

            configurable = (config or {}).get("configurable") or {}
            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            authorized_map: dict[str, ToolCatalogItem] = {
                t.tool_name: t for t in authorized_tools
            }

            decisions: dict[str, dict[str, Any]] = {}
            for tc in pending:
                tool_name = str(tc.get("tool_name") or "")
                tool_item = authorized_map.get(tool_name)
                if tool_item is None:
                    continue
                needs_hil = bool(
                    tool_item.requires_approval
                    or tool_name in task.approval_required_tools
                )
                if not needs_hil:
                    continue

                friendly_tool = humanize_tool_name(tool_name)
                hil_payload = {
                    "type": "hil_approval",
                    "action_type": "mcp_tool_call",
                    "task_id": task.task_id,
                    "title": task.title,
                    "tool_call_id": tc["id"],
                    "tool_name": tool_name,
                    "proposed_payload": tc.get("arguments") or {},
                    "action_summary": f"{task.title}: {friendly_tool}",
                }
                _emit_event(
                    RouterStreamEvent(
                        event="hil_required",
                        route=task.route,
                        data=hil_payload,
                    )
                )
                raw_decision = interrupt(hil_payload)
                approved = bool(
                    raw_decision.get("approved")
                    if isinstance(raw_decision, dict)
                    else getattr(raw_decision, "approved", False)
                )
                feedback = (
                    raw_decision.get("user_feedback")
                    if isinstance(raw_decision, dict)
                    else getattr(raw_decision, "user_feedback", None)
                )
                decisions[tc["id"]] = {
                    "approved": approved,
                    "user_feedback": (feedback or "").strip() or None,
                }

            return {"hil_decisions": decisions}

        async def execute_actions(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            """Execute proposed (and HIL-approved) MCP tools with live RBAC verification."""
            task = state["task"]
            cycle = int(state.get("cycle_count") or 1)
            observations = list(state.get("observations") or [])
            chunks = list(state.get("chunks") or [])
            tool_traces = list(state.get("tool_traces") or [])
            pending = list(state.get("pending_tool_calls") or [])
            hil_decisions = dict(state.get("hil_decisions") or {})
            text_content = (state.get("propose_text") or "").strip()

            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            scope: ToolRequestScope | None = configurable.get("scope")
            authorized_tools: list[ToolCatalogItem] = (
                configurable.get("authorized_tools") or []
            )
            authorized_map: dict[str, ToolCatalogItem] = {
                t.tool_name: t for t in authorized_tools
            }

            new_observations: list[ChildLabourerObservation] = []

            if not pending or mcp_client is None:
                obs = ChildLabourerObservation(
                    cycle=cycle,
                    action_type="reasoning",
                    tool_name=None,
                    arguments={},
                    success=True,
                    output=text_content or "No tool call emitted during act step.",
                )
                observations.append(obs)
                new_observations.append(obs)
                return {
                    "observations": observations,
                    "last_cycle_observations": new_observations,
                    "pending_tool_calls": [],
                    "hil_decisions": {},
                    "draft_answer": text_content or state.get("draft_answer", ""),
                    "tool_traces": tool_traces,
                    "chunks": chunks,
                }

            for tc in pending:
                tc_id = str(tc.get("id") or "")
                tool_name = str(tc.get("tool_name") or "").strip()
                parsed_args = dict(tc.get("arguments") or {})

                # Live RBAC verification (also catches permissions revoked while paused at HIL!)
                if not tool_name or tool_name not in authorized_map:
                    err = (
                        f"Tool '{tool_name}' is not in the live authorized tool catalog "
                        "for this user."
                    )
                    obs = ChildLabourerObservation(
                        cycle=cycle,
                        action_type="tool_call",
                        tool_name=tool_name or "unknown",
                        arguments=parsed_args,
                        success=False,
                        error=err,
                    )
                    observations.append(obs)
                    new_observations.append(obs)
                    continue

                if tc_id in hil_decisions and not hil_decisions[tc_id].get("approved"):
                    reason = (
                        hil_decisions[tc_id].get("user_feedback")
                        or "Action rejected by user."
                    )
                    obs = ChildLabourerObservation(
                        cycle=cycle,
                        action_type="hil_rejected",
                        tool_name=tool_name,
                        arguments=parsed_args,
                        success=False,
                        error=reason,
                    )
                    observations.append(obs)
                    new_observations.append(obs)
                    _emit_event(
                        RouterStreamEvent(
                            event="step_completed",
                            route=task.route,
                            data={
                                "step": "tool_call",
                                "actor_id": task.task_id,
                                "cycle": cycle,
                                "tool_name": tool_name,
                                "approved": False,
                                "success": False,
                                "error": reason,
                            },
                        )
                    )
                    continue

                _emit_event(
                    RouterStreamEvent(
                        event="step_started",
                        route=task.route,
                        data={
                            "step": "tool_call",
                            "actor_id": task.task_id,
                            "cycle": cycle,
                            "tool_name": tool_name,
                            "arguments": parsed_args,
                        },
                    )
                )

                tc_start = time.perf_counter()
                try:
                    call_res = await asyncio.wait_for(
                        mcp_client.call_tool(tool_name, parsed_args),
                        timeout=task.per_step_timeout_sec,
                    )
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
                    obs = ChildLabourerObservation(
                        cycle=cycle,
                        action_type="tool_call",
                        tool_name=tool_name,
                        arguments=parsed_args,
                        success=True,
                        output=serialized,
                    )
                    observations.append(obs)
                    new_observations.append(obs)

                    doc_event = _maybe_extract_document_event(
                        tool_name=tool_name,
                        arguments=parsed_args,
                        serialized_output=serialized,
                        task_id=task.task_id,
                    )
                    if doc_event is not None:
                        _emit_event(
                            RouterStreamEvent(
                                event="document_updated",
                                route=task.route,
                                data=doc_event,
                            )
                        )

                    if scope is not None and getattr(scope, "chunks_by_id", None):
                        seen_ids = {c.chunk_id for c in chunks}
                        for c in scope.chunks_by_id.values():
                            if isinstance(c, RetrievedChunk) and c.chunk_id not in seen_ids:
                                seen_ids.add(c.chunk_id)
                                chunks.append(c)

                    _emit_event(
                        RouterStreamEvent(
                            event="step_completed",
                            route=task.route,
                            data={
                                "step": "tool_call",
                                "actor_id": task.task_id,
                                "cycle": cycle,
                                "tool_name": tool_name,
                                "success": True,
                                "latency_ms": tc_latency,
                            },
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except (ConnectionError, OSError):
                    if task.raise_on_connection_error:
                        # Propagate so LangGraph checkpoints preserve prior steps for exact-node resume
                        raise
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    err_msg = "MCP connection error"
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=False,
                            latency_ms=tc_latency,
                            error=err_msg,
                        )
                    )
                    obs = ChildLabourerObservation(
                        cycle=cycle,
                        action_type="tool_call",
                        tool_name=tool_name,
                        arguments=parsed_args,
                        success=False,
                        error=err_msg,
                    )
                    observations.append(obs)
                    new_observations.append(obs)
                except Exception as exc:
                    tc_latency = (time.perf_counter() - tc_start) * 1000
                    err_msg = (
                        f"Timed out after {task.per_step_timeout_sec}s"
                        if isinstance(exc, TimeoutError)
                        else (str(exc) or type(exc).__name__)
                    )
                    tool_traces.append(
                        ToolCallTrace(
                            tool_name=tool_name,
                            arguments=parsed_args,
                            success=False,
                            latency_ms=tc_latency,
                            error=err_msg,
                        )
                    )
                    obs = ChildLabourerObservation(
                        cycle=cycle,
                        action_type="tool_call",
                        tool_name=tool_name,
                        arguments=parsed_args,
                        success=False,
                        error=err_msg,
                    )
                    observations.append(obs)
                    new_observations.append(obs)
                    _emit_event(
                        RouterStreamEvent(
                            event="step_completed",
                            route=task.route,
                            data={
                                "step": "tool_call",
                                "actor_id": task.task_id,
                                "cycle": cycle,
                                "tool_name": tool_name,
                                "success": False,
                                "error": err_msg,
                                "latency_ms": tc_latency,
                            },
                        )
                    )

            return {
                "observations": observations,
                "last_cycle_observations": new_observations,
                "pending_tool_calls": [],
                "hil_decisions": {},
                "tool_traces": tool_traces,
                "chunks": chunks,
            }

        def observe(state: ChildLabourerState) -> dict[str, Any]:
            task = state["task"]
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=task.soft_cycle_checkpoint)
            )
            recent = list(state.get("last_cycle_observations") or [])

            warning_prompt: str | None = None
            blocker_reason: str | None = None
            hit_soft_checkpoint = False

            for obs in recent:
                res_key = (
                    str(obs.arguments.get("document_id"))
                    if isinstance(obs.arguments, dict) and obs.arguments.get("document_id")
                    else None
                )
                verdict = tracker.record_and_evaluate(
                    actor_id=task.task_id,
                    action_type="tool_call" if obs.tool_name else "plan_step",
                    target_name=obs.tool_name or "reasoning",
                    resource_key=res_key,
                    arguments=obs.arguments,
                    success=obs.success,
                    error=obs.error,
                    output=obs.output,
                )
                if verdict.status == StagnationStatus.BLOCKED_STAGNANT:
                    blocker_reason = verdict.blocker_reason
                    break
                if verdict.status == StagnationStatus.WARN_REPETITIVE:
                    warning_prompt = verdict.warning_prompt
                elif verdict.status == StagnationStatus.SOFT_CHECKPOINT:
                    hit_soft_checkpoint = True
                    warning_prompt = verdict.warning_prompt

            if blocker_reason is not None:
                _emit_event(
                    RouterStreamEvent(
                        event="step_completed",
                        route=task.route,
                        data={
                            "step": "observe",
                            "actor_id": task.task_id,
                            "cycle": state.get("cycle_count", 1),
                            "stagnation_status": StagnationStatus.BLOCKED_STAGNANT.value,
                            "blocker_reason": blocker_reason,
                        },
                    )
                )
                return {
                    "stagnation": tracker,
                    "stagnation_warning": None,
                    "status": "blocked",
                    "blocker_reason": blocker_reason,
                    "next_after_observe": "blocked",
                }

            if hit_soft_checkpoint:
                return {
                    "stagnation": tracker,
                    "stagnation_warning": warning_prompt,
                    "next_after_observe": "soft_checkpoint",
                }

            if warning_prompt:
                _emit_event(
                    RouterStreamEvent(
                        event="step_completed",
                        route=task.route,
                        data={
                            "step": "observe",
                            "actor_id": task.task_id,
                            "cycle": state.get("cycle_count", 1),
                            "stagnation_status": StagnationStatus.WARN_REPETITIVE.value,
                        },
                    )
                )

            return {
                "stagnation": tracker,
                "stagnation_warning": warning_prompt,
                "next_after_observe": "continue",
            }

        def route_after_observe(
            state: ChildLabourerState,
        ) -> Literal["plan_step", "pause_checkpoint", "finalize_worker"]:
            nxt = state.get("next_after_observe", "continue")
            if nxt == "blocked":
                return "finalize_worker"
            if nxt == "soft_checkpoint":
                return "pause_checkpoint"
            return "plan_step"

        def pause_checkpoint(state: ChildLabourerState) -> dict[str, Any]:
            task = state["task"]
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=task.soft_cycle_checkpoint)
            )
            payload = {
                "type": "soft_checkpoint",
                "task_id": task.task_id,
                "title": task.title,
                "cycles_used": int(state.get("cycle_count") or 0),
                "message": (
                    state.get("stagnation_warning")
                    or "Soft execution checkpoint reached; confirm to continue."
                ),
            }
            resume_val = interrupt(payload)
            tracker.acknowledge_checkpoint_resume(task.task_id)
            guidance = (
                resume_val.get("user_guidance")
                if isinstance(resume_val, dict)
                else None
            )
            return {
                "stagnation": tracker,
                "stagnation_warning": (
                    f"User guidance on resume: {guidance}" if guidance else None
                ),
            }

        async def verify(state: ChildLabourerState) -> dict[str, Any]:
            task = state["task"]
            cycle = int(state.get("cycle_count") or 1)
            observations = list(state.get("observations") or [])
            draft = (state.get("draft_answer") or "").strip()
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=task.soft_cycle_checkpoint)
            )

            ver_start = time.perf_counter()
            _emit_event(
                RouterStreamEvent(
                    event="step_started",
                    route=task.route,
                    data={
                        "step": "verify",
                        "actor_id": task.task_id,
                        "cycle": cycle,
                    },
                )
            )

            end_goal = state.get("end_goal")
            payload = {
                "goal": task.goal,
                "instruction": task.instruction,
                "acceptance_criteria": (
                    [c.description for c in end_goal.criteria]
                    if end_goal is not None
                    else task.acceptance_criteria
                ),
                "draft_answer": draft,
                "observations": _format_observations_block(observations),
            }
            if end_goal is not None:
                payload["end_goal"] = end_goal.to_checklist_payload()
            wire: _VerifyWorkWire = await worker._structured_call(
                system_prompt=_VERIFY_SYSTEM_PROMPT,
                user_payload=payload,
                wire_cls=_VerifyWorkWire,
                fallback_keys_hint="passed, feedback, adjustment_instruction",
                max_tokens=1024,
                model_name=task.model_name,
            )

            _emit_event(
                RouterStreamEvent(
                    event="step_completed",
                    route=task.route,
                    data={
                        "step": "verify",
                        "actor_id": task.task_id,
                        "cycle": cycle,
                        "passed": wire.passed,
                        "feedback": wire.feedback[:300],
                        "latency_ms": (time.perf_counter() - ver_start) * 1000,
                    },
                )
            )

            if wire.passed:
                return {
                    "verification_passed": True,
                    "verification_feedback": wire.feedback,
                    "status": "succeeded",
                    "next_after_verify": "passed",
                }

            # Track verify retries without cycle numbers so oscillation/perfectionism stops cleanly
            evidence_digest = canonical_hash(
                [
                    (o.tool_name, o.success, canonical_hash(o.arguments), o.output[:200], o.error)
                    for o in observations
                ]
            )
            verdict = tracker.record_and_evaluate(
                actor_id=task.task_id,
                action_type="verify_retry",
                target_name="verify",
                arguments={"feedback": wire.feedback[:200]},
                success=False,
                output=evidence_digest,
            )
            if verdict.status == StagnationStatus.BLOCKED_STAGNANT:
                # If we hit verify retry convergence on a substantive draft (or locked end-goal is
                # already satisfied), accept the best completed draft rather than discarding it.
                converged_with_draft = len(draft) >= 20 and (
                    verdict.reason == "verify_retry_limit_reached"
                    or (
                        verdict.reason == "zero_progress_oscillation"
                        and end_goal is not None
                        and end_goal.is_satisfied()
                    )
                )
                if converged_with_draft:
                    return {
                        "stagnation": tracker,
                        "verification_passed": True,
                        "verification_feedback": wire.feedback,
                        "status": "succeeded",
                        "next_after_verify": "passed",
                    }
                return {
                    "stagnation": tracker,
                    "verification_passed": False,
                    "verification_feedback": wire.feedback,
                    "status": "blocked",
                    "blocker_reason": verdict.blocker_reason,
                    "next_after_verify": "blocked",
                }

            adjustment = (wire.adjustment_instruction or wire.feedback).strip()
            return {
                "stagnation": tracker,
                "verification_passed": False,
                "verification_feedback": adjustment,
                "stagnation_warning": verdict.warning_prompt,
                "next_after_verify": "adjust",
            }

        def route_after_verify(
            state: ChildLabourerState,
        ) -> Literal["finalize_worker", "plan_step"]:
            if state.get("next_after_verify") == "adjust":
                return "plan_step"
            return "finalize_worker"

        def finalize_worker(
            state: ChildLabourerState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            task = state["task"]
            started_at = float(state.get("started_at") or time.perf_counter())
            observations = list(state.get("observations") or [])
            chunks = list(state.get("chunks") or [])
            tool_traces = list(state.get("tool_traces") or [])
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            status: Literal["succeeded", "blocked", "failed"] = state.get(
                "status", "succeeded"
            )
            blocker_reason = state.get("blocker_reason")

            final_output = (state.get("draft_answer") or "").strip()
            if not final_output:
                if blocker_reason:
                    final_output = blocker_reason
                elif observations:
                    final_output = observations[-1].output or (
                        observations[-1].error or "Task completed."
                    )
                else:
                    final_output = "Task completed."

            if scope is not None and scope.registered_chunks:
                seen_cids = {c.chunk_id for c in chunks}
                for rc in scope.registered_chunks:
                    if rc.chunk_id not in seen_cids:
                        chunks.append(rc)
                        seen_cids.add(rc.chunk_id)

            result = ChildLabourerOutput(
                task_id=task.task_id,
                title=task.title,
                status=status,
                output=final_output,
                blocker_reason=blocker_reason,
                verification_passed=bool(state.get("verification_passed", status == "succeeded")),
                verification_feedback=state.get("verification_feedback"),
                cycles_used=int(state.get("cycle_count") or 0),
                tool_calls=tool_traces,
                observations=observations,
                citations=_merge_web_citations(_chunks_to_citations(chunks), scope),
                chunks=chunks,
                latency_ms=(time.perf_counter() - started_at) * 1000,
            )
            _emit_event(
                RouterStreamEvent(
                    event="step_completed",
                    route=task.route,
                    data={
                        "step": "child_labourer",
                        "actor_id": task.task_id,
                        "title": task.title,
                        "status": result.status,
                        "cycles_used": result.cycles_used,
                        "verification_passed": result.verification_passed,
                        "latency_ms": result.latency_ms,
                    },
                )
            )
            return {"result": result}

        graph = StateGraph(ChildLabourerState)
        graph.add_node("plan_step", plan_step, retry_policy=worker._retry_policy)
        graph.add_node("discover_tools", discover_tools)
        graph.add_node("propose_action", propose_action, retry_policy=worker._retry_policy)
        graph.add_node("hil_gate", hil_gate)
        graph.add_node("execute_actions", execute_actions)
        graph.add_node("observe", observe)
        graph.add_node("pause_checkpoint", pause_checkpoint)
        graph.add_node("verify", verify, retry_policy=worker._retry_policy)
        graph.add_node("finalize_worker", finalize_worker)

        graph.add_edge(START, "plan_step")
        graph.add_conditional_edges(
            "plan_step",
            route_after_plan,
            {
                "discover_tools": "discover_tools",
                "verify": "verify",
                "finalize_worker": "finalize_worker",
            },
        )
        graph.add_edge("discover_tools", "propose_action")
        graph.add_edge("propose_action", "hil_gate")
        graph.add_edge("hil_gate", "execute_actions")
        graph.add_edge("execute_actions", "observe")
        graph.add_conditional_edges(
            "observe",
            route_after_observe,
            {
                "plan_step": "plan_step",
                "pause_checkpoint": "pause_checkpoint",
                "finalize_worker": "finalize_worker",
            },
        )
        graph.add_edge("pause_checkpoint", "plan_step")
        graph.add_conditional_edges(
            "verify",
            route_after_verify,
            {
                "plan_step": "plan_step",
                "finalize_worker": "finalize_worker",
            },
        )
        graph.add_edge("finalize_worker", END)

        return graph.compile(checkpointer=checkpointer)

    async def run(
        self,
        task: ChildLabourerInput,
        *,
        config: RunnableConfig | None = None,
    ) -> ChildLabourerOutput:
        """Execute a single ``ChildLabourer`` task to completion and return its structured output."""
        merged_cfg: dict[str, Any] = dict(config or {})
        merged_cfg.setdefault("recursion_limit", settings.AGENT_GRAPH_RECURSION_LIMIT)
        out = await self.graph.ainvoke({"task": task}, config=merged_cfg)
        return out["result"]


__all__ = [
    "ChildLabourerState",
    "ChildLabourer",
]
