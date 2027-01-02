from collections.abc import AsyncIterator
import json
import operator
import re
import time
from typing import Annotated, Any, Literal, TypedDict
from uuid import UUID, uuid4

from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt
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
from core.settings import settings
from modules.router.guardrails.thought_sanitizer import (
    StreamingThoughtSanitizer,
    extract_manifest_filenames,
)
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.dispatcher import MultiServerMCPClient
from modules.mcp_server.registry.service import humanize_tool_name
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    build_authorized_catalog,
)
from modules.rag.corrective_retrieval import (
    SourceManifest,
    SourceManifestBuilder,
)
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.shared.child_labourer import ChildLabourer
from modules.router.shared.multi_step import _extract_interrupt_payload
from modules.router.shared.multimodal import (
    build_multimodal_user_content,
    format_inline_documents_section,
    resolve_retrieved_chunk_images,
)
from modules.router.shared.schema import (
    AgenticPlan,
    AgenticRequest,
    AgenticResponse,
    ChildLabourerInput,
    ChildLabourerOutput,
    RouterStreamEvent,
    SingleStepRequest,
    SubTask,
    SubTaskResult,
    ToolCallTrace,
)
from modules.router.shared.single_step import (
    SingleStepRouter,
    _chunks_to_citations,
    _merge_web_citations,
)
from modules.router.guardrails import (
    AUTONOMOUS_TOPIC_CONTINUITY_RULE,
    END_GOAL_CONVERGENCE_RULE,
    EndGoalContract,
    INTERNAL_NON_DISCLOSURE_RULE,
    SOURCE_PRIORITY_RULE,
    StagnationStatus,
    StagnationTracker,
    canonical_hash,
)
from shares.route_enums import PipelineRoute

_AGENTIC_TAG = "agentic"
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRANSIENT_LLM_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

_SUPERVISOR_PLAN_PROMPT = (
    "You are the Agentic Supervisor orchestrating universal, tool-capable `ChildLabourer` "
    "workers in an iterative Plan -> Dispatch (Parallel) -> Observe -> Verify loop.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    f"{END_GOAL_CONVERGENCE_RULE}\n"
    "Every `ChildLabourer` dynamically discovers and uses ANY authorized MCP tools (document "
    "search, SQL, vision, turn memory, workspace documents, web search, or external MCP servers) "
    "and verifies its own work — you do NOT assign hardcoded worker types.\n"
    "Rules:\n"
    "- On cycle 1, lock 2-4 concrete, finite, observable `validation_criteria` defining the "
    "End-Goal Contract for this request. On cycle 2+, NEVER move the goalposts by inventing new "
    "criteria—update `satisfied_criteria_ids` (and `blocked_criteria_ids`) against the locked "
    "`end_goal` checklist in the payload.\n"
    "- Set decision='clarify' if the request is genuinely ambiguous or underspecified and "
    "multiple valid directions exist (offer 1 concise clarifying question with concrete options), "
    "OR lock a single finite, cohesive deliverable pass as your End-Goal Contract and execute it cleanly.\n"
    "- Set decision='dispatch' ONLY while locked criteria remain PENDING: fan out 1 to 4 "
    "independent `next_tasks` to parallel `ChildLabourer` workers. Each task needs a unique short "
    "`task_id`, clear `title`, `goal`, concrete `instruction`, finite `acceptance_criteria`, and "
    "optional `tool_hints`.\n"
    "- Set decision='verify' IMMEDIATELY once all locked end-goal criteria are satisfied (or "
    "completed worker outputs cover the locked end-goal).\n"
    "- Set decision='blocked' ONLY if an unrecoverable blocker prevents completion (e.g., "
    "rejected HIL action with no alternative or missing access); explain in `blocker_reason`.\n"
    "- Inspect all completed/failed/blocked worker outputs carefully. If a worker failed or "
    "returned a gap, adapt your plan rather than repeating the exact same failed task.\n"
    "- If a STAGNATION ALERT, CONVERGENCE WARNING, or VERIFICATION FEEDBACK is present, you MUST "
    "converge cleanly, pivot strategy, or report a structured blocker.\n"
    "- Provide a concise, natural 6-12 word `user_facing_intent` summarizing what you are "
    "about to do next for the user (e.g., 'Checking your Q3 report and drafting the summary'). "
    "Never mention internal tool names, IDs, or worker names in `user_facing_intent`.\n"
    f"- For user-facing fields (`clarification_question`, `blocker_reason`, and `user_facing_intent`), strictly obey:\n{INTERNAL_NON_DISCLOSURE_RULE}"
)

_SUPERVISOR_VERIFY_PROMPT = (
    "You are the Supervisor VERIFY gate for an agentic workflow.\n"
    "Evaluate STRICTLY against the locked `end_goal` criteria and factual grounding—NEVER reject "
    "to chase subjective extra polish or out-of-scope perfectionism on open-ended tasks.\n"
    "Return passed=true as soon as the completed `ChildLabourer` outputs accurately and "
    "substantively satisfy the locked end-goal criteria; return passed=false with one concrete "
    "`corrective_instruction` ONLY if a verifiable locked criterion is clearly unmet or wrong, "
    "or if worker outputs leak internal backend IDs, turn numbers, raw tool names, or system details."
)

_SYNTHESIS_SYSTEM_PROMPT = (
    "You are Rem, a helpful AI assistant delivering a clear, natural final response.\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    "Rules:\n"
    "- Write directly and conversationally—jump straight into the answer without robotic "
    "meta-headings or internal checklists such as 'Done Criteria', 'Analysis & Response', "
    "'Verified Findings', or 'Response:'.\n"
    "- Combine all verified findings cleanly and cite document excerpts and figures inline as [1], [2]; "
    "citing a figure [N] automatically renders its image below the message (NEVER write Markdown `![alt](url)` image tags).\n"
    "- For spreadsheets and charts, ALWAYS report actual resolved labels and numeric values; "
    "NEVER reply with raw Excel cell ranges or formulas like `$B$1:$BC` or `=SUM(...)`.\n"
    "- If any action was rejected by the user, blocked, or failed, acknowledge it transparently "
    "in plain user-friendly language without fabricating completion.\n"
    "- Honor any Custom Instructions and earlier conversation context constraints.\n"
    f"- {INTERNAL_NON_DISCLOSURE_RULE}"
)


class _SupervisorTaskWire(BaseModel):
    """Strict OpenAI json_schema wire model for one dynamic ChildLabourer assignment."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    title: str
    goal: str
    instruction: str
    acceptance_criteria: list[str]
    tool_hints: list[str]


class _SupervisorPlanWire(BaseModel):
    """Strict OpenAI json_schema wire model for Supervisor Plan/Replan decisions."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    decision: Literal["clarify", "dispatch", "verify", "blocked"]
    reasoning: str
    clarification_question: str | None
    next_tasks: list[_SupervisorTaskWire]
    validation_criteria: list[str]
    blocker_reason: str | None
    satisfied_criteria_ids: list[str] = Field(default_factory=list)
    blocked_criteria_ids: list[str] = Field(default_factory=list)
    user_facing_intent: str | None = Field(
        default=None,
        description="Brief 6-12 word natural user-facing status summarizing the next action (no internal terms/IDs).",
    )


class _SupervisorVerifyWire(BaseModel):
    """Strict OpenAI json_schema wire model for Supervisor Verify stage."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    feedback: str
    corrective_instruction: str | None


def _merge_worker_results(
    existing: dict[str, ChildLabourerOutput] | None,
    incoming: dict[str, ChildLabourerOutput] | None,
) -> dict[str, ChildLabourerOutput]:
    merged = dict(existing or {})
    if incoming:
        merged.update(incoming)
    return merged


def _dedup_chunks(
    existing: list[RetrievedChunk] | None,
    incoming: list[RetrievedChunk] | None,
) -> list[RetrievedChunk]:
    out = list(existing or [])
    seen = {c.chunk_id for c in out}
    for c in incoming or []:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            out.append(c)
    return out


class AgenticState(TypedDict, total=False):
    """Serializable LangGraph state for the Supervisor + parallel Send() ChildLabourer graph.

    Live runtime objects (`mcp_client`, `scope`, `authorized_tools`, `tool_retriever`)
    live strictly in ``config["configurable"]`` so every node and parallel ``Send()``
    branch checkpoints cleanly into PostgreSQL.
    """

    request: AgenticRequest
    route_start: float
    supervisor_cycle: int
    plan: AgenticPlan
    end_goal: EndGoalContract
    source_manifest: SourceManifest | None
    supervisor_decision: Literal["clarify", "dispatch", "verify", "blocked"]
    dispatched_tasks: list[SubTask]
    worker_results: Annotated[dict[str, ChildLabourerOutput], _merge_worker_results]
    chunks: Annotated[list[RetrievedChunk], _dedup_chunks]
    tool_traces: Annotated[list[ToolCallTrace], operator.add]
    stagnation: StagnationTracker
    stagnation_warning: str | None
    verification_passed: bool
    verification_retries: int
    verification_feedback: str | None
    next_after_observe: Literal["replan", "soft_checkpoint", "blocked"]
    next_after_verify: Literal["passed", "replan", "blocked"]
    terminal_status: Literal["completed", "blocked", "clarification_needed"]
    blocker_reason: str | None
    response: AgenticResponse


class _LabourerSendPayload(TypedDict):
    """Payload passed into each parallel LangGraph ``Send('run_labourer', ...)`` branch."""

    labourer_task: ChildLabourerInput


def _parse_wire_json(raw: str, model_cls: type[BaseModel]) -> Any:
    cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
    if not cleaned:
        raise ValueError(f"Empty JSON content for {model_cls.__name__}.")
    return model_cls.model_validate(json.loads(cleaned))


def _format_worker_results_summary(
    worker_results: dict[str, ChildLabourerOutput],
    *,
    max_chars_each: int = 2000,
    include_internal_ids: bool = True,
) -> str:
    if not worker_results:
        return "(none yet)"
    blocks: list[str] = []
    for res in worker_results.values():
        body = (
            res.output[:max_chars_each]
            if res.output
            else (f"Blocker/Error: {res.blocker_reason}" if res.blocker_reason else "(empty)")
        )
        if include_internal_ids:
            blocks.append(
                f"### {res.title} ({res.task_id}) "
                f"[status={res.status}, verified={res.verification_passed}, cycles={res.cycles_used}]\n"
                f"{body}"
            )
        else:
            blocks.append(f"### {res.title}\n{body}")
    return "\n\n".join(blocks)


class AgenticRouter:
    """Supervisor + Dynamic ``Send()`` Parallel ``ChildLabourer`` LangGraph Router.

    Compiled StateGraph topology (backed by durable Postgres/InMemory checkpointer):
        START -> supervisor_plan
                   ├── "clarify"  -> finalize_clarification -> END
                   ├── "dispatch" -> [Send("run_labourer", task) ...] (parallel, each checkpointed!)
                   │                     └── fan-in -> supervisor_observe
                   │                                     ├── "replan"          -> supervisor_plan
                   │                                     ├── "soft_checkpoint" -> pause_supervisor_checkpoint -> supervisor_plan
                   │                                     └── "blocked"         -> synthesize_final -> END
                   ├── "verify"   -> supervisor_verify
                   │                   ├── "passed"  -> synthesize_final -> END
                   │                   ├── "replan"  -> supervisor_plan
                   │                   └── "blocked" -> synthesize_final -> END
                   └── "blocked"  -> synthesize_final -> END

    Every ``ChildLabourer`` is universal & tool-agnostic (zero hardcoded research/doc/tool
    worker methods), discovers authorized MCP tools dynamically per thought via
    ``AdaptiveToolRetriever``, enforces live RBAC + native LangGraph ``interrupt()`` HIL,
    and is guarded by its own ``StagnationTracker`` alongside the Supervisor's tracker.
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        worker_client: AsyncOpenAI | None = None,
        mcp_server: Any | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        manifest_builder: SourceManifestBuilder | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        labourer: ChildLabourer | None = None,
        model_name: str | None = None,
        worker_model_name: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2000,
        timeout: float = 60.0,
        retry_policy: RetryPolicy | None = ...,  # type: ignore[assignment]
    ) -> None:
        self.client = client if client is not None else get_llm_client()
        self.worker_client = worker_client if worker_client is not None else self.client
        self._mcp_server = mcp_server
        self._tool_retriever = tool_retriever
        self._manifest_builder = manifest_builder or SourceManifestBuilder()
        self.model_name = (
            model_name if model_name is not None else settings.MAIN_LLM_MODEL_NAME
        )
        self.worker_model_name = worker_model_name or self.model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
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

        # ChildLabourer compiled with checkpointer=None so parent Supervisor checkpointer owns all branches
        self._labourer = (
            labourer
            if labourer is not None
            else ChildLabourer(
                client=self.worker_client,
                tool_retriever=self._tool_retriever,
                checkpointer=None,
                model_name=self.worker_model_name,
                temperature=self.temperature,
                max_tokens=1600,
                timeout=self.timeout,
                retry_policy=self._retry_policy,
            )
        )
        self._checkpointer = (
            checkpointer if checkpointer is not None else get_langgraph_checkpointer()
        )
        self.graph = self._build_graph(checkpointer=self._checkpointer)

    def _get_mcp_server(self) -> Any:
        if self._mcp_server is None:
            from modules.mcp_server.server import mcp

            self._mcp_server = mcp
        return self._mcp_server

    def _get_tool_retriever(self) -> AdaptiveToolRetriever:
        if self._tool_retriever is None:
            self._tool_retriever = AdaptiveToolRetriever()
        return self._tool_retriever

    async def _structured_supervisor_call(
        self,
        *,
        system_prompt: str,
        payload: dict[str, Any],
        wire_cls: type[BaseModel],
        fallback_keys_hint: str,
        max_tokens: int = 1600,
        model_name: str | None = None,
    ) -> Any:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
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

    async def _synthesis_stream(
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

    def _build_graph(self, *, checkpointer: BaseCheckpointSaver | None = None) -> Any:
        router = self

        async def supervisor_plan(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            cycle = int(state.get("supervisor_cycle") or 0) + 1
            existing_plan = state.get("plan")
            worker_results = dict(state.get("worker_results") or {})
            stagnation = state.get("stagnation") or StagnationTracker(
                soft_cycle_checkpoint=req.soft_cycle_checkpoint
            )
            stagnation_warning = state.get("stagnation_warning")
            verification_feedback = state.get("verification_feedback")

            configurable = (config or {}).get("configurable") or {}
            authorized_tools = configurable.get("authorized_tools") or []

            plan_start = time.perf_counter()
            existing_manifest = state.get("source_manifest")
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "supervisor_plan",
                        "cycle": cycle,
                        "doc_filenames": extract_manifest_filenames(
                            existing_manifest, req.inline_documents
                        ),
                    },
                )
            )

            resolved_collection: str | None = None
            if req.rag_collection_name:
                resolved_collection = req.rag_collection_name
            elif req.workspace_id is not None:
                resolved_collection = settings.workspace_collection_name(req.workspace_id)
            elif req.user_id is not None:
                resolved_collection = settings.user_collection_name(req.user_id)

            manifest = state.get("source_manifest")
            conv_uuid: UUID | None = None
            if req.thread_id:
                try:
                    conv_uuid = UUID(req.thread_id)
                except (ValueError, TypeError):
                    conv_uuid = None
            if manifest is None and (
                req.user_id is not None or req.workspace_id is not None
            ) and (req.document_ids or conv_uuid is not None):
                try:
                    manifest = await router._manifest_builder.build(
                        user_id=req.user_id,
                        document_ids=req.document_ids,
                        collection_name=resolved_collection,
                        conversation_id=conv_uuid,
                        workspace_id=req.workspace_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Agentic source manifest build skipped (%s: %s).",
                        type(exc).__name__,
                        exc,
                    )
                    manifest = SourceManifest()

            existing_end_goal: EndGoalContract | None = state.get("end_goal")
            payload: dict[str, Any] = {
                "query": req.query,
                "cycle": cycle,
                "available_tool_count": len(authorized_tools),
                "completed_workers": _format_worker_results_summary(worker_results),
                "existing_validation_criteria": (
                    [c.description for c in existing_end_goal.criteria]
                    if existing_end_goal is not None
                    else (existing_plan.validation_criteria if existing_plan else [])
                ),
            }
            if existing_end_goal is not None:
                payload["end_goal"] = existing_end_goal.to_checklist_payload()
            if manifest is not None and not manifest.is_empty():
                payload["available_sources"] = manifest.to_prompt_block()
            if req.custom_instructions:
                payload["custom_instructions"] = req.custom_instructions
            if req.memory_context:
                topic_entries: list[str] = []
                for b in req.memory_context.topic_briefs[:2]:
                    brief_snippet = (b.summary_brief or "")[:400]
                    if brief_snippet:
                        topic_entries.append(f"{b.title}: {brief_snippet}")
                    elif b.uncompacted_turns:
                        recent_q = "; ".join(
                            (t.user_query or "")[:100]
                            for t in b.uncompacted_turns[-3:]
                            if t.user_query
                        )
                        topic_entries.append(f"{b.title} (recent: {recent_q})")
                if topic_entries:
                    payload["topic_briefs"] = topic_entries
                if req.memory_context.recent_turns:
                    payload["recent_turns"] = [
                        f"User: {(t.user_query or '')[:160]} | Assistant: {(t.assistant_answer or '')[:160]}"
                        for t in req.memory_context.recent_turns[-4:]
                    ]
            if stagnation_warning:
                payload["stagnation_alert"] = stagnation_warning
            if verification_feedback:
                payload["verification_feedback"] = verification_feedback

            wire: _SupervisorPlanWire = await router._structured_supervisor_call(
                system_prompt=_SUPERVISOR_PLAN_PROMPT,
                payload=payload,
                wire_cls=_SupervisorPlanWire,
                fallback_keys_hint=(
                    "goal, decision, reasoning, clarification_question, "
                    "next_tasks, validation_criteria, blocker_reason, "
                    "satisfied_criteria_ids, blocked_criteria_ids"
                ),
                max_tokens=900,
                model_name=req.model_name,
            )

            # Lock EndGoalContract on Cycle 1; later cycles only update checklist statuses
            resolved_goal = (
                existing_end_goal.goal
                if existing_end_goal is not None
                else (wire.goal or req.query or "Complete user request").strip()
            )
            if existing_end_goal is None:
                raw_criteria = [
                    c.strip() for c in wire.validation_criteria if c and c.strip()
                ]
                end_goal = EndGoalContract.from_raw_criteria(
                    goal=resolved_goal,
                    raw_criteria=raw_criteria,
                )
            else:
                end_goal = existing_end_goal
            end_goal = end_goal.apply_updates(
                satisfied_ids=wire.satisfied_criteria_ids,
                blocked_ids=wire.blocked_criteria_ids,
            )

            # Build unique, sanitized next tasks for parallel Send() dispatch
            seen_ids = set(worker_results.keys())
            new_tasks: list[SubTask] = []
            for idx, st in enumerate(wire.next_tasks[:4], start=1):
                tid = st.task_id.strip() or f"t{cycle}_{idx}"
                if tid in seen_ids:
                    tid = f"{tid}_c{cycle}"
                seen_ids.add(tid)
                new_tasks.append(
                    SubTask(
                        task_id=tid,
                        title=st.title.strip() or f"Task {tid}",
                        goal=(st.goal or st.title).strip() or st.instruction.strip(),
                        instruction=st.instruction.strip(),
                        acceptance_criteria=[
                            c.strip() for c in st.acceptance_criteria if c and c.strip()
                        ],
                        tool_hints=[h.strip() for h in st.tool_hints if h and h.strip()][:3],
                    )
                )

            all_subtasks = list(existing_plan.subtasks) if existing_plan else []
            all_subtasks.extend(new_tasks)
            criteria = [c.description for c in end_goal.criteria]

            decision = wire.decision
            if decision == "dispatch" and end_goal.is_satisfied() and worker_results:
                decision = "verify"
            if decision == "dispatch" and not new_tasks:
                decision = "verify" if worker_results else "blocked"

            plan = AgenticPlan(
                goal=resolved_goal,
                needs_clarification=(decision == "clarify"),
                clarification_question=(wire.clarification_question or "").strip() or None,
                subtasks=all_subtasks[:12],
                validation_criteria=criteria,
            )

            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "supervisor_plan",
                        "cycle": cycle,
                        "decision": decision,
                        "goal": plan.goal,
                        "dispatched_count": len(new_tasks),
                        "task_titles": [t.title for t in new_tasks[:3]],
                        "user_facing_intent": wire.user_facing_intent,
                        "reasoning": wire.reasoning[:400],
                        "latency_ms": (time.perf_counter() - plan_start) * 1000,
                    },
                )
            )

            return {
                "supervisor_cycle": cycle,
                "plan": plan,
                "end_goal": end_goal,
                "source_manifest": manifest,
                "supervisor_decision": decision,
                "dispatched_tasks": new_tasks,
                "stagnation": stagnation,
                "blocker_reason": (wire.blocker_reason or "").strip() or None,
                "terminal_status": (
                    "blocked"
                    if decision == "blocked"
                    else ("clarification_needed" if decision == "clarify" else "completed")
                ),
            }

        def route_after_supervisor_plan(
            state: AgenticState,
        ) -> Literal["finalize_clarification", "supervisor_verify", "synthesize_final"] | list[Send]:
            decision = state.get("supervisor_decision", "verify")
            if decision == "clarify":
                return "finalize_clarification"
            if decision == "blocked":
                return "synthesize_final"
            if decision == "verify":
                return "supervisor_verify"

            req = state["request"]
            tasks = list(state.get("dispatched_tasks") or [])
            if not tasks:
                return "supervisor_verify"

            prior_summary = _format_worker_results_summary(
                dict(state.get("worker_results") or {})
            )
            manifest_obj = state.get("source_manifest")
            manifest_block = (
                manifest_obj.to_prompt_block()
                if manifest_obj is not None and not manifest_obj.is_empty()
                else ""
            )
            prior_parts = [
                p
                for p in (
                    manifest_block,
                    None if prior_summary == "(none yet)" else prior_summary,
                )
                if p
            ]
            combined_prior = "\n\n".join(prior_parts) or None
            chunks = list(state.get("chunks") or req.chunks)

            sends: list[Send] = []
            for task in tasks:
                labourer_input = ChildLabourerInput(
                    task_id=task.task_id,
                    title=task.title,
                    goal=task.goal or task.title,
                    instruction=task.instruction,
                    acceptance_criteria=list(task.acceptance_criteria),
                    tool_hints=list(task.tool_hints),
                    prior_context=combined_prior,
                    route=PipelineRoute.AGENTIC,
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
                    enable_hil=True,
                    approval_required_tools=set(req.approval_required_tools),
                    per_step_timeout_sec=req.per_step_timeout_sec,
                    soft_cycle_checkpoint=req.soft_cycle_checkpoint,
                    raise_on_connection_error=req.raise_on_connection_error,
                )
                sends.append(Send("run_labourer", {"labourer_task": labourer_input}))
            return sends

        async def run_labourer(
            payload: _LabourerSendPayload,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            """Parallel branch node running one universal ChildLabourer subgraph."""
            task_input = payload["labourer_task"]
            out_state = await router._labourer.graph.ainvoke(
                {"task": task_input},
                config=config,
            )
            worker_out: ChildLabourerOutput = out_state["result"]
            return {
                "worker_results": {worker_out.task_id: worker_out},
                "chunks": list(worker_out.chunks),
                "tool_traces": list(worker_out.tool_calls),
            }

        def supervisor_observe(state: AgenticState) -> dict[str, Any]:
            """Supervisor observes fanned-in ChildLabourer outcomes & guards against repetition."""
            writer = get_stream_writer()
            req = state["request"]
            cycle = int(state.get("supervisor_cycle") or 1)
            dispatched = list(state.get("dispatched_tasks") or [])
            worker_results = dict(state.get("worker_results") or {})
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=req.soft_cycle_checkpoint)
            )

            wave_outputs = [
                worker_results[t.task_id]
                for t in dispatched
                if t.task_id in worker_results
            ]
            wave_succeeded = all(r.status == "succeeded" for r in wave_outputs) if wave_outputs else False
            wave_errors = "; ".join(
                f"{r.task_id}:{r.blocker_reason}"
                for r in wave_outputs
                if r.status != "succeeded" and r.blocker_reason
            ) or None
            wave_args = [
                {"title": t.title, "instruction": t.instruction}
                for t in dispatched
            ]
            wave_digest = [
                (r.task_id, r.status, r.output[:200], r.blocker_reason)
                for r in wave_outputs
            ]

            verdict = tracker.record_and_evaluate(
                actor_id="supervisor",
                action_type="dispatch_worker",
                target_name=",".join(t.title[:40] for t in dispatched) or "dispatch",
                arguments=wave_args,
                success=wave_succeeded,
                error=wave_errors,
                output=wave_digest,
            )

            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "supervisor_observe",
                        "cycle": cycle,
                        "completed_in_wave": len(wave_outputs),
                        "stagnation_status": verdict.status.value,
                    },
                )
            )

            if verdict.status == StagnationStatus.BLOCKED_STAGNANT:
                return {
                    "stagnation": tracker,
                    "stagnation_warning": None,
                    "terminal_status": "blocked",
                    "blocker_reason": verdict.blocker_reason,
                    "next_after_observe": "blocked",
                }

            if verdict.status == StagnationStatus.SOFT_CHECKPOINT:
                return {
                    "stagnation": tracker,
                    "stagnation_warning": verdict.warning_prompt,
                    "next_after_observe": "soft_checkpoint",
                }

            return {
                "stagnation": tracker,
                "stagnation_warning": verdict.warning_prompt,
                "next_after_observe": "replan",
            }

        def route_after_supervisor_observe(
            state: AgenticState,
        ) -> Literal["supervisor_plan", "pause_supervisor_checkpoint", "synthesize_final"]:
            nxt = state.get("next_after_observe", "replan")
            if nxt == "blocked":
                return "synthesize_final"
            if nxt == "soft_checkpoint":
                return "pause_supervisor_checkpoint"
            return "supervisor_plan"

        def pause_supervisor_checkpoint(state: AgenticState) -> dict[str, Any]:
            req = state["request"]
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=req.soft_cycle_checkpoint)
            )
            payload = {
                "type": "soft_checkpoint",
                "actor_id": "supervisor",
                "cycle": int(state.get("supervisor_cycle") or 0),
                "message": (
                    state.get("stagnation_warning")
                    or "Supervisor reached soft checkpoint; confirm to continue."
                ),
            }
            resume_val = interrupt(payload)
            tracker.acknowledge_checkpoint_resume("supervisor")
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

        async def supervisor_verify(state: AgenticState) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            plan = state["plan"]
            worker_results = dict(state.get("worker_results") or {})
            retries = int(state.get("verification_retries") or 0)
            tracker = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker(soft_cycle_checkpoint=req.soft_cycle_checkpoint)
            )

            val_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={"step": "supervisor_verify", "attempt": retries + 1},
                )
            )

            end_goal = state.get("end_goal")
            payload: dict[str, Any] = {
                "goal": plan.goal,
                "validation_criteria": (
                    [c.description for c in end_goal.criteria]
                    if end_goal is not None
                    else plan.validation_criteria
                ),
                "completed_workers": _format_worker_results_summary(worker_results),
            }
            if end_goal is not None:
                payload["end_goal"] = end_goal.to_checklist_payload()
            wire: _SupervisorVerifyWire = await router._structured_supervisor_call(
                system_prompt=_SUPERVISOR_VERIFY_PROMPT,
                payload=payload,
                wire_cls=_SupervisorVerifyWire,
                fallback_keys_hint="passed, feedback, corrective_instruction",
                max_tokens=1024,
                model_name=req.model_name,
            )

            writer(
                RouterStreamEvent(
                    event="step_completed",
                    route=PipelineRoute.AGENTIC,
                    data={
                        "step": "supervisor_verify",
                        "attempt": retries + 1,
                        "passed": wire.passed,
                        "feedback": wire.feedback[:300],
                        "latency_ms": (time.perf_counter() - val_start) * 1000,
                    },
                )
            )

            if wire.passed:
                return {
                    "verification_passed": True,
                    "verification_feedback": wire.feedback,
                    "terminal_status": "completed",
                    "next_after_verify": "passed",
                }

            evidence_digest = canonical_hash(
                [
                    (r.task_id, r.status, r.output[:200], r.blocker_reason)
                    for r in worker_results.values()
                ]
            )
            verdict = tracker.record_and_evaluate(
                actor_id="supervisor",
                action_type="verify_retry",
                target_name="supervisor_verify",
                arguments={"feedback": wire.feedback[:200]},
                success=False,
                output=evidence_digest,
            )
            if verdict.status == StagnationStatus.BLOCKED_STAGNANT:
                has_succeeded_output = any(
                    r.status == "succeeded" and (r.output or "").strip()
                    for r in worker_results.values()
                )
                if verdict.reason == "verify_retry_limit_reached" and has_succeeded_output:
                    return {
                        "stagnation": tracker,
                        "verification_passed": True,
                        "verification_retries": retries + 1,
                        "verification_feedback": wire.feedback,
                        "terminal_status": "completed",
                        "next_after_verify": "passed",
                    }
                return {
                    "stagnation": tracker,
                    "verification_passed": False,
                    "verification_retries": retries + 1,
                    "verification_feedback": wire.feedback,
                    "terminal_status": "blocked",
                    "blocker_reason": verdict.blocker_reason,
                    "next_after_verify": "blocked",
                }

            correction = (wire.corrective_instruction or wire.feedback).strip()
            return {
                "stagnation": tracker,
                "verification_passed": False,
                "verification_retries": retries + 1,
                "verification_feedback": correction,
                "stagnation_warning": verdict.warning_prompt,
                "next_after_verify": "replan",
            }

        def route_after_supervisor_verify(
            state: AgenticState,
        ) -> Literal["supervisor_plan", "synthesize_final"]:
            if state.get("next_after_verify") == "replan":
                return "supervisor_plan"
            return "synthesize_final"

        def finalize_clarification(state: AgenticState) -> dict[str, Any]:
            writer = get_stream_writer()
            plan = state["plan"]
            route_start = float(state.get("route_start") or time.perf_counter())
            question = (
                (plan.clarification_question or "").strip()
                or "Could you clarify the missing details before I proceed?"
            )
            writer(
                RouterStreamEvent(
                    event="token",
                    route=PipelineRoute.AGENTIC,
                    data={"delta": question},
                )
            )
            response = AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="clarification_needed",
                model_answer=question,
                plan=plan,
                model_name=router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.AGENTIC,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        async def synthesize_final(
            state: AgenticState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            plan = state.get("plan")
            worker_results = dict(state.get("worker_results") or {})
            chunks = list(state.get("chunks") or [])
            tool_traces = list(state.get("tool_traces") or [])
            route_start = float(state.get("route_start") or time.perf_counter())
            terminal_status = state.get("terminal_status", "completed")
            blocker_reason = state.get("blocker_reason")

            manifest_obj = state.get("source_manifest")
            manifest_block = (
                manifest_obj.to_prompt_block(include_internal_ids=False)
                if manifest_obj is not None and not manifest_obj.is_empty()
                else ""
            )

            results_block = _format_worker_results_summary(
                worker_results,
                include_internal_ids=False,
            )
            user_content = (
                f"Goal: {plan.goal if plan else req.query}\n\n"
                f"Findings:\n{results_block}"
            )
            if blocker_reason:
                user_content += (
                    "\n\nInternal Blocker Context (paraphrase naturally for the user—NEVER quote "
                    f"internal IDs, actor names, or raw tool names):\n{blocker_reason}"
                )

            retrieved_images = await resolve_retrieved_chunk_images(
                chunks,
                existing_images=req.inline_images,
            )
            combined_images = [*req.inline_images, *retrieved_images]
            kv_messages = SingleStepRouter.build_kv_messages(
                base_directive=_SYNTHESIS_SYSTEM_PROMPT,
                user_query_text=user_content,
                memory_context=req.memory_context,
                custom_instructions=req.custom_instructions,
                manifest_block=manifest_block,
                chunks=chunks,
                inline_documents=req.inline_documents,
                inline_images=req.inline_images,
                retrieved_images=retrieved_images,
                include_internal_ids=False,
                include_zero_chunk_addendum=False,
            )

            answer_parts: list[str] = []
            thought_sanitizer = StreamingThoughtSanitizer()
            synth_start = time.perf_counter()
            writer(
                RouterStreamEvent(
                    event="step_started",
                    route=PipelineRoute.AGENTIC,
                    data={"step": "synthesize"},
                )
            )
            try:
                cache_key = build_prompt_cache_key(
                    "agentic",
                    getattr(req, "user_id", None),
                    getattr(req, "conversation_id", None),
                )
                stream = await router._synthesis_stream(
                    messages=kv_messages,
                    has_images=bool(combined_images),
                    model_name=req.model_name,
                    prompt_cache_key=cache_key,
                )
                async for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        log_prompt_cache_usage(
                            route="agentic",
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
                                    route=PipelineRoute.AGENTIC,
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
                                    route=PipelineRoute.AGENTIC,
                                    data={"delta": tail_thought},
                                )
                            )
                        answer_parts.append(content_delta)
                        writer(
                            RouterStreamEvent(
                                event="token",
                                route=PipelineRoute.AGENTIC,
                                data={"delta": content_delta},
                            )
                        )
                tail_thought = thought_sanitizer.flush()
                if tail_thought:
                    writer(
                        RouterStreamEvent(
                            event="thought_delta",
                            route=PipelineRoute.AGENTIC,
                            data={"delta": tail_thought},
                        )
                    )
            except Exception as exc:
                logger.error(
                    "Agentic final synthesis failed (%s: %s).",
                    type(exc).__name__,
                    exc,
                )
                writer(
                    RouterStreamEvent(
                        event="error",
                        route=PipelineRoute.AGENTIC,
                        data={"message": f"Synthesis error: {type(exc).__name__}"},
                    )
                )
            finally:
                writer(
                    RouterStreamEvent(
                        event="step_completed",
                        route=PipelineRoute.AGENTIC,
                        data={
                            "step": "synthesize",
                            "latency_ms": (time.perf_counter() - synth_start) * 1000,
                        },
                    )
                )

            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            citations = _merge_web_citations(_chunks_to_citations(chunks), scope)
            if citations:
                writer(
                    RouterStreamEvent(
                        event="citations",
                        route=PipelineRoute.AGENTIC,
                        data={
                            "citations": [c.model_dump(mode="json") for c in citations]
                        },
                    )
                )

            final_answer = "".join(answer_parts).strip()
            if not final_answer:
                final_answer = (
                    (results_block[:1500] if worker_results else None)
                    or "I couldn't complete this request with the available information. Please try rephrasing or providing more details."
                )
                writer(
                    RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.AGENTIC,
                        data={"delta": final_answer},
                    )
                )

            task_results = [
                SubTaskResult(
                    task_id=r.task_id,
                    title=r.title,
                    status=r.status,
                    output=r.output,
                    cycles_used=r.cycles_used,
                    verification_passed=r.verification_passed,
                    tool_calls=r.tool_calls,
                    error=r.blocker_reason,
                )
                for r in worker_results.values()
            ]
            response = AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="blocked" if terminal_status == "blocked" else "completed",
                model_answer=final_answer,
                plan=plan,
                task_results=task_results,
                pending_hil=None,
                blocker_reason=blocker_reason,
                citations=citations,
                tool_calls=tool_traces,
                validation_passed=bool(state.get("verification_passed", terminal_status == "completed")),
                validation_retries=int(state.get("verification_retries") or 0),
                model_name=req.model_name or router.model_name,
                latency_ms=(time.perf_counter() - route_start) * 1000,
            )
            writer(
                RouterStreamEvent(
                    event="done",
                    route=PipelineRoute.AGENTIC,
                    data=response.model_dump(mode="json"),
                )
            )
            return {"response": response}

        graph = StateGraph(AgenticState)
        graph.add_node("supervisor_plan", supervisor_plan, retry_policy=router._retry_policy)
        graph.add_node("finalize_clarification", finalize_clarification)
        graph.add_node("run_labourer", run_labourer)
        graph.add_node("supervisor_observe", supervisor_observe)
        graph.add_node("pause_supervisor_checkpoint", pause_supervisor_checkpoint)
        graph.add_node("supervisor_verify", supervisor_verify, retry_policy=router._retry_policy)
        graph.add_node("synthesize_final", synthesize_final, retry_policy=router._retry_policy)

        graph.add_edge(START, "supervisor_plan")
        graph.add_conditional_edges(
            "supervisor_plan",
            route_after_supervisor_plan,
            [
                "finalize_clarification",
                "run_labourer",
                "supervisor_verify",
                "synthesize_final",
            ],
        )
        graph.add_edge("finalize_clarification", END)
        graph.add_edge("run_labourer", "supervisor_observe")
        graph.add_conditional_edges(
            "supervisor_observe",
            route_after_supervisor_observe,
            {
                "supervisor_plan": "supervisor_plan",
                "pause_supervisor_checkpoint": "pause_supervisor_checkpoint",
                "synthesize_final": "synthesize_final",
            },
        )
        graph.add_edge("pause_supervisor_checkpoint", "supervisor_plan")
        graph.add_conditional_edges(
            "supervisor_verify",
            route_after_supervisor_verify,
            {
                "supervisor_plan": "supervisor_plan",
                "synthesize_final": "synthesize_final",
            },
        )
        graph.add_edge("synthesize_final", END)

        return graph.compile(checkpointer=checkpointer)

    async def stream(
        self,
        request: AgenticRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Run or resume the compiled Supervisor + Send() ChildLabourer LangGraph."""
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

        # Resolve durable thread_id (prefer explicit graph_thread_id or persisted checkpoint metadata)
        graph_thread_id = request.graph_thread_id
        if not graph_thread_id and isinstance(request.checkpoint_state, dict):
            raw_tid = request.checkpoint_state.get("langgraph_thread_id")
            if isinstance(raw_tid, str) and raw_tid.strip():
                graph_thread_id = raw_tid.strip()
        if not graph_thread_id:
            graph_thread_id = f"ag-{uuid4()}"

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
                    route_tag=_AGENTIC_TAG,
                    allowed_tool_names=request.allowed_tool_names,
                    approval_required_tools=request.approval_required_tools,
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

                # Determine graph input: Command(resume=...) | None (error resume) | initial state
                # Never persist decrypted server_credentials inside LangGraph checkpoints
                clean_request = (
                    request.model_copy(update={"server_credentials": {}})
                    if request.server_credentials
                    else request
                )
                resume_payload = request.resume_command
                if resume_payload is None and request.hil_decision is not None:
                    resume_payload = request.hil_decision.model_dump(mode="json")

                graph_input: Any
                if resume_payload is not None:
                    graph_input = Command(resume=resume_payload)
                elif request.resume_from_checkpoint:
                    graph_input = None
                else:
                    graph_input = {
                        "request": clean_request,
                        "route_start": route_start,
                        "chunks": list(request.chunks),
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

                # If graph paused cleanly via native LangGraph interrupt(), emit structured done
                if not saw_done:
                    snapshot = await self.graph.aget_state(cfg, subgraphs=True)
                    int_payload = _extract_interrupt_payload(snapshot)
                    if int_payload is not None:
                        int_payload_with_thread = {
                            **int_payload,
                            "langgraph_thread_id": graph_thread_id,
                        }
                        is_hil = int_payload.get("type") == "hil_approval"
                        if is_hil:
                            tool_name = int_payload.get("tool_name") or ""
                            friendly_tool = humanize_tool_name(tool_name)
                            summary = int_payload.get("action_summary") or friendly_tool
                            prompt = (
                                f"Approval required before running {friendly_tool}: "
                                f"{summary}. Please approve or reject to continue."
                            )
                            status_val: Literal["waiting_hil", "paused_checkpoint"] = "waiting_hil"
                        else:
                            prompt = (
                                "I've paused here so you can review progress before continuing."
                            )
                            status_val = "paused_checkpoint"

                        yield RouterStreamEvent(
                            event="token",
                            route=PipelineRoute.AGENTIC,
                            data={"delta": prompt},
                        )
                        paused_resp = AgenticResponse(
                            route=PipelineRoute.AGENTIC,
                            status=status_val,
                            model_answer=prompt,
                            plan=snapshot.values.get("plan") if snapshot else None,
                            pending_hil=int_payload_with_thread,
                            model_name=self.model_name,
                            latency_ms=(time.perf_counter() - route_start) * 1000,
                        )
                        yield RouterStreamEvent(
                            event="done",
                            route=PipelineRoute.AGENTIC,
                            data=paused_resp.model_dump(mode="json"),
                        )

    async def run(self, request: AgenticRequest) -> AgenticResponse:
        """Non-streaming convenience wrapper consuming `stream(request)` into `AgenticResponse`."""
        done_payload: dict[str, Any] | None = None
        async for event in self.stream(request):
            if event.event == "done":
                done_payload = event.data

        if done_payload is None:
            return AgenticResponse(
                route=PipelineRoute.AGENTIC,
                status="completed",
                model_answer="I couldn't complete this request with the available information. Please try again.",
                model_name=self.model_name,
                latency_ms=0.0,
            )
        return AgenticResponse.model_validate(done_payload)


__all__ = ["AgenticState", "AgenticRouter"]
