from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from loguru import logger

from core.runtime_config import get_runtime_config
from modules.model_memory.shared.protocols import (
    RawTurnInsert,
    TopicMemoryRepositoryProtocol,
)
from modules.model_memory.shared.read_graph import _topic_orm_to_brief
from modules.model_memory.shared.schema import (
    DriftHint,
    DriftHintDecision,
    MemoryTurnSummary,
    MemoryWriteRequest,
    MemoryWriteResult,
    OutboxOp,
    SummarizerInput,
    TopicAction,
    TopicBrief,
    TopicCandidate,
    TopicRouterInput,
    TopicRouterOutput,
    TurnActionTrace,
    TurnToSummarize,
    TurnToolAction,
)
from modules.model_memory.shared.summarizer import MemorySummarizerEngine
from modules.model_memory.shared.topic_drift import (
    TopicDriftEngine,
    is_trivial_social_turn,
)
from modules.model_memory.shared.vector_store import TopicMemoryVectorStore
from utils.maintain_cache_key import MaintainCacheKeyUtils
from utils.tokenizer import count_tokens


class MemoryWriteState(TypedDict, total=False):
    """Typed state flowing through the compiled Topic Bucket v2 Memory Write LangGraph."""

    request: MemoryWriteRequest
    route_decision: Literal["already_recorded", "route_turn"]
    turn_text: str
    turn_tokens: int
    action_trace_dict: dict[str, Any]
    action_note: str | None
    previous_turn_preview: str | None
    candidate_topics: list[TopicCandidate]
    drift_hint: DriftHint
    routing_output: TopicRouterOutput
    topic_routed_via_llm: bool
    dedup_converted_to_upsert: bool
    persisted_turn_id: UUID
    persisted_topic: TopicBrief
    uncompacted_turns: list[MemoryTurnSummary]
    needs_compaction: bool
    compacted_turn_ids: list[UUID]
    cold_archived_topic_ids: list[UUID]
    result: MemoryWriteResult


def _resolve_repository(
    config: RunnableConfig | None,
    default_repo: TopicMemoryRepositoryProtocol | None,
) -> TopicMemoryRepositoryProtocol:
    configurable = (config or {}).get("configurable") or {}
    repo = configurable.get("repository") or default_repo
    if repo is None:
        raise ValueError(
            "Memory repository must be provided via build_memory_write_graph(...) "
            "or config={'configurable': {'repository': ...}}."
        )
    return repo


def _resolve_action_trace(req: MemoryWriteRequest) -> tuple[dict[str, Any], str | None]:
    trace = req.action_trace
    if trace is None and (req.route_used or req.tool_summary):
        tools: list[TurnToolAction] = []
        if req.tool_summary and req.tool_summary.strip():
            tools.append(
                TurnToolAction(
                    tool="workspace_action",
                    note=req.tool_summary.strip()[:240],
                    ok=True,
                )
            )
        trace = TurnActionTrace(route=req.route_used, tools=tools)
    elif trace is not None and req.route_used and not trace.route:
        trace = trace.model_copy(update={"route": req.route_used})

    if trace is None:
        return {}, None
    note = trace.to_compact_note().strip() or None
    return trace.model_dump(mode="json"), note


def _format_turn_text(
    user_query: str,
    assistant_answer: str,
    action_note: str | None,
    *,
    speaker_type: Literal["paired", "human", "assistant"] = "paired",
    sender_name: str | None = None,
) -> str:
    parts: list[str] = []
    if speaker_type == "human":
        label = sender_name or "Member"
        parts.append(f"{label}: {user_query}")
    elif speaker_type == "assistant":
        parts.append(f"Assistant: {assistant_answer}")
    else:
        parts.append(f"User: {user_query}")
        parts.append(f"Assistant: {assistant_answer}")
    if action_note:
        parts.append(f"Actions: {action_note}")
    return "\n".join(parts)


def _build_uncompacted_preview(turns: list[MemoryTurnSummary], *, max_chars: int = 1600) -> str:
    """Compact excerpt of a topic's uncompacted raw turns for Turn-1 Qdrant topic searchability."""
    if not turns:
        return ""
    lines: list[str] = []
    for t in turns[-6:]:
        if t.speaker_type == "human":
            speaker = t.sender_name or "Member"
            q = " ".join((t.user_query or "").split())[:220]
            lines.append(f"Turn #{t.turn_index} ({speaker}): {q}")
        elif t.speaker_type == "assistant":
            a = " ".join((t.assistant_answer or "").split())[:240]
            lines.append(f"Turn #{t.turn_index} (Assistant): {a}")
        else:
            q = " ".join((t.user_query or "").split())[:180]
            a = " ".join((t.assistant_answer or "").split())[:200]
            lines.append(f"Turn #{t.turn_index}: {q} -> {a}")
    return "\n".join(lines)[:max_chars]


def _derive_initial_title(query: str) -> str:
    words = (query or "").strip().split()
    title = " ".join(words[:7]).strip(" ?!.,;:")
    return title[:80] if title else "General Discussion"


def build_memory_write_graph(
    *,
    repository: TopicMemoryRepositoryProtocol | None = None,
    vector_store: TopicMemoryVectorStore | None = None,
    drift_engine: TopicDriftEngine | None = None,
    summarizer: MemorySummarizerEngine | None = None,
    cache_utils: MaintainCacheKeyUtils | None = None,
    cache_scope_prefix: str = "memory",
):
    """Build and compile the shared Topic Bucket v2 Memory Write LangGraph ``StateGraph``.

    Supports both:
    - Personal Chat paired turns (`speaker_type="paired"`, `tenant_id=user_id`)
    - Workspace Chat atomic per-message turns (`speaker_type="human" | "assistant"`, `tenant_id=workspace_id`)
    """
    eff_vector_store = vector_store or TopicMemoryVectorStore()
    eff_drift = drift_engine or TopicDriftEngine()
    eff_summarizer = summarizer or MemorySummarizerEngine()
    eff_cache = cache_utils or MaintainCacheKeyUtils()

    def _cache_kwargs(req: MemoryWriteRequest) -> dict[str, Any]:
        prefix = cache_scope_prefix
        if prefix == "memory":
            prefix = req.resolved_scope.cache_prefix
        return {"scope_prefix": prefix} if prefix != "memory" else {}

    async def _turn_already_exists(
        repo: TopicMemoryRepositoryProtocol,
        req: MemoryWriteRequest,
    ) -> bool:
        anchor_id = req.anchor_message_id
        msg_fn = getattr(repo, "turn_exists_for_message", None)
        if callable(msg_fn):
            return bool(await msg_fn(conversation_id=req.conversation_id, message_id=anchor_id))
        legacy_fn = getattr(repo, "turn_exists_for_assistant_message", None)
        if callable(legacy_fn) and req.assistant_message_id is not None:
            return bool(
                await legacy_fn(
                    conversation_id=req.conversation_id,
                    assistant_message_id=req.assistant_message_id,
                )
            )
        return False

    async def check_idempotency_and_prepare(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        tenant_id = req.resolved_tenant_id
        repo = _resolve_repository(config, repository)

        if await _turn_already_exists(repo, req):
            return {
                "route_decision": "already_recorded",
                "result": MemoryWriteResult(
                    skipped=True,
                    compaction_triggered=False,
                    skip_reason="assistant_message_already_recorded",
                ),
            }

        action_trace_dict, action_note = _resolve_action_trace(req)
        turn_text = _format_turn_text(
            req.user_query,
            req.assistant_answer,
            action_note,
            speaker_type=req.speaker_type,
            sender_name=req.sender_name,
        )
        turn_tokens = max(1, count_tokens(turn_text))

        prior_turns = await repo.get_recent_active_turns(
            owner_user_id=tenant_id,
            conversation_id=req.conversation_id,
            limit=1,
        )
        previous_preview: str | None = None
        if prior_turns:
            prev = prior_turns[-1]
            if prev.speaker_type == "human":
                speaker = prev.sender_name or "Member"
                pq = " ".join((prev.user_query or "").split())[:260]
                previous_preview = f"Turn #{prev.turn_index} | {speaker}: {pq}"
            elif prev.speaker_type == "assistant":
                pa = " ".join((prev.assistant_answer or "").split())[:320]
                previous_preview = f"Turn #{prev.turn_index} | Assistant: {pa}"
            else:
                pq = " ".join((prev.user_query or "").split())[:220]
                pa = " ".join((prev.assistant_answer or "").split())[:320]
                previous_preview = f"Turn #{prev.turn_index} | User: {pq} | Assistant: {pa}"

        return {
            "route_decision": "route_turn",
            "turn_text": turn_text,
            "turn_tokens": turn_tokens,
            "action_trace_dict": action_trace_dict,
            "action_note": action_note,
            "previous_turn_preview": previous_preview,
        }

    def route_after_check(
        state: MemoryWriteState,
    ) -> Literal["already_recorded", "route_turn"]:
        return state["route_decision"]

    async def route_turn_to_topic(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        tenant_id = req.resolved_tenant_id
        repo = _resolve_repository(config, repository)
        turn_text = state["turn_text"]
        primary_text = req.user_query or req.assistant_answer

        focus_orm = await repo.get_focus_topic(
            owner_user_id=tenant_id,
            conversation_id=req.conversation_id,
        )

        # First turn in stream -> create initial Topic Bucket immediately (0 LLM calls)
        if focus_orm is None:
            return {
                "candidate_topics": [],
                "routing_output": TopicRouterOutput(
                    topic_action=TopicAction.CREATE_NEW,
                    target_topic_id=None,
                    topic_title=_derive_initial_title(primary_text),
                    reason="Initial topic bucket for conversation.",
                ),
                "topic_routed_via_llm": False,
                "dedup_converted_to_upsert": False,
            }

        # Trivial greetings / small-talk check-ins attach to focus topic to prevent fragmentation
        if (
            req.speaker_type in ("paired", "human")
            and is_trivial_social_turn(req.user_query)
            and not state.get("action_note")
        ):
            focus_candidate = TopicCandidate(
                topic_id=focus_orm.id,
                title=focus_orm.title,
                summary_brief=focus_orm.summary_brief or "",
                is_current_focus=focus_orm.is_current_focus,
                similarity_score=1.0,
                turn_count=focus_orm.turn_count,
                version=focus_orm.version,
            )
            return {
                "candidate_topics": [focus_candidate],
                "routing_output": TopicRouterOutput(
                    topic_action=TopicAction.UPSERT_ACTIVE,
                    target_topic_id=focus_orm.id,
                    topic_title=focus_orm.title,
                    reason="Trivial greeting/social turn attached to active focus topic to prevent topic fragmentation.",
                ),
                "topic_routed_via_llm": False,
                "dedup_converted_to_upsert": False,
            }

        # Cosine search existing Topic Buckets in Qdrant
        try:
            qdrant_hits = await eff_vector_store.search_topic_candidates(
                user_id=tenant_id,
                conversation_id=req.conversation_id,
                text=turn_text,
                limit=4,
            )
        except Exception as exc:
            logger.warning(
                "Qdrant cosine topic search failed for stream={} ({}: {}); "
                "using focus topic candidate only.",
                req.conversation_id,
                type(exc).__name__,
                exc,
            )
            qdrant_hits = []

        sim_by_id: dict[UUID, float] = {tid: score for tid, score in qdrant_hits}
        ordered_ids: list[UUID] = [focus_orm.id]
        for tid, _ in qdrant_hits:
            if tid not in ordered_ids and len(ordered_ids) < 4:
                ordered_ids.append(tid)

        hydrated_rows = await repo.get_topics_by_ids(
            owner_user_id=tenant_id,
            conversation_id=req.conversation_id,
            topic_ids=ordered_ids,
        )

        candidates: list[TopicCandidate] = []
        for row in hydrated_rows:
            preview = ""
            if not (row.summary_brief or "").strip():
                raw_turns = await repo.get_uncompacted_turns_for_topic(
                    owner_user_id=tenant_id,
                    conversation_id=req.conversation_id,
                    topic_id=row.id,
                    max_turns=4,
                )
                preview = _build_uncompacted_preview(raw_turns, max_chars=500)
            candidates.append(
                TopicCandidate(
                    topic_id=row.id,
                    title=row.title,
                    summary_brief=row.summary_brief or "",
                    uncompacted_preview=preview,
                    is_current_focus=row.is_current_focus,
                    similarity_score=sim_by_id.get(row.id, 0.0),
                    turn_count=row.turn_count,
                    version=row.version,
                )
            )

        drift_hint = eff_drift.evaluate_drift(candidates)

        # Fast path: high-confidence hysteresis match (0 LLM calls!)
        if (
            drift_hint.decision == DriftHintDecision.UPSERT_ACTIVE
            and drift_hint.recommended_topic_id is not None
        ):
            target = next(c for c in candidates if c.topic_id == drift_hint.recommended_topic_id)
            return {
                "candidate_topics": candidates,
                "drift_hint": drift_hint,
                "routing_output": TopicRouterOutput(
                    topic_action=TopicAction.UPSERT_ACTIVE,
                    target_topic_id=target.topic_id,
                    topic_title=target.title,
                    reason=drift_hint.reason,
                ),
                "topic_routed_via_llm": False,
                "dedup_converted_to_upsert": False,
            }

        if (
            drift_hint.decision == DriftHintDecision.UPSERT_EXISTING
            and drift_hint.recommended_topic_id is not None
        ):
            target = next(c for c in candidates if c.topic_id == drift_hint.recommended_topic_id)
            return {
                "candidate_topics": candidates,
                "drift_hint": drift_hint,
                "routing_output": TopicRouterOutput(
                    topic_action=TopicAction.UPSERT_EXISTING,
                    target_topic_id=target.topic_id,
                    topic_title=target.title,
                    reason=drift_hint.reason,
                ),
                "topic_routed_via_llm": False,
                "dedup_converted_to_upsert": False,
            }

        # Option B: Ambiguous similarity / short confirmation -> async background Topic Router LLM
        router_output = await eff_summarizer.route_turn(
            TopicRouterInput(
                turn_index=req.turn_index,
                user_query=req.user_query,
                assistant_answer=req.assistant_answer,
                speaker_type=req.speaker_type,
                sender_name=req.sender_name,
                action_note=state.get("action_note"),
                previous_turn_preview=state.get("previous_turn_preview"),
                candidate_topics=candidates,
                drift_hint=drift_hint,
            )
        )

        # Semantic dedup BEFORE bucket creation
        dedup_converted = False
        if router_output.topic_action == TopicAction.CREATE_NEW:
            proposal_text = f"{router_output.topic_title}\n{primary_text[:300]}".strip()
            try:
                dedup_hits = await eff_vector_store.search_topic_candidates(
                    user_id=tenant_id,
                    conversation_id=req.conversation_id,
                    text=proposal_text,
                    limit=1,
                )
            except Exception:
                dedup_hits = []

            if dedup_hits:
                nearest_id, nearest_score = dedup_hits[0]
                nearest_rows = await repo.get_topics_by_ids(
                    owner_user_id=tenant_id,
                    conversation_id=req.conversation_id,
                    topic_ids=[nearest_id],
                )
                if nearest_rows:
                    nr = nearest_rows[0]
                    nearest_cand = TopicCandidate(
                        topic_id=nr.id,
                        title=nr.title,
                        summary_brief=nr.summary_brief or "",
                        is_current_focus=nr.is_current_focus,
                        similarity_score=nearest_score,
                        turn_count=nr.turn_count,
                        version=nr.version,
                    )
                    router_output, dedup_converted = eff_drift.resolve_dedup_routing(
                        router_output, nearest_cand
                    )
                    if dedup_converted and all(c.topic_id != nr.id for c in candidates):
                        candidates.append(nearest_cand)

        return {
            "candidate_topics": candidates,
            "drift_hint": drift_hint,
            "routing_output": router_output,
            "topic_routed_via_llm": True,
            "dedup_converted_to_upsert": dedup_converted,
        }

    async def persist_turn_and_check_compaction(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        tenant_id = req.resolved_tenant_id
        repo = _resolve_repository(config, repository)
        routing = state["routing_output"]
        turn_tokens = int(state["turn_tokens"])
        candidates = state.get("candidate_topics") or []

        expected_version: int | None = None
        if routing.target_topic_id is not None:
            for cand in candidates:
                if cand.topic_id == routing.target_topic_id:
                    expected_version = cand.version
                    break

        try:
            if routing.topic_action == TopicAction.CREATE_NEW or routing.target_topic_id is None:
                topic_orm = await repo.create_topic_bucket(
                    owner_user_id=tenant_id,
                    conversation_id=req.conversation_id,
                    title=routing.topic_title,
                    summary_brief="",
                    initial_turn_index=req.turn_index,
                    uncompacted_token_est=turn_tokens,
                    set_focus=True,
                )
            else:
                topic_orm = await repo.touch_topic_with_uncompacted_turn(
                    owner_user_id=tenant_id,
                    conversation_id=req.conversation_id,
                    topic_id=routing.target_topic_id,
                    added_tokens=turn_tokens,
                    latest_turn_index=req.turn_index,
                    set_focus=True,
                    expected_version=expected_version,
                )

            turn_row = await repo.insert_raw_turn(
                owner_user_id=tenant_id,
                conversation_id=req.conversation_id,
                item=RawTurnInsert(
                    turn_index=req.turn_index,
                    topic_id=topic_orm.id,
                    secondary_topic_id=routing.secondary_topic_id,
                    user_message_id=req.user_message_id,
                    assistant_message_id=req.assistant_message_id,
                    token_count=turn_tokens,
                    action_trace=state.get("action_trace_dict") or {},
                    original_content_hash=eff_drift.compute_content_hash(
                        user_query=req.user_query,
                        assistant_answer=req.assistant_answer,
                        action_note=state.get("action_note"),
                        sender_name=req.sender_name,
                    ),
                    speaker_type=req.speaker_type,
                    sender_user_id=req.sender_user_id,
                    message_id=req.anchor_message_id,
                    reply_to_message_id=req.reply_to_message_id,
                ),
            )

            archived_ids = await repo.cold_archive_stale_topics(
                owner_user_id=tenant_id,
                conversation_id=req.conversation_id,
                current_turn_index=req.turn_index,
                turn_gap=req.cold_archive_turn_gap,
            )

            uncompacted_turns = await repo.get_uncompacted_turns_for_topic(
                owner_user_id=tenant_id,
                conversation_id=req.conversation_id,
                topic_id=topic_orm.id,
                max_turns=max(req.max_uncompacted_turns, 40),
            )
            await repo.db.commit()
        except Exception:
            await repo.db.rollback()
            raise

        hydrated_uncompacted: list[MemoryTurnSummary] = []
        for t in uncompacted_turns:
            if t.turn_id == str(turn_row.id) and (not t.user_query and not t.assistant_answer):
                hydrated_uncompacted.append(
                    t.model_copy(
                        update={
                            "user_query": t.user_query or (req.user_query or None),
                            "assistant_answer": t.assistant_answer or (req.assistant_answer or None),
                            "sender_name": t.sender_name or req.sender_name,
                        }
                    )
                )
            elif t.turn_id == str(turn_row.id) and req.speaker_type == "paired" and (
                not t.user_query or not t.assistant_answer
            ):
                hydrated_uncompacted.append(
                    t.model_copy(
                        update={
                            "user_query": t.user_query or req.user_query,
                            "assistant_answer": t.assistant_answer or req.assistant_answer,
                        }
                    )
                )
            else:
                hydrated_uncompacted.append(t)

        uncompacted_tokens = sum(
            t.token_count if t.token_count > 0 else count_tokens(
                _format_turn_text(
                    t.user_query or "",
                    t.assistant_answer or "",
                    t.action_trace.to_compact_note() if t.action_trace else None,
                    speaker_type=t.speaker_type,
                    sender_name=t.sender_name,
                )
            )
            for t in hydrated_uncompacted
        )

        needs_compaction = bool(
            uncompacted_tokens >= req.compaction_token_threshold
            or len(hydrated_uncompacted) >= req.max_uncompacted_turns
            or (topic_orm.needs_recompaction and len(hydrated_uncompacted) >= 2)
        )

        return {
            "persisted_turn_id": turn_row.id,
            "persisted_topic": _topic_orm_to_brief(
                topic_orm, uncompacted_turns=hydrated_uncompacted
            ),
            "uncompacted_turns": hydrated_uncompacted,
            "needs_compaction": needs_compaction,
            "compacted_turn_ids": [],
            "cold_archived_topic_ids": archived_ids,
        }

    def route_after_persist(
        state: MemoryWriteState,
    ) -> Literal["compact_topic", "sync_outbox"]:
        return "compact_topic" if state.get("needs_compaction") else "sync_outbox"

    async def compact_target_topic(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        tenant_id = req.resolved_tenant_id
        repo = _resolve_repository(config, repository)
        topic = state["persisted_topic"]
        uncompacted = state.get("uncompacted_turns") or []
        if not uncompacted:
            return {"compacted_turn_ids": []}

        m_cfg = get_runtime_config().memory_config
        target_brief_tokens = max(500, int(m_cfg.default_max_brief_tokens))
        hard_cap_tokens = max(target_brief_tokens + 500, 2000)

        turns_input: list[TurnToSummarize] = []
        for t in uncompacted:
            u_text = (t.user_query or "").strip()
            a_text = (t.assistant_answer or "").strip()
            if t.speaker_type == "human":
                turns_input.append(
                    TurnToSummarize(
                        turn_index=t.turn_index,
                        speaker_type="human",
                        sender_name=t.sender_name,
                        user_query=u_text or "(empty message)",
                        assistant_answer="",
                        action_note=(
                            t.action_trace.to_compact_note()
                            if t.action_trace and not t.action_trace.is_empty()
                            else None
                        ),
                    )
                )
            elif t.speaker_type == "assistant":
                turns_input.append(
                    TurnToSummarize(
                        turn_index=t.turn_index,
                        speaker_type="assistant",
                        sender_name=t.sender_name,
                        user_query="",
                        assistant_answer=a_text or "(empty assistant reply)",
                        action_note=(
                            t.action_trace.to_compact_note()
                            if t.action_trace and not t.action_trace.is_empty()
                            else None
                        ),
                    )
                )
            else:
                turns_input.append(
                    TurnToSummarize(
                        turn_index=t.turn_index,
                        speaker_type="paired",
                        user_query=u_text or "(no user query)",
                        assistant_answer=a_text or "(no assistant answer)",
                        action_note=(
                            t.action_trace.to_compact_note()
                            if t.action_trace and not t.action_trace.is_empty()
                            else None
                        ),
                    )
                )

        compacted = await eff_summarizer.compact_topic(
            SummarizerInput(
                topic_id=topic.id,
                topic_title=topic.title,
                existing_summary_brief="" if topic.needs_recompaction else topic.summary_brief,
                turns=turns_input,
                max_brief_tokens=target_brief_tokens,
                hard_cap_tokens=hard_cap_tokens,
            )
        )
        capped_brief = eff_drift.enforce_brief_budget(
            compacted.updated_summary_brief,
            max_tokens=hard_cap_tokens,
        )

        compacted_ids = [UUID(t.turn_id) for t in uncompacted]
        latest_idx = max(t.turn_index for t in uncompacted)

        try:
            updated_orm = await repo.apply_topic_compaction(
                owner_user_id=tenant_id,
                conversation_id=req.conversation_id,
                topic_id=topic.id,
                title=compacted.topic_title,
                summary_brief=capped_brief,
                compacted_turn_ids=compacted_ids,
                latest_turn_index=latest_idx,
                expected_version=topic.version,
                rebuilt_full_brief=topic.needs_recompaction,
            )
            await repo.db.commit()
        except Exception:
            await repo.db.rollback()
            raise

        return {
            "persisted_topic": _topic_orm_to_brief(updated_orm, uncompacted_turns=[]),
            "uncompacted_turns": [],
            "compacted_turn_ids": compacted_ids,
        }

    async def sync_outbox_and_redis(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        tenant_id = req.resolved_tenant_id
        repo = _resolve_repository(config, repository)
        persisted_topic = state["persisted_topic"]
        compacted_ids = state.get("compacted_turn_ids") or []
        routing = state["routing_output"]
        c_kwargs = _cache_kwargs(req)

        pending_entries = await repo.list_pending_outbox(
            conversation_id=req.conversation_id,
            limit=30,
        )
        succeeded_ids: list[UUID] = []
        failed_ids: list[UUID] = []

        for entry in pending_entries:
            entry_tenant_id = getattr(entry, "owner_user_id", None) or getattr(
                entry, "workspace_id", tenant_id
            )
            entry_stream_id = getattr(entry, "conversation_id", None) or getattr(
                entry, "stream_id", req.conversation_id
            )
            try:
                if entry.op == OutboxOp.DELETE_CONVERSATION.value:
                    await eff_vector_store.delete_conversation_points(
                        entry_tenant_id,
                        entry_stream_id,
                    )
                elif entry.topic_id is not None:
                    rows = await repo.get_topics_by_ids(
                        owner_user_id=entry_tenant_id,
                        conversation_id=entry_stream_id,
                        topic_ids=[entry.topic_id],
                    )
                    if rows:
                        row = rows[0]
                        if entry.op == OutboxOp.UPDATE_TOPIC_FLAGS.value:
                            await eff_vector_store.update_topic_flags(
                                entry_tenant_id,
                                entry_stream_id,
                                row.id,
                                is_active=row.is_active,
                                is_current_focus=row.is_current_focus,
                                version=row.version,
                            )
                        else:
                            t_uncompacted = await repo.get_uncompacted_turns_for_topic(
                                owner_user_id=entry_tenant_id,
                                conversation_id=entry_stream_id,
                                topic_id=row.id,
                                max_turns=8,
                            )
                            brief_obj = _topic_orm_to_brief(row, uncompacted_turns=t_uncompacted)
                            preview = _build_uncompacted_preview(t_uncompacted)
                            await eff_vector_store.upsert_topic(
                                entry_tenant_id,
                                brief_obj,
                                uncompacted_preview=preview,
                            )
                        await repo.mark_topic_qdrant_synced(
                            topic_id=row.id,
                            synced_version=row.version,
                        )
                succeeded_ids.append(entry.id)
            except Exception as exc:
                logger.warning(
                    "Outbox sync op={} topic={} failed ({}: {}); will retry automatically.",
                    entry.op,
                    entry.topic_id,
                    type(exc).__name__,
                    exc,
                )
                failed_ids.append(entry.id)

        try:
            if succeeded_ids:
                await repo.delete_outbox_entries(succeeded_ids)
            if failed_ids:
                await repo.bump_outbox_attempts(failed_ids)
            await repo.db.commit()
        except Exception:
            await repo.db.rollback()

        recent_turns = await repo.get_recent_active_turns(
            owner_user_id=tenant_id,
            conversation_id=req.conversation_id,
            limit=3,
        )
        turn_id = state["persisted_turn_id"]
        latest_turn_payload = {
            "turn_id": str(turn_id),
            "turn_index": req.turn_index,
            "speaker_type": req.speaker_type,
            "sender_name": req.sender_name,
            "user_query": req.user_query or None,
            "assistant_answer": req.assistant_answer or None,
            "action_trace": state.get("action_trace_dict") or None,
        }
        await eff_cache.cache_memory_hot_state(
            conversation_id=req.conversation_id,
            focus_topic_payload=persisted_topic.model_dump(mode="json"),
            recent_turns_payload=[t.model_dump(mode="json") for t in recent_turns],
            turn_payload=latest_turn_payload,
            **c_kwargs,
        )

        return {
            "result": MemoryWriteResult(
                skipped=False,
                compaction_triggered=bool(compacted_ids),
                turn_id=turn_id,
                compacted_turn_ids=compacted_ids,
                primary_topic_id=persisted_topic.id,
                secondary_topic_id=routing.secondary_topic_id,
                topic_action_applied=routing.topic_action,
                topic_routed_via_llm=bool(state.get("topic_routed_via_llm", False)),
                dedup_converted_to_upsert=bool(state.get("dedup_converted_to_upsert", False)),
                cold_archived_topic_ids=list(state.get("cold_archived_topic_ids") or []),
            )
        }

    graph = StateGraph(MemoryWriteState)
    graph.add_node("check_idempotency_and_prepare", check_idempotency_and_prepare)
    graph.add_node("route_turn_to_topic", route_turn_to_topic)
    graph.add_node("persist_turn_and_check_compaction", persist_turn_and_check_compaction)
    graph.add_node("compact_target_topic", compact_target_topic)
    graph.add_node("sync_outbox_and_redis", sync_outbox_and_redis)

    graph.add_edge(START, "check_idempotency_and_prepare")
    graph.add_conditional_edges(
        "check_idempotency_and_prepare",
        route_after_check,
        {
            "already_recorded": END,
            "route_turn": "route_turn_to_topic",
        },
    )
    graph.add_edge("route_turn_to_topic", "persist_turn_and_check_compaction")
    graph.add_conditional_edges(
        "persist_turn_and_check_compaction",
        route_after_persist,
        {
            "compact_topic": "compact_target_topic",
            "sync_outbox": "sync_outbox_and_redis",
        },
    )
    graph.add_edge("compact_target_topic", "sync_outbox_and_redis")
    graph.add_edge("sync_outbox_and_redis", END)

    return graph.compile()


__all__ = [
    "MemoryWriteState",
    "build_memory_write_graph",
    "_build_uncompacted_preview",
    "_format_turn_text",
]
