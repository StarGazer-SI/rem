from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from loguru import logger

from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.model import ConversationTopic
from modules.model_memory.personal_chat.repository import (
    CompactedTurnInsert,
    PersonalMemoryRepository,
    UncompactedTurnRecord,
)
from modules.model_memory.personal_chat.schema import (
    DriftHint,
    MemoryTurnSummary,
    MemoryWriteRequest,
    MemoryWriteResult,
    SummarizerInput,
    SummarizerOutput,
    TopicAction,
    TopicBrief,
    TopicCandidate,
    TopicStructuredFacts,
    TurnToSummarize,
)
from modules.model_memory.personal_chat.summarizer import MemorySummarizerEngine
from modules.model_memory.personal_chat.topic_drift import TopicDriftEngine
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from utils.maintain_cache_key import MaintainCacheKeyUtils
from utils.tokenizer import count_tokens


class MemoryWriteState(TypedDict, total=False):
    """Typed state flowing through the compiled Memory Write LangGraph."""

    request: MemoryWriteRequest
    route_decision: Literal["already_recorded", "below_threshold", "trigger_compaction"]
    uncompacted_turns: list[UncompactedTurnRecord]
    batch_to_compact: list[UncompactedTurnRecord]
    focus_topic: TopicBrief | None
    focus_similarity: float | None
    uncompacted_tokens: int
    trigger_reason: str | None
    candidate_topics: list[TopicCandidate]
    drift_hint: DriftHint
    summarizer_output: SummarizerOutput
    dedup_converted_to_upsert: bool
    persisted_topic: TopicBrief
    persisted_secondary_topic: TopicBrief | None
    persisted_turns: list[MemoryTurnSummary]
    cold_archived_topic_ids: list[UUID]
    result: MemoryWriteResult


def _topic_orm_to_brief(topic: ConversationTopic) -> TopicBrief:
    raw_facts = topic.structured_facts if isinstance(topic.structured_facts, dict) else {}
    return TopicBrief(
        id=topic.id,
        conversation_id=topic.conversation_id,
        title=topic.title,
        summary_brief=topic.summary_brief or "",
        structured_facts=TopicStructuredFacts.model_validate(raw_facts),
        turn_count=topic.turn_count,
        last_turn_index=topic.last_turn_index,
        is_active=topic.is_active,
        is_current_focus=topic.is_current_focus,
        version=topic.version,
        last_touched_at=topic.last_touched_at,
    )


def _topic_orm_to_candidate(
    topic: ConversationTopic,
    *,
    similarity_score: float,
) -> TopicCandidate:
    raw_facts = topic.structured_facts if isinstance(topic.structured_facts, dict) else {}
    clamped = max(0.0, min(1.0, float(similarity_score)))
    return TopicCandidate(
        topic_id=topic.id,
        title=topic.title,
        summary_brief=topic.summary_brief or "",
        structured_facts=TopicStructuredFacts.model_validate(raw_facts),
        is_current_focus=topic.is_current_focus,
        similarity_score=clamped,
        turn_count=topic.turn_count,
        version=topic.version,
    )


def _resolve_repository(
    config: RunnableConfig | None,
    default_repo: PersonalMemoryRepository | None,
) -> PersonalMemoryRepository:
    configurable = (config or {}).get("configurable") or {}
    repo = configurable.get("repository") or default_repo
    if repo is None:
        raise ValueError(
            "PersonalMemoryRepository must be provided via build_memory_write_graph(...) "
            "or config={'configurable': {'repository': ...}}."
        )
    return repo


def _format_turn_text(
    turn: UncompactedTurnRecord,
    *,
    tool_summary: str | None = None,
) -> str:
    parts = [f"User: {turn.user_query}", f"Assistant: {turn.assistant_answer}"]
    if tool_summary:
        parts.append(f"Tools: {tool_summary}")
    return "\n".join(parts)


def build_memory_write_graph(
    *,
    repository: PersonalMemoryRepository | None = None,
    vector_store: PersonalMemoryVectorStore | None = None,
    drift_engine: TopicDriftEngine | None = None,
    summarizer: MemorySummarizerEngine | None = None,
    cache_utils: MaintainCacheKeyUtils | None = None,
    max_uncompacted_batch: int | None = None,
    max_brief_tokens: int | None = None,
):
    """Build and compile the background batch-compaction Memory Write LangGraph ``StateGraph``.

    Compaction triggers ONLY when:
    1. Combined uncompacted active-branch turns reach ``request.compaction_token_threshold`` (600), OR
    2. Latest turn's dense cosine similarity to the current focus topic drops below
       ``request.drift_flush_threshold`` (0.55).
    """
    m_cfg = get_runtime_config().memory_config
    max_uncompacted_batch = (
        max_uncompacted_batch
        if max_uncompacted_batch is not None
        else m_cfg.max_uncompacted_batch
    )
    max_brief_tokens = (
        max_brief_tokens
        if max_brief_tokens is not None
        else m_cfg.default_max_brief_tokens
    )
    eff_vector_store = vector_store or PersonalMemoryVectorStore()
    eff_drift = drift_engine or TopicDriftEngine(
        default_max_brief_tokens=max_brief_tokens
    )
    eff_summarizer = summarizer or MemorySummarizerEngine()
    eff_cache = cache_utils or MaintainCacheKeyUtils()

    async def check_idempotency_and_trigger(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)

        if await repo.turn_exists_for_assistant_message(
            conversation_id=req.conversation_id,
            assistant_message_id=req.assistant_message_id,
        ):
            return {
                "route_decision": "already_recorded",
                "result": MemoryWriteResult(
                    skipped=True,
                    compaction_triggered=False,
                    skip_reason="assistant_message_already_recorded",
                ),
            }

        uncompacted = list(
            await repo.get_uncompacted_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                max_turns=max_uncompacted_batch,
            )
        )
        known_asst_ids = {t.assistant_message_id for t in uncompacted}
        if req.assistant_message_id not in known_asst_ids:
            uncompacted.append(
                UncompactedTurnRecord(
                    turn_index=req.turn_index,
                    user_message_id=req.user_message_id,
                    assistant_message_id=req.assistant_message_id,
                    user_query=req.user_query,
                    assistant_answer=req.assistant_answer,
                )
            )
        uncompacted.sort(key=lambda t: t.turn_index)
        uncompacted = uncompacted[-max_uncompacted_batch:]

        total_tokens = sum(
            count_tokens(
                _format_turn_text(
                    turn,
                    tool_summary=(
                        req.tool_summary
                        if turn.assistant_message_id == req.assistant_message_id
                        else None
                    ),
                )
            )
            for turn in uncompacted
        )

        focus_orm = await repo.get_focus_topic(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
        )
        focus_brief = _topic_orm_to_brief(focus_orm) if focus_orm is not None else None

        if total_tokens >= req.compaction_token_threshold:
            return {
                "route_decision": "trigger_compaction",
                "uncompacted_turns": uncompacted,
                "batch_to_compact": uncompacted,
                "focus_topic": focus_brief,
                "focus_similarity": None,
                "uncompacted_tokens": total_tokens,
                "trigger_reason": "token_threshold",
            }

        # Secondary trigger: embedding similarity drift vs current focus topic (< 0.55)
        focus_similarity: float | None = None
        if focus_brief is not None:
            latest_turn = uncompacted[-1]
            latest_text = _format_turn_text(
                latest_turn,
                tool_summary=(
                    req.tool_summary
                    if latest_turn.assistant_message_id == req.assistant_message_id
                    else None
                ),
            )
            try:
                topic_hits = await eff_vector_store.search_topic_candidates(
                    user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    text=latest_text,
                    limit=4,
                )
            except Exception as exc:
                logger.warning(
                    "Drift-flush Qdrant check failed for conversation={} ({}: {}); "
                    "deferring compaction.",
                    req.conversation_id,
                    type(exc).__name__,
                    exc,
                )
                topic_hits = []

            if topic_hits:
                focus_similarity = next(
                    (score for tid, score in topic_hits if tid == focus_brief.id),
                    0.0,
                )
                if focus_similarity < req.drift_flush_threshold:
                    # Flush prior uncompacted turns cleanly into the old topic before the
                    # drifted turn starts a new topic; if only this 1 turn is pending, compact it.
                    batch = uncompacted[:-1] if len(uncompacted) > 1 else uncompacted
                    return {
                        "route_decision": "trigger_compaction",
                        "uncompacted_turns": uncompacted,
                        "batch_to_compact": batch,
                        "focus_topic": focus_brief,
                        "focus_similarity": focus_similarity,
                        "uncompacted_tokens": total_tokens,
                        "trigger_reason": "drift_flush",
                    }

        return {
            "route_decision": "below_threshold",
            "uncompacted_turns": uncompacted,
            "focus_topic": focus_brief,
            "focus_similarity": focus_similarity,
            "uncompacted_tokens": total_tokens,
            "trigger_reason": None,
        }

    def route_after_check(
        state: MemoryWriteState,
    ) -> Literal["already_recorded", "below_threshold", "trigger_compaction"]:
        return state["route_decision"]

    async def refresh_hot_buffer_only(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        focus_brief = state.get("focus_topic")

        recent_turns = await repo.get_recent_active_turns(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
            limit=3,
        )
        await eff_cache.cache_memory_hot_state(
            conversation_id=req.conversation_id,
            focus_topic_payload=(
                focus_brief.model_dump(mode="json") if focus_brief else None
            ),
            recent_turns_payload=[t.model_dump(mode="json") for t in recent_turns],
        )
        return {
            "result": MemoryWriteResult(
                skipped=False,
                compaction_triggered=False,
            )
        }

    async def fetch_topic_candidates(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        batch = state["batch_to_compact"]
        focus_brief = state.get("focus_topic")

        batch_text = "\n\n".join(
            _format_turn_text(
                turn,
                tool_summary=(
                    req.tool_summary
                    if turn.assistant_message_id == req.assistant_message_id
                    else None
                ),
            )
            for turn in batch
        )

        try:
            qdrant_hits = await eff_vector_store.search_topic_candidates(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                text=batch_text,
                limit=4,
            )
        except Exception as exc:
            logger.warning(
                "Topic candidate cosine search failed for conversation={} ({}: {}); "
                "falling back to focus topic only.",
                req.conversation_id,
                type(exc).__name__,
                exc,
            )
            qdrant_hits = []

        sim_by_id: dict[UUID, float] = {tid: score for tid, score in qdrant_hits}
        ordered_ids: list[UUID] = []

        if focus_brief is not None:
            ordered_ids.append(focus_brief.id)
        for tid, _ in qdrant_hits:
            if tid not in ordered_ids and len(ordered_ids) < 4:
                ordered_ids.append(tid)

        hydrated = (
            await repo.get_topics_by_ids(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                topic_ids=ordered_ids,
            )
            if ordered_ids
            else []
        )
        candidates = [
            _topic_orm_to_candidate(
                topic_row,
                similarity_score=sim_by_id.get(topic_row.id, 0.0),
            )
            for topic_row in hydrated
        ]
        return {"candidate_topics": candidates}

    def evaluate_drift(state: MemoryWriteState) -> dict[str, Any]:
        candidates = state.get("candidate_topics") or []
        hint = eff_drift.evaluate_drift(candidates)
        return {"drift_hint": hint}

    async def summarize_batch(state: MemoryWriteState) -> dict[str, Any]:
        req = state["request"]
        batch = state["batch_to_compact"]
        candidates = state.get("candidate_topics") or []
        drift_hint = state["drift_hint"]

        turns_input = [
            TurnToSummarize(
                turn_index=turn.turn_index,
                user_query=(turn.user_query or "").strip() or "(no user query)",
                assistant_answer=(turn.assistant_answer or "").strip()
                or "(no assistant answer)",
                tool_summary=(
                    req.tool_summary
                    if turn.assistant_message_id == req.assistant_message_id
                    else None
                ),
            )
            for turn in batch
        ]
        summarizer_input = SummarizerInput(
            turns=turns_input,
            candidate_topics=candidates,
            drift_hint=drift_hint,
            max_brief_tokens=max_brief_tokens,
        )
        output = await eff_summarizer.summarize(summarizer_input)

        capped_brief = eff_drift.enforce_brief_budget(
            output.updated_summary_brief,
            max_tokens=max_brief_tokens,
        )
        if capped_brief and capped_brief != output.updated_summary_brief:
            output = output.model_copy(update={"updated_summary_brief": capped_brief})

        return {
            "summarizer_output": output,
            "dedup_converted_to_upsert": False,
        }

    def route_after_summarize(
        state: MemoryWriteState,
    ) -> Literal["dedup", "commit"]:
        output = state["summarizer_output"]
        if output.topic_action == TopicAction.CREATE_NEW:
            return "dedup"
        return "commit"

    async def semantic_dedup(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        output = state["summarizer_output"]
        candidates = list(state.get("candidate_topics") or [])

        proposal_text = f"{output.topic_title}\n{output.updated_summary_brief}".strip()
        try:
            nearest_hits = await eff_vector_store.search_topic_candidates(
                user_id=req.user_id,
                conversation_id=req.conversation_id,
                text=proposal_text,
                limit=1,
            )
        except Exception as exc:
            logger.warning(
                "Semantic dedup search failed for conversation={} ({}: {}); "
                "proceeding with CREATE_NEW.",
                req.conversation_id,
                type(exc).__name__,
                exc,
            )
            nearest_hits = []

        if not nearest_hits:
            return {
                "summarizer_output": output,
                "dedup_converted_to_upsert": False,
            }

        nearest_id, nearest_score = nearest_hits[0]
        hydrated = await repo.get_topics_by_ids(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
            topic_ids=[nearest_id],
        )
        if not hydrated:
            return {
                "summarizer_output": output,
                "dedup_converted_to_upsert": False,
            }

        nearest_candidate = _topic_orm_to_candidate(
            hydrated[0],
            similarity_score=nearest_score,
        )
        resolved_output, converted = eff_drift.resolve_dedup(output, nearest_candidate)

        if converted and all(c.topic_id != nearest_candidate.topic_id for c in candidates):
            candidates.append(nearest_candidate)

        return {
            "summarizer_output": resolved_output,
            "dedup_converted_to_upsert": converted,
            "candidate_topics": candidates,
        }

    async def commit_postgres(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        batch = state["batch_to_compact"]
        output = state["summarizer_output"]
        candidates = state.get("candidate_topics") or []

        expected_version: int | None = None
        if output.target_topic_id is not None:
            for cand in candidates:
                if cand.topic_id == output.target_topic_id:
                    expected_version = cand.version
                    break

        latest_turn_index = max(turn.turn_index for turn in batch)
        summaries_by_index = {
            item.turn_index: item.summary for item in output.turn_summaries
        }

        try:
            topic_orm = await repo.upsert_topic_bucket(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                action=output.topic_action,
                title=output.topic_title,
                summary_brief=output.updated_summary_brief,
                structured_facts=output.updated_structured_facts,
                added_turn_count=len(batch),
                latest_turn_index=latest_turn_index,
                target_topic_id=output.target_topic_id,
                expected_version=expected_version,
            )

            secondary_orm: ConversationTopic | None = None
            if (
                output.secondary_topic_id is not None
                and output.secondary_topic_id != topic_orm.id
                and output.secondary_bridge_note
            ):
                secondary_orm = await repo.append_secondary_bridge_note(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    topic_id=output.secondary_topic_id,
                    note=output.secondary_bridge_note,
                    turn_index=latest_turn_index,
                )

            inserts: list[CompactedTurnInsert] = []
            for turn in batch:
                tool_trace = (
                    req.tool_summary
                    if turn.assistant_message_id == req.assistant_message_id
                    else None
                )
                turn_summary = summaries_by_index.get(
                    turn.turn_index,
                    f"Turn #{turn.turn_index}: {turn.user_query[:120]}",
                )
                inserts.append(
                    CompactedTurnInsert(
                        turn_index=turn.turn_index,
                        user_message_id=turn.user_message_id,
                        assistant_message_id=turn.assistant_message_id,
                        summary=turn_summary,
                        original_content_hash=eff_drift.compute_content_hash(
                            user_query=turn.user_query,
                            assistant_answer=turn.assistant_answer,
                            tool_summary=tool_trace,
                        ),
                    )
                )

            inserted_rows = await repo.bulk_insert_compacted_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                turns=inserts,
                primary_topic_id=topic_orm.id,
                secondary_topic_id=(
                    secondary_orm.id
                    if secondary_orm is not None
                    else output.secondary_topic_id
                ),
            )

            archived_ids = await repo.cold_archive_stale_topics(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                current_turn_index=latest_turn_index,
                turn_gap=req.cold_archive_turn_gap,
            )

            await repo.db.commit()
        except Exception:
            await repo.db.rollback()
            raise

        linked_topic_ids = [topic_orm.id]
        if (
            output.secondary_topic_id is not None
            and output.secondary_topic_id != topic_orm.id
        ):
            linked_topic_ids.append(output.secondary_topic_id)

        persisted_turns: list[MemoryTurnSummary] = []
        for row, src_turn in zip(inserted_rows, batch):
            persisted_turns.append(
                MemoryTurnSummary(
                    turn_id=str(row.id),
                    turn_index=row.turn_index,
                    summary=row.summary,
                    user_query=src_turn.user_query,
                    assistant_answer=src_turn.assistant_answer,
                    user_message_id=row.user_message_id,
                    assistant_message_id=row.assistant_message_id,
                    topic_ids=list(linked_topic_ids),
                    created_at=row.created_at,
                )
            )

        return {
            "persisted_topic": _topic_orm_to_brief(topic_orm),
            "persisted_secondary_topic": (
                _topic_orm_to_brief(secondary_orm) if secondary_orm is not None else None
            ),
            "persisted_turns": persisted_turns,
            "cold_archived_topic_ids": archived_ids,
        }

    async def sync_qdrant_and_redis(
        state: MemoryWriteState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        output = state["summarizer_output"]
        persisted_topic = state["persisted_topic"]
        persisted_secondary = state.get("persisted_secondary_topic")
        persisted_turns = state.get("persisted_turns") or []
        archived_ids = state.get("cold_archived_topic_ids") or []

        # Sync vectors to per-user Qdrant collection (non-fatal if Qdrant transiently blips)
        try:
            await eff_vector_store.upsert_topic(req.user_id, persisted_topic)
            if persisted_secondary is not None:
                await eff_vector_store.upsert_topic(req.user_id, persisted_secondary)
            if persisted_turns:
                await eff_vector_store.upsert_turns(
                    req.user_id,
                    req.conversation_id,
                    persisted_turns,
                )
        except Exception as exc:
            logger.warning(
                "Qdrant sync failed after Postgres commit for conversation={} ({}: {}).",
                req.conversation_id,
                type(exc).__name__,
                exc,
            )

        # Refresh Redis hot working memory + individual turn details (24h TTL)
        recent_turns = await repo.get_recent_active_turns(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
            limit=3,
        )
        await eff_cache.cache_memory_hot_state(
            conversation_id=req.conversation_id,
            focus_topic_payload=persisted_topic.model_dump(mode="json"),
            recent_turns_payload=[t.model_dump(mode="json") for t in recent_turns],
        )
        if persisted_turns:
            await eff_cache.cache_memory_turn_details(
                conversation_id=req.conversation_id,
                turns=[t.model_dump(mode="json") for t in persisted_turns],
            )

        compacted_ids = [UUID(t.turn_id) for t in persisted_turns]
        trigger_turn_id = next(
            (
                UUID(t.turn_id)
                for t in persisted_turns
                if t.assistant_message_id == req.assistant_message_id
            ),
            None,
        )

        return {
            "result": MemoryWriteResult(
                skipped=False,
                compaction_triggered=True,
                turn_id=trigger_turn_id,
                compacted_turn_ids=compacted_ids,
                primary_topic_id=persisted_topic.id,
                secondary_topic_id=(
                    persisted_secondary.id
                    if persisted_secondary is not None
                    else output.secondary_topic_id
                ),
                topic_action_applied=output.topic_action,
                dedup_converted_to_upsert=bool(
                    state.get("dedup_converted_to_upsert", False)
                ),
                cold_archived_topic_ids=archived_ids,
            )
        }

    graph = StateGraph(MemoryWriteState)
    graph.add_node("check_idempotency_and_trigger", check_idempotency_and_trigger)
    graph.add_node("refresh_hot_buffer_only", refresh_hot_buffer_only)
    graph.add_node("fetch_topic_candidates", fetch_topic_candidates)
    graph.add_node("evaluate_drift", evaluate_drift)
    graph.add_node("summarize_batch", summarize_batch)
    graph.add_node("semantic_dedup", semantic_dedup)
    graph.add_node("commit_postgres", commit_postgres)
    graph.add_node("sync_qdrant_and_redis", sync_qdrant_and_redis)

    graph.add_edge(START, "check_idempotency_and_trigger")
    graph.add_conditional_edges(
        "check_idempotency_and_trigger",
        route_after_check,
        {
            "already_recorded": END,
            "below_threshold": "refresh_hot_buffer_only",
            "trigger_compaction": "fetch_topic_candidates",
        },
    )
    graph.add_edge("refresh_hot_buffer_only", END)
    graph.add_edge("fetch_topic_candidates", "evaluate_drift")
    graph.add_edge("evaluate_drift", "summarize_batch")
    graph.add_conditional_edges(
        "summarize_batch",
        route_after_summarize,
        {
            "dedup": "semantic_dedup",
            "commit": "commit_postgres",
        },
    )
    graph.add_edge("semantic_dedup", "commit_postgres")
    graph.add_edge("commit_postgres", "sync_qdrant_and_redis")
    graph.add_edge("sync_qdrant_and_redis", END)

    return graph.compile()


__all__ = ["MemoryWriteState", "build_memory_write_graph"]
