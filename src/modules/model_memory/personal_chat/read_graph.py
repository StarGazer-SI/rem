import asyncio
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from loguru import logger

from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.model import ConversationTopic
from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
from modules.model_memory.personal_chat.repository import PersonalMemoryRepository
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryReadRequest,
    MemoryTurnSummary,
    TopicBrief,
)
from modules.model_memory.personal_chat.topic_drift import is_short_referential_followup
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from shares.route_enums import PipelineRoute
from utils.maintain_cache_key import MaintainCacheKeyUtils


class MemoryReadState(TypedDict, total=False):
    """Typed state flowing through the compiled Topic Bucket v2 Memory Read LangGraph."""

    request: MemoryReadRequest
    topic_count: int
    primary_topic: TopicBrief | None
    secondary_topics: list[TopicBrief]
    recent_turns: list[MemoryTurnSummary]
    candidate_topics: list[TopicBrief]
    topic_shift_suspected: bool
    cache_hit: bool
    reranker_fallback_used: bool
    result: MemoryReadContext


def _topic_orm_to_brief(
    topic: ConversationTopic,
    *,
    score: float | None = None,
    uncompacted_turns: list[MemoryTurnSummary] | None = None,
) -> TopicBrief:
    return TopicBrief(
        id=topic.id,
        conversation_id=topic.conversation_id,
        title=topic.title,
        summary_brief=topic.summary_brief or "",
        turn_count=topic.turn_count,
        uncompacted_token_est=topic.uncompacted_token_est,
        last_turn_index=topic.last_turn_index,
        is_active=topic.is_active,
        is_current_focus=topic.is_current_focus,
        needs_recompaction=topic.needs_recompaction,
        version=topic.version,
        qdrant_synced_version=topic.qdrant_synced_version,
        score=score,
        last_touched_at=topic.last_touched_at,
        uncompacted_turns=list(uncompacted_turns or []),
    )


def _resolve_repository(
    config: RunnableConfig | None,
    default_repo: PersonalMemoryRepository | None,
) -> PersonalMemoryRepository:
    configurable = (config or {}).get("configurable") or {}
    repo = configurable.get("repository") or default_repo
    if repo is None:
        raise ValueError(
            "PersonalMemoryRepository must be provided via build_memory_read_graph(...) "
            "or config={'configurable': {'repository': ...}}."
        )
    return repo


def _parse_cached_topic(raw: dict[str, Any] | None) -> TopicBrief | None:
    if not raw:
        return None
    try:
        return TopicBrief.model_validate(raw)
    except Exception as exc:
        logger.warning("Ignoring malformed cached focus topic: {}", exc)
        return None


def _parse_cached_recent_turns(
    raw_list: list[dict[str, Any]] | None,
) -> list[MemoryTurnSummary] | None:
    if raw_list is None:
        return None
    parsed: list[MemoryTurnSummary] = []
    for item in raw_list:
        try:
            parsed.append(MemoryTurnSummary.model_validate(item))
        except Exception as exc:
            logger.warning("Ignoring malformed cached recent turn item: {}", exc)
            return None
    return parsed


def build_memory_read_graph(
    *,
    repository: PersonalMemoryRepository | None = None,
    vector_store: PersonalMemoryVectorStore | None = None,
    pruner: MemoryPrunerEngine | None = None,
    cache_utils: MaintainCacheKeyUtils | None = None,
    topic_candidate_limit: int | None = None,
):
    """Build and compile the Topic Bucket v2 Memory Read LangGraph ``StateGraph``.

    Topology:
    - ``snapshot``: ``START -> fetch_snapshot_memory -> assemble_context -> END``
      (Redis hot-cache -> Postgres fallback; zero Qdrant or reranker calls).
    - ``working`` (``single_step``, ``multi_step``, ``agentic``):
      - If ``topic_count <= 1``: 0ms short-circuit loading the single topic's brief +
        uncompacted raw turns (zero Qdrant or Cross-Encoder calls).
      - If ``topic_count > 1``: Topic-Only Dynamic RAG (Hybrid Dense + BM25 RRF ->
        Two-Anchor Cross-Encoder pruning) loading Primary Topic (Zone 1 brief + Zone 2
        per-topic uncompacted raw turns) + optional Secondary Topic (Zone 3 brief).
        When 0 topics pass ``min_score``, distinguishes short referential follow-ups
        from substantive unrelated topic shifts.
    """
    eff_vector_store = vector_store or PersonalMemoryVectorStore()
    eff_pruner = pruner or MemoryPrunerEngine()
    eff_cache = cache_utils or MaintainCacheKeyUtils()

    def _resolve_topic_limit() -> int:
        return (
            topic_candidate_limit
            if topic_candidate_limit is not None
            else get_runtime_config().memory_config.topic_candidate_limit
        )

    def route_branch(state: MemoryReadState) -> Literal["snapshot", "working"]:
        req = state["request"]
        if req.route == PipelineRoute.SNAPSHOT:
            return "snapshot"
        return "working"

    async def fetch_snapshot_memory(
        state: MemoryReadState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)

        raw_focus, raw_recent = await asyncio.gather(
            eff_cache.get_memory_focus_topic(req.conversation_id),
            eff_cache.get_memory_recent_turns(req.conversation_id),
        )
        focus_brief = _parse_cached_topic(raw_focus)
        recent_turns = _parse_cached_recent_turns(raw_recent)

        cache_hit = recent_turns is not None and focus_brief is not None
        needs_rewarm = False

        if focus_brief is None:
            focus_orm = await repo.get_focus_topic(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
            )
            if focus_orm is not None:
                topic_raw_turns = await repo.get_uncompacted_turns_for_topic(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    topic_id=focus_orm.id,
                    max_turns=max(req.recent_turns_limit, 10),
                )
                focus_brief = _topic_orm_to_brief(
                    focus_orm,
                    uncompacted_turns=topic_raw_turns,
                )
                needs_rewarm = True

        if recent_turns is None:
            if focus_brief is not None and focus_brief.uncompacted_turns:
                recent_turns = focus_brief.uncompacted_turns[-req.recent_turns_limit :]
            else:
                recent_turns = await repo.get_recent_active_turns(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    limit=req.recent_turns_limit,
                )
            needs_rewarm = True

        recent_window = recent_turns[-req.recent_turns_limit :]
        if focus_brief is not None and not focus_brief.uncompacted_turns and recent_window:
            focus_brief = focus_brief.model_copy(
                update={"uncompacted_turns": recent_window}
            )

        if needs_rewarm and (focus_brief is not None or recent_window):
            await eff_cache.cache_memory_hot_state(
                conversation_id=req.conversation_id,
                focus_topic_payload=(
                    focus_brief.model_dump(mode="json") if focus_brief else None
                ),
                recent_turns_payload=[
                    t.model_dump(mode="json") for t in recent_window
                ],
            )

        return {
            "topic_count": 1 if focus_brief is not None else 0,
            "primary_topic": focus_brief,
            "secondary_topics": [],
            "recent_turns": recent_window,
            "topic_shift_suspected": False,
            "cache_hit": cache_hit,
            "reranker_fallback_used": False,
        }

    async def fetch_working_candidates(
        state: MemoryReadState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        max_uncompacted = get_runtime_config().memory_config.max_uncompacted_batch

        topic_count = await repo.count_conversation_topics(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
        )

        # Case 0: Brand-new conversation (zero topics yet)
        if topic_count == 0:
            recent = await repo.get_recent_active_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                limit=req.recent_turns_limit,
            )
            return {
                "topic_count": 0,
                "primary_topic": None,
                "secondary_topics": [],
                "recent_turns": recent,
                "candidate_topics": [],
                "topic_shift_suspected": False,
                "cache_hit": False,
                "reranker_fallback_used": False,
            }

        # Case 1: <= 1 Topic in Conv -> 0ms short-circuit (skip Qdrant & Cross-Encoder!)
        if topic_count == 1:
            focus_orm = await repo.get_focus_topic(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
            )
            if focus_orm is None:
                return {
                    "topic_count": 0,
                    "primary_topic": None,
                    "secondary_topics": [],
                    "recent_turns": [],
                    "candidate_topics": [],
                    "topic_shift_suspected": False,
                    "cache_hit": False,
                    "reranker_fallback_used": False,
                }
            raw_turns = await repo.get_uncompacted_turns_for_topic(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                topic_id=focus_orm.id,
                max_turns=max_uncompacted,
            )
            recent_turns = raw_turns
            if not recent_turns:
                recent_turns = await repo.get_recent_active_turns(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    limit=req.recent_turns_limit,
                )
            primary = _topic_orm_to_brief(focus_orm, uncompacted_turns=raw_turns)
            return {
                "topic_count": 1,
                "primary_topic": primary,
                "secondary_topics": [],
                "recent_turns": recent_turns,
                "candidate_topics": [],
                "topic_shift_suspected": False,
                "cache_hit": False,
                "reranker_fallback_used": False,
            }

        # Case 2: > 1 Topic in Conv -> Dynamic Topic RAG (Topic-Only Qdrant Hybrid RRF)
        candidate_topics: list[TopicBrief] = []
        if req.query:
            try:
                candidate_topics = await eff_vector_store.search_topics_for_read(
                    user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    query=req.query,
                    topic_limit=_resolve_topic_limit(),
                    precomputed_dense=req.precomputed_dense_vector,
                    precomputed_sparse_indices=req.precomputed_sparse_indices,
                    precomputed_sparse_values=req.precomputed_sparse_values,
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant topic RAG failed for conversation={} ({}: {}); "
                    "falling back to active focus topic.",
                    req.conversation_id,
                    type(exc).__name__,
                    exc,
                )
                candidate_topics = []

        # Hydrate authoritative briefs from PostgreSQL so Qdrant can never serve stale text
        if candidate_topics:
            pg_rows = await repo.get_topics_by_ids(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                topic_ids=[t.id for t in candidate_topics],
            )
            rows_by_id = {row.id: row for row in pg_rows}
            hydrated: list[TopicBrief] = []
            for cand in candidate_topics:
                row = rows_by_id.get(cand.id)
                if row is not None:
                    hydrated.append(_topic_orm_to_brief(row, score=cand.score))
            candidate_topics = hydrated

        return {
            "topic_count": topic_count,
            "candidate_topics": candidate_topics,
            "cache_hit": False,
        }

    def route_after_working_fetch(
        state: MemoryReadState,
    ) -> Literal["prune", "assemble"]:
        if (state.get("topic_count") or 0) > 1:
            return "prune"
        return "assemble"

    async def prune_and_hydrate_topics(
        state: MemoryReadState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)
        candidates = state.get("candidate_topics") or []
        max_uncompacted = get_runtime_config().memory_config.max_uncompacted_batch

        pruned_topics, fallback_used = await eff_pruner.prune_topics(
            query=req.query,
            candidate_topics=candidates,
        )

        # Strong match(es) found -> Primary topic owns Zone 1+2, optional 2nd topic -> Zone 3.
        # Always also fetch the actual chronological latest turns so recalling an older topic
        # never blinds the model to what the user just said 1-3 turns ago.
        if pruned_topics:
            primary = pruned_topics[0]
            raw_turns, recent_chronological = await asyncio.gather(
                repo.get_uncompacted_turns_for_topic(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    topic_id=primary.id,
                    max_turns=max_uncompacted,
                ),
                repo.get_recent_active_turns(
                    owner_user_id=req.user_id,
                    conversation_id=req.conversation_id,
                    limit=req.recent_turns_limit,
                ),
            )
            primary = primary.model_copy(update={"uncompacted_turns": raw_turns})
            secondary = list(pruned_topics[1:])
            return {
                "primary_topic": primary,
                "secondary_topics": secondary,
                "recent_turns": recent_chronological or raw_turns,
                "topic_shift_suspected": False,
                "reranker_fallback_used": fallback_used,
            }

        # Zero topics passed min_score:
        # - Short / referential follow-up ("I approved!", "ok fine", "compare that") -> anchor to Focus
        # - Substantive unrelated query -> pass Focus marked with `topic_shift_suspected=True`
        focus_orm = await repo.get_focus_topic(
            owner_user_id=req.user_id,
            conversation_id=req.conversation_id,
        )
        if focus_orm is None:
            recent = await repo.get_recent_active_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                limit=req.recent_turns_limit,
            )
            return {
                "primary_topic": None,
                "secondary_topics": [],
                "recent_turns": recent,
                "topic_shift_suspected": True,
                "reranker_fallback_used": fallback_used,
            }

        is_followup = is_short_referential_followup(req.query)
        raw_turns, recent_chronological = await asyncio.gather(
            repo.get_uncompacted_turns_for_topic(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                topic_id=focus_orm.id,
                max_turns=max_uncompacted if is_followup else req.recent_turns_limit,
            ),
            repo.get_recent_active_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                limit=req.recent_turns_limit,
            ),
        )
        focus_brief = _topic_orm_to_brief(focus_orm, uncompacted_turns=raw_turns)
        return {
            "primary_topic": focus_brief,
            "secondary_topics": [],
            "recent_turns": recent_chronological or raw_turns,
            "topic_shift_suspected": not is_followup,
            "reranker_fallback_used": fallback_used,
        }

    def assemble_context(state: MemoryReadState) -> dict[str, Any]:
        req = state["request"]
        primary = state.get("primary_topic")
        secondary = list(state.get("secondary_topics") or [])
        all_briefs = ([primary] if primary is not None else []) + secondary
        context = MemoryReadContext(
            route=req.route,
            primary_topic=primary,
            secondary_topics=secondary,
            topic_briefs=all_briefs,
            recent_turns=list(state.get("recent_turns") or []),
            relevant_turns=[],
            topic_count=int(state.get("topic_count") or len(all_briefs)),
            topic_shift_suspected=bool(state.get("topic_shift_suspected", False)),
            cache_hit=bool(state.get("cache_hit", False)),
            reranker_fallback_used=bool(state.get("reranker_fallback_used", False)),
        )
        return {"result": context}

    graph = StateGraph(MemoryReadState)
    graph.add_node("fetch_snapshot_memory", fetch_snapshot_memory)
    graph.add_node("fetch_working_candidates", fetch_working_candidates)
    graph.add_node("prune_and_hydrate_topics", prune_and_hydrate_topics)
    graph.add_node("assemble_context", assemble_context)

    graph.add_conditional_edges(
        START,
        route_branch,
        {
            "snapshot": "fetch_snapshot_memory",
            "working": "fetch_working_candidates",
        },
    )
    graph.add_edge("fetch_snapshot_memory", "assemble_context")
    graph.add_conditional_edges(
        "fetch_working_candidates",
        route_after_working_fetch,
        {
            "prune": "prune_and_hydrate_topics",
            "assemble": "assemble_context",
        },
    )
    graph.add_edge("prune_and_hydrate_topics", "assemble_context")
    graph.add_edge("assemble_context", END)

    return graph.compile()


__all__ = ["MemoryReadState", "build_memory_read_graph"]
