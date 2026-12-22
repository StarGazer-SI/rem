import asyncio
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from loguru import logger

from modules.model_memory.personal_chat.model import ConversationTopic
from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.pruner import MemoryPrunerEngine
from modules.model_memory.personal_chat.repository import PersonalMemoryRepository
from modules.model_memory.personal_chat.schema import (
    MemoryReadContext,
    MemoryReadRequest,
    MemoryTurnPointer,
    MemoryTurnSummary,
    TopicBrief,
    TopicStructuredFacts,
)
from modules.model_memory.personal_chat.vector_store import PersonalMemoryVectorStore
from shares.route_enums import PipelineRoute
from utils.maintain_cache_key import MaintainCacheKeyUtils


class MemoryReadState(TypedDict, total=False):
    """Typed state flowing through the compiled Memory Read LangGraph."""

    request: MemoryReadRequest
    recent_turns: list[MemoryTurnSummary]
    candidate_topics: list[TopicBrief]
    candidate_turns: list[MemoryTurnPointer]
    pruned_topics: list[TopicBrief]
    pruned_turns: list[MemoryTurnPointer]
    cache_hit: bool
    reranker_fallback_used: bool
    result: MemoryReadContext


def _topic_orm_to_brief(
    topic: ConversationTopic,
    *,
    score: float | None = None,
) -> TopicBrief:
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
        score=score,
        last_touched_at=topic.last_touched_at,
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
    turn_candidate_limit: int | None = None,
):
    """Build and compile the route-aware Memory Read LangGraph ``StateGraph``.

    Topology:
    - ``snapshot``: ``START -> fetch_snapshot_memory -> assemble_context -> END``
      (Redis hot-cache with Postgres fallback; zero Qdrant or reranker calls).
    - ``working`` (``single_step``, ``multi_step``, ``agentic``):
      ``START -> fetch_working_candidates -> prune_candidates -> assemble_context -> END``.
    """
    m_cfg = get_runtime_config().memory_config
    topic_candidate_limit = (
        topic_candidate_limit
        if topic_candidate_limit is not None
        else m_cfg.topic_candidate_limit
    )
    turn_candidate_limit = (
        turn_candidate_limit
        if turn_candidate_limit is not None
        else m_cfg.turn_candidate_limit
    )
    eff_vector_store = vector_store or PersonalMemoryVectorStore()
    eff_pruner = pruner or MemoryPrunerEngine()
    eff_cache = cache_utils or MaintainCacheKeyUtils()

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

        if recent_turns is None:
            recent_turns = await repo.get_recent_active_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                limit=req.recent_turns_limit,
            )
            needs_rewarm = True

        if focus_brief is None:
            focus_orm = await repo.get_focus_topic(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
            )
            if focus_orm is not None:
                focus_brief = _topic_orm_to_brief(focus_orm)
                needs_rewarm = True
            elif raw_recent is not None:
                # Conversation has recent turns cached but no compacted focus topic yet
                cache_hit = True

        recent_window = recent_turns[-req.recent_turns_limit :]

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
            "recent_turns": recent_window,
            "pruned_topics": [focus_brief] if focus_brief is not None else [],
            "pruned_turns": [],
            "cache_hit": cache_hit,
            "reranker_fallback_used": False,
        }

    async def fetch_working_candidates(
        state: MemoryReadState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        req = state["request"]
        repo = _resolve_repository(config, repository)

        raw_recent = await eff_cache.get_memory_recent_turns(req.conversation_id)
        recent_turns = _parse_cached_recent_turns(raw_recent)
        cache_hit = recent_turns is not None

        if recent_turns is None:
            recent_turns = await repo.get_recent_active_turns(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                limit=req.recent_turns_limit,
            )
            if recent_turns:
                await eff_cache.cache_memory_hot_state(
                    conversation_id=req.conversation_id,
                    focus_topic_payload=None,
                    recent_turns_payload=[
                        t.model_dump(mode="json") for t in recent_turns
                    ],
                )

        recent_window = recent_turns[-req.recent_turns_limit :]
        exclude_turn_ids = [t.turn_id for t in recent_window if t.turn_id]

        candidate_topics: list[TopicBrief] = []
        candidate_turns: list[MemoryTurnPointer] = []

        if req.query:
            try:
                candidate_topics, candidate_turns = (
                    await eff_vector_store.search_memory_for_read(
                        user_id=req.user_id,
                        conversation_id=req.conversation_id,
                        query=req.query,
                        exclude_turn_ids=exclude_turn_ids,
                        topic_limit=topic_candidate_limit,
                        turn_limit=turn_candidate_limit,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Qdrant memory read failed for conversation={} ({}: {}); "
                    "continuing with recent turns only.",
                    req.conversation_id,
                    type(exc).__name__,
                    exc,
                )
                candidate_topics, candidate_turns = [], []

        # Hydrate any Qdrant topic hits missing a summary_brief from Postgres
        stale_topic_ids: list[UUID] = [
            t.id for t in candidate_topics if not (t.summary_brief or "").strip()
        ]
        if stale_topic_ids:
            hydrated_rows = await repo.get_topics_by_ids(
                owner_user_id=req.user_id,
                conversation_id=req.conversation_id,
                topic_ids=stale_topic_ids,
            )
            hydrated_by_id = {row.id: row for row in hydrated_rows}
            refreshed_topics: list[TopicBrief] = []
            for topic in candidate_topics:
                if topic.id in hydrated_by_id:
                    refreshed_topics.append(
                        _topic_orm_to_brief(
                            hydrated_by_id[topic.id],
                            score=topic.score,
                        )
                    )
                else:
                    refreshed_topics.append(topic)
            candidate_topics = refreshed_topics

        # Defensive dedup in case an exclude_turn_id slipped through mock/payload
        exclude_set = set(exclude_turn_ids)
        if exclude_set and candidate_turns:
            candidate_turns = [
                ptr for ptr in candidate_turns if ptr.turn_id not in exclude_set
            ]

        return {
            "recent_turns": recent_window,
            "candidate_topics": candidate_topics,
            "candidate_turns": candidate_turns,
            "cache_hit": cache_hit,
        }

    async def prune_candidates(state: MemoryReadState) -> dict[str, Any]:
        req = state["request"]
        candidate_topics = state.get("candidate_topics") or []
        candidate_turns = state.get("candidate_turns") or []

        pruned_topics, pruned_turns, fallback_used = await eff_pruner.prune(
            query=req.query,
            candidate_topics=candidate_topics,
            candidate_turns=candidate_turns,
        )
        return {
            "pruned_topics": pruned_topics,
            "pruned_turns": pruned_turns,
            "reranker_fallback_used": fallback_used,
        }

    def assemble_context(state: MemoryReadState) -> dict[str, Any]:
        req = state["request"]
        context = MemoryReadContext(
            route=req.route,
            topic_briefs=list(state.get("pruned_topics") or []),
            recent_turns=list(state.get("recent_turns") or []),
            relevant_turns=list(state.get("pruned_turns") or []),
            cache_hit=bool(state.get("cache_hit", False)),
            reranker_fallback_used=bool(state.get("reranker_fallback_used", False)),
        )
        return {"result": context}

    graph = StateGraph(MemoryReadState)
    graph.add_node("fetch_snapshot_memory", fetch_snapshot_memory)
    graph.add_node("fetch_working_candidates", fetch_working_candidates)
    graph.add_node("prune_candidates", prune_candidates)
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
    graph.add_edge("fetch_working_candidates", "prune_candidates")
    graph.add_edge("prune_candidates", "assemble_context")
    graph.add_edge("assemble_context", END)

    return graph.compile()


__all__ = ["MemoryReadState", "build_memory_read_graph"]
