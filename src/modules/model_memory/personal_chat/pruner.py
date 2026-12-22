import asyncio
from uuid import UUID, uuid5, NAMESPACE_OID

from loguru import logger

from clients.reranker_client import is_reranker_active
from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.schema import (
    DEFAULT_TOPIC_PRUNE_BUDGET,
    DEFAULT_TURN_PRUNE_BUDGET,
    MemoryPruneBudget,
    MemoryTurnPointer,
    TopicBrief,
)
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.schema import RetrievedChunk


def _to_chunk_uuid(raw_id: str | UUID, index: int) -> UUID:
    """Convert an item ID to UUID (falling back to deterministic uuid5 for non-UUID test IDs)."""
    if isinstance(raw_id, UUID):
        return raw_id
    try:
        return UUID(str(raw_id))
    except (ValueError, TypeError):
        return uuid5(NAMESPACE_OID, f"memory-item:{index}:{raw_id}")


class MemoryPrunerEngine:
    """Reuse-first Dynamic Top-K Pruning sub-engine for Topic Briefs and TurnPointers.

    Delegates Two-Anchor score calibration, cross-encoder reranking retries, and
    Dynamic Top-K Pruning (`min_score`, `relative_ratio`, `max_k`, `token_budget`,
    and `apply_score_threshold=False` RRF fallback) directly to `DocumentReranker`.
    """

    def __init__(
        self,
        topic_budget: MemoryPruneBudget | None = None,
        turn_budget: MemoryPruneBudget | None = None,
        topic_reranker: DocumentReranker | None = None,
        turn_reranker: DocumentReranker | None = None,
    ) -> None:
        m_cfg = get_runtime_config().memory_config
        resolved_topic_budget = topic_budget or MemoryPruneBudget(
            max_k=m_cfg.topic_prune.max_k,
            min_score=m_cfg.topic_prune.min_score,
            relative_ratio=m_cfg.topic_prune.relative_ratio,
            token_budget=m_cfg.topic_prune.token_budget,
        )
        resolved_turn_budget = turn_budget or MemoryPruneBudget(
            max_k=m_cfg.turn_prune.max_k,
            min_score=m_cfg.turn_prune.min_score,
            relative_ratio=m_cfg.turn_prune.relative_ratio,
            token_budget=m_cfg.turn_prune.token_budget,
        )
        self.topic_budget = resolved_topic_budget
        self.turn_budget = resolved_turn_budget
        self.topic_reranker = topic_reranker or DocumentReranker(
            min_score=resolved_topic_budget.min_score,
            relative_ratio=resolved_topic_budget.relative_ratio,
        )
        self.turn_reranker = turn_reranker or DocumentReranker(
            min_score=resolved_turn_budget.min_score,
            relative_ratio=resolved_turn_budget.relative_ratio,
        )

    async def prune(
        self,
        query: str,
        candidate_topics: list[TopicBrief],
        candidate_turns: list[MemoryTurnPointer],
        topic_budget: MemoryPruneBudget | None = None,
        turn_budget: MemoryPruneBudget | None = None,
    ) -> tuple[list[TopicBrief], list[MemoryTurnPointer], bool]:
        """Rerank and dynamically prune topic and turn candidates in parallel.

        Returns `(pruned_topics, pruned_turns, reranker_fallback_used)`.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query or (not candidate_topics and not candidate_turns):
            return [], [], False

        eff_topic_budget = topic_budget or self.topic_budget
        eff_turn_budget = turn_budget or self.turn_budget

        topic_reranker = (
            self.topic_reranker
            if topic_budget is None
            else DocumentReranker(
                min_score=eff_topic_budget.min_score,
                relative_ratio=eff_topic_budget.relative_ratio,
            )
        )
        turn_reranker = (
            self.turn_reranker
            if turn_budget is None
            else DocumentReranker(
                min_score=eff_turn_budget.min_score,
                relative_ratio=eff_turn_budget.relative_ratio,
            )
        )

        (pruned_topics, topic_fallback), (pruned_turns, turn_fallback) = (
            await asyncio.gather(
                self._prune_topics(
                    cleaned_query, candidate_topics, topic_reranker, eff_topic_budget
                ),
                self._prune_turns(
                    cleaned_query, candidate_turns, turn_reranker, eff_turn_budget
                ),
            )
        )
        return pruned_topics, pruned_turns, (topic_fallback or turn_fallback)

    async def _prune_topics(
        self,
        query: str,
        candidates: list[TopicBrief],
        reranker: DocumentReranker,
        budget: MemoryPruneBudget,
    ) -> tuple[list[TopicBrief], bool]:
        if not candidates:
            return [], False

        by_chunk_id: dict[UUID, TopicBrief] = {}
        chunks: list[RetrievedChunk] = []
        doc_texts: list[str] = []

        for idx, topic in enumerate(candidates):
            chunk_id = _to_chunk_uuid(topic.id, idx)
            body = topic.summary_brief.strip() or topic.title.strip()
            by_chunk_id[chunk_id] = topic
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    score=float(topic.score) if topic.score is not None else 0.0,
                    chunk_type="memory_topic",
                    content=body,
                    path=topic.title.strip(),
                )
            )
            doc_texts.append(
                f"{topic.title.strip()}\n{body}" if topic.summary_brief.strip() else body
            )

        kept_chunks, fallback_used = await self._score_and_prune(
            query=query,
            chunks=chunks,
            doc_texts=doc_texts,
            reranker=reranker,
            budget=budget,
            label="topics",
        )
        pruned = [
            by_chunk_id[chunk.chunk_id].model_copy(update={"score": chunk.score})
            for chunk in kept_chunks
            if chunk.chunk_id in by_chunk_id
        ]
        return pruned, fallback_used

    async def _prune_turns(
        self,
        query: str,
        candidates: list[MemoryTurnPointer],
        reranker: DocumentReranker,
        budget: MemoryPruneBudget,
    ) -> tuple[list[MemoryTurnPointer], bool]:
        if not candidates:
            return [], False

        by_chunk_id: dict[UUID, MemoryTurnPointer] = {}
        chunks: list[RetrievedChunk] = []
        doc_texts: list[str] = []

        for idx, pointer in enumerate(candidates):
            body = pointer.summary.strip()
            if not body:
                continue
            chunk_id = _to_chunk_uuid(pointer.turn_id, idx)
            by_chunk_id[chunk_id] = pointer
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    score=float(pointer.score) if pointer.score is not None else 0.0,
                    chunk_type="memory_turn",
                    content=body,
                )
            )
            doc_texts.append(body)

        if not chunks:
            return [], False

        kept_chunks, fallback_used = await self._score_and_prune(
            query=query,
            chunks=chunks,
            doc_texts=doc_texts,
            reranker=reranker,
            budget=budget,
            label="turns",
        )
        pruned = [
            by_chunk_id[chunk.chunk_id].model_copy(update={"score": chunk.score})
            for chunk in kept_chunks
            if chunk.chunk_id in by_chunk_id
        ]
        return pruned, fallback_used

    @staticmethod
    async def _score_and_prune(
        query: str,
        chunks: list[RetrievedChunk],
        doc_texts: list[str],
        reranker: DocumentReranker,
        budget: MemoryPruneBudget,
        label: str,
    ) -> tuple[list[RetrievedChunk], bool]:
        if not is_reranker_active():
            logger.info(
                "Reranker disabled; preserving Qdrant RRF order for memory %s.", label
            )
            kept = reranker.return_top_k(
                documents=chunks,
                max_k=budget.max_k,
                token_budget=budget.token_budget,
                apply_score_threshold=False,
            )
            return kept, True

        try:
            reranked = await reranker._call_reranker(
                query=query,
                doc_texts=doc_texts,
                valid_chunks=chunks,
            )
            kept = reranker.return_top_k(
                documents=reranked,
                max_k=budget.max_k,
                token_budget=budget.token_budget,
                apply_score_threshold=True,
            )
            return kept, False
        except Exception as exc:
            logger.warning(
                "Memory %s reranking failed (%s: %s); falling back to RRF order.",
                label,
                type(exc).__name__,
                exc,
            )
            kept = reranker.return_top_k(
                documents=chunks,
                max_k=budget.max_k,
                token_budget=budget.token_budget,
                apply_score_threshold=False,
            )
            return kept, True


__all__ = ["MemoryPrunerEngine"]
