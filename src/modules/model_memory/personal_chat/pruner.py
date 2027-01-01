from uuid import UUID, uuid5, NAMESPACE_OID

from loguru import logger

from clients.reranker_client import is_reranker_active
from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.schema import (
    MemoryPruneBudget,
    TopicBrief,
)
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.schema import RetrievedChunk


def _to_chunk_uuid(raw_id: str | UUID, index: int) -> UUID:
    if isinstance(raw_id, UUID):
        return raw_id
    try:
        return UUID(str(raw_id))
    except (ValueError, TypeError):
        return uuid5(NAMESPACE_OID, f"memory-topic:{index}:{raw_id}")


class MemoryPrunerEngine:
    """Topic-Only Dynamic Top-K Pruning sub-engine for Topic Bucket v2.

    Delegates Two-Anchor score calibration, cross-encoder reranking, and Dynamic
    Top-K Pruning (`min_score`, `relative_ratio`, `max_k`, `token_budget`, and
    RRF fallback) directly to `DocumentReranker`. Reads runtime config dynamically
    on each call so Admin System Config changes hot-reload without restarts.
    """

    def __init__(
        self,
        topic_budget: MemoryPruneBudget | None = None,
        topic_reranker: DocumentReranker | None = None,
    ) -> None:
        self._topic_budget_override = topic_budget
        self._topic_reranker_override = topic_reranker

    def _resolve_budget(self, override: MemoryPruneBudget | None = None) -> MemoryPruneBudget:
        if override is not None:
            return override
        if self._topic_budget_override is not None:
            return self._topic_budget_override
        cfg = get_runtime_config().memory_config.topic_prune
        return MemoryPruneBudget(
            max_k=cfg.max_k,
            min_score=cfg.min_score,
            relative_ratio=cfg.relative_ratio,
            token_budget=cfg.token_budget,
        )

    def _resolve_reranker(self, budget: MemoryPruneBudget) -> DocumentReranker:
        if self._topic_reranker_override is not None:
            return self._topic_reranker_override
        return DocumentReranker(
            min_score=budget.min_score,
            relative_ratio=budget.relative_ratio,
        )

    async def prune_topics(
        self,
        query: str,
        candidate_topics: list[TopicBrief],
        topic_budget: MemoryPruneBudget | None = None,
    ) -> tuple[list[TopicBrief], bool]:
        """Rerank and dynamically prune Topic Bucket candidates.

        Returns `(pruned_topics, reranker_fallback_used)`.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query or not candidate_topics:
            return [], False

        budget = self._resolve_budget(topic_budget)
        reranker = self._resolve_reranker(budget)

        by_chunk_id: dict[UUID, TopicBrief] = {}
        chunks: list[RetrievedChunk] = []
        doc_texts: list[str] = []

        for idx, topic in enumerate(candidate_topics):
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

        if not is_reranker_active():
            logger.info("Reranker disabled; preserving Qdrant RRF order for memory topics.")
            kept = reranker.return_top_k(
                documents=chunks,
                max_k=budget.max_k,
                token_budget=budget.token_budget,
                apply_score_threshold=False,
            )
            fallback_used = True
        else:
            try:
                reranked = await reranker._call_reranker(
                    query=cleaned_query,
                    doc_texts=doc_texts,
                    valid_chunks=chunks,
                )
                kept = reranker.return_top_k(
                    documents=reranked,
                    max_k=budget.max_k,
                    token_budget=budget.token_budget,
                    apply_score_threshold=True,
                )
                fallback_used = False
            except Exception as exc:
                logger.warning(
                    "Memory topic reranking failed (%s: %s); falling back to RRF order.",
                    type(exc).__name__,
                    exc,
                )
                kept = reranker.return_top_k(
                    documents=chunks,
                    max_k=budget.max_k,
                    token_budget=budget.token_budget,
                    apply_score_threshold=False,
                )
                fallback_used = True

        pruned = [
            by_chunk_id[chunk.chunk_id].model_copy(update={"score": chunk.score})
            for chunk in kept
            if chunk.chunk_id in by_chunk_id
        ]
        return pruned, fallback_used


__all__ = ["MemoryPrunerEngine"]
