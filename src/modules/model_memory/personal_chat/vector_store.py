import asyncio
from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID

import httpx
from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    Rrf,
    RrfQuery,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from clients.qdrant_client import qdrant_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.personal_chat.schema import (
    MemoryRecordType,
    MemoryTurnPointer,
    MemoryTurnSummary,
    TopicBrief,
    TopicStructuredFacts,
)
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.document_vector_store import _build_bm25_encoders

SparseEncoderFn = Callable[[list[str]], tuple[list[list[int]], list[list[float]]]]

_MEMORY_PAYLOAD_INDEXES: tuple[tuple[str, PayloadSchemaType], ...] = (
    ("conversation_id", PayloadSchemaType.UUID),
    ("record_type", PayloadSchemaType.KEYWORD),
    ("topic_ids", PayloadSchemaType.UUID),
    ("is_active_branch", PayloadSchemaType.BOOL),
)

_RRF_K = 60
_RRF_WEIGHTS: list[float] = [1.3, 0.7]


def _clamp_cosine(score: float | None) -> float:
    """Clamp cosine similarity to [0.0, 1.0] to guard against float drift."""
    if score is None:
        return 0.0
    return max(0.0, min(1.0, float(score)))


def _parse_iso_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


class PersonalMemoryVectorStore:
    """Per-user isolated Qdrant store and hybrid retriever for Personal Conversational Memory.

    Design invariants:
    - Physical per-user collection isolation via ``settings.user_memory_collection_name(user_id)``.
    - Write-path topic candidate search (``search_topic_candidates``) ALWAYS uses pure dense
      cosine similarity so scores are true ``[0.0, 1.0]`` cosines for ``TopicDriftEngine``
      hysteresis (0.78 / 0.72 / 0.85) and drift flush (< 0.55).
    - Read-path recall (``search_memory_for_read``) uses Hybrid Dense + BM25 RRF
      (``k=60, weights=[1.3, 0.7]``) with automatic stopword-only dense fallback, feeding
      ``MemoryPrunerEngine`` (Two-Anchor reranker).
    """

    def __init__(
        self,
        *,
        embedder: DocumentEmbedder | None = None,
        client: AsyncQdrantClient | None = None,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "bm25",
        sparse_model_name: str | None = None,
        sparse_enabled: bool | None = None,
        sparse_doc_fn: SparseEncoderFn | None = None,
        sparse_query_fn: SparseEncoderFn | None = None,
    ) -> None:
        self.embedder = embedder or DocumentEmbedder()
        self._client = client
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name
        self.sparse_enabled = (
            sparse_enabled if sparse_enabled is not None else settings.SPARSE_ENABLED
        )
        self.sparse_model_name = (
            sparse_model_name
            if sparse_model_name is not None
            else settings.SPARSE_MODEL_NAME
        )
        self._sparse_doc_fn = sparse_doc_fn
        self._sparse_query_fn = sparse_query_fn
        self._ensured_collections: set[str] = set()

    def _get_client(self) -> AsyncQdrantClient:
        return self._client if self._client is not None else qdrant_client()

    def _get_sparse_encoders(
        self,
    ) -> tuple[SparseEncoderFn | None, SparseEncoderFn | None]:
        if not self.sparse_enabled:
            return None, None
        if self._sparse_doc_fn is None or self._sparse_query_fn is None:
            doc_fn, query_fn = _build_bm25_encoders(self.sparse_model_name)
            if self._sparse_doc_fn is None:
                self._sparse_doc_fn = doc_fn
            if self._sparse_query_fn is None:
                self._sparse_query_fn = query_fn
        return self._sparse_doc_fn, self._sparse_query_fn

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def ensure_collection(
        self,
        user_id: UUID | str,
        *,
        vector_size: int | None = None,
    ) -> str:
        """Idempotently create the user's memory Qdrant collection and payload indexes."""
        collection_name = settings.user_memory_collection_name(user_id)
        if collection_name in self._ensured_collections:
            return collection_name

        client = self._get_client()
        if not await client.collection_exists(collection_name):
            dim = (
                vector_size
                or self.embedder.dimensions
                or self.embedder.detected_dimensions
            )
            if dim is None or dim <= 0:
                raise ValueError(
                    "Cannot create Qdrant memory collection without EMBEDDING_DIMENSIONS or vector_size."
                )

            vectors_config = {
                self.dense_vector_name: VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                )
            }
            sparse_vectors_config = (
                {
                    self.sparse_vector_name: SparseVectorParams(
                        modifier=Modifier.IDF,
                    )
                }
                if self.sparse_enabled
                else None
            )
            await client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )
            logger.info(
                "Created Qdrant memory collection={} (dim={}, sparse={}).",
                collection_name,
                dim,
                self.sparse_enabled,
            )

        for field_name, field_schema in _MEMORY_PAYLOAD_INDEXES:
            await client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

        self._ensured_collections.add(collection_name)
        return collection_name

    async def _encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[SparseVector | None]]:
        """Encode texts concurrently with dense embedder and optional BM25 doc encoder."""
        sparse_doc_fn, _ = self._get_sparse_encoders()

        if sparse_doc_fn is not None:
            dense_vectors, (sparse_indices_batch, sparse_values_batch) = (
                await asyncio.gather(
                    self.embedder._embed(texts),
                    asyncio.to_thread(sparse_doc_fn, texts),
                )
            )
        else:
            dense_vectors = await self.embedder._embed(texts)
            sparse_indices_batch = []
            sparse_values_batch = []

        if not dense_vectors or len(dense_vectors) != len(texts):
            raise ValueError(
                f"Dense embedder returned {0 if not dense_vectors else len(dense_vectors)} "
                f"vectors for {len(texts)} memory texts."
            )

        sparse_vectors: list[SparseVector | None] = []
        for idx in range(len(texts)):
            indices = (
                sparse_indices_batch[idx] if idx < len(sparse_indices_batch) else []
            )
            values = (
                sparse_values_batch[idx] if idx < len(sparse_values_batch) else []
            )
            if indices and values:
                sparse_vectors.append(SparseVector(indices=indices, values=values))
            else:
                sparse_vectors.append(None)

        return dense_vectors, sparse_vectors

    async def _encode_query(
        self,
        query: str,
    ) -> tuple[list[float], list[int], list[float]]:
        """Encode a search query with dense embedder and optional BM25 query encoder."""
        _, sparse_query_fn = self._get_sparse_encoders()

        if sparse_query_fn is not None:
            dense_vector, (sparse_indices, sparse_values) = await asyncio.gather(
                self.embedder.embed_query(query),
                asyncio.to_thread(sparse_query_fn, [query]),
            )
            indices = sparse_indices[0] if sparse_indices else []
            values = sparse_values[0] if sparse_values else []
        else:
            dense_vector = await self.embedder.embed_query(query)
            indices = []
            values = []

        return dense_vector, indices, values

    def _build_named_vector(
        self,
        dense_vec: list[float],
        sparse_vec: SparseVector | None,
    ) -> dict[str, Any]:
        vector_map: dict[str, Any] = {self.dense_vector_name: dense_vec}
        if sparse_vec is not None:
            vector_map[self.sparse_vector_name] = sparse_vec
        return vector_map

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def upsert_topic(
        self,
        user_id: UUID | str,
        topic: TopicBrief,
    ) -> UUID:
        """Embed ``title + summary_brief`` and upsert a topic bucket point into Qdrant."""
        embed_text = f"{topic.title}\n{topic.summary_brief}".strip()
        dense_vectors, sparse_vectors = await self._encode_documents([embed_text])
        dense_vec = dense_vectors[0]
        sparse_vec = sparse_vectors[0]

        collection_name = await self.ensure_collection(
            user_id,
            vector_size=len(dense_vec),
        )
        point = PointStruct(
            id=str(topic.id),
            vector=self._build_named_vector(dense_vec, sparse_vec),
            payload={
                "user_id": str(user_id),
                "conversation_id": str(topic.conversation_id),
                "record_type": MemoryRecordType.TOPIC.value,
                "topic_id": str(topic.id),
                "topic_ids": [str(topic.id)],
                "title": topic.title,
                "summary_brief": topic.summary_brief,
                "structured_facts": topic.structured_facts.model_dump(mode="json"),
                "turn_count": topic.turn_count,
                "last_turn_index": topic.last_turn_index,
                "is_active": topic.is_active,
                "is_current_focus": topic.is_current_focus,
                "version": topic.version,
                "is_active_branch": True,
                "last_touched_at": (
                    topic.last_touched_at.isoformat() if topic.last_touched_at else None
                ),
            },
        )
        await self._get_client().upsert(
            collection_name=collection_name,
            points=[point],
            wait=True,
        )
        return topic.id

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def upsert_turns(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        turns: list[MemoryTurnSummary],
    ) -> list[UUID]:
        """Batch-embed compacted turn summaries and upsert turn points into Qdrant."""
        if not turns:
            return []

        texts = [turn.summary.strip() for turn in turns]
        dense_vectors, sparse_vectors = await self._encode_documents(texts)

        collection_name = await self.ensure_collection(
            user_id,
            vector_size=len(dense_vectors[0]),
        )

        points: list[PointStruct] = []
        upserted_ids: list[UUID] = []
        for turn, dense_vec, sparse_vec in zip(turns, dense_vectors, sparse_vectors):
            turn_uuid = UUID(str(turn.turn_id))
            upserted_ids.append(turn_uuid)
            points.append(
                PointStruct(
                    id=str(turn_uuid),
                    vector=self._build_named_vector(dense_vec, sparse_vec),
                    payload={
                        "user_id": str(user_id),
                        "conversation_id": str(conversation_id),
                        "record_type": MemoryRecordType.TURN.value,
                        "turn_id": str(turn_uuid),
                        "turn_index": turn.turn_index,
                        "summary": turn.summary,
                        "topic_ids": [str(tid) for tid in turn.topic_ids],
                        "primary_topic_id": (
                            str(turn.topic_ids[0]) if turn.topic_ids else None
                        ),
                        "is_active_branch": True,
                        "created_at": (
                            turn.created_at.isoformat() if turn.created_at else None
                        ),
                    },
                )
            )

        await self._get_client().upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )
        return upserted_ids

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def search_topic_candidates(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        text: str,
        *,
        limit: int = 4,
    ) -> list[tuple[UUID, float]]:
        """Pure dense cosine topic search returning true ``[0.0, 1.0]`` similarity scores.

        Used exclusively by the write-path drift flush (``< 0.55``), ``TopicDriftEngine``
        hysteresis (``>= 0.78`` / ``>= 0.72``), and semantic dedup (``>= 0.85``).
        Never uses RRF fusion so cosine thresholds stay calibrated.
        """
        cleaned = text.strip()
        if not cleaned or limit <= 0:
            return []

        collection_name = settings.user_memory_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return []

        dense_vector = await self.embedder.embed_query(cleaned)
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=str(conversation_id)),
                ),
                FieldCondition(
                    key="record_type",
                    match=MatchValue(value=MemoryRecordType.TOPIC.value),
                ),
            ]
        )

        response = await client.query_points(
            collection_name=collection_name,
            query=dense_vector,
            using=self.dense_vector_name,
            query_filter=query_filter,
            limit=limit,
            with_payload=False,
            with_vectors=False,
        )
        return [
            (UUID(str(point.id)), _clamp_cosine(point.score))
            for point in response.points
        ]

    async def _query_hybrid_or_dense(
        self,
        *,
        client: AsyncQdrantClient,
        collection_name: str,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        query_filter: Filter,
        limit: int,
        prefetch_limit: int,
    ) -> list[ScoredPoint]:
        if limit <= 0:
            return []

        if sparse_indices and sparse_values:
            response = await client.query_points(
                collection_name=collection_name,
                prefetch=[
                    Prefetch(
                        query=dense_vector,
                        using=self.dense_vector_name,
                        limit=max(prefetch_limit, limit),
                        filter=query_filter,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                        using=self.sparse_vector_name,
                        limit=max(prefetch_limit, limit),
                        filter=query_filter,
                    ),
                ],
                query=RrfQuery(
                    rrf=Rrf(
                        k=get_runtime_config().rag_retrieval.memory_rrf_k,
                        weights=[
                            get_runtime_config().rag_retrieval.memory_rrf_dense_weight,
                            get_runtime_config().rag_retrieval.memory_rrf_sparse_weight,
                        ],
                    )
                ),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        else:
            # Stopword-only query or sparse disabled -> dense-only fallback
            response = await client.query_points(
                collection_name=collection_name,
                query=dense_vector,
                using=self.dense_vector_name,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        return list(response.points)

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def search_memory_for_read(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        query: str,
        *,
        exclude_turn_ids: list[str] | None = None,
        topic_limit: int = 4,
        turn_limit: int = 10,
        prefetch_limit: int = 60,
    ) -> tuple[list[TopicBrief], list[MemoryTurnPointer]]:
        """Concurrently retrieve top topics and older turns using Hybrid Dense + BM25 RRF."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return [], []

        collection_name = settings.user_memory_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return [], []

        dense_vector, sparse_indices, sparse_values = await self._encode_query(
            cleaned_query
        )

        topic_filter = Filter(
            must=[
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=str(conversation_id)),
                ),
                FieldCondition(
                    key="record_type",
                    match=MatchValue(value=MemoryRecordType.TOPIC.value),
                ),
                FieldCondition(
                    key="is_active_branch",
                    match=MatchValue(value=True),
                ),
            ]
        )

        turn_must: list[Any] = [
            FieldCondition(
                key="conversation_id",
                match=MatchValue(value=str(conversation_id)),
            ),
            FieldCondition(
                key="record_type",
                match=MatchValue(value=MemoryRecordType.TURN.value),
            ),
            FieldCondition(
                key="is_active_branch",
                match=MatchValue(value=True),
            ),
        ]
        cleaned_excludes = [
            str(tid).strip() for tid in (exclude_turn_ids or []) if str(tid).strip()
        ]
        turn_must_not: list[Any] | None = (
            [HasIdCondition(has_id=cleaned_excludes)] if cleaned_excludes else None
        )
        turn_filter = Filter(must=turn_must, must_not=turn_must_not)

        topic_points, turn_points = await asyncio.gather(
            self._query_hybrid_or_dense(
                client=client,
                collection_name=collection_name,
                dense_vector=dense_vector,
                sparse_indices=sparse_indices,
                sparse_values=sparse_values,
                query_filter=topic_filter,
                limit=topic_limit,
                prefetch_limit=prefetch_limit,
            ),
            self._query_hybrid_or_dense(
                client=client,
                collection_name=collection_name,
                dense_vector=dense_vector,
                sparse_indices=sparse_indices,
                sparse_values=sparse_values,
                query_filter=turn_filter,
                limit=turn_limit,
                prefetch_limit=prefetch_limit,
            ),
        )

        topics = [
            self._parse_topic_point(point, conversation_id) for point in topic_points
        ]
        turns = [self._parse_turn_point(point) for point in turn_points]
        return topics, turns

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def set_turns_branch_active(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        turn_ids: list[UUID | str],
        *,
        is_active: bool,
    ) -> int:
        """Toggle ``is_active_branch`` payload on Qdrant turn points during branch switches."""
        normalized_ids = list(
            dict.fromkeys(str(UUID(str(tid))) for tid in turn_ids if str(tid).strip())
        )
        if not normalized_ids:
            return 0

        collection_name = settings.user_memory_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return 0

        points_filter = Filter(
            must=[
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=str(conversation_id)),
                ),
                FieldCondition(
                    key="record_type",
                    match=MatchValue(value=MemoryRecordType.TURN.value),
                ),
                HasIdCondition(has_id=normalized_ids),
            ]
        )
        await client.set_payload(
            collection_name=collection_name,
            payload={"is_active_branch": bool(is_active)},
            points=points_filter,
            wait=True,
        )
        return len(normalized_ids)

    @staticmethod
    def _parse_topic_point(
        point: ScoredPoint,
        fallback_conversation_id: UUID,
    ) -> TopicBrief:
        payload: dict[str, Any] = point.payload or {}
        raw_facts = payload.get("structured_facts")
        facts = (
            TopicStructuredFacts.model_validate(raw_facts)
            if isinstance(raw_facts, dict)
            else TopicStructuredFacts()
        )
        raw_conv_id = payload.get("conversation_id")
        conv_id = UUID(str(raw_conv_id)) if raw_conv_id else fallback_conversation_id

        return TopicBrief(
            id=UUID(str(payload.get("topic_id") or point.id)),
            conversation_id=conv_id,
            title=str(payload.get("title") or "Untitled Topic"),
            summary_brief=str(payload.get("summary_brief") or ""),
            structured_facts=facts,
            turn_count=int(payload.get("turn_count") or 0),
            last_turn_index=int(payload.get("last_turn_index") or 0),
            is_active=bool(payload.get("is_active", True)),
            is_current_focus=bool(payload.get("is_current_focus", False)),
            version=max(1, int(payload.get("version") or 1)),
            score=float(point.score) if point.score is not None else None,
            last_touched_at=_parse_iso_datetime(payload.get("last_touched_at")),
        )

    @staticmethod
    def _parse_turn_point(point: ScoredPoint) -> MemoryTurnPointer:
        payload: dict[str, Any] = point.payload or {}
        primary_topic_raw = payload.get("primary_topic_id")
        if not primary_topic_raw:
            topic_ids = payload.get("topic_ids")
            if isinstance(topic_ids, list) and topic_ids:
                primary_topic_raw = topic_ids[0]

        turn_index_raw = payload.get("turn_index")
        turn_index = int(turn_index_raw) if turn_index_raw is not None else None

        return MemoryTurnPointer(
            turn_id=str(payload.get("turn_id") or point.id),
            summary=str(payload.get("summary") or "(no summary)"),
            turn_index=turn_index,
            topic_id=UUID(str(primary_topic_raw)) if primary_topic_raw else None,
            score=float(point.score) if point.score is not None else None,
        )


__all__ = ["PersonalMemoryVectorStore"]
