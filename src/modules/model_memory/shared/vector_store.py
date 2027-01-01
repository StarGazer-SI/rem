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
    FilterSelector,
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
from modules.model_memory.shared.schema import (
    MemoryRecordType,
    TopicBrief,
)
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.document_vector_store import _build_bm25_encoders

SparseEncoderFn = Callable[[list[str]], tuple[list[list[int]], list[list[float]]]]
CollectionNameResolver = Callable[[UUID | str], str]

_MEMORY_PAYLOAD_INDEXES: tuple[tuple[str, PayloadSchemaType], ...] = (
    ("conversation_id", PayloadSchemaType.UUID),
    ("record_type", PayloadSchemaType.KEYWORD),
    ("topic_id", PayloadSchemaType.UUID),
)


def _clamp_cosine(score: float | None) -> float:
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


class TopicMemoryVectorStore:
    """Topic-Only isolated Qdrant vector store shared across Personal and Workspace Topic Buckets.

    Design invariants:
    - Physical tenant isolation via ``collection_name_resolver``:
      - Personal Chat: ``{prefix}_memory_{user_id}``
      - Workspace Chat: ``{prefix}_ws_memory_{workspace_id}``
    - Stores **TOPIC points only** (no per-turn Qdrant vectors; raw turns live in Postgres).
    - Every topic embeds ``title + summary_brief + compact uncompacted preview`` so new topics
      are 100% semantically searchable from Turn 1 before their first compaction.
    - Write-path topic candidate search uses pure dense cosine similarity (calibrated `[0, 1]`).
    - Read-path Dynamic Topic RAG uses Hybrid Dense + BM25 RRF and accepts precomputed shared
      query vectors so the turn query is never embedded twice.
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
        collection_name_resolver: CollectionNameResolver | None = None,
        tenant_payload_key: str = "user_id",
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
        self._collection_name_resolver = (
            collection_name_resolver or settings.user_memory_collection_name
        )
        self.tenant_payload_key = tenant_payload_key
        self._ensured_collections: set[str] = set()

    def resolve_collection_name(self, tenant_id: UUID | str) -> str:
        return self._collection_name_resolver(tenant_id)

    def _get_client(self) -> AsyncQdrantClient:
        return self._client if self._client is not None else qdrant_client()

    def _get_sparse_encoders(
        self,
    ) -> tuple[SparseEncoderFn | None, SparseEncoderFn | None]:
        if not self.sparse_enabled:
            return None, None
        if self._sparse_doc_fn is not None or self._sparse_query_fn is not None:
            return self._sparse_doc_fn, self._sparse_query_fn
        doc_fn, query_fn = _build_bm25_encoders(self.sparse_model_name)
        self._sparse_doc_fn = doc_fn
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
        tenant_id: UUID | str,
        *,
        vector_size: int | None = None,
    ) -> str:
        collection_name = self.resolve_collection_name(tenant_id)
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
                "Created Qdrant topic-only memory collection={} (dim={}, sparse={}).",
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

    async def encode_query(
        self,
        query: str,
    ) -> tuple[list[float], list[int], list[float]]:
        """Encode a query into (dense_vector, sparse_indices, sparse_values) for reuse."""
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

    async def _encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[SparseVector | None]]:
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
        *,
        uncompacted_preview: str = "",
    ) -> UUID:
        """Embed ``title + summary_brief + uncompacted_preview`` and upsert a Topic Bucket point."""
        effective_preview = (uncompacted_preview or "").strip()
        if not effective_preview and topic.uncompacted_turns:
            turn_snippets: list[str] = []
            for t in topic.uncompacted_turns[-4:]:
                if t.speaker_type == "human" and t.user_query:
                    speaker = t.sender_name or "Member"
                    turn_snippets.append(f"{speaker}: {t.user_query.strip()[:240]}")
                elif t.speaker_type == "assistant" and t.assistant_answer:
                    turn_snippets.append(f"Assistant: {t.assistant_answer.strip()[:240]}")
                elif t.user_query or t.assistant_answer:
                    turn_snippets.append(
                        f"User: {(t.user_query or '').strip()[:240]}\n"
                        f"Assistant: {(t.assistant_answer or '').strip()[:240]}"
                    )
            effective_preview = "\n".join(turn_snippets).strip()

        parts = [topic.title.strip()]
        if topic.summary_brief.strip():
            parts.append(topic.summary_brief.strip())
        if effective_preview:
            parts.append(effective_preview[:1600])
        embed_text = "\n\n".join(parts).strip()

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
                self.tenant_payload_key: str(user_id),
                "conversation_id": str(topic.conversation_id),
                "record_type": MemoryRecordType.TOPIC.value,
                "topic_id": str(topic.id),
                "title": topic.title,
                "summary_brief": topic.summary_brief,
                "uncompacted_preview": uncompacted_preview.strip()[:800],
                "turn_count": topic.turn_count,
                "uncompacted_token_est": topic.uncompacted_token_est,
                "last_turn_index": topic.last_turn_index,
                "is_active": topic.is_active,
                "is_current_focus": topic.is_current_focus,
                "version": topic.version,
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
    async def update_topic_flags(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        topic_id: UUID,
        *,
        is_active: bool,
        is_current_focus: bool,
        version: int,
    ) -> None:
        """Update mutable topic payload flags in Qdrant without re-embedding."""
        collection_name = self.resolve_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return

        points_filter = Filter(
            must=[
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=str(conversation_id)),
                ),
                FieldCondition(
                    key="record_type",
                    match=MatchValue(value=MemoryRecordType.TOPIC.value),
                ),
                HasIdCondition(has_id=[str(topic_id)]),
            ]
        )
        await client.set_payload(
            collection_name=collection_name,
            payload={
                "is_active": bool(is_active),
                "is_current_focus": bool(is_current_focus),
                "version": int(version),
            },
            points=points_filter,
            wait=True,
        )

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def delete_conversation_points(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
    ) -> None:
        """Delete ALL Qdrant memory points belonging to a deleted conversation/channel/thread."""
        collection_name = self.resolve_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return

        conv_filter = Filter(
            must=[
                FieldCondition(
                    key="conversation_id",
                    match=MatchValue(value=str(conversation_id)),
                ),
            ]
        )
        await client.delete(
            collection_name=collection_name,
            points_selector=FilterSelector(filter=conv_filter),
            wait=True,
        )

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
        """Pure dense cosine topic search returning calibrated `[0.0, 1.0]` scores."""
        cleaned = text.strip()
        if not cleaned or limit <= 0:
            return []

        collection_name = self.resolve_collection_name(user_id)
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

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def search_topics_for_read(
        self,
        user_id: UUID | str,
        conversation_id: UUID,
        query: str,
        *,
        topic_limit: int = 4,
        prefetch_limit: int = 30,
        precomputed_dense: list[float] | None = None,
        precomputed_sparse_indices: list[int] | None = None,
        precomputed_sparse_values: list[float] | None = None,
    ) -> list[TopicBrief]:
        """Topic-Only Dynamic Topic RAG using Hybrid Dense + BM25 RRF."""
        cleaned_query = query.strip()
        if not cleaned_query or topic_limit <= 0:
            return []

        collection_name = self.resolve_collection_name(user_id)
        client = self._get_client()
        if not await client.collection_exists(collection_name):
            return []

        if precomputed_dense is not None:
            dense_vector = precomputed_dense
            sparse_indices = precomputed_sparse_indices or []
            sparse_values = precomputed_sparse_values or []
        else:
            dense_vector, sparse_indices, sparse_values = await self.encode_query(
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
            ]
        )

        if sparse_indices and sparse_values:
            rag_cfg = get_runtime_config().rag_retrieval
            response = await client.query_points(
                collection_name=collection_name,
                prefetch=[
                    Prefetch(
                        query=dense_vector,
                        using=self.dense_vector_name,
                        limit=max(prefetch_limit, topic_limit),
                        filter=topic_filter,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                        using=self.sparse_vector_name,
                        limit=max(prefetch_limit, topic_limit),
                        filter=topic_filter,
                    ),
                ],
                query=RrfQuery(
                    rrf=Rrf(
                        k=rag_cfg.memory_rrf_k,
                        weights=[
                            rag_cfg.memory_rrf_dense_weight,
                            rag_cfg.memory_rrf_sparse_weight,
                        ],
                    )
                ),
                limit=topic_limit,
                with_payload=True,
                with_vectors=False,
            )
        else:
            response = await client.query_points(
                collection_name=collection_name,
                query=dense_vector,
                using=self.dense_vector_name,
                query_filter=topic_filter,
                limit=topic_limit,
                with_payload=True,
                with_vectors=False,
            )

        return [
            self._parse_topic_point(point, conversation_id)
            for point in response.points
        ]

    @staticmethod
    def _parse_topic_point(
        point: ScoredPoint,
        fallback_conversation_id: UUID,
    ) -> TopicBrief:
        payload: dict[str, Any] = point.payload or {}
        raw_conv_id = payload.get("conversation_id")
        conv_id = UUID(str(raw_conv_id)) if raw_conv_id else fallback_conversation_id

        return TopicBrief(
            id=UUID(str(payload.get("topic_id") or point.id)),
            conversation_id=conv_id,
            title=str(payload.get("title") or "Untitled Topic"),
            summary_brief=str(payload.get("summary_brief") or ""),
            turn_count=int(payload.get("turn_count") or 0),
            uncompacted_token_est=int(payload.get("uncompacted_token_est") or 0),
            last_turn_index=int(payload.get("last_turn_index") or 0),
            is_active=bool(payload.get("is_active", True)),
            is_current_focus=bool(payload.get("is_current_focus", False)),
            version=max(1, int(payload.get("version") or 1)),
            score=float(point.score) if point.score is not None else None,
            last_touched_at=_parse_iso_datetime(payload.get("last_touched_at")),
        )


__all__ = ["TopicMemoryVectorStore", "CollectionNameResolver", "SparseEncoderFn"]
