import asyncio
from collections.abc import Callable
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
    MatchAny,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointIdsList,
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
from modules.mcp_server.tool_retrieval.schema import ToolRetrievalHit
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.embeddings.document_vector_store import _build_bm25_encoders

SparseEncoderFn = Callable[[list[str]], tuple[list[list[int]], list[list[float]]]]

_TOOL_PAYLOAD_INDEXES: tuple[tuple[str, PayloadSchemaType], ...] = (
    ("tool_id", PayloadSchemaType.KEYWORD),
    ("server_id", PayloadSchemaType.KEYWORD),
    ("server_slug", PayloadSchemaType.KEYWORD),
    ("is_enabled_globally", PayloadSchemaType.BOOL),
)

_RRF_K = 60
_RRF_WEIGHTS: list[float] = [1.3, 0.7]


class ToolCatalogVectorStore:
    """Shared Qdrant hybrid vector store (Dense + BM25 RRF) for the MCP tool catalog.

    Design invariants:
    - 1 Qdrant point = 1 MCP tool (`point_id = str(tool.id)`).
    - All reads strictly pre-filter by `tool_id IN authorized_tool_ids` (post-ABAC/RBAC)
      so unauthorized tools can never enter candidate recall.
    - Uses `dense` (COSINE) + `bm25` (Modifier.IDF) with weighted RRF (`k=60, [1.3, 0.7]`)
      and automatic stopword-only dense fallback.
    """

    def __init__(
        self,
        *,
        embedder: DocumentEmbedder | None = None,
        client: AsyncQdrantClient | None = None,
        collection_name: str | None = None,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "bm25",
        sparse_model_name: str | None = None,
        sparse_enabled: bool | None = None,
        sparse_doc_fn: SparseEncoderFn | None = None,
        sparse_query_fn: SparseEncoderFn | None = None,
    ) -> None:
        self.embedder = embedder or DocumentEmbedder()
        self._client = client
        self.collection_name = (
            collection_name or settings.MCP_TOOLS_COLLECTION_NAME
        ).strip()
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
        self._collection_ensured = False

    def is_available(self) -> bool:
        """Return True when an explicit client was injected or Qdrant is enabled & initialized."""
        if self._client is not None:
            return True
        return bool(settings.ENABLE_QDRANT and qdrant_client() is not None)

    def _get_client(self) -> AsyncQdrantClient:
        client = self._client if self._client is not None else qdrant_client()
        if client is None:
            raise RuntimeError("Qdrant async client is not initialized.")
        return client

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
    async def ensure_collection(self, *, vector_size: int | None = None) -> str:
        """Idempotently create the shared MCP tool catalog collection and payload indexes."""
        if self._collection_ensured:
            return self.collection_name

        client = self._get_client()
        if not await client.collection_exists(self.collection_name):
            dim = (
                vector_size
                or self.embedder.dimensions
                or self.embedder.detected_dimensions
            )
            if dim is None or dim <= 0:
                raise ValueError(
                    "Cannot create MCP tool Qdrant collection without EMBEDDING_DIMENSIONS or vector_size."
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
                collection_name=self.collection_name,
                vectors_config=vectors_config,
                sparse_vectors_config=sparse_vectors_config,
            )
            logger.info(
                "Created Qdrant MCP tool catalog collection={} (dim={}, sparse={}).",
                self.collection_name,
                dim,
                self.sparse_enabled,
            )

        for field_name, field_schema in _TOOL_PAYLOAD_INDEXES:
            await client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

        self._collection_ensured = True
        return self.collection_name

    async def _encode_documents(
        self,
        texts: list[str],
    ) -> tuple[list[list[float]], list[SparseVector | None]]:
        """Encode tool retrieval cards concurrently with dense + optional BM25 encoders."""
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
                f"vectors for {len(texts)} tool retrieval cards."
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
        """Encode a model thought query with dense + optional BM25 query encoder."""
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
    async def get_existing_payloads(
        self,
        tool_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        """Return `{tool_id: payload}` for points currently stored in Qdrant."""
        if not tool_ids:
            return {}
        client = self._get_client()
        if not await client.collection_exists(self.collection_name):
            return {}

        records = await client.retrieve(
            collection_name=self.collection_name,
            ids=tool_ids,
            with_payload=True,
            with_vectors=False,
        )
        return {
            str(rec.id): dict(rec.payload or {})
            for rec in (records or [])
            if getattr(rec, "id", None) is not None
        }

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def upsert_tool_points(
        self,
        entries: list[tuple[str, str, dict[str, Any]]],
    ) -> int:
        """Embed retrieval cards and upsert `(tool_id, retrieval_text, payload)` points."""
        if not entries:
            return 0

        texts = [item[1] for item in entries]
        dense_vectors, sparse_vectors = await self._encode_documents(texts)
        await self.ensure_collection(vector_size=len(dense_vectors[0]))

        points = [
            PointStruct(
                id=tool_id,
                vector=self._build_named_vector(dense_vec, sparse_vec),
                payload=payload,
            )
            for (tool_id, _text, payload), dense_vec, sparse_vec in zip(
                entries, dense_vectors, sparse_vectors
            )
        ]
        client = self._get_client()
        await client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def delete_by_tool_ids(self, tool_ids: list[str]) -> int:
        """Delete tool points by their canonical `tool_id` point IDs."""
        cleaned = [str(tid).strip() for tid in tool_ids if str(tid).strip()]
        if not cleaned:
            return 0
        client = self._get_client()
        if not await client.collection_exists(self.collection_name):
            return 0
        await client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=cleaned),
            wait=True,
        )
        return len(cleaned)

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, ConnectionError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        reraise=True,
    )
    async def delete_by_server_id(self, server_id: UUID | str) -> None:
        """Delete all tool points belonging to `server_id`."""
        client = self._get_client()
        if not await client.collection_exists(self.collection_name):
            return
        await client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="server_id",
                            match=MatchValue(value=str(server_id)),
                        )
                    ]
                )
            ),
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
    async def hybrid_search_authorized(
        self,
        *,
        query: str,
        authorized_tool_ids: list[str],
        top_k: int = 12,
    ) -> list[ToolRetrievalHit]:
        """Run pre-filtered Hybrid Dense + BM25 RRF search restricted to `authorized_tool_ids`."""
        if not query.strip() or not authorized_tool_ids:
            return []

        client = self._get_client()
        if not await client.collection_exists(self.collection_name):
            return []

        dense_vec, sparse_indices, sparse_values = await self._encode_query(query)
        auth_filter = Filter(
            must=[
                FieldCondition(
                    key="tool_id",
                    match=MatchAny(any=[str(tid) for tid in authorized_tool_ids]),
                )
            ]
        )

        limit = max(1, min(top_k, len(authorized_tool_ids)))
        if sparse_indices and sparse_values:
            prefetch = [
                Prefetch(
                    query=dense_vec,
                    using=self.dense_vector_name,
                    filter=auth_filter,
                    limit=limit,
                ),
                Prefetch(
                    query=SparseVector(indices=sparse_indices, values=sparse_values),
                    using=self.sparse_vector_name,
                    filter=auth_filter,
                    limit=limit,
                ),
            ]
            response = await client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetch,
                query=RrfQuery(
                    rrf=Rrf(
                        k=get_runtime_config().rag_retrieval.mcp_tool_rrf_k,
                        weights=[
                            get_runtime_config().rag_retrieval.mcp_tool_rrf_dense_weight,
                            get_runtime_config().rag_retrieval.mcp_tool_rrf_sparse_weight,
                        ],
                    )
                ),
                limit=limit,
                with_payload=True,
            )
        else:
            # Stopword-only or sparse-disabled fallback -> dense-only with identical auth filter
            response = await client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using=self.dense_vector_name,
                query_filter=auth_filter,
                limit=limit,
                with_payload=True,
            )

        points: list[ScoredPoint] = list(getattr(response, "points", None) or [])
        hits: list[ToolRetrievalHit] = []
        for pt in points:
            payload = dict(pt.payload or {})
            tid = str(payload.get("tool_id") or pt.id)
            hits.append(
                ToolRetrievalHit(
                    tool_id=tid,
                    tool_name=str(payload.get("tool_name") or ""),
                    server_id=(
                        str(payload["server_id"])
                        if payload.get("server_id") is not None
                        else None
                    ),
                    retrieval_text=str(payload.get("retrieval_text") or ""),
                    rrf_score=float(pt.score or 0.0),
                )
            )
        return hits


__all__ = ["ToolCatalogVectorStore"]
