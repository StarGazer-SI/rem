from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    Prefetch,
    ScoredPoint,
    SparseVector,
    Rrf,
    RrfQuery
)
import json
from typing import Any
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.embeddings.document_embedder import DocumentEmbedder
from modules.rag.retriever.schema import RetrievedChunk
from modules.rag.embeddings.document_vector_store import _build_bm25_encoders
from clients.qdrant_client import qdrant_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from uuid import UUID
import asyncio
from loguru import logger

class DocumentRetriever:
    def __init__(
        self,
        embedder: DocumentEmbedder | None = None,
        collection_name: str | None = None,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "bm25",
        sparse_model_name: str | None = None,
        sparse_enabled: bool | None = None,
    ):
        self.embedder = embedder or DocumentEmbedder()
        self.collection_name = collection_name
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
        if self.sparse_enabled:
            _, self._sparse_query_fn = _build_bm25_encoders(
                model_name=self.sparse_model_name
            )
        else:
            self._sparse_query_fn = None


    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        prefetch_limit: int | None = None,
        document_ids: list[UUID] | None = None,
        chunk_types: list[str] | None = None,
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve document chunk applying Hybrid retrieval[bm25 + semantic] and RRF.

        ``collection_name`` overrides the instance-level collection for this call,
        enabling per-user collection isolation without the pipeline generating
        user_id internally.
        """
        retrieval_cfg = get_runtime_config().rag_retrieval
        effective_top_k = top_k if top_k is not None else retrieval_cfg.doc_default_top_k
        effective_prefetch = (
            prefetch_limit
            if prefetch_limit is not None
            else retrieval_cfg.doc_default_prefetch_limit
        )
        cleaned_query = query.strip()
        if not cleaned_query:
            logger.warning("No query found after stripping the whitespaces.")
            return []

        raw_coll = collection_name if collection_name is not None else self.collection_name
        coll = raw_coll.strip() if isinstance(raw_coll, str) else ""
        if not coll:
            raise ValueError(
                "No Qdrant collection name configured for retrieval. "
                "Pass collection_name or configure DocumentRetriever with one."
            )

        client = qdrant_client()
        if not await client.collection_exists(coll):
            logger.warning(f"No found QDrant collection with name: {coll}")
            return []
        
        # encode dense (+ optional bm25 sparse) query vectors concurrently
        if self._sparse_query_fn is not None:
            dense_vector, (sparse_indices, sparse_values) = await asyncio.gather(
                self.embedder.embed_query(cleaned_query),
                asyncio.to_thread(self._sparse_query_fn, [cleaned_query]),
            )
            indices = sparse_indices[0] if sparse_indices else []
            values = sparse_values[0] if sparse_values else []
        else:
            dense_vector = await self.embedder.embed_query(cleaned_query)
            indices = []
            values = []

        # optional payload filters (backed by qdrant payload indexes)
        query_filter = self._build_filter(
            document_ids=document_ids,
            chunk_types=chunk_types,
        )
        
        if indices:
            logger.info("Query with bm25 keyword + semantic search.")
            response = await client.query_points(
                prefetch=[
                    Prefetch( # dense/semantic search
                        query=dense_vector,
                        using=self.dense_vector_name,
                        limit=effective_prefetch,
                        filter=query_filter,
                    ),
                    Prefetch( # bm25 keyword search
                        query=SparseVector(
                            indices=indices,
                            values=values
                        ),
                        using=self.sparse_vector_name,
                        limit=effective_prefetch,
                        filter=query_filter,
                    ),
                ],
                query=RrfQuery(
                    # apply rrf formula for control (Tier 1 / Tier -1 runtime config)
                    rrf=Rrf(
                        k=retrieval_cfg.doc_rrf_k,
                        weights=[
                            retrieval_cfg.doc_rrf_dense_weight,
                            retrieval_cfg.doc_rrf_sparse_weight,
                        ],
                    )
                ),
                collection_name=coll,
                limit=effective_top_k,
                with_payload=True,
                with_vectors=False,
            )
        else:
            logger.info("Query only with semantic search")
            # fallback if query had only stopwords (empty bm25 vector)
            response = await client.query_points(
                collection_name=coll,
                query=dense_vector,
                using=self.dense_vector_name,
                query_filter=query_filter,
                limit=effective_top_k,
                with_payload=True,
                with_vectors=False,
            )

        return [self._parse_point(point) for point in response.points]


    def _build_filter(
        self,
        document_ids: list[UUID] | None = None,
        chunk_types: list[str] | None = None,
    ) -> Filter | None:
        must: list[FieldCondition] = []
        if document_ids:
            must.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=[str(id) for id in document_ids]),
                )
            )
        if chunk_types:
            must.append(
                FieldCondition(
                    key="chunk_type",
                    match=MatchAny(any=chunk_types),
                )
            )
            
        return Filter(must=must) if must else None
    
    
    def _parse_point(self, point: ScoredPoint) -> RetrievedChunk:
        payload: dict[str, Any] = point.payload or {}

        # Important: LlamaIndex's QdrantVectorStore stores raw node text inside `_node_content` JSON,
        # not as a top-level `content` key.
        content = payload.get("content")
        if not content and isinstance(payload.get("_node_content"), str):
            try:
                content = json.loads(payload["_node_content"]).get("text")
            except json.JSONDecodeError:
                content = None

        content = content or payload.get("embed_text") or ""
        
        raw_asset = payload.get("asset_metadata")
        asset = AssetMetadata.model_validate(raw_asset) if isinstance(raw_asset, dict) else None
        
        return RetrievedChunk(
            chunk_id=UUID(str(point.id)),
            document_id=UUID(payload["document_id"]) if
            payload.get("document_id") else None,
            score=float(point.score),
            chunk_type=payload.get("chunk_type", "text"),
            content=content,
            embed_text=payload.get("embed_text"),
            source=payload.get("source"),
            page=payload.get("page"),
            path=payload.get("path"),
            parent_id=UUID(payload["parent_id"]) if
            payload.get("parent_id") else None,
            prev_id=UUID(payload["prev_id"]) if payload.get("prev_id")
            else None,
            next_id=UUID(payload["next_id"]) if payload.get("next_id")
            else None,
            asset_metadata=asset,
        )
        