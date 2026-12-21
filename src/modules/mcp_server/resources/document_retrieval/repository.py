import json
from typing import TYPE_CHECKING, Any
from uuid import UUID

from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, Range
from sqlalchemy.ext.asyncio import AsyncSession

from database.s3_service import S3StorageService
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.retrieval_pipeline.repository import RetrieverRepository
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.schema import RetrievedChunk

if TYPE_CHECKING:
    from modules.rag.retriever.document_reranker import DocumentReranker
    from modules.rag.retriever.document_retriever import DocumentRetriever


def _parse_qdrant_record(point: Any) -> RetrievedChunk:
    """Convert a Qdrant Record / ScoredPoint into a RetrievedChunk."""
    payload: dict[str, Any] = point.payload or {}

    content = payload.get("content")
    if not content and isinstance(payload.get("_node_content"), str):
        try:
            content = json.loads(payload["_node_content"]).get("text")
        except json.JSONDecodeError:
            content = None
    content = content or payload.get("embed_text") or ""

    raw_asset = payload.get("asset_metadata")
    asset = (
        AssetMetadata.model_validate(raw_asset)
        if isinstance(raw_asset, dict)
        else None
    )

    return RetrievedChunk(
        chunk_id=UUID(str(point.id)),
        document_id=UUID(str(payload["document_id"])) if payload.get("document_id") else None,
        score=float(getattr(point, "score", 0.0) or 0.0),
        chunk_type=payload.get("chunk_type", "text"),
        content=content,
        embed_text=payload.get("embed_text"),
        source=payload.get("source"),
        page=payload.get("page"),
        path=payload.get("path"),
        parent_id=UUID(str(payload["parent_id"])) if payload.get("parent_id") else None,
        prev_id=UUID(str(payload["prev_id"])) if payload.get("prev_id") else None,
        next_id=UUID(str(payload["next_id"])) if payload.get("next_id") else None,
        asset_metadata=asset,
    )


class DocumentRetrievalRepository:
    """Qdrant vector retrieval, reranking, and asset hydration access layer."""

    def __init__(
        self,
        qdrant: AsyncQdrantClient | None = None,
        db_session: AsyncSession | None = None,
        retriever: "DocumentRetriever | None" = None,
        reranker: "DocumentReranker | None" = None,
        s3_service: S3StorageService | None = None,
        collection_name: str | None = None,
    ):
        self._qdrant = qdrant
        self._db_session = db_session
        self._retriever = retriever
        self._reranker = reranker
        self._s3_service = s3_service
        self._collection_name = collection_name or (
            getattr(retriever, "collection_name", None) if retriever else None
        )

    @property
    def collection_name(self) -> str | None:
        """Configured fallback Qdrant collection name, if any."""
        return self._collection_name

    def _resolve_collection_name(self, collection_name: str | None) -> str:
        raw = collection_name if collection_name is not None else self._collection_name
        coll = raw.strip() if isinstance(raw, str) else ""
        if not coll:
            raise RuntimeError(
                "No Qdrant collection name configured. Pass collection_name or "
                "configure the repository with one."
            )
        return coll

    async def get_qdrant_chunks_by_ids(
        self,
        chunk_ids: list[UUID],
        user_id: UUID | None = None,
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Batch-fetch chunks from Qdrant by point ID while preserving requested order.

        User isolation is enforced primarily via the per-user ``collection_name``.
        When ``user_id`` is also provided, any record whose payload carries a
        conflicting ``user_id`` is rejected as defense-in-depth.
        """
        if not chunk_ids:
            return []
        if self._qdrant is None:
            raise RuntimeError("Qdrant client was not provided to DocumentRetrievalRepository.")
        coll = self._resolve_collection_name(collection_name)

        if not await self._qdrant.collection_exists(coll):
            logger.warning("Qdrant collection '%s' does not exist.", coll)
            return []

        records = await self._qdrant.retrieve(
            collection_name=coll,
            ids=[str(cid) for cid in chunk_ids],
            with_payload=True,
            with_vectors=False,
        )
        by_id: dict[UUID, RetrievedChunk] = {}
        expected_uid = str(user_id) if user_id is not None else None
        for rec in records:
            payload = rec.payload or {}
            rec_uid = payload.get("user_id")
            if (
                expected_uid is not None
                and rec_uid is not None
                and str(rec_uid) != expected_uid
            ):
                logger.warning(
                    "Skipping chunk '%s' from collection '%s' due to user_id mismatch.",
                    rec.id,
                    coll,
                )
                continue
            chunk = _parse_qdrant_record(rec)
            by_id[chunk.chunk_id] = chunk

        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def hybrid_search_chunks(
        self,
        query: str,
        top_k: int,
        document_ids: list[UUID] | None = None,
        chunk_types: list[str] | None = None,
        collection_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run Hybrid Search (dense + BM25 + RRF) with oversampling for deduplication.

        ``collection_name`` is derived from ``user_id`` at the service layer
        (per-user collection isolation). The repository does not generate
        user_id or collection_name internally.
        """
        if self._retriever is None:
            raise RuntimeError("DocumentRetriever was not provided to DocumentRetrievalRepository.")
        coll = self._resolve_collection_name(collection_name)

        candidate_limit = max(top_k * 3, 15)
        return await self._retriever.retrieve(
            query=query,
            top_k=candidate_limit,
            prefetch_limit=candidate_limit,
            document_ids=document_ids,
            chunk_types=chunk_types,
            collection_name=coll,
        )

    async def rerank_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        max_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks using the calibrated DocumentReranker."""
        if not chunks:
            return []
        if self._reranker is None:
            return chunks[:max_k]

        return await self._reranker.rerank(
            query=query,
            documents=chunks,
            max_k=max_k,
        )

    async def hydrate_chunks(
        self,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Attach presigned S3 image URLs and Postgres DuckDB tabular schemas."""
        if not chunks:
            return []

        retriever_repo = (
            RetrieverRepository(db=self._db_session)
            if self._db_session is not None
            else None
        )
        hydrator = AssetHydrator(
            retriever_repo=retriever_repo,
            s3=self._s3_service,
        )
        return await hydrator.hydrate(chunks)

    async def scroll_document_chunks(
        self,
        *,
        document_id: UUID,
        user_id: UUID | None = None,
        collection_name: str | None = None,
        page_start: int | None = None,
        page_end: int | None = None,
        limit: int = 120,
    ) -> list[RetrievedChunk]:
        """Scroll indexed Qdrant chunks for a single document (optionally bounded by page range)."""
        if self._qdrant is None:
            raise RuntimeError("Qdrant client was not provided to DocumentRetrievalRepository.")
        coll = self._resolve_collection_name(collection_name)

        if not await self._qdrant.collection_exists(coll):
            return []

        must_conditions: list[Any] = [
            FieldCondition(
                key="document_id",
                match=MatchValue(value=str(document_id)),
            )
        ]
        if page_start is not None or page_end is not None:
            must_conditions.append(
                FieldCondition(
                    key="page",
                    range=Range(
                        gte=page_start if page_start is not None else 1,
                        lte=page_end if page_end is not None else 10_000,
                    ),
                )
            )

        points, _ = await self._qdrant.scroll(
            collection_name=coll,
            scroll_filter=Filter(must=must_conditions),
            limit=max(1, min(limit, 250)),
            with_payload=True,
            with_vectors=False,
        )
        expected_uid = str(user_id) if user_id is not None else None
        results: list[RetrievedChunk] = []
        for rec in points:
            payload = rec.payload or {}
            rec_uid = payload.get("user_id")
            if expected_uid is not None and rec_uid is not None and str(rec_uid) != expected_uid:
                continue
            results.append(_parse_qdrant_record(rec))

        results.sort(
            key=lambda c: (
                c.page if c.page is not None else 0,
                (c.path or "").lower(),
                str(c.chunk_id),
            )
        )
        return results
