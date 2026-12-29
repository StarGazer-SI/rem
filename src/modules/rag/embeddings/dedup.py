# Deduplication Flag Score:
# 1. File has identical content from the ingested document - 100% (Stage 1: exact SHA-256)
# 2. File has nearly similar content from the ingested document - up to 80% (Stage 2: vector cosine)
# 3. File has similar file name from the ingested document - up to 15%
# 4. File has same uploader from the ingested document - 5%

from difflib import SequenceMatcher
import hashlib
from loguru import logger
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from pydantic import BaseModel
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

from clients.qdrant_client import qdrant_client
from core.runtime_config import get_runtime_config
from modules.rag.embeddings.schema import EmbeddedChunk


class DedupResult(BaseModel):
    """Result of exact-match (Stage 1) and near-duplicate (Stage 2) checks."""

    is_duplicate: bool
    match_type: Literal["none", "exact", "near"] = "none"
    score: float = 0.0
    content_hash: str | None = None
    existing_document_id: str | None = None


class Deduplication:
    """Checks whether an incoming document is an exact or near-duplicate in Qdrant.

    Does not run chunking, embedding, upserts, or deletes — only detects duplicates.
    """

    def __init__(
        self,
        collection_name: str | None = None,
        vector_name: str | None = "dense",
        similarity_threshold: float | None = None,
        sample_size: int | None = None,
    ):
        self.collection_name = collection_name
        self.vector_name = vector_name
        self._explicit_similarity_threshold = similarity_threshold
        self._explicit_sample_size = sample_size

    @property
    def similarity_threshold(self) -> float:
        if self._explicit_similarity_threshold is not None:
            return self._explicit_similarity_threshold
        return get_runtime_config().rag_chunking.dedup_similarity_threshold

    @property
    def sample_size(self) -> int:
        if self._explicit_sample_size is not None:
            return self._explicit_sample_size
        return get_runtime_config().rag_chunking.dedup_sample_size


    def _resolve_collection_name(self, collection_name: str | None = None) -> str:
        raw = collection_name if collection_name is not None else self.collection_name
        cleaned = raw.strip() if isinstance(raw, str) else ""
        if not cleaned:
            raise ValueError(
                "No Qdrant collection name configured for deduplication. "
                "Pass collection_name or configure Deduplication with one."
            )
        return cleaned


    def compute_file_hash(self, path: Path | str) -> str:
        """Compute the SHA-256 hex digest of a local file's raw bytes."""
        file_path = Path(path)
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            chunk = f.read(65536)
            while chunk:
                hasher.update(chunk)
                chunk = f.read(65536)
        return hasher.hexdigest()


    async def check_content_matching(
        self,
        path: Path | str | None = None,
        content_hash: str | None = None,
        collection_name: str | None = None,
    ) -> DedupResult:
        """Stage 1: Exact SHA-256 content_hash lookup in Qdrant (100% match)."""
        if content_hash is None:
            if path is None:
                raise ValueError("Provide either 'path' or 'content_hash'.")
            content_hash = self.compute_file_hash(path)

        coll = self._resolve_collection_name(collection_name)
        client = qdrant_client()
        if not await client.collection_exists(coll):
            return DedupResult(is_duplicate=False, content_hash=content_hash)

        records, _ = await client.scroll(
            collection_name=coll,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="content_hash",
                        match=MatchValue(value=content_hash),
                    )
                ]
            ),
            limit=1,
            with_payload=["document_id", "content_hash"],
            with_vectors=False,
        )

        if not records:
            return DedupResult(is_duplicate=False, content_hash=content_hash)

        payload = records[0].payload or {}
        existing_doc_id = payload.get("document_id")
        logger.info(
            "Exact duplicate found (content_hash={}, document_id={}).",
            content_hash,
            existing_doc_id,
        )
        return DedupResult(
            is_duplicate=True,
            match_type="exact",
            score=100.0,
            content_hash=content_hash,
            existing_document_id=str(existing_doc_id) if existing_doc_id else None,
        )


    async def check_vector_similarity(
        self,
        embedded_chunks: list[EmbeddedChunk],
        collection_name: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Stage 2 (up to 80%): Query Qdrant with sampled chunk vectors to score candidate docs."""
        if not embedded_chunks:
            return {}

        coll = self._resolve_collection_name(collection_name)
        client = qdrant_client()
        if not await client.collection_exists(coll):
            return {}

        # Evenly sample up to self.sample_size chunks across the document
        total = len(embedded_chunks)
        if total <= self.sample_size:
            sampled = embedded_chunks
        else:
            step = total / self.sample_size
            sampled = [embedded_chunks[int(i * step)] for i in range(self.sample_size)]

        incoming_doc_ids = {str(emb.chunk.document_id) for emb in embedded_chunks}
        score_sums: dict[str, float] = {}
        candidate_meta: dict[str, dict[str, Any]] = {}

        for emb in sampled:
            response = await client.query_points(
                collection_name=coll,
                query=emb.vectors,
                using=self.vector_name,
                limit=5,
                with_payload=["document_id", "source", "uploader"],
                with_vectors=False,
            )

            # Keep each candidate document's best score for this sampled chunk
            best_for_chunk: dict[str, float] = {}
            for pt in response.points:
                payload = pt.payload or {}
                doc_id = payload.get("document_id")
                if not doc_id:
                    continue
                doc_id_str = str(doc_id)
                if doc_id_str in incoming_doc_ids:
                    continue

                pt_score = max(0.0, min(1.0, float(pt.score)))
                if pt_score > best_for_chunk.get(doc_id_str, 0.0):
                    best_for_chunk[doc_id_str] = pt_score

                if doc_id_str not in candidate_meta:
                    candidate_meta[doc_id_str] = {
                        "source": payload.get("source"),
                        "uploader": payload.get("uploader"),
                    }

            for doc_id_str, best_score in best_for_chunk.items():
                score_sums[doc_id_str] = score_sums.get(doc_id_str, 0.0) + best_score

        num_sampled = len(sampled)
        candidates: dict[str, dict[str, Any]] = {}
        vec_weight = get_runtime_config().rag_chunking.dedup_vector_weight
        for doc_id_str, total_sim in score_sums.items():
            avg_sim = total_sim / num_sampled
            candidates[doc_id_str] = {
                "content_score": avg_sim * vec_weight,
                "source": candidate_meta[doc_id_str]["source"],
                "uploader": candidate_meta[doc_id_str]["uploader"],
            }
        return candidates


    def check_filename_similarity(
        self,
        incoming_source: str | None,
        stored_source: str | None,
    ) -> float:
        """Stage 2 (up to 15%): Compare normalized filename stems."""
        if not incoming_source or not stored_source:
            return 0.0

        incoming_raw = (
            unquote(urlparse(incoming_source).path)
            if incoming_source.startswith(("http://", "https://"))
            else incoming_source
        )
        stored_raw = (
            unquote(urlparse(stored_source).path)
            if stored_source.startswith(("http://", "https://"))
            else stored_source
        )

        incoming_stem = Path(incoming_raw.replace("\\", "/").rsplit("/", 1)[-1]).stem.lower()
        stored_stem = Path(stored_raw.replace("\\", "/").rsplit("/", 1)[-1]).stem.lower()
        if not incoming_stem or not stored_stem:
            return 0.0

        return (
            SequenceMatcher(None, incoming_stem, stored_stem).ratio()
            * get_runtime_config().rag_chunking.dedup_filename_weight
        )


    def check_uploader_match(
        self,
        incoming_uploader: str | None,
        stored_uploader: str | None,
    ) -> float:
        """Stage 2 (5%): Full 5 points when both uploaders are present and match."""
        if not incoming_uploader or not stored_uploader:
            return 0.0
        if incoming_uploader.strip().lower() == stored_uploader.strip().lower():
            return get_runtime_config().rag_chunking.dedup_uploader_weight
        return 0.0


    async def deduplicate(
        self,
        content_hash: str | None = None,
        embedded_chunks: list[EmbeddedChunk] | None = None,
        source: str | None = None,
        uploader: str | None = None,
        collection_name: str | None = None,
    ) -> DedupResult:
        """Run Stage 2 near-duplicate weighted scoring (80% content + 15% filename + 5% uploader)."""
        resolved_hash = content_hash
        if not embedded_chunks:
            return DedupResult(is_duplicate=False, content_hash=resolved_hash)

        incoming_source = source or embedded_chunks[0].chunk.metadata.source
        if resolved_hash is None:
            resolved_hash = embedded_chunks[0].chunk.metadata.content_hash

        candidates = await self.check_vector_similarity(
            embedded_chunks,
            collection_name=collection_name,
        )
        if not candidates:
            return DedupResult(is_duplicate=False, content_hash=resolved_hash)

        best_doc_id: str | None = None
        best_score = 0.0
        for doc_id_str, info in candidates.items():
            total_score = (
                info["content_score"]
                + self.check_filename_similarity(incoming_source, info["source"])
                + self.check_uploader_match(uploader, info["uploader"])
            )
            if total_score > best_score:
                best_score = total_score
                best_doc_id = doc_id_str

        rounded_score = round(best_score, 2)
        if best_doc_id is not None and rounded_score >= self.similarity_threshold:
            logger.info(
                "Near-duplicate found (score={:.2f}%, existing_document_id={}).",
                rounded_score,
                best_doc_id,
            )
            return DedupResult(
                is_duplicate=True,
                match_type="near",
                score=rounded_score,
                content_hash=resolved_hash,
                existing_document_id=best_doc_id,
            )

        return DedupResult(
            is_duplicate=False,
            match_type="none",
            score=rounded_score,
            content_hash=resolved_hash,
            existing_document_id=best_doc_id,
        )
