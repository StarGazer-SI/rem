import asyncio
import json
from typing import Any
from uuid import UUID

from loguru import logger
from openai import AsyncOpenAI

from clients.openai_client import get_llm_client, parse_structured_completion
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.rag.corrective_retrieval.manifest import SourceManifestBuilder
from modules.rag.corrective_retrieval.schema import (
    CRAGRewriteDecision,
    CorrectiveRetrievalResult,
    SourceManifest,
)
from modules.rag.retriever.schema import RetrievedChunk

_CRAG_REWRITE_SYSTEM_PROMPT = (
    "You are a precision search query corrector for a document retrieval engine.\n"
    "The initial search for the user's query returned weak or empty results, even though "
    "documents exist in scope.\n"
    "Inspect the user's query, optional recent conversation hints, and the Available Sources "
    "(filenames, section headings, chart titles, and spreadsheet table columns).\n"
    "Rules:\n"
    "1. Set `source_match_likely=false` ONLY when the user's query is clearly unrelated to ALL "
    "available sources (e.g., asking about an unrelated domain or absent document).\n"
    "2. When `source_match_likely=true`, generate 2 to 3 sharp, concrete search queries that "
    "translate the user's ambiguous phrasing into exact domain vocabulary, section titles, "
    "chart labels, or column names present in the Available Sources.\n"
    "3. Keep each rewritten query concise (<= 16 words) and distinct."
)


class CorrectiveRetriever:
    """Bounded Corrective RAG (CRAG) gate + Manifest-CAG orchestrator.

    Reusable across Phase 1 personal chat (`SingleStepRouter`, `MultiStepRouter`,
    `AgenticRouter`) and Phase 2+ workspace agents:
    - Evaluates initial retrieval confidence (`high` vs `ambiguous`/`empty`).
    - Strictly capped at ``max_rewrites`` (default ``settings.CRAG_MAX_REWRITES = 1``)
      so off-topic questions about non-existent sources NEVER spin in a rewrite loop.
    - Short-circuits cleanly when ``source_match_likely=False``.
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        model_name: str | None = None,
        manifest_builder: SourceManifestBuilder | None = None,
        min_confidence: float | None = None,
        max_rewrites: int | None = None,
    ) -> None:
        cfg = get_runtime_config()
        self._client = client
        self.model_name = model_name or cfg.models_active.resolved_router_model
        self.manifest_builder = manifest_builder or SourceManifestBuilder()
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(cfg.rag_reranker.crag_min_confidence)
        )
        self.max_rewrites = (
            max_rewrites
            if max_rewrites is not None
            else max(0, int(cfg.rag_reranker.crag_max_rewrites))
        )

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = get_llm_client()
        return self._client

    def needs_correction(self, chunks: list[RetrievedChunk]) -> bool:
        """Return True when retrieval returned empty or below confidence threshold."""
        if not chunks:
            return True
        top_score = max(float(c.score or 0.0) for c in chunks)
        return top_score < self.min_confidence

    async def _rewrite_query_llm(
        self,
        *,
        query: str,
        manifest: SourceManifest,
        recent_turn_hints: list[str] | None = None,
    ) -> CRAGRewriteDecision:
        payload: dict[str, Any] = {
            "user_query": query,
            "available_sources": manifest.to_prompt_block(),
        }
        if recent_turn_hints:
            payload["recent_turns"] = recent_turn_hints[-3:]

        parsed, raw = await parse_structured_completion(
            self._get_client(),
            model=self.model_name,
            messages=[
                {"role": "system", "content": _CRAG_REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format=CRAGRewriteDecision,
            fallback_system_instruction=(
                f"{_CRAG_REWRITE_SYSTEM_PROMPT}\n"
                'Return ONLY JSON with keys: "source_match_likely", "rewritten_queries", "reason".'
            ),
            temperature=get_runtime_config().rag_reranker.crag_rewrite_temperature,
            max_tokens=get_runtime_config().rag_reranker.crag_rewrite_max_tokens,
            timeout=get_runtime_config().rag_reranker.crag_rewrite_timeout_sec,
        )
        if isinstance(parsed, CRAGRewriteDecision):
            return parsed

        if raw:
            try:
                data = json.loads(raw.strip())
                return CRAGRewriteDecision.model_validate(data)
            except Exception:
                pass
        return CRAGRewriteDecision(
            source_match_likely=True,
            rewritten_queries=[query],
            reason="fallback_original_query",
        )

    async def evaluate_and_correct(
        self,
        *,
        query: str,
        initial_chunks: list[RetrievedChunk],
        user_id: UUID | None,
        document_ids: list[UUID] | None,
        retriever: Any,
        reranker: Any,
        hydrator: Any,
        manifest: SourceManifest | None = None,
        recent_turn_hints: list[str] | None = None,
        collection_name: str | None = None,
        workspace_id: UUID | None = None,
        retrieve_top_k: int = 12,
        rerank_max_k: int = 8,
        rerank_token_budget: int = 3000,
    ) -> CorrectiveRetrievalResult:
        """Grade initial chunks and execute at most ``max_rewrites`` bounded CRAG pass."""
        resolved_coll: str | None = collection_name
        if not resolved_coll:
            if workspace_id is not None:
                resolved_coll = settings.workspace_collection_name(workspace_id)
            elif user_id is not None:
                resolved_coll = settings.user_collection_name(user_id)

        resolved_manifest = manifest
        if (
            resolved_manifest is None
            and (user_id is not None or workspace_id is not None)
            and document_ids
        ):
            resolved_manifest = await self.manifest_builder.build(
                user_id=user_id,
                document_ids=document_ids,
                collection_name=resolved_coll,
                workspace_id=workspace_id,
            )
        resolved_manifest = resolved_manifest or SourceManifest()

        if not document_ids or (user_id is None and workspace_id is None) or not resolved_coll:
            return CorrectiveRetrievalResult(
                chunks=initial_chunks,
                grade="high" if initial_chunks else "empty",
                rewrites_used=0,
                manifest=resolved_manifest,
            )

        if not settings.CRAG_ENABLED or self.max_rewrites < 1 or not self.needs_correction(initial_chunks):
            return CorrectiveRetrievalResult(
                chunks=initial_chunks,
                grade="high" if initial_chunks else "empty",
                rewrites_used=0,
                manifest=resolved_manifest,
            )

        # Single bounded corrective rewrite pass (CRAG_MAX_REWRITES = 1)
        try:
            decision = await self._rewrite_query_llm(
                query=query,
                manifest=resolved_manifest,
                recent_turn_hints=recent_turn_hints,
            )
        except Exception as exc:
            logger.warning(
                "CRAG query rewrite failed ({}: {}); keeping initial retrieval result.",
                type(exc).__name__,
                exc,
            )
            return CorrectiveRetrievalResult(
                chunks=initial_chunks,
                grade="ambiguous" if initial_chunks else "empty",
                rewrites_used=0,
                manifest=resolved_manifest,
            )

        if not decision.source_match_likely:
            logger.info("CRAG determined query is off-topic relative to available sources; short-circuiting.")
            return CorrectiveRetrievalResult(
                chunks=initial_chunks,
                grade="off_topic" if not initial_chunks else "ambiguous",
                rewrites_used=1,
                source_match_likely=False,
                manifest=resolved_manifest,
            )

        cleaned_queries = list(
            dict.fromkeys(
                q.strip()
                for q in decision.rewritten_queries
                if isinstance(q, str) and q.strip()
            )
        )[:3]
        if not cleaned_queries:
            return CorrectiveRetrievalResult(
                chunks=initial_chunks,
                grade="ambiguous" if initial_chunks else "empty",
                rewrites_used=1,
                manifest=resolved_manifest,
            )

        coll = resolved_coll
        sem = asyncio.Semaphore(3)

        async def _search_one(q: str) -> list[RetrievedChunk]:
            async with sem:
                return await retriever.retrieve(
                    query=q,
                    top_k=retrieve_top_k,
                    document_ids=document_ids,
                    collection_name=coll,
                )

        batches = await asyncio.gather(
            *(_search_one(q) for q in cleaned_queries),
            return_exceptions=True,
        )

        best_by_id: dict[UUID, RetrievedChunk] = {c.chunk_id: c for c in initial_chunks}
        for batch in batches:
            if isinstance(batch, Exception):
                logger.warning(
                    "CRAG rewritten retrieval failed ({}: {}).",
                    type(batch).__name__,
                    batch,
                )
                continue
            for chunk in batch:
                existing = best_by_id.get(chunk.chunk_id)
                if existing is None or (chunk.score or 0.0) > (existing.score or 0.0):
                    best_by_id[chunk.chunk_id] = chunk

        merged = sorted(
            best_by_id.values(),
            key=lambda c: float(c.score or 0.0),
            reverse=True,
        )
        if not merged:
            return CorrectiveRetrievalResult(
                chunks=[],
                grade="empty",
                rewrites_used=1,
                rewritten_queries=cleaned_queries,
                manifest=resolved_manifest,
            )

        rerank_query = f"{query} ({'; '.join(cleaned_queries)})"
        reranked = await reranker.rerank(
            query=rerank_query,
            documents=merged,
            max_k=rerank_max_k,
            token_budget=rerank_token_budget,
        )
        # Soft fallback: if reranker threshold cut everything despite a manifest match,
        # keep top 3 fused candidates so the model can inspect them rather than going blind.
        if not reranked and merged:
            reranked = merged[: min(3, rerank_max_k)]

        hydrated = await hydrator.hydrate(reranked) if reranked else []
        return CorrectiveRetrievalResult(
            chunks=hydrated,
            grade="corrected" if hydrated else "empty",
            rewrites_used=1,
            rewritten_queries=cleaned_queries,
            manifest=resolved_manifest,
        )
