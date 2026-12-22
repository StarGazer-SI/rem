from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from tenacity import wait_none

from clients.reranker_client import RerankerTransientError
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.retriever.calibration import RerankerAnchors
import modules.rag.retriever.document_reranker as reranker_mod
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.schema import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def make_chunk(
    *,
    content: str = "Sample chunk content",
    score: float = 0.03,
    path: str | None = "Section A",
    chunk_type: str = "text",
    with_asset: bool = False,
) -> RetrievedChunk:
    asset = (
        AssetMetadata(
            bbox=[10, 20, 300, 400],
            asset_id="doc_abc123def456_001",
            asset_key="s3://bucket/rag/assets/doc/doc_abc123def456_001.png",
        )
        if with_asset
        else None
    )
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=score,
        chunk_type=chunk_type,
        content=content,
        source="s3://bucket/rag/document/sample.pdf",
        page=1,
        path=path,
        asset_metadata=asset,
    )


def make_rerank_response(items: list[tuple[int, float]]) -> SimpleNamespace:
    return SimpleNamespace(
        results=[{"index": idx, "relevance_score": score} for idx, score in items]
    )


@pytest.fixture
def mock_reranker_client(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Replace reranker_client and calibrate_reranker with offline mocks and disable retry sleep."""
    mock = AsyncMock()
    monkeypatch.setattr(reranker_mod, "reranker_client", mock)
    monkeypatch.setattr(reranker_mod, "calibrate_reranker", AsyncMock(return_value=None))
    monkeypatch.setattr(DocumentReranker._call_reranker.retry, "wait", wait_none())
    return mock


@pytest.fixture
def reranker(mock_reranker_client: AsyncMock) -> DocumentReranker:
    return DocumentReranker()


# ---------------------------------------------------------------------------
# rerank: Happy Paths, Index Alignment, Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentRerankerRerank:
    async def test_happy_reranks_skips_empty_prepends_path_and_preserves_metadata(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
    ) -> None:
        c_empty = make_chunk(content="   \n\t ", path="Ignored")
        c_no_path = make_chunk(content="Plain body text", path=None, score=0.025)
        c_with_path = make_chunk(
            content="Quarterly revenue grew 20%",
            path="Dashboard > Q4 Summary",
            chunk_type="table",
            score=0.020,
            with_asset=True,
        )
        c_low = make_chunk(content="Unrelated footer note", path="Footer", score=0.015)

        # Provider returns out-of-order scores: index 1 (c_with_path) highest, index 0 second, index 2 below drop-off
        mock_reranker_client.return_value = make_rerank_response(
            [(0, 0.72), (1, 0.94), (2, 0.25)]
        )

        results = await reranker.rerank(
            "  Q4 revenue growth  ",
            [c_empty, c_no_path, c_with_path, c_low],
        )

        # Stripped query + formatted texts sent with empty chunk skipped
        mock_reranker_client.assert_awaited_once_with(
            query="Q4 revenue growth",
            documents=[
                "Plain body text",
                "Dashboard > Q4 Summary\nQuarterly revenue grew 20%",
                "Footer\nUnrelated footer note",
            ],
            top_k=3,
        )

        # Sorted descending, c_low (0.25 < 0.30) dropped, metadata preserved, originals unmutated
        assert [r.chunk_id for r in results] == [c_with_path.chunk_id, c_no_path.chunk_id]
        assert results[0].score == pytest.approx(0.94)
        assert results[0].asset_metadata == c_with_path.asset_metadata
        assert results[0].content == "Quarterly revenue grew 20%"
        assert results[1].score == pytest.approx(0.72)
        assert c_with_path.score == pytest.approx(0.020)

    @pytest.mark.parametrize("blank_query", ["", "   \n\t  "])
    async def test_edge_blank_query_or_empty_docs_skips_api_call(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
        blank_query: str,
    ) -> None:
        assert await reranker.rerank(blank_query, [make_chunk()]) == []
        assert await reranker.rerank("valid query", []) == []
        assert await reranker.rerank("valid query", [make_chunk(content="   ")]) == []
        mock_reranker_client.assert_not_awaited()

    async def test_edge_ignores_out_of_range_indices_and_none_results(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
    ) -> None:
        c1 = make_chunk(content="Valid chunk")
        mock_reranker_client.return_value = make_rerank_response(
            [(-1, 0.99), (0, 0.85), (99, 0.95)]
        )

        results = await reranker.rerank("query", [c1])
        assert len(results) == 1
        assert results[0].chunk_id == c1.chunk_id
        assert results[0].score == pytest.approx(0.85)

        mock_reranker_client.return_value = SimpleNamespace(results=None)
        assert await reranker.rerank("query", [c1]) == []

    async def test_happy_normalizes_compressed_model_scores_using_calibrated_anchors(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Simulate a low-magnitude reranker (neg=0.022, pos=0.160) with fixed defaults (min=0.30, ratio=0.50)
        monkeypatch.setattr(
            reranker_mod,
            "calibrate_reranker",
            AsyncMock(return_value=RerankerAnchors(neg_anchor=0.022, pos_anchor=0.160)),
        )
        c_best = make_chunk(content="Sanity Studio serves as the CMS")
        c_good = make_chunk(content="Sanity Studio is the control panel")
        c_tangential = make_chunk(content="Sanity CDN caches images")
        c_off = make_chunk(content="Unrelated footer note")

        mock_reranker_client.return_value = make_rerank_response(
            [(0, 0.1608), (1, 0.1034), (2, 0.0897), (3, 0.0230)]
        )

        results = await reranker.rerank(
            "What is Sanity Studio?",
            [c_best, c_good, c_tangential, c_off],
        )

        # c_best -> 1.00, c_good -> 0.59 (passes >= 0.50), c_tangential -> 0.491 (< 0.50), c_off -> 0.007 (< 0.30)
        assert [r.chunk_id for r in results] == [c_best.chunk_id, c_good.chunk_id]
        assert results[0].score == pytest.approx(1.0)
        assert 0.55 < results[1].score < 0.65


# ---------------------------------------------------------------------------
# Retries & RRF Fallback
# ---------------------------------------------------------------------------


@pytest.mark.anyio
class TestDocumentRerankerRetriesAndFallback:
    async def test_happy_retries_transient_errors_and_recovers(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
    ) -> None:
        c1 = make_chunk(content="Recovered chunk")
        mock_reranker_client.side_effect = [
            RerankerTransientError("Connection timed out"),
            RerankerTransientError("429 Too Many Requests"),
            make_rerank_response([(0, 0.91)]),
        ]

        results = await reranker.rerank("query", [c1])

        assert len(results) == 1
        assert results[0].score == pytest.approx(0.91)
        assert mock_reranker_client.await_count == 3

    async def test_sad_exhausted_retries_falls_back_to_rrf_chunks_preserving_low_rrf_scores(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
    ) -> None:
        mock_reranker_client.side_effect = RerankerTransientError("503 Service Unavailable")
        # Typical RRF scores (k=60) are ~0.015-0.032 (well below min_score=0.30)
        chunks = [
            make_chunk(content=f"RRF chunk {i}", score=0.032 - i * 0.002)
            for i in range(5)
        ]

        results = await reranker.rerank("query", chunks, max_k=3)

        assert mock_reranker_client.await_count == 4
        assert [r.chunk_id for r in results] == [c.chunk_id for c in chunks[:3]]
        assert results[0].score == pytest.approx(0.032)

    async def test_sad_non_retryable_error_falls_back_immediately_without_retrying(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
    ) -> None:
        mock_reranker_client.side_effect = PermissionError("401 invalid api key")
        c1 = make_chunk(content="Fallback doc", score=0.028)

        results = await reranker.rerank("query", [c1])

        assert mock_reranker_client.await_count == 1
        assert len(results) == 1
        assert results[0].chunk_id == c1.chunk_id

    async def test_disabled_reranker_preserves_rrf_order_without_api_call(
        self,
        reranker: DocumentReranker,
        mock_reranker_client: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(reranker_mod.settings, "RERANKER_ENABLED", False)
        chunks = [
            make_chunk(content=f"RRF chunk {i}", score=0.03 - i * 0.005)
            for i in range(4)
        ]

        results = await reranker.rerank("query", chunks, max_k=2)

        mock_reranker_client.assert_not_awaited()
        assert [r.chunk_id for r in results] == [chunks[0].chunk_id, chunks[1].chunk_id]

    async def test_init_reads_settings_dynamically_at_instantiation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from core.runtime_config import runtime_config_store

        dynamic = DocumentReranker()
        try:
            runtime_config_store.apply_overrides(
                version=1,
                overrides={
                    "rag.reranker": {"min_score": 0.65, "relative_ratio": 0.75}
                },
                hydrated=True,
            )
            # Even an already-instantiated reranker (e.g. FastMCP Shared) hot-reloads live
            assert dynamic.min_score == 0.65
            assert dynamic.relative_ratio == 0.75
        finally:
            runtime_config_store.reset_to_defaults()


# ---------------------------------------------------------------------------
# return_top_k: Thresholds, Relative Drop-off, max_k, and Token Budget
# ---------------------------------------------------------------------------


class TestDocumentRerankerReturnTopK:
    def test_enforces_min_score_and_relative_dropoff_with_early_break(
        self, reranker: DocumentReranker
    ) -> None:
        # top_score = 0.90 -> min_relative_score = 0.45
        c1 = make_chunk(content="best", score=0.90)
        c2 = make_chunk(content="exact relative boundary", score=0.45)
        c3 = make_chunk(content="below relative boundary", score=0.44)
        c4 = make_chunk(content="below min score", score=0.25)

        results = reranker.return_top_k([c1, c2, c3, c4])
        assert [r.chunk_id for r in results] == [c1.chunk_id, c2.chunk_id]

    def test_returns_empty_when_top_chunk_below_min_score(
        self, reranker: DocumentReranker
    ) -> None:
        c1 = make_chunk(content="irrelevant 1", score=0.29)
        c2 = make_chunk(content="irrelevant 2", score=0.10)

        assert reranker.return_top_k([c1, c2]) == []
        # Exact 0.30 boundary passes
        c_edge = make_chunk(content="borderline", score=0.30)
        assert [r.chunk_id for r in reranker.return_top_k([c_edge])] == [c_edge.chunk_id]

    def test_enforces_max_k_and_token_budget_while_keeping_first_oversized_chunk(
        self, reranker: DocumentReranker
    ) -> None:
        # 1. max_k cap
        many = [make_chunk(content="short", score=0.90) for _ in range(10)]
        assert len(reranker.return_top_k(many, max_k=4)) == 4

        # 2. token_budget stops before overflowing on chunk #2
        chunk_text = "word " * 40  # ~40 tokens
        c1 = make_chunk(content=chunk_text, score=0.95)
        c2 = make_chunk(content=chunk_text, score=0.90)
        c3 = make_chunk(content=chunk_text, score=0.85)
        bounded = reranker.return_top_k([c1, c2, c3], token_budget=60)
        assert [r.chunk_id for r in bounded] == [c1.chunk_id]

        # 3. Single oversized #1 chunk is still kept (never drops to empty if it passed score)
        oversized = make_chunk(content="token " * 100, score=0.98)
        kept = reranker.return_top_k([oversized], token_budget=10)
        assert [r.chunk_id for r in kept] == [oversized.chunk_id]

    def test_apply_score_threshold_false_keeps_rrf_chunks_within_budget_and_max_k(
        self, reranker: DocumentReranker
    ) -> None:
        rrf_chunks = [make_chunk(content="rrf body", score=0.02) for _ in range(5)]
        results = reranker.return_top_k(
            rrf_chunks, max_k=3, token_budget=3000, apply_score_threshold=False
        )
        assert len(results) == 3
