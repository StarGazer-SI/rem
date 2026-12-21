from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import openpyxl
from openpyxl.chart import BarChart, LineChart, Reference
import pytest

from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.resources.document_retrieval.repository import (
    DocumentRetrievalRepository,
)
from modules.mcp_server.resources.document_retrieval.service import (
    DocumentRetrievalService,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.personal_chat.agent.orchestrator import format_client_step_event
from modules.rag.chunkings.tabular_chunker import TabularChunker
from modules.rag.corrective_retrieval import (
    CRAGRewriteDecision,
    CorrectiveRetriever,
    DocumentManifestEntry,
    SourceManifest,
    SourceManifestBuilder,
    SourceTableSummary,
)
from modules.rag.retriever.schema import RetrievedChunk


# =====================================================================
# 1. Excel Native Chart Resolution (Fixes Raw `$B$1:$BC` Bug)
# =====================================================================


def test_tabular_chunker_resolves_vertical_and_wide_horizontal_chart_values(
    tmp_path: Path,
) -> None:
    wb = openpyxl.Workbook()

    # Sheet 1: Quarterly Revenue vertical BarChart
    ws1 = wb.active
    ws1.title = "Quarterly"
    ws1.append(["Quarter", "Revenue", "Profit"])
    ws1.append(["Q1 2026", 120000, 30000])
    ws1.append(["Q2 2026", 145000, 41000])
    ws1.append(["Q3 2026", 162000, 48000])
    ws1.append(["Q4 2026", 190000, 62000])

    bar = BarChart()
    bar.title = "Quarterly Revenue vs Profit"
    cats = Reference(ws1, min_col=1, min_row=2, max_row=5)
    vals = Reference(ws1, min_col=2, max_col=3, min_row=1, max_row=5)
    bar.add_data(vals, titles_from_data=True)
    bar.set_categories(cats)
    ws1.add_chart(bar, "E2")

    # Sheet 2: Wide 54-column horizontal LineChart (B1:BC2 — reproduces `$B$1:$BC`)
    ws2 = wb.create_sheet("Monthly Trend")
    ws2.cell(row=1, column=1, value="Metric")
    ws2.cell(row=2, column=1, value="Monthly Sales")
    for idx in range(1, 55):  # Columns B (2) through BC (55)
        ws2.cell(row=1, column=idx + 1, value=f"M{idx:02d}")
        ws2.cell(row=2, column=idx + 1, value=1000 + idx * 50)

    line = LineChart()
    line.title = "54-Month Sales Trajectory"
    h_cats = Reference(ws2, min_col=2, max_col=55, min_row=1, max_row=1)
    h_vals = Reference(ws2, min_col=1, max_col=55, min_row=2, max_row=2)
    line.add_data(h_vals, from_rows=True, titles_from_data=True)
    line.set_categories(h_cats)
    ws2.add_chart(line, "B5")

    xlsx_path = tmp_path / "financial_charts.xlsx"
    wb.save(xlsx_path)

    chunker = TabularChunker(
        recalc_formulas=False,
        extract_images=False,
        duckdb_path=None,
    )
    chunks = chunker.chunk(document_id=uuid4(), path=xlsx_path)

    chart_chunks = [c for c in chunks if c.metadata.path and "> Chart >" in c.metadata.path]
    assert len(chart_chunks) == 2

    q_chart = next(c for c in chart_chunks if "Quarterly Revenue vs Profit" in (c.content or ""))
    assert "Q1 2026" in q_chart.content
    assert "190,000" in q_chart.content
    assert "Revenue" in q_chart.content
    assert "Profit" in q_chart.content
    assert "max=190,000 (Q4 2026)" in q_chart.content
    assert "$B$" not in q_chart.content
    assert "Data ranges:" not in q_chart.content

    m_chart = next(c for c in chart_chunks if "54-Month Sales Trajectory" in (c.content or ""))
    assert "54 points" in m_chart.content
    assert "M01" in m_chart.content
    assert "M54" in m_chart.content
    assert "max=3,700 (M54)" in m_chart.content
    assert "$B$1:$BC" not in m_chart.content
    assert "intermediate points omitted" in m_chart.content


# =====================================================================
# 2. Bounded CRAG (Rewrite Recovery, Off-Topic Short-Circuit & High-Hit Skip)
# =====================================================================


@pytest.mark.asyncio
async def test_corrective_retriever_rewrites_ambiguous_query_and_short_circuits_off_topic() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    found_chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        score=0.88,
        chunk_type="text",
        content="Employees are eligible for 20 days of annual leave after probation.",
        page=4,
        path="HR Policy > Annual Leave",
    )

    manifest = SourceManifest(
        documents=[
            DocumentManifestEntry(
                document_id=doc_id,
                filename="HR_Handbook_2026.pdf",
                file_type="pdf",
                page_count=12,
                headings=["HR Policy > Remote Work", "HR Policy > Annual Leave"],
                tables=[
                    SourceTableSummary(
                        sheet_name="Leave",
                        duckdb_table_name="tbl_leave",
                        row_count=10,
                        columns=["role", "days"],
                    )
                ],
            )
        ]
    )
    assert "HR_Handbook_2026.pdf" in manifest.to_prompt_block()
    assert "tbl_leave" in manifest.to_prompt_block()

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[found_chunk])
    reranker = MagicMock()
    reranker.rerank = AsyncMock(return_value=[found_chunk])
    hydrator = MagicMock()
    hydrator.hydrate = AsyncMock(return_value=[found_chunk])

    corrector = CorrectiveRetriever(client=MagicMock(), min_confidence=0.45, max_rewrites=1)

    # Case A: High-confidence initial hit -> skips CRAG completely (0 rewrites, 0 latency)
    res_high = await corrector.evaluate_and_correct(
        query="Annual leave days",
        initial_chunks=[found_chunk],
        user_id=user_id,
        document_ids=[doc_id],
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        manifest=manifest,
    )
    assert res_high.grade == "high"
    assert res_high.rewrites_used == 0
    retriever.retrieve.assert_not_awaited()

    # Case B: Ambiguous query with 0 initial chunks -> 1 bounded CRAG rewrite recovers chunk!
    with patch.object(
        corrector,
        "_rewrite_query_llm",
        new=AsyncMock(
            return_value=CRAGRewriteDecision(
                source_match_likely=True,
                rewritten_queries=["HR Policy Annual Leave eligibility days"],
                reason="Ambiguous phrasing maps to Annual Leave section",
            )
        ),
    ):
        res_corr = await corrector.evaluate_and_correct(
            query="how does the time off thing work?",
            initial_chunks=[],
            user_id=user_id,
            document_ids=[doc_id],
            retriever=retriever,
            reranker=reranker,
            hydrator=hydrator,
            manifest=manifest,
        )
    assert res_corr.grade == "corrected"
    assert res_corr.rewrites_used == 1
    assert len(res_corr.chunks) == 1
    assert res_corr.chunks[0].chunk_id == found_chunk.chunk_id
    retriever.retrieve.assert_awaited_once()

    # Case C: Off-topic query -> short-circuits immediately without wasting vector search!
    retriever.retrieve.reset_mock()
    with patch.object(
        corrector,
        "_rewrite_query_llm",
        new=AsyncMock(
            return_value=CRAGRewriteDecision(
                source_match_likely=False,
                rewritten_queries=[],
                reason="No document discusses Mars rockets",
            )
        ),
    ):
        res_off = await corrector.evaluate_and_correct(
            query="What fuel does a Mars lander use?",
            initial_chunks=[],
            user_id=user_id,
            document_ids=[doc_id],
            retriever=retriever,
            reranker=reranker,
            hydrator=hydrator,
            manifest=manifest,
        )
    assert res_off.grade == "off_topic"
    assert res_off.source_match_likely is False
    assert res_off.rewrites_used == 1
    retriever.retrieve.assert_not_awaited()


@pytest.mark.asyncio
async def test_source_manifest_builder_reads_from_redis_cache() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    cached_entry = DocumentManifestEntry(
        document_id=doc_id,
        filename="Budget_2026.xlsx",
        file_type="xlsx",
        headings=["Summary > Chart > Revenue"],
    ).model_dump(mode="json")

    fake_cache = MagicMock()
    fake_cache.get_document_manifest_cache = AsyncMock(return_value=cached_entry)

    builder = SourceManifestBuilder(
        session_factory_provider=lambda: None,
        qdrant_provider=lambda: None,
        cache_utils=fake_cache,
    )
    manifest = await builder.build(user_id=user_id, document_ids=[doc_id])
    assert len(manifest.documents) == 1
    assert manifest.documents[0].filename == "Budget_2026.xlsx"
    assert "Summary > Chart > Revenue" in manifest.documents[0].headings


# =====================================================================
# 3. Direct Source-Inspection MCP Tools + Scope Enforcement + SSE Labels
# =====================================================================


@pytest.mark.asyncio
async def test_browse_outline_and_read_section_enforce_scope_and_return_content() -> None:
    user_id = uuid4()
    allowed_doc = uuid4()
    other_doc = uuid4()
    c1_id, c2_id = uuid4(), uuid4()

    chunks = [
        RetrievedChunk(
            chunk_id=c1_id,
            document_id=allowed_doc,
            score=0.0,
            chunk_type="text",
            content="Section 1: Overview of company benefits.",
            page=1,
            path="Handbook > Benefits",
        ),
        RetrievedChunk(
            chunk_id=c2_id,
            document_id=allowed_doc,
            score=0.0,
            chunk_type="text",
            content="Section 2: Remote work allows 3 days per week.",
            page=2,
            path="Handbook > Remote Work",
        ),
    ]

    repo = MagicMock(spec=DocumentRetrievalRepository)
    repo.collection_name = f"rem_user_{user_id}"
    repo.scroll_document_chunks = AsyncMock(return_value=chunks)
    repo.hydrate_chunks = AsyncMock(side_effect=lambda items: items)

    scope = ToolRequestScope(user_id=user_id, document_ids=[allowed_doc])
    svc = DocumentRetrievalService(repo=repo, scope=scope)

    # Unauthorized document_id must fail closed with GuardrailError
    with pytest.raises(GuardrailError):
        await svc.browse_document_outline(document_id=other_doc)
    with pytest.raises(GuardrailError):
        await svc.read_document_section(document_id=other_doc, page_start=1)

    # Allowed document outline returns ordered sections
    outline = await svc.browse_document_outline(document_id=allowed_doc)
    assert outline.document_id == allowed_doc
    assert outline.page_count == 2
    assert [s.section_path for s in outline.sections] == [
        "Handbook > Benefits",
        "Handbook > Remote Work",
    ]

    # Direct section read filters cleanly by section_path and registers chunks in scope
    sec = await svc.read_document_section(
        document_id=allowed_doc,
        section_path="Remote Work",
    )
    assert sec.count == 1
    assert "3 days per week" in sec.chunks[0].content
    assert c2_id in scope.seen_chunk_ids

    # Friendly client SSE labels never expose raw tool/step identifiers
    assert format_client_step_event("step_started", {"tool_name": "browse_document_outline"})["label"] == "Reviewing document outline..."
    assert format_client_step_event("step_started", {"tool_name": "read_document_section"})["label"] == "Reading document section..."
    assert format_client_step_event("step_started", {"step": "crag_rewrite"})["label"] == "Refining search across your documents..."
