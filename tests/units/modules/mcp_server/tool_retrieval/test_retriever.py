"""Offline unit tests for Post-RBAC AdaptiveToolRetriever, Catalog Builder & Service Facade."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from modules.mcp_server.model import MCPApprovalMode, MCPToolRisk, MCPTransport
from modules.mcp_server.registry.schema import ResolvedToolEntry
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    build_authorized_catalog,
)
from modules.mcp_server.tool_retrieval.schema import (
    ToolCatalogItem,
    ToolRetrievalHit,
)
from modules.mcp_server.tool_retrieval.service import MCPToolRetrievalService
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore
from modules.rag.retriever.document_reranker import DocumentReranker


def _make_tool(
    name: str,
    description: str,
    *,
    props: dict | None = None,
    risk_level: MCPToolRisk = MCPToolRisk.READ_ONLY,
    approval_mode: MCPApprovalMode = MCPApprovalMode.AUTO_APPROVE,
) -> ToolCatalogItem:
    return ToolCatalogItem(
        tool_id=str(uuid4()),
        server_id=str(uuid4()),
        server_slug="builtin-mcp",
        server_name="Built-in MCP Tools",
        tool_name=name,
        display_name=name.replace("_", " ").title(),
        description=description,
        input_schema={
            "type": "object",
            "properties": props or {"query": {"type": "string"}},
            "required": list((props or {"query": {"type": "string"}}).keys()),
        },
        risk_level=risk_level,
        effective_approval_mode=approval_mode,
    )


def _five_tools() -> list[ToolCatalogItem]:
    return [
        _make_tool(
            "inspect_image",
            "Visually inspect an ingested S3 image, chart, architecture diagram, or figure with a VLM.",
            props={"asset_key": {"type": "string"}, "question": {"type": "string"}},
        ),
        _make_tool(
            "run_duckdb_sql",
            "Execute read-only DuckDB SELECT SQL queries against Excel and CSV spreadsheets for sums and counts.",
            props={"sql": {"type": "string"}},
        ),
        _make_tool(
            "search_document_chunks",
            "Run hybrid semantic and keyword search across uploaded PDF and Markdown documents.",
            props={"rewritten_query": {"type": "string"}},
        ),
        _make_tool(
            "expand_chunk_context",
            "Fetch adjacent previous or next sibling chunks around a cutoff document passage.",
            props={"chunk_id": {"type": "string"}},
        ),
        _make_tool(
            "inspect_prev_turns",
            "Retrieve full verbatim details of earlier conversation turns cited as Turn #N.",
            props={"turn_ids": {"type": "array"}},
        ),
    ]


# =====================================================================
# 1. Strict <= 3 Bypass Rule (0 ms, Zero Qdrant/Reranker Calls)
# =====================================================================


@pytest.mark.asyncio
async def test_bypass_when_three_or_fewer_authorized_tools() -> None:
    tools = _five_tools()[:3]
    mock_store = MagicMock(spec=ToolCatalogVectorStore)
    mock_store.is_available.return_value = True
    mock_store.hybrid_search_authorized = AsyncMock()

    mock_reranker = MagicMock(spec=DocumentReranker)
    mock_reranker.rerank = AsyncMock()

    retriever = AdaptiveToolRetriever(
        vector_store=mock_store,
        reranker=mock_reranker,
        bypass_threshold=3,
        max_k=3,
    )

    res = await retriever.select_tools(
        thought_query="I should inspect the chart image",
        authorized_tools=tools,
    )
    assert res.bypassed_retrieval is True
    assert res.used_fallback is False
    assert [t.tool_name for t in res.tools] == [t.tool_name for t in tools]
    mock_store.hybrid_search_authorized.assert_not_awaited()
    mock_reranker.rerank.assert_not_awaited()

    multi_res = await retriever.select_tools_for_thoughts(
        thoughts=["view chart", "run sql"],
        authorized_tools=tools,
    )
    assert multi_res.bypassed_retrieval is True
    assert len(multi_res.tools) == 3
    mock_store.hybrid_search_authorized.assert_not_awaited()


# =====================================================================
# 2. > 3 Tools: Pre-Filtered Qdrant + Dynamic Top-K Pruning (max_k=3)
# =====================================================================


@pytest.mark.asyncio
async def test_select_tools_prefilters_prunes_to_max_3_and_hydrates_full_schema() -> None:
    tools = _five_tools()
    by_name = {t.tool_name: t for t in tools}

    # Include 4 authorized hits + 1 sneaky UNAUTHORIZED tool_id from a misbehaving store
    unauthorized_id = str(uuid4())
    mock_store = MagicMock(spec=ToolCatalogVectorStore)
    mock_store.is_available.return_value = True
    mock_store.hybrid_search_authorized = AsyncMock(
        return_value=[
            ToolRetrievalHit(
                tool_id=unauthorized_id,
                tool_name="secret_admin_drop_db",
                retrieval_text="Drop database",
                rrf_score=0.99,
            ),
            ToolRetrievalHit(
                tool_id=by_name["inspect_image"].tool_id,
                tool_name="inspect_image",
                retrieval_text="Inspect S3 architecture diagram image with VLM",
                rrf_score=0.95,
            ),
            ToolRetrievalHit(
                tool_id=by_name["search_document_chunks"].tool_id,
                tool_name="search_document_chunks",
                retrieval_text="Hybrid document chunk search",
                rrf_score=0.80,
            ),
            ToolRetrievalHit(
                tool_id=by_name["expand_chunk_context"].tool_id,
                tool_name="expand_chunk_context",
                retrieval_text="Expand neighboring chunks",
                rrf_score=0.75,
            ),
            ToolRetrievalHit(
                tool_id=by_name["run_duckdb_sql"].tool_id,
                tool_name="run_duckdb_sql",
                retrieval_text="Run DuckDB SQL query",
                rrf_score=0.70,
            ),
        ]
    )

    # Reranker drops nothing below threshold, so hard ceiling max_k=3 must cap at 3
    async def _fake_rerank(*, query, documents, max_k, token_budget):
        assert max_k == 3
        # Unauthorized chunk must already have been stripped before reranker sees it
        assert len(documents) == 4
        return documents[:max_k]

    mock_reranker = MagicMock(spec=DocumentReranker)
    mock_reranker.rerank = AsyncMock(side_effect=_fake_rerank)

    retriever = AdaptiveToolRetriever(
        vector_store=mock_store,
        reranker=mock_reranker,
        bypass_threshold=3,
        max_k=3,
    )

    res = await retriever.select_tools(
        thought_query="The user asked about the architecture chart, I should inspect the image",
        authorized_tools=tools,
    )

    assert res.bypassed_retrieval is False
    assert res.used_fallback is False
    assert len(res.tools) == 3
    assert [t.tool_name for t in res.tools] == [
        "inspect_image",
        "search_document_chunks",
        "expand_chunk_context",
    ]
    assert "secret_admin_drop_db" not in {t.tool_name for t in res.tools}

    # Verify full input_schema and description hydrated from authorized catalog
    vision_tool = res.tools[0]
    assert "asset_key" in vision_tool.input_schema["properties"]
    assert "question" in vision_tool.input_schema["properties"]
    assert "architecture diagram" in vision_tool.description

    # Verify exact authorized_tool_ids passed to Qdrant pre-filter
    search_kwargs = mock_store.hybrid_search_authorized.call_args.kwargs
    assert set(search_kwargs["authorized_tool_ids"]) == {t.tool_id for t in tools}


# =====================================================================
# 3. Offline / Error Lexical Fallback Capped at 3
# =====================================================================


@pytest.mark.asyncio
async def test_lexical_fallback_when_qdrant_unavailable_or_raises() -> None:
    tools = _five_tools()

    broken_store = MagicMock(spec=ToolCatalogVectorStore)
    broken_store.is_available.return_value = True
    broken_store.hybrid_search_authorized = AsyncMock(
        side_effect=RuntimeError("Qdrant connection refused")
    )

    retriever = AdaptiveToolRetriever(
        vector_store=broken_store,
        bypass_threshold=3,
        max_k=3,
    )

    res = await retriever.select_tools(
        thought_query="I need to view the architecture diagram image in S3",
        authorized_tools=tools,
    )
    assert res.bypassed_retrieval is False
    assert res.used_fallback is True
    assert 1 <= len(res.tools) <= 3
    assert res.tools[0].tool_name == "inspect_image"

    # Also test SQL thought ranking run_duckdb_sql first when Qdrant is disabled
    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False
    offline_retriever = AdaptiveToolRetriever(
        vector_store=disabled_store,
        bypass_threshold=3,
        max_k=3,
    )
    sql_res = await offline_retriever.select_tools(
        thought_query="Run SQL aggregation sums on the Excel spreadsheet",
        authorized_tools=tools,
    )
    assert sql_res.used_fallback is True
    assert sql_res.tools[0].tool_name == "run_duckdb_sql"
    assert len(sql_res.tools) <= 3


# =====================================================================
# 4. Multi-Thought Deduplication & Service Facade
# =====================================================================


@pytest.mark.asyncio
async def test_select_tools_for_thoughts_deduplicates_and_respects_max_total() -> None:
    tools = _five_tools()
    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False

    retriever = AdaptiveToolRetriever(
        vector_store=disabled_store,
        bypass_threshold=3,
        max_k=3,
    )
    service = MCPToolRetrievalService(vector_store=disabled_store, retriever=retriever)
    res = await service.select_tools_for_thoughts(
        thoughts=[
            "Inspect the architecture diagram image",
            "Run SQL query sums on the CSV spreadsheet",
            "Inspect the architecture diagram image",  # duplicate thought ignored
        ],
        authorized_tools=tools,
        max_per_thought=2,
        max_total=3,
    )

    assert res.bypassed_retrieval is False
    assert len(res.queries_run) == 2
    assert len(res.tools) <= 3
    names = [t.tool_name for t in res.tools]
    assert len(names) == len(set(names))
    assert "inspect_image" in names
    assert "run_duckdb_sql" in names


@pytest.mark.asyncio
async def test_default_bypass_threshold_12_returns_alphabetically_sorted_tools_for_kv_cache() -> None:
    tools = _five_tools()
    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False

    retriever = AdaptiveToolRetriever(vector_store=disabled_store)
    assert retriever.bypass_threshold == 12
    res = await retriever.select_tools(
        thought_query="Anything at all",
        authorized_tools=list(reversed(tools)),
    )
    assert res.bypassed_retrieval is True
    assert [t.tool_name for t in res.tools] == sorted(t.tool_name for t in tools)


# =====================================================================
# 5. Shared `build_authorized_catalog` Helper
# =====================================================================


def test_build_authorized_catalog_normalizes_resolved_and_raw_mcp_tools() -> None:
    resolved = [
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=uuid4(),
            server_slug="jira-cloud",
            server_name="Jira Cloud",
            transport=MCPTransport.STREAMABLE_HTTP,
            tool_name="jira_delete_issue",
            display_name="Delete Jira Issue",
            description="Permanently delete a Jira issue.",
            risk_level=MCPToolRisk.DESTRUCTIVE,
            effective_approval_mode=MCPApprovalMode.REQUIRE_HIL,
            input_schema={"type": "object", "properties": {"issue_key": {"type": "string"}}},
        ),
        ResolvedToolEntry(
            tool_id=uuid4(),
            server_id=uuid4(),
            server_slug="jira-cloud",
            server_name="Jira Cloud",
            transport=MCPTransport.STREAMABLE_HTTP,
            tool_name="jira_search",
            description="Search Jira issues.",
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
            input_schema={"type": "object", "properties": {"jql": {"type": "string"}}},
        ),
    ]

    from_resolved = build_authorized_catalog(
        resolved_tools=resolved,
        allowed_tool_names={"jira_delete_issue"},
    )
    assert len(from_resolved) == 1
    assert from_resolved[0].tool_name == "jira_delete_issue"
    assert from_resolved[0].description == "Permanently delete a Jira issue."
    assert from_resolved[0].requires_approval is True

    raw_tools = [
        SimpleNamespace(
            name="inspect_image",
            title="Inspect Image",
            description="Inspect S3 image.",
            input_schema={"type": "object", "properties": {"asset_key": {"type": "string"}}},
            meta={"fastmcp": {"tags": ["single_step", "agentic"]}},
        ),
        SimpleNamespace(
            name="agent_only_tool",
            title="Agent Only",
            description="Only for agentic.",
            input_schema={"type": "object", "properties": {}},
            meta={"fastmcp": {"tags": ["agentic"]}},
        ),
    ]

    from_raw = build_authorized_catalog(
        raw_mcp_tools=raw_tools,
        route_tag="single_step",
        approval_required_tools={"inspect_image"},
    )
    assert len(from_raw) == 1
    assert from_raw[0].tool_name == "inspect_image"
    assert from_raw[0].requires_approval is True
    assert from_raw[0].to_planner_spec()["tool_name"] == "inspect_image"
    assert from_raw[0].to_openai_tool_schema()["function"]["name"] == "inspect_image"
