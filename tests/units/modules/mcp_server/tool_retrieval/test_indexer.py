"""Offline unit tests for MCP Tool Catalog Ingestion, Retrieval Cards & Registry Hooks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from fastmcp import Client

from modules.mcp_server.crypto import MCPCredentialCipher
from modules.mcp_server.model import (
    MCPApprovalMode,
    MCPAuthType,
    MCPServerType,
    MCPToolRisk,
    MCPTransport,
)
from modules.mcp_server.registry.schema import UpdateMCPToolRequest
from modules.mcp_server.registry.service import (
    BUILTIN_MCP_SLUG,
    MCPRegistryService,
)
from modules.mcp_server.server import mcp
from modules.mcp_server.tool_retrieval.indexer import (
    ToolCatalogIndexer,
    build_tool_retrieval_card,
    compute_retrieval_hash,
)
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.mcp_server.tool_retrieval.vector_store import ToolCatalogVectorStore


def _make_catalog_item(
    *,
    tool_id: str | None = None,
    server_id: str | None = None,
    tool_name: str = "inspect_image",
    display_name: str = "Inspect Image Asset",
    description: str = "Visually inspect an S3 image, chart, or architecture diagram.",
    risk_level: MCPToolRisk = MCPToolRisk.READ_ONLY,
    is_enabled_globally: bool = True,
) -> ToolCatalogItem:
    return ToolCatalogItem(
        tool_id=tool_id or str(uuid4()),
        server_id=server_id or str(uuid4()),
        server_slug="builtin-mcp",
        server_name="Built-in MCP Tools",
        tool_name=tool_name,
        display_name=display_name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {
                "asset_key": {
                    "type": "string",
                    "description": "BOILERPLATE_FIELD_DESCRIPTION_SHOULD_NOT_BE_INDEXED",
                },
                "question": {
                    "type": "string",
                    "description": "ANOTHER_FIELD_DESCRIPTION_EXCLUDED",
                },
            },
            "required": ["asset_key", "question"],
        },
        risk_level=risk_level,
        is_enabled_globally=is_enabled_globally,
    )


# =====================================================================
# 1. Option 2 Retrieval Card (Description + Param Names Only)
# =====================================================================


def test_retrieval_card_includes_description_and_param_names_without_field_descriptions() -> (
    None
):
    item = _make_catalog_item()
    card = build_tool_retrieval_card(item)

    assert "Tool: inspect_image (Inspect Image Asset) | Server: Built-in MCP Tools" in card
    assert "Description: Visually inspect an S3 image, chart, or architecture diagram." in card
    assert "Inputs: asset_key, question" in card
    assert "BOILERPLATE_FIELD_DESCRIPTION_SHOULD_NOT_BE_INDEXED" not in card
    assert "ANOTHER_FIELD_DESCRIPTION_EXCLUDED" not in card


@pytest.mark.asyncio
async def test_builtin_mcp_tools_have_enriched_descriptions() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()

    by_name = {t.name: (t.description or "") for t in tools}
    assert {
        "search_document_chunks",
        "expand_chunk_context",
        "run_duckdb_sql",
        "inspect_image",
        "inspect_prev_turns",
    }.issubset(by_name.keys())

    # Every built-in tool should have an enriched context-rich description (>= 120 chars)
    for name in (
        "search_document_chunks",
        "expand_chunk_context",
        "run_duckdb_sql",
        "inspect_image",
        "inspect_prev_turns",
    ):
        assert len(by_name[name]) >= 120, f"Tool '{name}' description too short."


# =====================================================================
# 2. Content-Hash Diffing, Upsert, Delete & Qdrant-Disabled Degradation
# =====================================================================


@pytest.mark.asyncio
async def test_indexer_skips_unchanged_tools_and_reembeds_changed_ones() -> None:
    unchanged = _make_catalog_item(tool_name="run_duckdb_sql")
    changed = _make_catalog_item(
        tool_name="inspect_image",
        description="Updated richer vision inspection description.",
    )
    unchanged_card = build_tool_retrieval_card(unchanged)

    mock_store = MagicMock(spec=ToolCatalogVectorStore)
    mock_store.is_available.return_value = True
    mock_store.get_existing_payloads = AsyncMock(
        return_value={
            unchanged.tool_id: {
                "content_hash": compute_retrieval_hash(unchanged_card),
                "risk_level": unchanged.risk_level.value,
                "is_enabled_globally": True,
            },
            changed.tool_id: {
                "content_hash": "old-hash-value",
                "risk_level": changed.risk_level.value,
                "is_enabled_globally": True,
            },
        }
    )
    mock_store.upsert_tool_points = AsyncMock(return_value=1)
    mock_store.delete_by_tool_ids = AsyncMock(return_value=1)

    removed_id = str(uuid4())
    indexer = ToolCatalogIndexer(vector_store=mock_store)
    result = await indexer.upsert_tools(
        [unchanged, changed],
        removed_tool_ids=[removed_id],
    )

    assert result.upserted == 1
    assert result.skipped_unchanged == 1
    assert result.deleted == 1
    assert result.skipped_disabled is False

    upsert_entries = mock_store.upsert_tool_points.call_args.args[0]
    assert len(upsert_entries) == 1
    upserted_id, upserted_card, upserted_payload = upsert_entries[0]
    assert upserted_id == changed.tool_id
    assert "Updated richer vision inspection description." in upserted_card
    assert upserted_payload["tool_id"] == changed.tool_id
    assert upserted_payload["content_hash"] == compute_retrieval_hash(upserted_card)
    mock_store.delete_by_tool_ids.assert_awaited_once_with([removed_id])


@pytest.mark.asyncio
async def test_indexer_reindexes_when_governance_flags_change() -> None:
    item = _make_catalog_item(is_enabled_globally=False)
    card = build_tool_retrieval_card(item)

    mock_store = MagicMock(spec=ToolCatalogVectorStore)
    mock_store.is_available.return_value = True
    mock_store.get_existing_payloads = AsyncMock(
        return_value={
            item.tool_id: {
                "content_hash": compute_retrieval_hash(card),
                "risk_level": item.risk_level.value,
                "is_enabled_globally": True,  # flipped from True -> False
            }
        }
    )
    mock_store.upsert_tool_points = AsyncMock(return_value=1)

    indexer = ToolCatalogIndexer(vector_store=mock_store)
    result = await indexer.upsert_tools([item])
    assert result.upserted == 1
    assert result.skipped_unchanged == 0


@pytest.mark.asyncio
async def test_indexer_degrades_safely_when_qdrant_disabled_or_errors() -> None:
    disabled_store = MagicMock(spec=ToolCatalogVectorStore)
    disabled_store.is_available.return_value = False
    indexer = ToolCatalogIndexer(vector_store=disabled_store)

    res = await indexer.upsert_tools([_make_catalog_item()])
    assert res.skipped_disabled is True
    assert res.upserted == 0
    assert await indexer.delete_server_tools(uuid4()) is False

    # Transient Qdrant outage does not raise
    broken_store = MagicMock(spec=ToolCatalogVectorStore)
    broken_store.is_available.return_value = True
    broken_store.get_existing_payloads = AsyncMock(
        side_effect=RuntimeError("Qdrant unreachable")
    )
    broken_store.delete_by_server_id = AsyncMock(
        side_effect=RuntimeError("Qdrant unreachable")
    )
    broken_indexer = ToolCatalogIndexer(vector_store=broken_store)

    res_err = await broken_indexer.upsert_tools([_make_catalog_item()])
    assert res_err.upserted == 0
    assert await broken_indexer.delete_server_tools(uuid4()) is False


# =====================================================================
# 3. ToolCatalogVectorStore Pre-Filtered Hybrid Search & Delete
# =====================================================================


@pytest.mark.asyncio
async def test_vector_store_upsert_search_and_delete_by_server() -> None:
    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists = AsyncMock(side_effect=[False, True, True])
    mock_qdrant.create_collection = AsyncMock()
    mock_qdrant.create_payload_index = AsyncMock()
    mock_qdrant.upsert = AsyncMock()
    mock_qdrant.delete = AsyncMock()

    t1_id = str(uuid4())
    srv_id = str(uuid4())
    mock_qdrant.query_points = AsyncMock(
        return_value=SimpleNamespace(
            points=[
                SimpleNamespace(
                    id=t1_id,
                    score=0.91,
                    payload={
                        "tool_id": t1_id,
                        "server_id": srv_id,
                        "tool_name": "inspect_image",
                        "retrieval_text": "Tool: inspect_image",
                    },
                )
            ]
        )
    )

    mock_embedder = MagicMock()
    mock_embedder.dimensions = 4
    mock_embedder.detected_dimensions = 4
    mock_embedder._embed = AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])
    mock_embedder.embed_query = AsyncMock(return_value=[0.1, 0.2, 0.3, 0.4])

    store = ToolCatalogVectorStore(
        embedder=mock_embedder,
        client=mock_qdrant,
        collection_name="test_mcp_tools",
        sparse_enabled=True,
        sparse_doc_fn=lambda texts: ([[1, 2]], [[0.5, 0.5]]),
        sparse_query_fn=lambda texts: ([[1]], [[0.8]]),
    )

    count = await store.upsert_tool_points(
        [(t1_id, "Tool: inspect_image", {"tool_id": t1_id, "server_id": srv_id})]
    )
    assert count == 1
    mock_qdrant.create_collection.assert_awaited_once()
    assert mock_qdrant.create_payload_index.await_count == 4
    mock_qdrant.upsert.assert_awaited_once()

    hits = await store.hybrid_search_authorized(
        query="view the architecture diagram",
        authorized_tool_ids=[t1_id],
        top_k=5,
    )
    assert len(hits) == 1
    assert hits[0].tool_id == t1_id
    assert hits[0].tool_name == "inspect_image"

    # Verify strict tool_id MatchAny pre-filter on both prefetch legs
    qp_kwargs = mock_qdrant.query_points.call_args.kwargs
    assert len(qp_kwargs["prefetch"]) == 2
    for pf in qp_kwargs["prefetch"]:
        cond = pf.filter.must[0]
        assert cond.key == "tool_id"
        assert cond.match.any == [t1_id]

    await store.delete_by_server_id(srv_id)
    mock_qdrant.delete.assert_awaited_once()


# =====================================================================
# 4. MCPRegistryService Lifecycle Hook Verification
# =====================================================================


@pytest.mark.asyncio
async def test_registry_service_triggers_indexer_on_seed_update_and_delete() -> None:
    srv_id = uuid4()
    tool_id = uuid4()
    removed_id = uuid4()

    old_tool = SimpleNamespace(
        id=removed_id,
        server_id=srv_id,
        tool_name="obsolete_tool",
        display_name=None,
        description="Old tool",
        input_schema={"type": "object", "properties": {}},
        risk_level=MCPToolRisk.READ_ONLY,
        default_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        is_enabled_globally=True,
        server=None,
    )
    synced_tool = SimpleNamespace(
        id=tool_id,
        server_id=srv_id,
        tool_name="inspect_image",
        display_name="Inspect Image Asset",
        description="Visually inspect an image.",
        input_schema={"type": "object", "properties": {"asset_key": {"type": "string"}}},
        risk_level=MCPToolRisk.READ_ONLY,
        default_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        required_permission_id=None,
        required_permission=None,
        is_enabled_globally=True,
        created_at="2026-12-16T00:00:00Z",
        updated_at="2026-12-16T00:00:00Z",
        server=None,
    )
    server = SimpleNamespace(
        id=srv_id,
        slug=BUILTIN_MCP_SLUG,
        name="Built-in MCP Tools",
        server_type=MCPServerType.INTERNAL,
        transport=MCPTransport.IN_PROCESS,
        endpoint_url=None,
        auth_type=MCPAuthType.NONE,
        tools=[old_tool],
    )
    synced_tool.server = server

    repo = MagicMock()
    repo.db = MagicMock()
    repo.db.commit = AsyncMock()
    repo.db.rollback = AsyncMock()
    repo.get_server_by_slug = AsyncMock(return_value=server)
    repo.get_server_by_id = AsyncMock(return_value=server)
    repo.upsert_synced_tools = AsyncMock(return_value=[synced_tool])
    repo.get_tool_by_id = AsyncMock(return_value=synced_tool)
    repo.update_tool = AsyncMock(return_value=synced_tool)
    repo.delete_server = AsyncMock()

    mock_indexer = MagicMock(spec=ToolCatalogIndexer)
    mock_indexer.upsert_tools = AsyncMock()
    mock_indexer.delete_server_tools = AsyncMock(return_value=True)

    service = MCPRegistryService(
        repo=repo,
        rbac_service=None,  # type: ignore[arg-type]
        cipher=MCPCredentialCipher(encryption_key=Fernet.generate_key().decode("utf-8")),
        tool_indexer=mock_indexer,
    )

    # 1. Seed triggers upsert + removed_tool_ids cleanup
    await service.seed_internal_mcp()
    mock_indexer.upsert_tools.assert_awaited_once()
    seed_args, seed_kwargs = mock_indexer.upsert_tools.call_args
    assert [t.tool_name for t in seed_args[0]] == ["inspect_image"]
    assert seed_kwargs["removed_tool_ids"] == [removed_id]

    # 2. Tool update triggers re-index
    mock_indexer.upsert_tools.reset_mock()
    await service.update_tool(
        tool_id=tool_id,
        payload=UpdateMCPToolRequest(is_enabled_globally=False),
    )
    mock_indexer.upsert_tools.assert_awaited_once()

    # 3. Server delete triggers Qdrant deletion by server_id
    await service.delete_server(server_id=srv_id)
    mock_indexer.delete_server_tools.assert_awaited_once_with(srv_id)
