from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from core.settings import settings
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.resources.document_retrieval import (
    DocumentRetrievalRepository,
    DocumentRetrievalService,
    ExpandContextResponse,
    RetrievalGuardrail,
)
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp


def _qdrant_record(
    chunk_id: UUID,
    document_id: UUID,
    content: str,
    *,
    user_id: UUID | None = None,
    chunk_type: str = "text",
    prev_id: UUID | None = None,
    next_id: UUID | None = None,
    parent_id: UUID | None = None,
    asset_key: str | None = None,
) -> SimpleNamespace:
    payload: dict = {
        "document_id": str(document_id),
        "chunk_type": chunk_type,
        "content": content,
        "source": "report.pdf",
        "page": 3,
        "path": "Results > Summary",
    }
    if user_id:
        payload["user_id"] = str(user_id)
    if prev_id:
        payload["prev_id"] = str(prev_id)
    if next_id:
        payload["next_id"] = str(next_id)
    if parent_id:
        payload["parent_id"] = str(parent_id)
    if asset_key:
        payload["asset_metadata"] = {
            "asset_id": f"asset_{chunk_id}",
            "asset_key": asset_key,
            "bbox": [0, 0, 100, 100],
        }
    return SimpleNamespace(id=str(chunk_id), payload=payload)


@pytest.mark.anyio
class TestExpandChunkContextService:
    async def test_fetches_neighbors_in_reading_order_hydrates_and_registers_scope(
        self, mock_qdrant_client: MagicMock, mock_s3_client: MagicMock
    ) -> None:
        doc_id = uuid4()
        parent_id, prev_id, anchor_id, next_id = uuid4(), uuid4(), uuid4(), uuid4()
        user_id = uuid4()

        records_by_id = {
            str(parent_id): _qdrant_record(parent_id, doc_id, "Parent section header"),
            str(prev_id): _qdrant_record(prev_id, doc_id, "Previous paragraph"),
            str(anchor_id): _qdrant_record(
                anchor_id,
                doc_id,
                "Anchor paragraph",
                parent_id=parent_id,
                prev_id=prev_id,
                next_id=next_id,
            ),
            str(next_id): _qdrant_record(
                next_id,
                doc_id,
                "Chart caption",
                chunk_type="image",
                asset_key="s3://project-storage/docs/fig2.png",
            ),
        }
        mock_qdrant_client.retrieve = AsyncMock(
            side_effect=lambda collection_name, ids, **kwargs: [
                records_by_id[i] for i in ids if i in records_by_id
            ]
        )

        scope = ToolRequestScope(
            user_id=user_id, document_ids=[doc_id], seen_chunk_ids={anchor_id}
        )
        repo = DocumentRetrievalRepository(qdrant=mock_qdrant_client)
        service = DocumentRetrievalService(
            repo=repo,
            retrieval_guardrail=RetrievalGuardrail(),
            scope=scope,
        )

        res = await service.expand_chunk_context(
            chunk_id=anchor_id,
            include_prev=True,
            include_next=True,
            include_parent=True,
        )

        assert isinstance(res, ExpandContextResponse)
        assert res.anchor_chunk_id == anchor_id
        assert res.count == 3
        assert [c.chunk_id for c in res.chunks] == [parent_id, prev_id, next_id]
        expected_coll = settings.user_collection_name(user_id)
        for call in mock_qdrant_client.retrieve.await_args_list:
            assert call.kwargs["collection_name"] == expected_coll
        # Image neighbor was hydrated with a presigned URL and added to scope
        assert res.chunks[2].image_url == "https://s3.example.test/project-storage/test-key"
        assert "s3://project-storage/docs/fig2.png" in scope.allowed_asset_keys
        assert {parent_id, prev_id, next_id}.issubset(scope.seen_chunk_ids)

    async def test_blocks_anchor_chunk_outside_document_scope(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        allowed_doc = uuid4()
        other_doc = uuid4()
        anchor_id = uuid4()
        user_id = uuid4()

        mock_qdrant_client.retrieve = AsyncMock(
            return_value=[_qdrant_record(anchor_id, other_doc, "Confidential text")]
        )

        scope = ToolRequestScope(user_id=user_id, document_ids=[allowed_doc])
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(qdrant=mock_qdrant_client),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=scope,
        )

        with pytest.raises(GuardrailError, match="outside the allowed document scope"):
            await service.expand_chunk_context(chunk_id=anchor_id)

    async def test_returns_empty_when_anchor_not_found(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        anchor_id = uuid4()
        doc_id = uuid4()
        user_id = uuid4()
        mock_qdrant_client.retrieve = AsyncMock(return_value=[])

        scope = ToolRequestScope(user_id=user_id, document_ids=[doc_id])
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(qdrant=mock_qdrant_client),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=scope,
        )
        res = await service.expand_chunk_context(chunk_id=anchor_id)
        assert res.count == 0
        assert res.chunks == []

    async def test_blocks_expand_when_no_documents_pinned(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        """Unpinned conversations cannot expand arbitrary chunk IDs from other chats."""
        mock_qdrant_client.retrieve = AsyncMock()
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(qdrant=mock_qdrant_client),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=ToolRequestScope(user_id=uuid4(), document_ids=None),
        )
        with pytest.raises(GuardrailError, match="No documents are pinned"):
            await service.expand_chunk_context(chunk_id=uuid4())
        mock_qdrant_client.retrieve.assert_not_awaited()

    async def test_blocks_expand_without_user_id_or_collection(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(qdrant=mock_qdrant_client),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=ToolRequestScope(user_id=None),
        )
        with pytest.raises(GuardrailError, match="No active user_id"):
            await service.expand_chunk_context(chunk_id=uuid4())
        mock_qdrant_client.collection_exists.assert_not_awaited()

    async def test_filters_out_record_with_conflicting_payload_user_id(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        user_a, user_b = uuid4(), uuid4()
        doc_id = uuid4()
        anchor_id = uuid4()
        mock_qdrant_client.retrieve = AsyncMock(
            return_value=[
                _qdrant_record(
                    anchor_id,
                    doc_id,
                    "Foreign tenant chunk",
                    user_id=user_b,
                )
            ]
        )

        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(qdrant=mock_qdrant_client),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=ToolRequestScope(user_id=user_a, document_ids=[doc_id]),
        )
        res = await service.expand_chunk_context(chunk_id=anchor_id)
        assert res.count == 0
        assert res.chunks == []


@pytest.mark.anyio
class TestExpandChunkContextMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self, mock_qdrant_client: MagicMock, mock_s3_client: MagicMock
    ) -> None:
        doc_id = uuid4()
        anchor_id, next_id = uuid4(), uuid4()
        user_id = uuid4()

        records = {
            str(anchor_id): _qdrant_record(anchor_id, doc_id, "Part 1", next_id=next_id),
            str(next_id): _qdrant_record(next_id, doc_id, "Part 2 continuation"),
        }
        mock_qdrant_client.retrieve = AsyncMock(
            side_effect=lambda collection_name, ids, **kwargs: [
                records[i] for i in ids if i in records
            ]
        )

        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "expand_chunk_context" in tools
            tool = tools["expand_chunk_context"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, document_ids=[doc_id])
            ):
                result = await client.call_tool(
                    "expand_chunk_context",
                    {
                        "chunk_id": str(anchor_id),
                        "include_prev": False,
                        "include_next": True,
                    },
                )

        parsed = ExpandContextResponse.model_validate(result.structured_content)
        assert parsed.count == 1
        assert parsed.chunks[0].chunk_id == next_id
        assert parsed.chunks[0].content == "Part 2 continuation"

    async def test_tool_rejects_invalid_uuid(
        self, mock_qdrant_client: MagicMock
    ) -> None:
        async with Client(mcp) as client:
            with pytest.raises(ToolError, match="Invalid chunk_id"):
                await client.call_tool(
                    "expand_chunk_context",
                    {"chunk_id": "not-a-uuid"},
                )
