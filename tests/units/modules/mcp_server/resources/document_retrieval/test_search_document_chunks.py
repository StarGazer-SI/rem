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
    RetrievalGuardrail,
    SearchChunksResponse,
)
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.retriever.schema import RetrievedChunk


def _chunk(
    content: str,
    *,
    chunk_id: UUID | None = None,
    document_id: UUID | None = None,
    score: float = 0.8,
    chunk_type: str = "text",
    asset_key: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or uuid4(),
        document_id=document_id or uuid4(),
        score=score,
        chunk_type=chunk_type,
        content=content,
        asset_metadata=(
            AssetMetadata(asset_id="asset_1", asset_key=asset_key)
            if asset_key
            else None
        ),
    )


@pytest.mark.anyio
class TestSearchDocumentChunksService:
    async def test_deduplicates_seen_chunks_reranks_hydrates_and_updates_scope(
        self, mock_s3_client: MagicMock
    ) -> None:
        doc_id = uuid4()
        user_id = uuid4()
        seen_chunk = _chunk("Already in prompt", document_id=doc_id, score=0.9)
        fresh_chunk = _chunk(
            "New relevant table summary",
            document_id=doc_id,
            score=0.85,
            chunk_type="image",
            asset_key="s3://project-storage/docs/new_fig.png",
        )

        retriever = MagicMock()
        retriever.collection_name = "test_col"
        retriever.retrieve = AsyncMock(return_value=[seen_chunk, fresh_chunk])

        reranker = MagicMock()
        reranker.rerank = AsyncMock(return_value=[fresh_chunk])

        scope = ToolRequestScope(
            user_id=user_id,
            document_ids=[doc_id],
            seen_chunk_ids={seen_chunk.chunk_id},
        )
        repo = DocumentRetrievalRepository(retriever=retriever, reranker=reranker)
        service = DocumentRetrievalService(
            repo=repo,
            retrieval_guardrail=RetrievalGuardrail(max_top_k=6),
            scope=scope,
        )

        res = await service.search_document_chunks(
            rewritten_query="  Q4 operating margin  ",
            chunk_types=["IMAGE", "text"],
            top_k=20,
        )

        assert isinstance(res, SearchChunksResponse)
        assert res.query == "Q4 operating margin"
        assert res.count == 1
        assert res.chunks[0].chunk_id == fresh_chunk.chunk_id
        assert res.chunks[0].image_url == "https://s3.example.test/project-storage/test-key"
        # Scope enforced per-user collection, document_ids & clamped top_k=6
        retriever.retrieve.assert_awaited_once_with(
            query="Q4 operating margin",
            top_k=18,
            prefetch_limit=18,
            document_ids=[doc_id],
            chunk_types=["image", "text"],
            collection_name=settings.user_collection_name(user_id),
        )
        # Reranker only received unseen chunks
        reranker.rerank.assert_awaited_once_with(
            query="Q4 operating margin",
            documents=[fresh_chunk],
            max_k=6,
        )
        assert fresh_chunk.chunk_id in scope.seen_chunk_ids
        assert "s3://project-storage/docs/new_fig.png" in scope.allowed_asset_keys

    async def test_returns_empty_when_all_candidates_already_seen(self) -> None:
        doc_id = uuid4()
        seen = _chunk("Duplicate", document_id=doc_id)
        retriever = MagicMock()
        retriever.retrieve = AsyncMock(return_value=[seen])
        reranker = MagicMock()
        reranker.rerank = AsyncMock()

        scope = ToolRequestScope(
            user_id=uuid4(),
            document_ids=[doc_id],
            seen_chunk_ids={seen.chunk_id},
        )
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(retriever=retriever, reranker=reranker),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=scope,
        )

        res = await service.search_document_chunks(rewritten_query="duplicate topic")
        assert res.count == 0
        assert res.chunks == []
        reranker.rerank.assert_not_awaited()

    async def test_rejects_invalid_chunk_type(self) -> None:
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(),
            retrieval_guardrail=RetrievalGuardrail(),
        )
        with pytest.raises(GuardrailError, match="Unsupported chunk_type"):
            await service.search_document_chunks(
                rewritten_query="revenue", chunk_types=["video"]
            )

    async def test_blocks_search_without_user_id_or_collection(self) -> None:
        retriever = MagicMock()
        retriever.collection_name = None
        retriever.retrieve = AsyncMock(return_value=[])
        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(retriever=retriever),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=ToolRequestScope(user_id=None),
        )
        with pytest.raises(GuardrailError, match="No active user_id"):
            await service.search_document_chunks(rewritten_query="revenue")
        retriever.retrieve.assert_not_awaited()

    async def test_isolates_different_users_to_distinct_collections(
        self, mock_s3_client: MagicMock
    ) -> None:
        user_a, user_b = uuid4(), uuid4()
        doc_a, doc_b = uuid4(), uuid4()
        chunk_a = _chunk("User A doc", document_id=doc_a)
        chunk_b = _chunk("User B doc", document_id=doc_b)
        retriever = MagicMock()
        retriever.collection_name = None
        retriever.retrieve = AsyncMock(side_effect=[[chunk_a], [chunk_b]])
        repo = DocumentRetrievalRepository(retriever=retriever)

        svc_a = DocumentRetrievalService(
            repo=repo, scope=ToolRequestScope(user_id=user_a, document_ids=[doc_a])
        )
        svc_b = DocumentRetrievalService(
            repo=repo, scope=ToolRequestScope(user_id=user_b, document_ids=[doc_b])
        )

        await svc_a.search_document_chunks(rewritten_query="revenue")
        await svc_b.search_document_chunks(rewritten_query="revenue")

        assert retriever.retrieve.await_args_list[0].kwargs["collection_name"] == settings.user_collection_name(user_a)
        assert retriever.retrieve.await_args_list[1].kwargs["collection_name"] == settings.user_collection_name(user_b)

    async def test_returns_empty_without_querying_when_no_documents_pinned(self) -> None:
        """Convo 2 with 0 pinned docs must return 0 chunks instead of searching Convo 1's docs."""
        retriever = MagicMock()
        retriever.retrieve = AsyncMock(return_value=[_chunk("Convo 1 secret")])
        reranker = MagicMock()
        reranker.rerank = AsyncMock()

        service = DocumentRetrievalService(
            repo=DocumentRetrievalRepository(retriever=retriever, reranker=reranker),
            retrieval_guardrail=RetrievalGuardrail(),
            scope=ToolRequestScope(user_id=uuid4(), document_ids=None),
        )

        res = await service.search_document_chunks(rewritten_query="what is policy about x?")
        assert res.count == 0
        assert res.chunks == []
        retriever.retrieve.assert_not_awaited()
        reranker.rerank.assert_not_awaited()


@pytest.mark.anyio
class TestSearchDocumentChunksMCPTool:
    async def test_tool_registered_and_executes_end_to_end(
        self, monkeypatch: pytest.MonkeyPatch, mock_s3_client: MagicMock
    ) -> None:
        doc_id = uuid4()
        user_id = uuid4()
        fresh = _chunk("EBITDA grew 14% YoY", document_id=doc_id, score=0.92)

        fake_retriever = MagicMock()
        fake_retriever.collection_name = "test_col"
        fake_retriever.retrieve = AsyncMock(return_value=[fresh])

        fake_reranker = MagicMock()
        fake_reranker.rerank = AsyncMock(return_value=[fresh])

        monkeypatch.setattr(
            "modules.rag.retriever.document_retriever.DocumentRetriever",
            lambda: fake_retriever,
        )
        monkeypatch.setattr(
            "modules.rag.retriever.document_reranker.DocumentReranker",
            lambda: fake_reranker,
        )

        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert "search_document_chunks" in tools
            tool = tools["search_document_chunks"]
            assert "single_step" not in (tool.description or "").lower()
            assert tool.output_schema is not None
            tags = set((tool.meta or {}).get("fastmcp", {}).get("tags", []))
            assert {"single_step", "multi_step", "agentic"}.issubset(tags)

            async with tool_request_scope(
                ToolRequestScope(user_id=user_id, document_ids=[doc_id])
            ):
                result = await client.call_tool(
                    "search_document_chunks",
                    {"rewritten_query": "EBITDA YoY growth", "top_k": 3},
                )

        parsed = SearchChunksResponse.model_validate(result.structured_content)
        assert parsed.query == "EBITDA YoY growth"
        assert parsed.count == 1
        assert parsed.chunks[0].content == "EBITDA grew 14% YoY"

    async def test_tool_rejects_blank_query(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "modules.rag.retriever.document_retriever.DocumentRetriever",
            lambda: MagicMock(),
        )
        monkeypatch.setattr(
            "modules.rag.retriever.document_reranker.DocumentReranker",
            lambda: MagicMock(),
        )
        async with Client(mcp) as client:
            with pytest.raises(ToolError, match="must not be empty"):
                await client.call_tool(
                    "search_document_chunks",
                    {"rewritten_query": "   "},
                )
