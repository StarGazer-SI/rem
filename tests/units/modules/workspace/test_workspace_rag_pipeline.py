"""Offline unit tests verifying Workspace RAG collection routing, shared ACLs, and dedup repointing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from core.settings import settings
from modules.mcp_server.resources.document_retrieval.service import DocumentRetrievalService
from modules.mcp_server.schema import ToolRequestScope
from modules.rag.corrective_retrieval.corrector import CorrectiveRetriever
from modules.rag.corrective_retrieval.schema import (
    CRAGRewriteDecision,
    CorrectiveRetrievalResult,
    SourceManifest,
)
from modules.rag.document_source.service import DocumentSourceService
from modules.rag.ingestion_pipeline.repository import IngestionRepository
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.shared.query_router import QueryRouter
from modules.router.shared.schema import (
    RouterDispatchRequest,
    RouterStreamEvent,
    SingleStepRequest,
)
from modules.router.shared.single_step import SingleStepRouter
from modules.workspace.service import _clean_workspace_ai_query
from shares.route_enums import PipelineRoute


@pytest.mark.asyncio
async def test_mcp_document_retrieval_uses_workspace_collection_and_allows_teammate_chunks() -> None:
    ws_id = uuid4()
    viewer_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    expected_coll = settings.workspace_collection_name(ws_id)

    repo = MagicMock()
    repo.collection_name = None
    repo.hybrid_search_chunks = AsyncMock(return_value=[])
    repo.scroll_document_chunks = AsyncMock(
        return_value=[
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                score=0.9,
                chunk_type="text",
                content="Runbook escalation procedure.",
                path="Operations > Runbook",
                page=1,
            )
        ]
    )
    repo.get_qdrant_chunks_by_ids = AsyncMock(
        return_value=[
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                score=1.0,
                chunk_type="text",
                content="Anchor chunk",
            )
        ]
    )
    repo.hydrate_chunks = AsyncMock(side_effect=lambda chunks: chunks)

    scope = ToolRequestScope(
        scope_type="workspace",
        user_id=viewer_id,
        workspace_id=ws_id,
        document_ids=[doc_id],
    )
    svc = DocumentRetrievalService(repo=repo, scope=scope)

    await svc.search_document_chunks(rewritten_query="Runbook escalation")
    assert repo.hybrid_search_chunks.await_args.kwargs["collection_name"] == expected_coll

    await svc.browse_document_outline(document_id=doc_id)
    assert repo.scroll_document_chunks.await_args.kwargs["collection_name"] == expected_coll
    assert repo.scroll_document_chunks.await_args.kwargs["user_id"] is None

    await svc.expand_chunk_context(chunk_id=chunk_id)
    assert repo.get_qdrant_chunks_by_ids.await_args.kwargs["collection_name"] == expected_coll
    assert repo.get_qdrant_chunks_by_ids.await_args.kwargs["user_id"] is None


@pytest.mark.asyncio
async def test_mcp_document_retrieval_personal_scope_keeps_user_collection_and_owner_filter() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    expected_coll = settings.user_collection_name(user_id)

    repo = MagicMock()
    repo.collection_name = None
    repo.scroll_document_chunks = AsyncMock(return_value=[])

    scope = ToolRequestScope(
        scope_type="personal",
        user_id=user_id,
        workspace_id=None,
        document_ids=[doc_id],
    )
    svc = DocumentRetrievalService(repo=repo, scope=scope)
    await svc.browse_document_outline(document_id=doc_id)

    assert repo.scroll_document_chunks.await_args.kwargs["collection_name"] == expected_coll
    assert repo.scroll_document_chunks.await_args.kwargs["user_id"] == user_id


@pytest.mark.asyncio
async def test_single_step_passes_workspace_collection_to_manifest_and_crag() -> None:
    ws_id = uuid4()
    user_id = uuid4()
    doc_id = uuid4()
    expected_coll = settings.workspace_collection_name(ws_id)

    manifest_calls: list[dict] = []
    crag_calls: list[dict] = []

    class FakeManifestBuilder:
        async def build(self, **kwargs):
            manifest_calls.append(kwargs)
            return SourceManifest()

    class FakeCorrector:
        manifest_builder = FakeManifestBuilder()

        def needs_correction(self, chunks):
            return True

        async def evaluate_and_correct(self, **kwargs):
            crag_calls.append(kwargs)
            return CorrectiveRetrievalResult(
                chunks=[],
                grade="empty",
                rewrites_used=1,
                manifest=kwargs.get("manifest") or SourceManifest(),
            )

    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[])
    reranker = MagicMock()
    reranker.rerank = AsyncMock(return_value=[])
    hydrator = MagicMock()
    hydrator.hydrate = AsyncMock(return_value=[])

    async def fake_stream():
        delta = SimpleNamespace(content="Here is the runbook summary.", tool_calls=None)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)

    fake_client = MagicMock()
    router = SingleStepRouter(
        model_name="test-model",
        client=fake_client,
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
        corrective_retriever=FakeCorrector(),
    )
    router._create_stream = AsyncMock(return_value=fake_stream())  # type: ignore[method-assign]

    req = SingleStepRequest(
        query="Explain the platform operations runbook",
        user_id=user_id,
        workspace_id=ws_id,
        rag_collection_name=expected_coll,
        document_ids=[doc_id],
        allowed_tool_names=set(),
    )
    events = [ev async for ev in router.stream(req)]
    assert any(ev.event == "done" for ev in events)

    assert len(manifest_calls) == 1
    assert manifest_calls[0]["collection_name"] == expected_coll
    assert manifest_calls[0]["workspace_id"] == ws_id

    assert len(crag_calls) == 1
    assert crag_calls[0]["collection_name"] == expected_coll
    assert crag_calls[0]["workspace_id"] == ws_id


@pytest.mark.asyncio
async def test_corrector_uses_workspace_collection_for_rewritten_queries() -> None:
    ws_id = uuid4()
    user_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    expected_coll = settings.workspace_collection_name(ws_id)

    retrieved_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.95,
        chunk_type="text",
        content="Platform Operations Runbook defines incident response steps.",
    )
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=[retrieved_chunk])
    reranker = MagicMock()
    reranker.rerank = AsyncMock(return_value=[retrieved_chunk])
    hydrator = MagicMock()
    hydrator.hydrate = AsyncMock(return_value=[retrieved_chunk])

    manifest_builder = MagicMock()
    manifest_builder.build = AsyncMock(return_value=SourceManifest())

    corrector = CorrectiveRetriever(
        client=MagicMock(),
        model_name="test-router",
        manifest_builder=manifest_builder,
        min_confidence=0.5,
        max_rewrites=1,
    )
    corrector._rewrite_query_llm = AsyncMock(  # type: ignore[method-assign]
        return_value=CRAGRewriteDecision(
            source_match_likely=True,
            rewritten_queries=["Platform Operations Runbook incident response"],
            reason="matched filename",
        )
    )

    result = await corrector.evaluate_and_correct(
        query="what is a runbook",
        initial_chunks=[],
        user_id=user_id,
        workspace_id=ws_id,
        document_ids=[doc_id],
        retriever=retriever,
        reranker=reranker,
        hydrator=hydrator,
    )

    assert len(result.chunks) == 1
    assert manifest_builder.build.await_args.kwargs["collection_name"] == expected_coll
    assert manifest_builder.build.await_args.kwargs["workspace_id"] == ws_id
    assert retriever.retrieve.await_args.kwargs["collection_name"] == expected_coll


@pytest.mark.asyncio
async def test_query_router_stream_resume_preserves_workspace_rag_fields() -> None:
    ws_id = uuid4()
    user_id = uuid4()
    doc_id = uuid4()
    expected_coll = settings.workspace_collection_name(ws_id)

    captured_ms: list = []
    captured_ag: list = []

    class FakeMS:
        async def stream(self, req):
            captured_ms.append(req)
            yield RouterStreamEvent(event="done", route=PipelineRoute.MULTI_STEP, data={})

    class FakeAG:
        async def stream(self, req):
            captured_ag.append(req)
            yield RouterStreamEvent(event="done", route=PipelineRoute.AGENTIC, data={})

    qr = QueryRouter(
        model_name="test-router",
        execution_model_name="test-main",
        client=MagicMock(),
        multi_step_router=FakeMS(),  # type: ignore[arg-type]
        agentic_router=FakeAG(),  # type: ignore[arg-type]
    )

    dispatch = RouterDispatchRequest(
        query="Resume check",
        user_id=user_id,
        workspace_id=ws_id,
        rag_collection_name=expected_coll,
        sender_name="Alice",
        document_ids=[doc_id],
        resume_from_checkpoint=True,
    )

    _ = [ev async for ev in qr.stream_resume(route=PipelineRoute.MULTI_STEP, request=dispatch)]
    _ = [ev async for ev in qr.stream_resume(route=PipelineRoute.AGENTIC, request=dispatch)]

    assert captured_ms[0].workspace_id == ws_id
    assert captured_ms[0].rag_collection_name == expected_coll
    assert captured_ms[0].sender_name == "Alice"

    assert captured_ag[0].workspace_id == ws_id
    assert captured_ag[0].rag_collection_name == expected_coll
    assert captured_ag[0].sender_name == "Alice"


@pytest.mark.asyncio
async def test_repoint_duplicate_document_links_updates_workspace_attachments() -> None:
    dup_id = uuid4()
    canon_id = uuid4()
    user_id = uuid4()

    db = MagicMock()
    empty_res = MagicMock()
    empty_res.all.return_value = []
    ws_update_res = MagicMock()
    ws_update_res.rowcount = 1

    db.execute = AsyncMock(side_effect=[empty_res, empty_res, ws_update_res])
    db.flush = AsyncMock()

    repo = IngestionRepository(db=db)
    await repo.repoint_duplicate_document_links(
        duplicate_doc_id=dup_id,
        existing_doc_id=canon_id,
        user_id=user_id,
    )

    assert db.execute.await_count == 3
    third_stmt = str(db.execute.await_args_list[2].args[0])
    assert "message_attachments" in third_stmt
    assert "ingestion_document_id" in third_stmt
    db.flush.assert_awaited_once()


@pytest.mark.asyncio
async def test_document_source_service_workspace_chunk_lookup_allows_teammate_chunks() -> None:
    ws_id = uuid4()
    viewer_id = uuid4()
    uploader_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    expected_coll = settings.workspace_collection_name(ws_id)

    qdrant = MagicMock()
    qdrant.collection_exists = AsyncMock(return_value=True)
    qdrant.retrieve = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=str(chunk_id),
                payload={
                    "document_id": str(doc_id),
                    "user_id": str(uploader_id),
                    "content": "Shared runbook section text.",
                    "chunk_type": "text",
                    "page": 2,
                    "path": "Operations > Escalation",
                },
            )
        ]
    )

    svc = DocumentSourceService(
        repo=MagicMock(),
        s3_service=None,
        qdrant=qdrant,
    )
    target, prev_item, next_item = await svc._fetch_target_and_neighbors(
        user_id=viewer_id,
        document_id=doc_id,
        chunk_id=chunk_id,
        include_neighbors=False,
        workspace_id=ws_id,
    )

    assert target is not None
    assert target.chunk_id == chunk_id
    assert target.content == "Shared runbook section text."
    assert prev_item is None and next_item is None
    assert qdrant.retrieve.await_args.kwargs["collection_name"] == expected_coll


def test_clean_workspace_ai_query_strips_leading_rem_mention() -> None:
    assert (
        _clean_workspace_ai_query("@rem can you explain to me what's the meaning of Runbook.")
        == "can you explain to me what's the meaning of Runbook."
    )
    assert _clean_workspace_ai_query("  @AI: summarize this doc") == "summarize this doc"
    assert _clean_workspace_ai_query("@rem") == "@rem"
    assert _clean_workspace_ai_query("Plain question") == "Plain question"


@pytest.mark.asyncio
async def test_select_route_tools_keeps_inspect_image_for_visual_queries() -> None:
    from modules.mcp_server.tool_retrieval.retriever import (
        AdaptiveToolRetriever,
        select_route_tools,
    )
    from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem

    tools = [
        ToolCatalogItem(tool_id=f"t{i}", tool_name=name, description=desc)
        for i, (name, desc) in enumerate(
            [
                ("search_document_chunks", "Hybrid search over document chunks"),
                ("browse_document_outline", "Browse document outline and headings"),
                ("read_document_section", "Read document pages or section"),
                ("expand_chunk_context", "Expand neighboring document chunks"),
                ("run_duckdb_sql", "Run SQL over spreadsheet tables"),
                ("inspect_image", "Visually inspect an S3 image asset with VLM"),
            ]
        )
    ]
    retriever = AdaptiveToolRetriever(bypass_threshold=3, max_k=3)
    retriever.vector_store = MagicMock()
    retriever.vector_store.is_available.return_value = False

    res = await select_route_tools(
        retriever=retriever,
        authorized_tools=tools,
        thoughts=["can you view the architecture diagram in the doc?"],
        chunks=[],
        max_total=3,
    )
    assert "inspect_image" in {t.tool_name for t in res.tools}


def test_tool_request_scope_tracks_registered_chunks_and_asset_keys() -> None:
    from modules.rag.chunkings.schema import AssetMetadata

    scope = ToolRequestScope(scope_type="workspace", workspace_id=uuid4(), channel_id=uuid4())
    chunk_id = uuid4()
    doc_id = uuid4()
    img_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.92,
        chunk_type="image",
        content="Architecture diagram",
        image_url="https://example.com/signed.png",
        asset_metadata=AssetMetadata(
            asset_id="fig-1",
            asset_key="s3://hybrid-agentic-rag/rag/assets/doc/fig-1.png",
        ),
    )

    scope.register_chunks([img_chunk, img_chunk])
    assert len(scope.registered_chunks) == 1
    assert scope.registered_chunks[0].chunk_id == chunk_id
    assert "s3://hybrid-agentic-rag/rag/assets/doc/fig-1.png" in scope.allowed_asset_keys


@pytest.mark.asyncio
async def test_workspace_documents_mcp_tool_uses_workspace_channel_scope() -> None:
    from datetime import datetime, timezone
    from modules.coworkspace.model import WorkspaceDocStatus, WorkspaceDocType
    from modules.mcp_server.resources.workspace_documents.service import (
        AgentWorkspaceDocumentService,
    )

    ws_id = uuid4()
    ch_id = uuid4()
    user_id = uuid4()
    doc_id = uuid4()

    fake_doc = SimpleNamespace(
        id=doc_id,
        title="Channel Runbook Canvas",
        doc_type=WorkspaceDocType.DOCUMENT,
        status=WorkspaceDocStatus.DRAFT,
        current_version=1,
        updated_at=datetime.now(timezone.utc),
    )
    fake_repo = MagicMock()
    fake_repo.list_workspace_channel_documents = AsyncMock(return_value=[fake_doc])
    fake_repo.create_workspace_channel_document = AsyncMock(return_value=fake_doc)
    fake_repo.create_revision = AsyncMock()
    fake_repo.db = MagicMock()
    fake_repo.db.commit = AsyncMock()

    fake_doc_svc = SimpleNamespace(repo=fake_repo)
    scope = ToolRequestScope(
        scope_type="workspace",
        user_id=user_id,
        workspace_id=ws_id,
        channel_id=ch_id,
        thread_id=str(ch_id),
    )
    svc = AgentWorkspaceDocumentService(doc_service=fake_doc_svc, scope=scope)

    listed = await svc.list_workspace_documents(limit=10)
    assert listed.total == 1
    assert listed.documents[0].title == "Channel Runbook Canvas"
    fake_repo.list_workspace_channel_documents.assert_awaited_once_with(
        workspace_id=ws_id,
        channel_id=ch_id,
    )

    created = await svc.create_workspace_document(
        title="New Team Plan",
        content_markdown="# Plan",
    )
    assert created.document_id == str(doc_id)
    fake_repo.create_workspace_channel_document.assert_awaited_once()
    fake_repo.db.commit.assert_awaited_once()

