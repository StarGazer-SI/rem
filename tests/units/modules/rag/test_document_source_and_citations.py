from datetime import datetime, timezone
from decimal import Decimal
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from exceptions.app_exception import NotFoundException
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.repository import AgentRunRepository
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import SendChatMessageRequest
from modules.personal_chat.chat.model import (
    CitationType,
    ConversationStatus,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.personal_chat.chat.service import ChatService
from modules.rag.chunkings.schema import AssetMetadata
from modules.rag.document_source import (
    DocumentSourceService,
    build_highlight_snippet,
    extract_cited_indices,
    locate_text_highlight,
    strip_invalid_citation_markers,
)
from modules.rag.ingestion_pipeline.model import AssetType, IngestionStatus
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.schema import RouterStreamEvent
from modules.router.personal_chat.single_step import _chunks_to_citations
from shares.route_enums import PipelineRoute


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_fake_session_factory():
    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def commit(self):
            pass

        async def rollback(self):
            pass

    return lambda: _FakeSession()


# =====================================================================
# 1. Citation Anchor & Text Highlight Utilities
# =====================================================================


def test_citation_anchor_and_highlight_helpers() -> None:
    text = "Remote work is 3 days/week [1] and travel is reimbursed [2], per hallucination [9]."
    assert extract_cited_indices(text) == {1, 2, 9}

    cleaned = strip_invalid_citation_markers(text, valid_indices={1, 2})
    assert "[1]" in cleaned
    assert "[2]" in cleaned
    assert "[9]" not in cleaned
    assert "hallucination." in cleaned

    doc_text = (
        "# HR Handbook\n\n"
        "## Remote Work\n"
        "Employees may work remotely up to 3 days per week with manager approval.\n\n"
        "## Travel\n"
        "Receipts are required for expenses over $25.\n"
    )
    chunk_text = "Employees may work remotely up to 3 days per week with manager approval."
    loc = locate_text_highlight(doc_text, chunk_text)
    assert loc is not None
    assert loc.start_line == 4
    assert loc.end_line == 4
    assert doc_text[loc.start_char : loc.end_char] == chunk_text

    snippet = build_highlight_snippet("Line 1\n\nLine 2   with   spaces", max_chars=240)
    assert snippet == "Line 1 Line 2 with spaces"


# =====================================================================
# 2. _chunks_to_citations Preserves Verbatim Chunk Content (NOT just path)
# =====================================================================


@pytest.mark.asyncio
async def test_chunks_to_citations_and_bulk_create_preserve_verbatim_excerpt() -> None:
    doc_id = uuid4()
    chunk_id = uuid4()
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.92,
        chunk_type="text",
        content="Employees are eligible for 20 days of paid annual leave after probation.",
        source="s3://bucket/hr_policy.pdf",
        page=4,
        path="Section 3 > Leave Policy > Annual Leave",
        asset_metadata=AssetMetadata(asset_id="a1", bbox=[10, 20, 300, 400]),
    )

    cits = _chunks_to_citations([chunk])
    assert len(cits) == 1
    assert cits[0].citation_index == 1
    assert cits[0].excerpt == "Employees are eligible for 20 days of paid annual leave after probation."
    assert cits[0].section_path == "Section 3 > Leave Policy > Annual Leave"
    assert cits[0].bbox == [10, 20, 300, 400]

    # Verify AgentRunRepository.bulk_create_citations persists verbatim excerpt, NOT path!
    fake_db = MagicMock()
    fake_db.add = MagicMock()
    fake_db.flush = AsyncMock()
    repo = AgentRunRepository(db=fake_db)
    rows = await repo.bulk_create_citations(
        message_id=uuid4(),
        citations=[cits[0].model_dump(mode="python")],
    )
    assert len(rows) == 1
    assert rows[0].citation_index == 1
    assert rows[0].excerpt == "Employees are eligible for 20 days of paid annual leave after probation."


# =====================================================================
# 3. Orchestrator Enriches Live SSE Citations, Strips Orphan [N] & Saves citation_meta
# =====================================================================


@pytest.mark.asyncio
async def test_orchestrator_enriches_sse_citations_and_strips_out_of_range_brackets() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    chunk_1_id = uuid4()
    chunk_2_id = uuid4()
    assistant_updates: list[dict] = []

    async def _fake_router_stream(_req):
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.SINGLE_STEP,
            data={"route": "single_step", "reason": "policy"},
        )
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.SINGLE_STEP,
            data={"delta": "Annual leave is 20 days [1] and invalid ref [7]."},
        )
        yield RouterStreamEvent(
            event="citations",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "citations": [
                    {
                        "citation_index": 1,
                        "chunk_id": chunk_1_id,
                        "document_id": doc_id,
                        "page": 4,
                        "path": "Section 3 > Annual Leave",
                        "section_path": "Section 3 > Annual Leave",
                        "excerpt": "Employees receive 20 days of paid annual leave.",
                        "chunk_type": "text",
                        "score": 0.91,
                    },
                    {
                        "citation_index": 2,
                        "chunk_id": chunk_2_id,
                        "document_id": doc_id,
                        "page": 5,
                        "path": "Section 4 > Sick Leave",
                        "section_path": "Section 4 > Sick Leave",
                        "excerpt": "Sick leave requires a doctor note after 3 days.",
                        "chunk_type": "text",
                        "score": 0.65,
                    },
                ]
            },
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SINGLE_STEP,
            data={
                "model_answer": "Annual leave is 20 days [1] and invalid ref [7].",
                "model_name": "gpt-4o-mini",
            },
        )

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_conversation_by_id(self, **kwargs):
            return SimpleNamespace(
                id=conv_id,
                owner_user_id=user_id,
                status=ConversationStatus.ACTIVE,
                active_leaf_message_id=None,
            )

        async def get_owned_documents_by_ids(self, *, owner_user_id, document_ids):
            return [
                SimpleNamespace(
                    id=doc_id,
                    user_id=owner_user_id,
                    filename="HR_Handbook_2026.pdf",
                    file_type="pdf",
                    mime_type="application/pdf",
                    file_size_bytes=50_000,
                    storage_key="uploads/hr.pdf",
                    status=IngestionStatus.COMPLETED,
                )
            ]

    class _FakeChatSvc:
        def __init__(self, repo, memory_service, s3_service):
            pass

        async def resolve_effective_context(self, **kwargs):
            return EffectiveChatContext(
                conversation_id=conv_id,
                pinned_document_ids=[doc_id],
                effective_model="gpt-4o-mini",
            )

    class _FakeAgentRepo:
        def __init__(self, db):
            self.db = db

        async def has_pending_hil(self, **kwargs):
            return False

        async def get_next_turn_index(self, **kwargs):
            return 1

        async def create_message(self, **kwargs):
            return SimpleNamespace(id=uuid4(), created_at=_now(), **kwargs)

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def update_message(self, *, message_id, updates):
            assistant_updates.append(updates)

        async def bulk_create_citations(self, *, message_id, citations):
            return [
                SimpleNamespace(
                    id=uuid4(),
                    citation_index=c["citation_index"],
                    citation_type=CitationType.TEXT_CHUNK,
                    document_id=c["document_id"],
                    chunk_asset_id=None,
                    tabular_table_id=None,
                    qdrant_chunk_id=c["chunk_id"],
                    page_number=c["page"],
                    relevance_score=Decimal("0.9100"),
                    excerpt=c["excerpt"],
                )
                for c in citations
            ]

        async def update_run(self, **kwargs):
            pass

        async def update_conversation_after_turn(self, **kwargs):
            pass

        async def release_document_locks_for_run(self, **kwargs):
            pass

        async def get_run_by_id(self, **kwargs):
            return None

        async def get_message_by_id(self, **kwargs):
            return SimpleNamespace(id=kwargs["message_id"], created_at=_now())

    run_manager = AgentRunManager()
    memory_svc = MagicMock()
    memory_svc.record_turn = AsyncMock()

    with (
        patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo),
        patch("modules.personal_chat.agent.orchestrator.ChatService", _FakeChatSvc),
        patch("modules.personal_chat.agent.orchestrator.AgentRunRepository", _FakeAgentRepo),
    ):
        orch = ChatOrchestratorService(
            query_router=SimpleNamespace(stream=_fake_router_stream),
            memory_service=memory_svc,
            run_manager=run_manager,
            session_factory_provider=lambda: _make_fake_session_factory(),
            mcp_tools_resolver=AsyncMock(return_value=None),
        )
        handle, run_id, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="How many annual leave days?", stream=True),
        )
        resp = await run_manager.await_completion(run_id=run_id, owner_user_id=user_id)

    assert resp is not None
    # Hallucinated [7] stripped, valid [1] kept
    assert "[1]" in resp.answer
    assert "[7]" not in resp.answer

    # Live SSE `citations` event is enriched with documentFilename, sectionPath, excerpt, citedInAnswer
    buffered_events = [ev async for ev in handle.subscribe(after_seq=0)]
    sse_events = [ev.to_wire_payload() for ev in buffered_events]
    cit_sse = next(e for e in sse_events if e["event"] == "citations")
    sse_cits = cit_sse["data"]["citations"]
    assert len(sse_cits) == 2
    assert sse_cits[0]["citationIndex"] == 1
    assert sse_cits[0]["documentFilename"] == "HR_Handbook_2026.pdf"
    assert sse_cits[0]["sectionPath"] == "Section 3 > Annual Leave"
    assert sse_cits[0]["excerpt"] == "Employees receive 20 days of paid annual leave."
    assert sse_cits[0]["citedInAnswer"] is True
    assert sse_cits[1]["citedInAnswer"] is False

    # Persisted assistant message metadata_json carries citation_meta for GET /messages hydration
    assert assistant_updates[-1]["metadata_json"]["citation_meta"]["1"]["section_path"] == "Section 3 > Annual Leave"
    assert assistant_updates[-1]["metadata_json"]["citation_meta"]["2"]["cited_in_answer"] is False


# =====================================================================
# 4. Reusable DocumentSourceService Modal API (Markdown Highlight, PDF/Asset, Tabular, 404)
# =====================================================================


@pytest.mark.asyncio
async def test_document_source_service_returns_text_highlight_neighbors_and_presigned_url() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    prev_id = uuid4()
    chunk_id = uuid4()
    next_id = uuid4()

    md_content = (
        "# Policy\n\n"
        "Intro paragraph.\n\n"
        "Remote work is allowed up to 3 days per week.\n\n"
        "Equipment stipend is $500.\n"
    )

    repo = MagicMock()
    repo.get_accessible_document = AsyncMock(
        return_value=SimpleNamespace(
            id=doc_id,
            user_id=user_id,
            filename="policy.md",
            file_type="md",
            mime_type="text/markdown",
            file_size_bytes=len(md_content.encode("utf-8")),
            storage_key="uploads/policy.md",
            status=IngestionStatus.COMPLETED,
            created_at=_now(),
        )
    )
    repo.get_chunk_asset = AsyncMock(return_value=None)
    repo.get_tabular_table = AsyncMock(return_value=None)

    s3 = MagicMock()
    s3.generate_download_url = AsyncMock(return_value="https://s3.example/policy.md?sig=1")
    s3.download_bytes = AsyncMock(return_value=(md_content.encode("utf-8"), "text/markdown"))

    target_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=0.95,
        chunk_type="text",
        content="Remote work is allowed up to 3 days per week.",
        page=1,
        path="Policy > Remote Work",
        prev_id=prev_id,
        next_id=next_id,
    )
    prev_chunk = RetrievedChunk(
        chunk_id=prev_id,
        document_id=doc_id,
        score=0.0,
        chunk_type="text",
        content="Intro paragraph.",
        page=1,
        path="Policy",
    )
    next_chunk = RetrievedChunk(
        chunk_id=next_id,
        document_id=doc_id,
        score=0.0,
        chunk_type="text",
        content="Equipment stipend is $500.",
        page=1,
        path="Policy > Stipend",
    )

    fake_qdrant = MagicMock()
    svc = DocumentSourceService(repo=repo, s3_service=s3, qdrant=fake_qdrant)

    async def _fake_get_chunks(chunk_ids, user_id=None, collection_name=None):
        mapping = {
            chunk_id: target_chunk,
            prev_id: prev_chunk,
            next_id: next_chunk,
        }
        return [mapping[cid] for cid in chunk_ids if cid in mapping]

    with patch(
        "modules.rag.document_source.service.DocumentRetrievalRepository.get_qdrant_chunks_by_ids",
        new=AsyncMock(side_effect=_fake_get_chunks),
    ):
        res = await svc.get_source_view(
            user_id=user_id,
            document_id=doc_id,
            chunk_id=chunk_id,
        )

    assert res.document_id == doc_id
    assert res.filename == "policy.md"
    assert res.document_url == "https://s3.example/policy.md?sig=1"
    assert res.target_chunk is not None
    assert res.target_chunk.content == "Remote work is allowed up to 3 days per week."
    assert res.prev_chunk is not None and res.prev_chunk.content == "Intro paragraph."
    assert res.next_chunk is not None and res.next_chunk.content == "Equipment stipend is $500."
    assert res.document_text == md_content
    assert res.text_highlight is not None
    assert res.text_highlight.start_line == 5
    assert res.text_highlight.matched_text == "Remote work is allowed up to 3 days per week."
    assert res.highlight_text == "Remote work is allowed up to 3 days per week."


@pytest.mark.asyncio
async def test_document_source_service_handles_tabular_asset_and_tenant_404() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    tbl_id = uuid4()
    asset_id = uuid4()

    repo = MagicMock()
    repo.get_accessible_document = AsyncMock(return_value=None)
    svc_missing = DocumentSourceService(repo=repo, s3_service=None, qdrant=None)
    with pytest.raises(NotFoundException) as exc:
        await svc_missing.get_source_view(user_id=user_id, document_id=doc_id)
    assert exc.value.error_code == "DOCUMENT_NOT_FOUND"

    # CSV tabular + image asset hydration
    repo.get_accessible_document = AsyncMock(
        return_value=SimpleNamespace(
            id=doc_id,
            user_id=user_id,
            filename="q3_sales.csv",
            file_type="csv",
            mime_type="text/csv",
            file_size_bytes=120,
            storage_key="uploads/q3_sales.csv",
            status=IngestionStatus.COMPLETED,
            created_at=_now(),
        )
    )
    repo.get_tabular_table = AsyncMock(
        return_value=SimpleNamespace(
            id=tbl_id,
            sheet_name="q3_sales",
            table_title="Q3 Sales",
            duckdb_table_name="tbl_q3_sales",
            row_count=2,
            column_count=2,
            columns_schema=[{"name": "region", "type": "VARCHAR"}],
        )
    )
    repo.get_chunk_asset = AsyncMock(
        return_value=SimpleNamespace(
            id=asset_id,
            asset_type=AssetType.CHART,
            mime_type="image/png",
            page=2,
            width=800,
            height=600,
            bbox=[0, 0, 800, 600],
            vlm_description="Bar chart comparing APAC and EMEA.",
            storage_key="assets/chart.png",
        )
    )

    s3 = MagicMock()
    s3.generate_download_url = AsyncMock(
        side_effect=lambda object_key, expires_in=3600: f"https://s3.example/{object_key}"
    )
    s3.download_bytes = AsyncMock(return_value=(b"region,sales\nAPAC,100\nEMEA,80\n", "text/csv"))

    svc = DocumentSourceService(repo=repo, s3_service=s3, qdrant=None)
    res = await svc.get_source_view(
        user_id=user_id,
        document_id=doc_id,
        chunk_asset_id=asset_id,
        tabular_table_id=tbl_id,
    )

    assert res.tabular_preview is not None
    assert res.tabular_preview.duckdb_table_name == "tbl_q3_sales"
    assert "APAC" in (res.tabular_preview.preview_markdown or "")
    assert res.asset_preview is not None
    assert res.asset_preview.image_url == "https://s3.example/assets/chart.png"
    assert res.asset_preview.bbox == [0, 0, 800, 600]
