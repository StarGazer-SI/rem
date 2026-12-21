"""Offline unit tests for Co-Authored Workspace Documents, Export, RAG Publish & MCP Tools."""

from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

from docx import Document as DocxDocument
from fastapi import FastAPI
from fastmcp import Client
import pytest

from exceptions.app_exception import BadRequestException, ConflictException
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.resources.workspace_documents.service import (
    AgentWorkspaceDocumentService,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.server import mcp
from modules.personal_chat.chat.model import Visibility
from modules.coworkspace.exporter import WorkspaceDocumentExporter
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocStatus,
    WorkspaceDocType,
)
from modules.coworkspace.router import router as workspace_documents_router
from modules.coworkspace.schema import (
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
    RollbackDocumentRequest,
    UpdateWorkspaceDocumentRequest,
)
from modules.coworkspace.service import (
    WorkspaceDocumentService,
    _sha256_text,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_revision(
    *,
    doc_id: UUID,
    version_number: int,
    content_text: str,
    author_type: DocAuthorType = DocAuthorType.USER,
    author_user_id: UUID | None = None,
    change_summary: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        document_id=doc_id,
        version_number=version_number,
        author_type=author_type,
        author_user_id=author_user_id,
        source_message_id=None,
        change_summary=change_summary,
        content_text=content_text,
        content_hash=_sha256_text(content_text),
        created_at=_now(),
    )


def _make_doc(
    *,
    owner_user_id: UUID,
    conversation_id: UUID | None = None,
    title: str = "Q4 Travel Policy Draft",
    current_version: int = 1,
    current_revision: SimpleNamespace | None = None,
    locked_by_run_id: UUID | None = None,
    status: WorkspaceDocStatus = WorkspaceDocStatus.DRAFT,
) -> SimpleNamespace:
    doc_id = current_revision.document_id if current_revision else uuid4()
    ts = _now()
    return SimpleNamespace(
        id=doc_id,
        owner_user_id=owner_user_id,
        folder_id=None,
        conversation_id=conversation_id or uuid4(),
        published_ingestion_document_id=None,
        title=title,
        doc_type=WorkspaceDocType.DOCUMENT,
        content_format=DocContentFormat.MARKDOWN,
        status=status,
        visibility=Visibility.PRIVATE,
        current_version=current_version,
        current_revision_id=current_revision.id if current_revision else None,
        current_revision=current_revision,
        locked_by_run_id=locked_by_run_id,
        coauthor_messages_json=[],
        created_at=ts,
        updated_at=ts,
    )


def _make_mock_repo() -> MagicMock:
    repo = MagicMock()
    repo.db = MagicMock()
    repo.db.commit = AsyncMock()
    repo.db.rollback = AsyncMock()
    repo.get_owned_folder = AsyncMock(return_value=None)
    repo.get_owned_conversation = AsyncMock(return_value=None)
    repo.create_document = AsyncMock()
    repo.create_revision = AsyncMock()
    repo.get_document_by_id = AsyncMock(return_value=None)
    repo.list_documents = AsyncMock(return_value=[])
    repo.update_document = AsyncMock()
    repo.delete_document = AsyncMock()
    repo.list_revisions = AsyncMock(return_value=[])
    repo.get_revision_by_version = AsyncMock(return_value=None)
    repo.get_accessible_image_storage_keys = AsyncMock(return_value={})
    repo.list_conversation_embeddable_images = AsyncMock(return_value=[])
    repo.create_image_document = AsyncMock()
    repo.append_coauthor_messages = AsyncMock()
    repo.clear_coauthor_messages = AsyncMock()
    return repo


# =====================================================================
# 1. OpenAPI Route Registration & BaseSchema camelCase Check
# =====================================================================


def test_workspace_documents_openapi_routes_and_camelcase() -> None:
    app = FastAPI()
    app.include_router(workspace_documents_router)

    schema = app.openapi()
    paths = set(schema["paths"].keys())
    expected = {
        "/api/private/chat/documents",
        "/api/private/chat/documents/import",
        "/api/private/chat/documents/{document_id}",
        "/api/private/chat/documents/{document_id}/revisions",
        "/api/private/chat/documents/{document_id}/revisions/{version_number}",
        "/api/private/chat/documents/{document_id}/diff",
        "/api/private/chat/documents/{document_id}/rollback",
        "/api/private/chat/documents/{document_id}/export",
        "/api/private/chat/documents/{document_id}/publish-to-rag",
        "/api/private/chat/documents/{document_id}/images",
        "/api/private/chat/documents/{document_id}/coauthor",
        "/api/private/chat/documents/{document_id}/coauthor/messages",
    }
    assert expected.issubset(paths)

    doc_summary_props = set(
        schema["components"]["schemas"]["WorkspaceDocumentSummaryResponse"][
            "properties"
        ].keys()
    )
    assert {"currentVersion", "isLocked", "publishedIngestionDocumentId"}.issubset(
        doc_summary_props
    )


# =====================================================================
# 2. Versioning & SHA-256 Content Hash Deduplication
# =====================================================================


@pytest.mark.asyncio
async def test_revision_versioning_and_sha256_deduplication() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_revision(
        doc_id=doc_id,
        version_number=1,
        content_text="# Policy\nHotel cap is $200.",
        author_user_id=user_id,
    )
    doc = _make_doc(
        owner_user_id=user_id,
        current_version=1,
        current_revision=rev_v1,
    )

    repo = _make_mock_repo()
    repo.get_document_by_id.return_value = doc

    service = WorkspaceDocumentService(repo=repo)

    # Identical content -> skipped (deduplicated=True), no DB write
    dup_res = await service.create_revision(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=CreateDocumentRevisionRequest(
            content_text="# Policy\nHotel cap is $200.",
            change_summary="No-op save",
        ),
    )
    assert dup_res.deduplicated is True
    assert dup_res.revision.version_number == 1
    repo.create_revision.assert_not_awaited()

    # Changed content -> appends immutable v2
    rev_v2 = _make_revision(
        doc_id=doc_id,
        version_number=2,
        content_text="# Policy\nHotel cap is $250.",
        author_user_id=user_id,
        change_summary="Raised cap to $250",
    )
    repo.create_revision.return_value = rev_v2

    new_res = await service.create_revision(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=CreateDocumentRevisionRequest(
            content_text="# Policy\nHotel cap is $250.",
            change_summary="Raised cap to $250",
        ),
    )
    assert new_res.deduplicated is False
    assert new_res.revision.version_number == 2
    repo.create_revision.assert_awaited_once()
    repo.db.commit.assert_awaited_once()


# =====================================================================
# 3. Concurrency Lock Conflict (409) & Agent Lock Cleanup
# =====================================================================


@pytest.mark.asyncio
async def test_locked_document_rejects_user_edits_with_409_conflict() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_revision(doc_id=doc_id, version_number=1, content_text="Draft")
    locked_doc = _make_doc(
        owner_user_id=user_id,
        current_revision=rev_v1,
        locked_by_run_id=uuid4(),
    )

    repo = _make_mock_repo()
    repo.get_document_by_id.return_value = locked_doc
    service = WorkspaceDocumentService(repo=repo)

    with pytest.raises(ConflictException) as rev_exc:
        await service.create_revision(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=CreateDocumentRevisionRequest(content_text="User edit"),
        )
    assert rev_exc.value.error_code == "DOCUMENT_LOCKED_BY_AGENT"

    with pytest.raises(ConflictException):
        await service.update_document(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=UpdateWorkspaceDocumentRequest(title="Renamed"),
        )

    with pytest.raises(ConflictException):
        await service.rollback_document(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=RollbackDocumentRequest(target_version=1),
        )

    with pytest.raises(ConflictException):
        await service.delete_document(owner_user_id=user_id, document_id=doc_id)


@pytest.mark.asyncio
async def test_agent_revision_always_releases_lock_in_finally() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    run_id = uuid4()
    rev_v1 = _make_revision(doc_id=doc_id, version_number=1, content_text="Initial")
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_mock_repo()
    repo.get_document_by_id.return_value = doc
    repo.create_revision.side_effect = RuntimeError("Simulated DB flush error")

    service = WorkspaceDocumentService(repo=repo)
    with pytest.raises(RuntimeError):
        await service.create_revision(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=CreateDocumentRevisionRequest(content_text="Agent updated text"),
            author_type=DocAuthorType.AGENT,
            agent_run_id=run_id,
        )

    # Verify update_document was called to set lock AND cleared back to None in finally
    lock_updates = [call.args[1] for call in repo.update_document.call_args_list]
    assert {"locked_by_run_id": run_id} in lock_updates
    assert {"locked_by_run_id": None} in lock_updates


# =====================================================================
# 4. Unified Diff & Immutable Rollback
# =====================================================================


@pytest.mark.asyncio
async def test_diff_and_immutable_rollback() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_revision(
        doc_id=doc_id,
        version_number=1,
        content_text="# Guide\nLine A\nLine B\n",
    )
    rev_v2 = _make_revision(
        doc_id=doc_id,
        version_number=2,
        content_text="# Guide\nLine A\nLine C\nLine D\n",
    )
    doc = _make_doc(
        owner_user_id=user_id,
        current_version=2,
        current_revision=rev_v2,
    )

    repo = _make_mock_repo()
    repo.get_document_by_id.return_value = doc
    repo.get_revision_by_version.side_effect = lambda *, document_id, version_number: (
        rev_v1 if version_number == 1 else rev_v2
    )

    service = WorkspaceDocumentService(repo=repo)
    diff = await service.get_diff(
        owner_user_id=user_id,
        document_id=doc_id,
        from_version=1,
        to_version=2,
    )
    assert diff.changed is True
    assert diff.added_lines == 2
    assert diff.removed_lines == 1
    assert "-Line B" in diff.unified_diff
    assert "+Line C" in diff.unified_diff

    # Rollback to v1 appends new immutable v3 with v1's content
    rev_v3 = _make_revision(
        doc_id=doc_id,
        version_number=3,
        content_text=rev_v1.content_text,
        change_summary="Rolled back to v1",
    )
    repo.create_revision.return_value = rev_v3
    rb = await service.rollback_document(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=RollbackDocumentRequest(target_version=1),
    )
    assert rb.deduplicated is False
    assert rb.revision.version_number == 3
    assert rb.revision.content_text == rev_v1.content_text
    assert repo.create_revision.call_args.kwargs["version_number"] == 3


# =====================================================================
# 5. Stateless On-Demand Export (.md, .docx, .pdf) & Size Guard
# =====================================================================


@pytest.mark.asyncio
async def test_exporter_generates_valid_md_docx_and_pdf_bytes() -> None:
    sample_md = (
        "# Travel Policy 2026\n\n"
        "All employees must follow **economy class** and *approved* hotels (`tier-1`).\n\n"
        "> Receipts are required within 14 days.\n\n"
        "- Hotel cap: **$200/night**\n"
        "- Meal allowance: $60/day\n\n"
        "1. Book via portal\n"
        "2. Upload receipts\n\n"
        "| Category | Limit |\n"
        "| --- | --- |\n"
        "| Hotel | $200 |\n"
        "| Meals | $60 |\n\n"
        "```sql\nSELECT * FROM expenses LIMIT 10;\n```\n"
    )
    exporter = WorkspaceDocumentExporter()

    # .md
    md_bytes, md_mime, md_name = await exporter.export(
        title="Travel Policy 2026",
        content_text=sample_md,
        fmt="md",
        version=2,
    )
    assert md_bytes.decode("utf-8") == sample_md
    assert md_mime == "text/markdown; charset=utf-8"
    assert md_name == "Travel_Policy_2026_v2.md"

    # .docx (valid OOXML zip readable by python-docx)
    docx_bytes, docx_mime, docx_name = await exporter.export(
        title="Travel Policy 2026",
        content_text=sample_md,
        fmt="docx",
        version=2,
    )
    assert docx_bytes.startswith(b"PK\x03\x04")
    assert "wordprocessingml" in docx_mime
    assert docx_name.endswith(".docx")
    parsed_docx = DocxDocument(BytesIO(docx_bytes))
    full_docx_text = "\n".join(p.text for p in parsed_docx.paragraphs)
    assert "Travel Policy 2026" in full_docx_text
    assert "economy class" in full_docx_text
    assert len(parsed_docx.tables) == 1
    assert parsed_docx.tables[0].cell(1, 1).text == "$200"

    # .pdf (pure-Python ReportLab valid PDF header & non-trivial body)
    pdf_bytes, pdf_mime, pdf_name = await exporter.export(
        title="Travel Policy 2026",
        content_text=sample_md,
        fmt="pdf",
        version=2,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000
    assert pdf_mime == "application/pdf"
    assert pdf_name.endswith(".pdf")

    # Size cap enforced cleanly
    tiny_exporter = WorkspaceDocumentExporter(max_bytes=10)
    with pytest.raises(BadRequestException) as size_exc:
        await tiny_exporter.export(
            title="Huge",
            content_text="X" * 100,
            fmt="pdf",
        )
    assert size_exc.value.error_code == "EXPORT_SIZE_LIMIT_EXCEEDED"


# =====================================================================
# 6. Publish to RAG (Via S3 + IngestionPipelineService)
# =====================================================================


@pytest.mark.asyncio
async def test_publish_to_rag_uploads_markdown_and_marks_finalized() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    ingested_id = uuid4()
    rev_v1 = _make_revision(
        doc_id=doc_id,
        version_number=1,
        content_text="# Final Handbook\nApproved rules.",
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_mock_repo()
    repo.get_document_by_id.return_value = doc

    async def _fake_update(target_doc, updates):
        for k, v in updates.items():
            setattr(target_doc, k, v)
        return target_doc

    repo.update_document.side_effect = _fake_update

    s3_mock = MagicMock()
    s3_mock.upload_bytes = AsyncMock(
        return_value=f"s3://project-storage/workspace_published/{user_id}/doc.md"
    )

    ingestion_svc = MagicMock()
    confirmed_doc = SimpleNamespace(id=ingested_id, status="pending")
    ingestion_svc.bulk_confirm_uploads = AsyncMock(return_value=[confirmed_doc])

    service = WorkspaceDocumentService(repo=repo, s3_service=s3_mock)
    resp, confirmed = await service.publish_to_rag(
        owner_user_id=user_id,
        document_id=doc_id,
        ingestion_service=ingestion_svc,
    )

    assert resp.ingestion_document_id == ingested_id
    assert resp.ingestion_status == "pending"
    assert resp.document.status == WorkspaceDocStatus.FINALIZED
    assert resp.document.published_ingestion_document_id == ingested_id
    assert len(confirmed) == 1
    s3_mock.upload_bytes.assert_awaited_once()
    ingestion_svc.bulk_confirm_uploads.assert_awaited_once()
    confirm_kwargs = ingestion_svc.bulk_confirm_uploads.call_args.kwargs
    assert confirm_kwargs["conversation_id"] == doc.conversation_id
    assert confirm_kwargs["folder_id"] is None
    repo.db.commit.assert_awaited_once()


# =====================================================================
# 7. MCP Agent Document Tools Registration & User-Scope Guard
# =====================================================================


@pytest.mark.asyncio
async def test_mcp_workspace_document_tools_registered_and_scope_guarded() -> None:
    async with Client(mcp) as client:
        tools = await client.list_tools()

    by_name = {t.name: t for t in tools}
    for name in (
        "list_workspace_documents",
        "create_workspace_document",
        "read_workspace_document",
        "update_workspace_document",
    ):
        assert name in by_name
        assert len(by_name[name].description or "") >= 120
        tags = set((by_name[name].meta or {}).get("fastmcp", {}).get("tags", []))
        assert {"single_step", "multi_step", "agentic"}.issubset(tags)

    # Without authenticated user scope, AgentWorkspaceDocumentService blocks immediately
    unscoped_svc = AgentWorkspaceDocumentService(
        doc_service=MagicMock(spec=WorkspaceDocumentService),
        scope=None,
    )
    with pytest.raises(GuardrailError):
        await unscoped_svc.create_workspace_document(
            title="Unauthorized",
            content_markdown="Should fail",
        )

    # With authenticated user scope, delegates cleanly with server-side user_id
    user_id = uuid4()
    thread_id = str(uuid4())
    doc_id = uuid4()
    fake_doc_service = MagicMock(spec=WorkspaceDocumentService)
    fake_doc_service.create_document = AsyncMock(
        return_value=SimpleNamespace(
            document=SimpleNamespace(
                id=doc_id,
                title="Memo",
                current_version=1,
                status=WorkspaceDocStatus.DRAFT,
            )
        )
    )
    scoped_svc = AgentWorkspaceDocumentService(
        doc_service=fake_doc_service,
        scope=ToolRequestScope(user_id=user_id, thread_id=thread_id),
    )
    created = await scoped_svc.create_workspace_document(
        title="Memo",
        content_markdown="# Memo\nHello",
    )
    assert created.document_id == str(doc_id)
    assert created.version_number == 1
    assert fake_doc_service.create_document.call_args.kwargs["owner_user_id"] == user_id
    assert (
        fake_doc_service.create_document.call_args.kwargs["author_type"]
        == DocAuthorType.AGENT
    )
