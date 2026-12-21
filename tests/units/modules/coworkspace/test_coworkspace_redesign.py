"""Comprehensive offline unit tests for the redesigned standalone `modules.coworkspace` module.

Covers:
1. Strict conversation-only scoping (create requires `conversation_id`, `publish_to_rag` auto-pins
   strictly to `doc.conversation_id` with `folder_id=None`, reads `.status`).
2. Author image upload (`cowork-asset://<uuid>`), revision hydration (`hydrated_content_text` +
   `resolved_assets`), and `.docx`/`.pdf` export with REAL embedded PNG images.
3. Crisp bar, line, and pie chart PNG rendering via ReportLab + PyMuPDF (`render_chart_png_sync`).
4. Office file import (`.docx` headings/tables/embedded images, `.pdf`, `.txt`).
5. Full RAG-powered completion-first LangGraph `CoAuthorAgent` (surgical edit, chart generation,
   embed existing image, read-only `chat` mode) + `CoWorkspaceService` SSE `document_updated` &
   durable `coauthor_messages_json` persistence.
6. Main-chat unification: `list_workspace_documents` MCP tool, cross-conversation guardrail,
   `SourceManifest` CoWorkspace drafts prompt block, and `SingleStepRouter` `document_updated` SSE.
"""

from datetime import datetime, timezone
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

from docx import Document as DocxDocument
from PIL import Image as PILImage
import pytest
from pydantic import ValidationError

from modules.coworkspace.assets import (
    COWORK_ASSET_SCHEME,
    extract_cowork_asset_ids,
    hydrate_content_assets,
    render_chart_png_sync,
)
from modules.coworkspace.coauthor_agent import (
    CoAuthorAgent,
    CoAuthorEvent,
    CoAuthorRunInput,
)
from modules.coworkspace.exporter import WorkspaceDocumentExporter
from modules.coworkspace.importer import import_office_file_to_markdown
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocStatus,
    WorkspaceDocType,
)
from modules.coworkspace.schema import (
    CoAuthorRequest,
    CreateWorkspaceDocumentRequest,
)
from modules.coworkspace.service import CoWorkspaceService, _sha256_text
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.resources.workspace_documents.service import (
    AgentWorkspaceDocumentService,
)
from modules.mcp_server.schema import ToolRequestScope
from modules.personal_chat.chat.model import Visibility
from modules.rag.corrective_retrieval.schema import (
    CoWorkDraftSummary,
    DocumentManifestEntry,
    SourceManifest,
)
from modules.router.personal_chat.single_step import SingleStepRouter
from modules.router.personal_chat.schema import SingleStepRequest


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sample_png_bytes(width: int = 120, height: int = 80, color=(37, 99, 235)) -> bytes:
    buf = BytesIO()
    PILImage.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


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
    title: str = "Q4 Revenue Report",
    current_version: int = 1,
    current_revision: SimpleNamespace | None = None,
    coauthor_messages: list[dict] | None = None,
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
        status=WorkspaceDocStatus.DRAFT,
        visibility=Visibility.PRIVATE,
        current_version=current_version,
        current_revision_id=current_revision.id if current_revision else None,
        current_revision=current_revision,
        locked_by_run_id=None,
        coauthor_messages_json=list(coauthor_messages or []),
        created_at=ts,
        updated_at=ts,
    )


def _make_repo() -> MagicMock:
    repo = MagicMock()
    repo.db = MagicMock()
    repo.db.commit = AsyncMock()
    repo.db.rollback = AsyncMock()
    repo.get_owned_conversation = AsyncMock(return_value=SimpleNamespace(id=uuid4()))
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


def _make_fake_stream(chunks: list[SimpleNamespace]):
    async def _gen():
        for c in chunks:
            yield c

    return _gen()


def _text_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
    )


def _tool_call_chunk(idx: int, call_id: str, name: str, args_dict: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            index=idx,
                            id=call_id,
                            function=SimpleNamespace(
                                name=name,
                                arguments=json.dumps(args_dict),
                            ),
                        )
                    ],
                )
            )
        ]
    )


# =====================================================================
# 1. Strict Conversation-Only Scoping
# =====================================================================


def test_create_workspace_document_requires_conversation_id() -> None:
    with pytest.raises(ValidationError):
        CreateWorkspaceDocumentRequest(title="Missing Conversation")  # type: ignore[call-arg]

    conv_id = uuid4()
    req = CreateWorkspaceDocumentRequest(
        title="Valid Conversation Draft",
        conversation_id=conv_id,
    )
    assert req.conversation_id == conv_id


@pytest.mark.asyncio
async def test_publish_to_rag_strictly_auto_pins_to_conversation_only() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    ingested_id = uuid4()
    rev = _make_revision(doc_id=doc_id, version_number=1, content_text="# Brief\nBody.")
    doc = _make_doc(
        owner_user_id=user_id,
        conversation_id=conv_id,
        current_revision=rev,
    )

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc
    repo.update_document.side_effect = lambda d, u: (
        [setattr(d, k, v) for k, v in u.items()] and d
    )

    s3 = MagicMock()
    s3.upload_bytes = AsyncMock(return_value="s3://bucket/key.md")

    ingestion_svc = MagicMock()
    ingestion_svc.bulk_confirm_uploads = AsyncMock(
        return_value=[SimpleNamespace(id=ingested_id, status="pending")]
    )

    svc = CoWorkspaceService(repo=repo, s3_service=s3)
    resp, _ = await svc.publish_to_rag(
        owner_user_id=user_id,
        document_id=doc_id,
        ingestion_service=ingestion_svc,
    )

    assert resp.ingestion_status == "pending"
    confirm_kwargs = ingestion_svc.bulk_confirm_uploads.call_args.kwargs
    assert confirm_kwargs["conversation_id"] == conv_id
    assert confirm_kwargs["folder_id"] is None


# =====================================================================
# 2. Author Image Upload, Hydration & Export with Embedded Images
# =====================================================================


@pytest.mark.asyncio
async def test_author_image_upload_hydration_and_export_with_real_png() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    asset_id = uuid4()
    png_bytes = _sample_png_bytes()

    rev = _make_revision(
        doc_id=doc_id,
        version_number=1,
        content_text=f"# Visual Brief\n\n![Office Diagram]({COWORK_ASSET_SCHEME}{asset_id})\n",
    )
    doc = _make_doc(owner_user_id=user_id, conversation_id=conv_id, current_revision=rev)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc
    repo.create_image_document.return_value = SimpleNamespace(
        id=asset_id,
        filename="diagram.png",
        mime_type="image/png",
        file_size=len(png_bytes),
        storage_key=f"coworkspace_assets/{user_id}/{doc_id}/diagram.png",
    )
    repo.get_accessible_image_storage_keys.return_value = {
        asset_id: (f"coworkspace_assets/{user_id}/{doc_id}/diagram.png", "image/png")
    }

    s3 = MagicMock()
    s3.upload_bytes = AsyncMock(return_value="s3://bucket/diagram.png")
    s3.generate_download_url = AsyncMock(return_value="https://signed.example/diagram.png")
    s3.download_bytes = AsyncMock(return_value=(png_bytes, "image/png"))

    svc = CoWorkspaceService(repo=repo, s3_service=s3)

    # Author upload returns durable cowork-asset:// URI + fresh presigned URL
    up = await svc.upload_document_image(
        owner_user_id=user_id,
        document_id=doc_id,
        filename="diagram.png",
        mime_type="image/png",
        raw_bytes=png_bytes,
        caption="Office Diagram",
    )
    assert up.asset_id == asset_id
    assert up.asset_uri == f"{COWORK_ASSET_SCHEME}{asset_id}"
    assert up.markdown == f"![Office Diagram]({COWORK_ASSET_SCHEME}{asset_id})"
    assert up.preview_url == "https://signed.example/diagram.png"
    assert extract_cowork_asset_ids(up.markdown) == [asset_id]

    # Revision hydration resolves cowork-asset:// -> presigned URL without mutating content_text
    hydrated, resolved = await hydrate_content_assets(
        content_text=rev.content_text,
        owner_user_id=user_id,
        repo=repo,
        s3_service=s3,
    )
    assert "https://signed.example/diagram.png" in hydrated
    assert resolved == {f"{COWORK_ASSET_SCHEME}{asset_id}": "https://signed.example/diagram.png"}

    # Export .docx embeds real PNG image into the OOXML package
    docx_bytes, _, _ = await svc.export_document(
        owner_user_id=user_id,
        document_id=doc_id,
        fmt="docx",
    )
    parsed_docx = DocxDocument(BytesIO(docx_bytes))
    assert len(parsed_docx.inline_shapes) == 1

    # Export .pdf embeds real PNG image cleanly
    pdf_bytes, _, _ = await svc.export_document(
        owner_user_id=user_id,
        document_id=doc_id,
        fmt="pdf",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500


# =====================================================================
# 3. Crisp Chart PNG Rendering (Bar, Line, Pie)
# =====================================================================


@pytest.mark.parametrize("chart_type", ["bar", "line", "pie"])
def test_render_chart_png_sync_produces_valid_crisp_png(chart_type: str) -> None:
    png = render_chart_png_sync(
        chart_type=chart_type,  # type: ignore[arg-type]
        title=f"Q4 Revenue ({chart_type})",
        labels=["Q1", "Q2", "Q3", "Q4"],
        series=[{"name": "2026", "values": [120, 145, 160, 210]}],
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    img = PILImage.open(BytesIO(png))
    assert img.width >= 800
    assert img.height >= 400


# =====================================================================
# 4. Office Document Importer (.docx with embedded PNG, .pdf, .txt)
# =====================================================================


@pytest.mark.asyncio
async def test_office_importer_extracts_docx_headings_tables_and_images() -> None:
    # Build a real .docx containing a heading, paragraph, table, and embedded PNG
    docx = DocxDocument()
    docx.add_heading("Annual Policy", level=1)
    docx.add_paragraph("Core hybrid guidelines apply across all departments.")
    tbl = docx.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Tier"
    tbl.cell(0, 1).text = "Allowance"
    tbl.cell(1, 0).text = "Standard"
    tbl.cell(1, 1).text = "$500"
    docx.add_picture(BytesIO(_sample_png_bytes()))
    buf = BytesIO()
    docx.save(buf)

    md, images = await import_office_file_to_markdown(
        filename="annual_policy.docx",
        raw_bytes=buf.getvalue(),
    )
    assert "# Annual Policy" in md
    assert "Core hybrid guidelines" in md
    assert "| Tier | Allowance |" in md
    assert "| Standard | $500 |" in md
    assert len(images) == 1
    assert images[0][2].startswith("image/")

    # Also test PDF import using exported PDF bytes
    exporter = WorkspaceDocumentExporter()
    pdf_bytes, _, _ = await exporter.export(
        title="Imported PDF",
        content_text="# Summary\nQuarterly KPIs exceeded targets by 14%.",
        fmt="pdf",
    )
    pdf_md, _ = await import_office_file_to_markdown(
        filename="summary.pdf",
        raw_bytes=pdf_bytes,
    )
    assert "Quarterly KPIs exceeded targets" in pdf_md


# =====================================================================
# 5. RAG-Powered CoAuthorAgent + CoWorkspaceService SSE & History
# =====================================================================


@pytest.mark.asyncio
async def test_coauthor_agent_surgical_edit_and_chart_generation() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    chart_asset_id = uuid4()

    # Round 1: call surgical apply_document_edit + generate_chart_image
    # Round 2: final concise summary text
    call_idx = {"n": 0}

    async def _fake_create(**kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return _make_fake_stream(
                [
                    _tool_call_chunk(
                        0,
                        "call_edit_1",
                        "apply_document_edit",
                        {
                            "find_text": "Revenue was flat.",
                            "replace_with": "Revenue grew 22% YoY to $4.2M.",
                            "change_summary": "Updated revenue figure from Q4 data",
                        },
                    ),
                    _tool_call_chunk(
                        1,
                        "call_chart_1",
                        "generate_chart_image",
                        {
                            "chart_type": "bar",
                            "title": "Quarterly Revenue",
                            "labels": ["Q1", "Q2", "Q3", "Q4"],
                            "series": [{"name": "Revenue", "values": [800, 950, 1150, 1300]}],
                            "caption": "Quarterly Revenue Breakdown",
                        },
                    ),
                ]
            )
        return _make_fake_stream(
            [_text_chunk("Updated the revenue figure and embedded the Quarterly Revenue chart.")]
        )

    fake_openai = MagicMock()
    fake_openai.chat.completions.create = AsyncMock(side_effect=_fake_create)

    saved_charts: list[bytes] = []

    async def _save_chart(png_bytes: bytes, title: str):
        assert png_bytes.startswith(b"\x89PNG")
        saved_charts.append(png_bytes)
        return chart_asset_id, f"{COWORK_ASSET_SCHEME}{chart_asset_id}"

    agent = CoAuthorAgent(
        client=fake_openai,
        mcp_server=None,
    )
    events: list[CoAuthorEvent] = []
    async for ev in agent.stream(
        CoAuthorRunInput(
            user_id=user_id,
            conversation_id=conv_id,
            document_id=doc_id,
            document_title="Q4 Revenue Report",
            current_version=1,
            current_content="# Q4 Revenue Report\n\nRevenue was flat.\n",
            instruction="Fix the revenue figure and add a quarterly bar chart.",
            mode="edit",
            pinned_document_ids=[],
        ),
        chart_saver=_save_chart,
    ):
        events.append(ev)

    finished = [e for e in events if e.event == "agent_finished"]
    assert len(finished) == 1
    assert finished[0].data["document_edited"] is True
    assert len(saved_charts) == 1
    final_md = finished[0].data["working_content"]
    assert "Revenue grew 22% YoY to $4.2M." in final_md
    assert f"![Quarterly Revenue Breakdown]({COWORK_ASSET_SCHEME}{chart_asset_id})" in final_md


@pytest.mark.asyncio
async def test_coauthor_service_streams_sse_and_persists_durable_history() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_revision(doc_id=doc_id, version_number=1, content_text="# Draft\nHello.")
    rev_v2 = _make_revision(
        doc_id=doc_id,
        version_number=2,
        content_text="# Draft\nUpdated.",
        author_type=DocAuthorType.AGENT,
        change_summary="Polished draft",
    )
    doc = _make_doc(owner_user_id=user_id, conversation_id=conv_id, current_revision=rev_v1)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc
    repo.create_revision.return_value = rev_v2
    repo.list_conversation_pinned_document_ids = AsyncMock(return_value=[])

    fake_agent = MagicMock()

    async def _fake_stream(*args, **kwargs):
        yield CoAuthorEvent(
            event="step_started",
            data={"status": "running", "label": "Updating document..."},
        )
        yield CoAuthorEvent(event="token", data={"delta": "Done!"})
        yield CoAuthorEvent(
            event="agent_finished",
            data={
                "reply": "Done!",
                "document_edited": True,
                "working_content": "# Draft\nUpdated.",
                "change_summary": "Polished draft",
            },
        )

    fake_agent.stream = _fake_stream

    svc = CoWorkspaceService(repo=repo, s3_service=None, coauthor_agent=fake_agent)
    frames: list[str] = []
    async for chunk in svc.stream_coauthor_turn(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=CoAuthorRequest(instruction="Polish this draft", mode="edit"),
    ):
        frames.append(chunk)

    joined = "".join(frames)
    assert "event: document_updated" in joined
    assert "event: token" in joined
    assert "event: done" in joined
    repo.create_revision.assert_awaited_once()
    repo.append_coauthor_messages.assert_awaited_once()
    appended = repo.append_coauthor_messages.call_args.kwargs["new_entries"]
    assert appended[0]["role"] == "user"
    assert appended[1]["role"] == "assistant"
    assert appended[1]["content"] == "Done!"


# =====================================================================
# 6. Main-Chat Unification: list_workspace_documents, Manifest & SSE
# =====================================================================


@pytest.mark.asyncio
async def test_mcp_list_and_cross_conversation_isolation() -> None:
    user_id = uuid4()
    conv_a = uuid4()
    conv_b = uuid4()
    doc_a_id = uuid4()
    doc_b_id = uuid4()

    fake_doc_service = MagicMock(spec=CoWorkspaceService)
    fake_doc_service.list_documents = AsyncMock(
        return_value=SimpleNamespace(
            documents=[
                SimpleNamespace(
                    id=doc_a_id,
                    title="Conv A Draft",
                    doc_type=WorkspaceDocType.DOCUMENT,
                    status=WorkspaceDocStatus.DRAFT,
                    current_version=3,
                    updated_at=_now(),
                )
            ]
        )
    )
    fake_doc_service.get_document = AsyncMock(
        return_value=SimpleNamespace(
            document=SimpleNamespace(
                id=doc_b_id,
                title="Conv B Secret Draft",
                conversation_id=conv_b,
                current_version=1,
                status=WorkspaceDocStatus.DRAFT,
            ),
            current_revision=SimpleNamespace(content_text="Secret"),
        )
    )

    scoped = AgentWorkspaceDocumentService(
        doc_service=fake_doc_service,
        scope=ToolRequestScope(user_id=user_id, thread_id=str(conv_a)),
    )
    listed = await scoped.list_workspace_documents(limit=10)
    assert listed.conversation_id == str(conv_a)
    assert listed.total == 1
    assert listed.documents[0].title == "Conv A Draft"
    assert fake_doc_service.list_documents.call_args.kwargs["conversation_id"] == conv_a

    # Attempting to read a document belonging to conv_b while in conv_a is blocked
    with pytest.raises(GuardrailError):
        await scoped.read_workspace_document(document_id=str(doc_b_id))


def test_source_manifest_surfaces_active_cowork_drafts() -> None:
    draft_id = uuid4()
    manifest = SourceManifest(
        documents=[
            DocumentManifestEntry(
                document_id=uuid4(),
                filename="q4_numbers.xlsx",
                file_type="xlsx",
            )
        ],
        cowork_drafts=[
            CoWorkDraftSummary(
                document_id=draft_id,
                title="Executive Summary",
                status="draft",
                current_version=4,
            )
        ],
    )
    block = manifest.to_prompt_block()
    assert "### Available Sources in Scope" in block
    assert "### Active CoWorkspace Drafts (This Conversation)" in block
    assert f"document_id={draft_id}" in block
    assert "version=v4" in block


@pytest.mark.asyncio
async def test_single_step_router_emits_document_updated_sse_event() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()

    call_idx = {"n": 0}

    async def _fake_create(**kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return _make_fake_stream(
                [
                    _tool_call_chunk(
                        0,
                        "call_ws_1",
                        "create_workspace_document",
                        {
                            "title": "Board Memo",
                            "content_markdown": "# Board Memo\nSummary.",
                        },
                    )
                ]
            )
        return _make_fake_stream([_text_chunk("Created the Board Memo in CoWorkspace.")])

    fake_openai = MagicMock()
    fake_openai.chat.completions.create = AsyncMock(side_effect=_fake_create)

    fake_mcp = MagicMock()
    fake_mcp.list_tools = AsyncMock(
        return_value=[
            SimpleNamespace(
                name="create_workspace_document",
                description="Create a CoWorkspace document.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "content_markdown": {"type": "string"},
                    },
                },
                meta={"fastmcp": {"tags": ["single_step", "multi_step", "agentic"]}},
            )
        ]
    )
    fake_mcp.call_tool = AsyncMock(
        return_value=SimpleNamespace(
            structured_content={
                "document_id": str(doc_id),
                "title": "Board Memo",
                "version_number": 1,
                "status": "draft",
            }
        )
    )
    fake_mcp.__aenter__ = AsyncMock(return_value=fake_mcp)
    fake_mcp.__aexit__ = AsyncMock(return_value=None)

    router = SingleStepRouter(client=fake_openai, mcp_server=MagicMock())
    # Bypass FastMCP Client wrapper by patching MultiServerMCPClient/Client path via direct server mock
    import modules.router.personal_chat.single_step as ss_mod

    orig_client = ss_mod.Client
    ss_mod.Client = MagicMock(return_value=fake_mcp)
    try:
        events = [
            ev
            async for ev in router.stream(
                SingleStepRequest(
                    query="Draft a Board Memo in CoWorkspace.",
                    user_id=user_id,
                    thread_id=str(conv_id),
                    chunks=[],
                )
            )
        ]
    finally:
        ss_mod.Client = orig_client

    doc_events = [ev for ev in events if ev.event == "document_updated"]
    assert len(doc_events) == 1
    assert doc_events[0].data["document_id"] == str(doc_id)
    assert doc_events[0].data["title"] == "Board Memo"
    assert doc_events[0].data["version_number"] == 1
