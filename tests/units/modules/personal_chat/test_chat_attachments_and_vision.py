from datetime import datetime, timezone
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

from fastapi import BackgroundTasks
from PIL import Image
import pymupdf
import pytest

from core.settings import settings
from exceptions.app_exception import NotFoundException
from modules.personal_chat.agent.attachment_loader import (
    AttachmentCandidate,
    AttachmentContextLoader,
)
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.personal_chat.agent.schema import SendChatMessageRequest
from modules.personal_chat.chat.model import (
    ConversationStatus,
    MessageRole,
    MessageStatus,
)
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.personal_chat.chat.service import ChatService
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.rag.ingestion_pipeline.router import bulk_confirm_uploads
from modules.rag.ingestion_pipeline.schema import (
    ConfirmUploadRequest,
    DocumentResponse,
    UploadUrlRequest,
)
from modules.rag.ingestion_pipeline.service import IngestionPipelineService
from modules.router.personal_chat.query_router import QueryRouter
from modules.router.personal_chat.schema import (
    InlineDocumentAttachment,
    InlineImageAttachment,
    RouterStreamEvent,
    RoutingRequest,
    SingleStepRequest,
    SnapshotRequest,
)
from modules.router.personal_chat.single_step import SingleStepRouter
from modules.router.personal_chat.snapshot import SnapshotRouter
from shares.route_enums import PipelineRoute


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_png_bytes(width: int = 32, height: int = 32) -> bytes:
    img = Image.new("RGB", (width, height), color=(20, 120, 220))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes(text: str | None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    if text:
        page.insert_textbox(pymupdf.Rect(20, 20, 380, 380), text)
    raw = doc.tobytes()
    doc.close()
    return raw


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
# 1. Image Upload Allowed, Instant COMPLETED, Skips RAG Ingestion & Pinning
# =====================================================================


@pytest.mark.asyncio
async def test_image_upload_confirm_marks_completed_and_skips_rag_pipeline() -> None:
    for mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        UploadUrlRequest(filename="shot.png", content_type=mime).validate_content_type()

    user_id = uuid4()
    conv_id = uuid4()
    img_id = uuid4()
    pdf_id = uuid4()

    fake_repo = MagicMock()
    fake_repo.db = MagicMock()
    fake_repo.db.commit = AsyncMock()
    fake_repo.db.rollback = AsyncMock()
    fake_repo.verify_conversation_ownership = AsyncMock(return_value=True)
    fake_repo.link_documents_to_conversations = AsyncMock()
    fake_repo.link_documents_to_folders = AsyncMock()

    created_payloads: list[dict] = []

    async def _fake_create_docs(docs, user_id=None):
        created_payloads.extend(docs)
        now = _now()
        return [
            SimpleNamespace(
                id=img_id if d["mime_type"] == "image/png" else pdf_id,
                user_id=user_id,
                source=d["source"],
                filename=d["filename"],
                file_type=d["file_type"],
                mime_type=d["mime_type"],
                file_size_bytes=d["file_size_bytes"],
                storage_key=d["storage_key"],
                status=d.get("status", IngestionStatus.PENDING),
                created_at=now,
                updated_at=now,
            )
            for d in docs
        ]

    fake_repo.create_documents = AsyncMock(side_effect=_fake_create_docs)
    service = IngestionPipelineService(ingestion_repo=fake_repo)
    service.s3 = MagicMock()
    service.s3.get_file_byte_size = AsyncMock(return_value=1024)

    uploads = [
        ConfirmUploadRequest(
            source="s3://bucket/shot.png",
            filename="shot.png",
            file_type="png",
            mime_type="image/png",
            storage_key="uploads/shot.png",
        ),
        ConfirmUploadRequest(
            source="s3://bucket/report.pdf",
            filename="report.pdf",
            file_type="pdf",
            mime_type="application/pdf",
            storage_key="uploads/report.pdf",
        ),
    ]

    bg = BackgroundTasks()
    confirmed = await bulk_confirm_uploads(
        request=uploads,
        background_task=bg,
        conversation_id=conv_id,
        folder_id=None,
        user_id=user_id,
        service=service,
    )

    assert len(confirmed) == 2
    img_resp = next(d for d in confirmed if d.id == img_id)
    pdf_resp = next(d for d in confirmed if d.id == pdf_id)
    assert img_resp.status == IngestionStatus.COMPLETED
    assert pdf_resp.status == IngestionStatus.PENDING

    # Only the PDF is linked to conversation_documents (image must NOT pollute RAG pins)
    fake_repo.link_documents_to_conversations.assert_awaited_once_with(
        [(conv_id, pdf_id)], user_id=user_id
    )
    # Only the PDF is scheduled for background RAG ingestion
    assert len(bg.tasks) == 1
    scheduled_docs = bg.tasks[0].kwargs["documents"]
    assert [d.id for d in scheduled_docs] == [pdf_id]


# =====================================================================
# 2. Fast AttachmentContextLoader (Images, Digital PDF, Scanned PDF, CSV, Redis Cache)
# =====================================================================


@pytest.mark.asyncio
async def test_attachment_loader_extracts_pdf_scanned_pdf_csv_and_caches_in_redis() -> None:
    png_bytes = _make_png_bytes(width=2600, height=1300)  # triggers Pillow resize <= 2048px
    digital_pdf = _make_pdf_bytes("Quarterly revenue grew 22% YoY in Q3 2026 across APAC and EMEA regions with strong renewal rates.")
    scanned_pdf = _make_pdf_bytes(None)  # 0 text -> triggers page-to-image fallback
    csv_bytes = b"region,revenue\nAPAC,120\nEMEA,95\n"

    storage_map = {
        "k/img.png": (png_bytes, "image/png"),
        "k/digital.pdf": (digital_pdf, "application/pdf"),
        "k/scanned.pdf": (scanned_pdf, "application/pdf"),
        "k/data.csv": (csv_bytes, "text/csv"),
    }

    fake_s3 = MagicMock()
    download_calls: list[str] = []

    async def _download(key: str):
        download_calls.append(key)
        return storage_map[key]

    fake_s3.download_bytes = AsyncMock(side_effect=_download)

    redis_store: dict[str, dict] = {}
    fake_cache = MagicMock()

    async def _get_cache(doc_id):
        return redis_store.get(str(doc_id))

    async def _set_cache(doc_id, payload, ttl_sec=900):
        redis_store[str(doc_id)] = payload

    fake_cache.get_attachment_preview_cache = AsyncMock(side_effect=_get_cache)
    fake_cache.set_attachment_preview_cache = AsyncMock(side_effect=_set_cache)

    img_id, pdf_id, scan_id, csv_id = uuid4(), uuid4(), uuid4(), uuid4()
    candidates = [
        AttachmentCandidate(
            document_id=img_id,
            filename="diagram.png",
            file_type="png",
            mime_type="image/png",
            storage_key="k/img.png",
            status=IngestionStatus.COMPLETED,
            explicitly_attached=True,
        ),
        AttachmentCandidate(
            document_id=pdf_id,
            filename="q3_report.pdf",
            file_type="pdf",
            mime_type="application/pdf",
            storage_key="k/digital.pdf",
            status=IngestionStatus.CHUNKING,
            explicitly_attached=True,
        ),
        AttachmentCandidate(
            document_id=scan_id,
            filename="scanned_invoice.pdf",
            file_type="pdf",
            mime_type="application/pdf",
            storage_key="k/scanned.pdf",
            status=IngestionStatus.PENDING,
            explicitly_attached=True,
        ),
        AttachmentCandidate(
            document_id=csv_id,
            filename="sales.csv",
            file_type="csv",
            mime_type="text/csv",
            storage_key="k/data.csv",
            status=IngestionStatus.EMBEDDING,
            explicitly_attached=False,  # Carried over in-flight doc!
        ),
    ]

    loader = AttachmentContextLoader(s3_service=fake_s3, cache_utils=fake_cache)
    with patch(
        "modules.personal_chat.agent.attachment_loader.should_inline_vlm_image",
        return_value=True,
    ):
        imgs, docs = await loader.load(candidates)

    # 1 direct PNG + 1 rendered page from scanned PDF = 2 inline images
    assert len(imgs) == 2
    assert imgs[0].document_id == img_id
    assert imgs[0].image_url.startswith("data:image/")
    assert imgs[1].document_id == scan_id
    assert "Page 1 of 1" in imgs[1].filename

    # 3 non-image documents extracted and cached in Redis
    assert len(docs) == 3
    by_id = {d.document_id: d for d in docs}
    assert "Quarterly revenue grew 22%" in by_id[pdf_id].content_text
    assert "APAC" in by_id[csv_id].content_text
    assert str(pdf_id) in redis_store
    assert str(csv_id) in redis_store

    # Turn 2 carryover (while still CHUNKING): MUST hit Redis cache with ZERO S3 re-download!
    download_calls.clear()
    imgs_t2, docs_t2 = await loader.load([candidates[1], candidates[3]])
    assert imgs_t2 == []
    assert len(docs_t2) == 2
    assert download_calls == []


# =====================================================================
# 3. Orchestrator: Attachment Persistence + In-Flight Turn 2 Carryover + Cutover
# =====================================================================


@pytest.mark.asyncio
async def test_orchestrator_persists_attachments_and_carries_over_in_flight_pinned_docs() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()
    img_id = uuid4()

    # Blank content is allowed when attachments are present; rejected when none
    with pytest.raises(ValueError):
        SendChatMessageRequest(content="   ")
    req_with_attach = SendChatMessageRequest(content="", attachment_document_ids=[img_id, doc_id])
    assert req_with_attach.attachment_document_ids == [img_id, doc_id]

    doc_status = {"value": IngestionStatus.CHUNKING}
    captured_dispatches: list = []
    created_messages: list[dict] = []

    async def _fake_router_stream(dispatch_req):
        captured_dispatches.append(dispatch_req)
        yield RouterStreamEvent(
            event="route_selected",
            route=PipelineRoute.SINGLE_STEP,
            data={"route": "single_step", "reason": "attached_document_fast_path"},
        )
        yield RouterStreamEvent(
            event="token",
            route=PipelineRoute.SINGLE_STEP,
            data={"delta": "Saw your file."},
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SINGLE_STEP,
            data={"model_answer": "Saw your file.", "model_name": "gpt-4o-mini"},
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
            all_docs = {
                img_id: SimpleNamespace(
                    id=img_id,
                    user_id=owner_user_id,
                    filename="ui.png",
                    file_type="png",
                    mime_type="image/png",
                    file_size_bytes=2048,
                    storage_key="s3/ui.png",
                    status=IngestionStatus.COMPLETED,
                ),
                doc_id: SimpleNamespace(
                    id=doc_id,
                    user_id=owner_user_id,
                    filename="policy.md",
                    file_type="md",
                    mime_type="text/markdown",
                    file_size_bytes=512,
                    storage_key="s3/policy.md",
                    status=doc_status["value"],
                ),
            }
            return [all_docs[d] for d in document_ids if d in all_docs]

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
            return len(created_messages) // 2 + 1

        async def create_message(self, **kwargs):
            mid = uuid4()
            created_messages.append({"id": mid, **kwargs})
            return SimpleNamespace(id=mid, created_at=_now(), **kwargs)

        async def create_run(self, **kwargs):
            return SimpleNamespace(id=uuid4(), **kwargs)

        async def update_message(self, **kwargs):
            pass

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

    fake_loader = MagicMock()
    fake_loader.load = AsyncMock(
        side_effect=lambda cands: (
            [
                InlineImageAttachment(
                    document_id=c.document_id,
                    filename=c.filename,
                    mime_type="image/png",
                    image_url="data:image/png;base64,AAA",
                )
                for c in cands
                if c.explicitly_attached and c.mime_type == "image/png"
            ],
            [
                InlineDocumentAttachment(
                    document_id=c.document_id,
                    filename=c.filename,
                    file_type=c.file_type,
                    status=c.status.value,
                    content_text="Remote work is 3 days/week.",
                )
                for c in cands
                if c.mime_type != "image/png"
            ],
        )
    )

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
            attachment_loader=fake_loader,
        )

        # Turn 1: explicit image + pending doc
        h1, r1, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=req_with_attach,
        )
        res1 = await run_manager.await_completion(run_id=r1, owner_user_id=user_id)
        assert res1 is not None
        assert len(res1.attachments) == 2
        # Persisted metadata_json on user message must contain attachments WITHOUT storage_key
        user_msg_t1 = created_messages[0]
        assert len(user_msg_t1["metadata_json"]["attachments"]) == 2
        assert all("storage_key" not in a for a in user_msg_t1["metadata_json"]["attachments"])
        assert len(captured_dispatches[0].inline_images) == 1
        assert len(captured_dispatches[0].inline_documents) == 1

        # Turn 2: user asks follow-up WITHOUT re-attaching, while doc is STILL CHUNKING!
        _, r2, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="What about section 2?"),
        )
        await run_manager.await_completion(run_id=r2, owner_user_id=user_id)
        assert len(captured_dispatches[1].inline_documents) == 1
        assert captured_dispatches[1].inline_documents[0].document_id == doc_id

        # Turn 3: RAG ingestion finishes -> status becomes COMPLETED -> stops raw injection!
        doc_status["value"] = IngestionStatus.COMPLETED
        _, r3, _, _ = await orch.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=SendChatMessageRequest(content="Any other policy notes?"),
        )
        await run_manager.await_completion(run_id=r3, owner_user_id=user_id)
        assert captured_dispatches[2].inline_documents == []

        # Missing / unowned attachment ID must raise 404 DOCUMENT_NOT_FOUND
        with pytest.raises(NotFoundException) as exc_info:
            await orch.start_message_turn(
                owner_user_id=user_id,
                conversation_id=conv_id,
                payload=SendChatMessageRequest(
                    content="check",
                    attachment_document_ids=[uuid4()],
                ),
            )
        assert exc_info.value.error_code == "DOCUMENT_NOT_FOUND"


# =====================================================================
# 4. ChatService Hydrates Attachments + Live Status + Presigned Image Preview
# =====================================================================


@pytest.mark.asyncio
async def test_chat_service_hydrates_message_attachments_with_preview_url() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    img_id = uuid4()
    msg_id = uuid4()

    msg = SimpleNamespace(
        id=msg_id,
        conversation_id=conv_id,
        owner_user_id=user_id,
        parent_message_id=None,
        turn_index=1,
        role=MessageRole.USER,
        content="What is in this screenshot?",
        status=MessageStatus.COMPLETED,
        model_name=None,
        token_count=5,
        metadata_json={
            "attachments": [
                {
                    "document_id": str(img_id),
                    "filename": "err.png",
                    "file_type": "png",
                    "mime_type": "image/png",
                    "file_size_bytes": 1000,
                    "kind": "image",
                    "status": "pending",
                }
            ]
        },
        citations=[],
        created_at=_now(),
    )

    repo = MagicMock()
    repo.get_conversation_by_id = AsyncMock(
        return_value=SimpleNamespace(id=conv_id, active_leaf_message_id=msg_id)
    )
    repo.list_active_branch_messages_page = AsyncMock(
        return_value=([msg], {None: [msg_id]}, False)
    )
    repo.get_owned_documents_by_ids = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=img_id,
                filename="err.png",
                file_type="png",
                mime_type="image/png",
                file_size_bytes=1000,
                storage_key="uploads/err.png",
                status=IngestionStatus.COMPLETED,
            )
        ]
    )

    s3 = MagicMock()
    s3.generate_download_url = AsyncMock(return_value="https://s3.example/presigned-err.png")

    svc = ChatService(repo=repo, memory_service=MagicMock(), s3_service=s3)
    resp = await svc.list_messages(
        owner_user_id=user_id,
        conversation_id=conv_id,
        hydrate_images=True,
    )

    assert len(resp.messages) == 1
    atts = resp.messages[0].attachments
    assert len(atts) == 1
    assert atts[0].document_id == img_id
    assert atts[0].kind == "image"
    assert atts[0].status == IngestionStatus.COMPLETED
    assert atts[0].preview_url == "https://s3.example/presigned-err.png"


# =====================================================================
# 5. Direct Multimodal Vision Routing & Model-Agnostic VLM Fallback
# =====================================================================


@pytest.mark.asyncio
async def test_query_router_and_snapshot_direct_vision_no_tool_no_rag() -> None:
    router = QueryRouter(client=MagicMock())

    # Blank query + image only -> instant SNAPSHOT direct vision fast-path
    d_img = await router.classify(
        RoutingRequest(query="", has_inline_images=True, has_pinned_documents=False)
    )
    assert d_img.route == PipelineRoute.SNAPSHOT
    assert d_img.reason == "direct_image_fast_path"

    # Blank query + attached doc -> instant SINGLE_STEP so model reads attached file
    d_doc = await router.classify(
        RoutingRequest(query="", has_inline_documents=True)
    )
    assert d_doc.route == PipelineRoute.SINGLE_STEP
    assert d_doc.reason == "attached_document_fast_path"

    # SnapshotRouter sends multimodal image_url content blocks directly (no tools, no RAG)
    captured_calls: list[dict] = []

    async def _fake_stream_create(**kwargs):
        captured_calls.append(kwargs)

        async def _gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="It shows a blue square."))]
            )

        return _gen()

    main_client = MagicMock()
    main_client.chat.completions.create = AsyncMock(side_effect=_fake_stream_create)
    vlm_client = MagicMock()
    vlm_client.chat.completions.create = AsyncMock(side_effect=_fake_stream_create)

    snap = SnapshotRouter(client=main_client, model_name="text-only-llm")
    req = SnapshotRequest(
        query="What color is this?",
        inline_images=[
            InlineImageAttachment(
                filename="box.png",
                mime_type="image/png",
                image_url="data:image/png;base64,AAAA",
            )
        ],
    )

    # Case A: MAIN_LLM_SUPPORTS_VISION=True -> uses main_client directly
    with patch.object(settings, "MAIN_LLM_SUPPORTS_VISION", True):
        events = [ev async for ev in snap.stream_snapshot(req)]
    assert any(ev.event == "done" and "blue square" in ev.data["model_answer"] for ev in events)
    assert captured_calls[-1]["model"] == "text-only-llm"
    user_msg = captured_calls[-1]["messages"][1]["content"]
    assert isinstance(user_msg, list)
    assert user_msg[1]["type"] == "image_url"
    assert user_msg[1]["image_url"]["url"] == "data:image/png;base64,AAAA"

    # Case B: MAIN_LLM_SUPPORTS_VISION=False -> seamlessly falls back to VLM client + VLM_MODEL_NAME
    with (
        patch.object(settings, "MAIN_LLM_SUPPORTS_VISION", False),
        patch.object(settings, "VLM_MODEL_NAME", "vision-vlm-1"),
        patch(
            "modules.router.personal_chat.multimodal.get_vlm_client",
            return_value=vlm_client,
        ),
    ):
        events_vlm = [ev async for ev in snap.stream_snapshot(req)]
    assert any(ev.event == "done" and ev.data["model_name"] == "vision-vlm-1" for ev in events_vlm)
    assert captured_calls[-1]["model"] == "vision-vlm-1"

    # SingleStepRouter skips _ZERO_CHUNK_HONESTY_ADDENDUM when inline_documents are present
    ss = SingleStepRouter(client=main_client)
    ss_req = SingleStepRequest(
        query="Summarize the attached file",
        inline_documents=[
            InlineDocumentAttachment(
                document_id=uuid4(),
                filename="notes.md",
                file_type="md",
                status="pending",
                content_text="Launch date is May 15.",
            )
        ],
    )
    sys_prompt = ss._build_system_prompt(ss_req, chunks=[])
    assert "### Attached File Content" in sys_prompt
    assert "[Attached File: notes.md]" in sys_prompt
    assert "Launch date is May 15." in sys_prompt
    assert "No document chunks were retrieved" not in sys_prompt


@pytest.mark.asyncio
async def test_gemini_auto_inlines_base64_and_single_step_image_error_and_citation_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from modules.mcp_server.resources.image_vision.repository import (
        requires_base64_image_delivery,
        should_inline_vlm_image,
    )
    from modules.rag.retriever.schema import RetrievedChunk
    from modules.router.personal_chat.single_step import (
        _GENERATION_ERROR_FALLBACK_ANSWER,
        _NO_EVIDENCE_FALLBACK_ANSWER,
    )

    # 1. Gemini OpenAI-compat endpoint forces base64 in "auto" mode even with public Supabase S3
    monkeypatch.setattr(settings, "VLM_IMAGE_DELIVERY", "auto")
    monkeypatch.setattr(
        settings,
        "S3_ENDPOINT_URL",
        "https://example.storage.supabase.co/storage/v1/s3",
    )
    monkeypatch.setattr(settings, "S3_PUBLIC_ENDPOINT_URL", None)
    assert requires_base64_image_delivery(
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert (
        should_inline_vlm_image(
            provider_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        is True
    )
    assert should_inline_vlm_image(provider_url="https://api.openai.com/v1") is False

    unrelated_chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="Unrelated figure from older PDF.",
        source="Copy of 1804.01189v2.pdf",
        page=4,
        chunk_type="image",
        score=0.72,
    )
    img_attachment = InlineImageAttachment(
        filename="diagram.png",
        mime_type="image/png",
        image_url="data:image/png;base64,AAAA",
    )

    # 2. LLM generation error is NEVER masked as _NO_EVIDENCE_FALLBACK_ANSWER and emits 0 citations
    failing_client = MagicMock()
    failing_client.chat.completions.create = AsyncMock(
        side_effect=RuntimeError("400 Invalid image URL")
    )
    ss_fail = SingleStepRouter(client=failing_client)
    fail_events = [
        ev
        async for ev in ss_fail.stream(
            SingleStepRequest(
                query="Can you explain to me the diagram.",
                chunks=[unrelated_chunk],
                inline_images=[img_attachment],
            )
        )
    ]
    done_fail = [ev for ev in fail_events if ev.event == "done"][-1]
    assert done_fail.data["model_answer"] == _GENERATION_ERROR_FALLBACK_ANSWER
    assert done_fail.data["model_answer"] != _NO_EVIDENCE_FALLBACK_ANSWER
    assert not any(ev.event == "citations" for ev in fail_events)
    assert done_fail.data["citations"] == []

    # 3. Direct image answer without [N] PDF citations omits unrelated background PDF sources
    async def _ok_stream(**kwargs):
        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="This diagram shows an Inference Server communicating over HTTP with three clients.",
                            tool_calls=None,
                        )
                    )
                ]
            )

        return _gen()

    ok_client = MagicMock()
    ok_client.chat.completions.create = AsyncMock(side_effect=_ok_stream)
    ss_ok = SingleStepRouter(client=ok_client)
    ok_req = SingleStepRequest(
        query="Can you explain to me the diagram.",
        chunks=[unrelated_chunk],
        inline_images=[img_attachment],
    )
    assert "### Directly Attached Image(s)" in ss_ok._build_system_prompt(
        ok_req, chunks=[unrelated_chunk]
    )
    ok_events = [ev async for ev in ss_ok.stream(ok_req)]
    done_ok = [ev for ev in ok_events if ev.event == "done"][-1]
    assert "Inference Server" in done_ok.data["model_answer"]
    assert done_ok.data["citations"] == []
    assert done_ok.data["grounded"] is True


def test_stream_tool_call_accumulator_and_cross_provider_schema_sanitization() -> None:
    from modules.mcp_server.tool_retrieval.schema import sanitize_openai_parameters_schema
    from modules.router.guardrails import StreamToolCallAccumulator

    # Case 1: Gemini parallel tool calls all arriving on index=0 (or None) with distinct IDs
    acc = StreamToolCallAccumulator()
    acc.feed(
        [
            SimpleNamespace(
                index=0,
                id="call_a",
                function=SimpleNamespace(
                    name="inspect_image",
                    arguments='{"asset_key": "s3://b/1.png", "question": "q1"}',
                ),
            )
        ]
    )
    acc.feed(
        [
            SimpleNamespace(
                index=0,
                id="call_b",
                function=SimpleNamespace(
                    name="inspect_image",
                    arguments='{"asset_key": "s3://b/2.png", "question": "q2"}',
                ),
            )
        ]
    )
    calls = acc.to_openai_tool_calls()
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "inspect_image"
    assert calls[1]["function"]["name"] == "inspect_image"
    assert '"s3://b/1.png"' in calls[0]["function"]["arguments"]
    assert '"s3://b/2.png"' in calls[1]["function"]["arguments"]

    # Case 2: Ollama/Gemini parallel calls with index=None & id=None and complete JSON objects
    acc_noid = StreamToolCallAccumulator()
    acc_noid.feed(
        [
            SimpleNamespace(
                index=None,
                id=None,
                function=SimpleNamespace(name="inspect_image", arguments='{"a": 1}'),
            ),
            SimpleNamespace(
                index=None,
                id=None,
                function=SimpleNamespace(name="inspect_prev_turns", arguments='{"b": 2}'),
            ),
        ]
    )
    calls_noid = acc_noid.to_openai_tool_calls()
    assert [c["function"]["name"] for c in calls_noid] == [
        "inspect_image",
        "inspect_prev_turns",
    ]

    # Case 3: Repeated full tool name on continuation chunk does NOT concatenate into name+name
    acc_rep = StreamToolCallAccumulator()
    acc_rep.feed(
        [
            SimpleNamespace(
                index=0,
                id="c1",
                function=SimpleNamespace(name="inspect_image", arguments='{"a":'),
            )
        ]
    )
    acc_rep.feed(
        [
            SimpleNamespace(
                index=0,
                id="c1",
                function=SimpleNamespace(name="inspect_image", arguments=' 1}'),
            )
        ]
    )
    calls_rep = acc_rep.to_openai_tool_calls()
    assert len(calls_rep) == 1
    assert calls_rep[0]["function"]["name"] == "inspect_image"
    assert calls_rep[0]["function"]["arguments"] == '{"a": 1}'

    # Case 4: Cross-provider schema sanitizer flattens Pydantic v2 anyOf nullable fields
    raw_pydantic_schema = {
        "type": "object",
        "title": "WebSearchArgs",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string", "title": "Query"},
            "time_range": {
                "anyOf": [{"enum": ["d", "w", "m", "y"], "type": "string"}, {"type": "null"}],
                "default": None,
                "description": "Recency filter",
            },
        },
        "required": ["query"],
    }
    clean = sanitize_openai_parameters_schema(raw_pydantic_schema)
    assert "anyOf" not in str(clean)
    assert "additionalProperties" not in clean
    assert "title" not in clean
    assert clean["properties"]["time_range"]["type"] == "string"
    assert clean["properties"]["time_range"]["enum"] == ["d", "w", "m", "y"]

    # Case 5: Gemini thinking-model extra_content (thought_signature) is preserved on tool_calls
    acc_sig = StreamToolCallAccumulator()
    acc_sig.feed(
        [
            SimpleNamespace(
                index=0,
                id="call_gem_1",
                model_extra={"extra_content": {"google": {"thought_signature": "sig_abc123"}}},
                function=SimpleNamespace(name="inspect_prev_turns", arguments='{"turn_numbers": [25]}'),
            )
        ]
    )
    gem_calls = acc_sig.to_openai_tool_calls()
    assert gem_calls[0]["extra_content"] == {"google": {"thought_signature": "sig_abc123"}}


@pytest.mark.asyncio
async def test_inspect_prev_turns_accepts_turn_numbers_alias() -> None:
    from modules.mcp_server.resources.turn_memory.tool import inspect_prev_turns_tool

    fake_svc = MagicMock()
    fake_svc.inspect_prev_turns = AsyncMock(return_value="ok")
    res = await inspect_prev_turns_tool(
        turn_ids=None,
        turn_numbers=[25],
        thread_id=None,
        service=fake_svc,
    )
    assert res == "ok"
    fake_svc.inspect_prev_turns.assert_awaited_once_with(
        turn_ids=["25"],
        thread_id=None,
    )



