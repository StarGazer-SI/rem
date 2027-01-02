"""Offline unit tests for CoWorkspace Option B:
1. Deterministic LaTeX normalization (double-escaped commands, Markdown-escaped underscores,
   code-block immunity, and readable .docx / .pdf math export).
2. Lightweight Google Docs-style coalesced auto-save (`PUT /draft`, conflict detection,
   author-switch / idle-window / force-checkpoint versioning).
3. FastAPI native WebSocket collaboration room (`WS /{document_id}/ws`): JWT auth,
   binary Yjs CRDT relay + late-joiner replay, JSON presence/cursor, and live AI edit push.
"""

from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

from docx import Document as DocxDocument
from fastapi import FastAPI
from fastapi.testclient import TestClient
import jwt
import pytest

from core.settings import settings
from exceptions.app_exception import ConflictException
from modules.coworkspace.exporter import WorkspaceDocumentExporter
from modules.coworkspace.latex import (
    latex_math_to_readable,
    normalize_latex_markdown,
)
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocStatus,
    WorkspaceDocType,
)
from modules.coworkspace.realtime import cowork_realtime_hub
from modules.coworkspace.router import router as cowork_router
from modules.coworkspace.schema import (
    AutoSaveDraftRequest,
    CreateDocumentRevisionRequest,
)
from modules.coworkspace.service import CoWorkspaceService, _sha256_text
from modules.personal_chat.chat.model import Visibility


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_rev(
    *,
    doc_id: UUID,
    version_number: int,
    content_text: str,
    author_type: DocAuthorType = DocAuthorType.USER,
    author_user_id: UUID | None = None,
    created_at: datetime | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        document_id=doc_id,
        version_number=version_number,
        author_type=author_type,
        author_user_id=author_user_id,
        source_message_id=None,
        change_summary="Draft",
        content_text=content_text,
        content_hash=_sha256_text(content_text),
        created_at=created_at or _now(),
    )


def _make_doc(
    *,
    owner_user_id: UUID,
    current_revision: SimpleNamespace,
    updated_at: datetime | None = None,
) -> SimpleNamespace:
    ts = updated_at or _now()
    return SimpleNamespace(
        id=current_revision.document_id,
        owner_user_id=owner_user_id,
        folder_id=None,
        conversation_id=uuid4(),
        published_ingestion_document_id=None,
        title="Attention Essay",
        doc_type=WorkspaceDocType.DOCUMENT,
        content_format=DocContentFormat.MARKDOWN,
        status=WorkspaceDocStatus.DRAFT,
        visibility=Visibility.PRIVATE,
        current_version=current_revision.version_number,
        current_revision_id=current_revision.id,
        current_revision=current_revision,
        locked_by_run_id=None,
        coauthor_messages_json=[],
        created_at=ts,
        updated_at=ts,
    )


def _make_repo() -> MagicMock:
    repo = MagicMock()
    repo.db = MagicMock()
    repo.db.commit = AsyncMock()
    repo.db.rollback = AsyncMock()
    repo.get_document_by_id = AsyncMock(return_value=None)
    repo.update_document = AsyncMock()
    repo.create_revision = AsyncMock()
    repo.update_revision_in_place = AsyncMock()
    repo.get_revision_by_version = AsyncMock(return_value=None)
    repo.get_accessible_image_storage_keys = AsyncMock(return_value={})
    return repo


# =====================================================================
# 1. Deterministic LaTeX Normalization & Readable Export
# =====================================================================


@pytest.mark.asyncio
async def test_deterministic_latex_normalizer_repairs_corrupted_math_and_exports_cleanly() -> None:
    corrupted = (
        "varying frequencies:\n\n"
        r"$$PE\_{(pos, 2i)} = \\sin\\left(\\frac{pos}{10000^{2i/d\_{\\text{model}}}}\\right)$$"
        "\n\n"
        r"$$PE\_{(pos, 2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/d\_{\\text{model}}}}\\right)$$"
        "\n\n"
        r"Inline check: \(x\_1 + \\alpha = \\beta\) and display \[a^2 + b^2 = c^2\]."
        "\n\n"
        "```python\n"
        r'escaped = "\\sin\\left(x\\right)"  # code must stay untouched!'
        "\n```\n"
    )
    fixed = normalize_latex_markdown(corrupted)
    assert r"$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$" in fixed
    assert r"$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$" in fixed
    assert r"$x_1 + \alpha = \beta$" in fixed
    assert r"$$a^2 + b^2 = c^2$$" in fixed
    # Code blocks are NEVER touched
    assert r'escaped = "\\sin\\left(x\\right)"' in fixed

    # Readable Unicode export for .docx and .pdf (non-code portion)
    readable = latex_math_to_readable(fixed)
    prose_only = readable.split("```")[0]
    assert r"\frac" not in prose_only
    assert r"\\sin" not in prose_only
    assert "sin(" in prose_only
    assert "α" in prose_only
    assert "β" in prose_only
    assert r'escaped = "\\sin\\left(x\\right)"' in readable

    exporter = WorkspaceDocumentExporter()
    docx_bytes, _, _ = await exporter.export(
        title="Positional Encoding",
        content_text=corrupted,
        fmt="docx",
    )
    parsed = DocxDocument(BytesIO(docx_bytes))
    docx_prose = "\n".join(p.text for p in parsed.paragraphs if "escaped =" not in p.text)
    assert "sin(" in docx_prose
    assert r"\\sin" not in docx_prose
    assert r"\frac" not in docx_prose

    pdf_bytes, _, _ = await exporter.export(
        title="Positional Encoding",
        content_text=corrupted,
        fmt="pdf",
    )
    assert pdf_bytes.startswith(b"%PDF-")


# =====================================================================
# 2. Coalesced Auto-Save (`PUT /draft`) — Zero Version History Spam
# =====================================================================


@pytest.mark.asyncio
async def test_autosave_coalesces_in_place_and_snapshots_on_boundaries() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_rev(
        doc_id=doc_id,
        version_number=1,
        content_text="# Essay\nInitial line.",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc

    async def _in_place(*, document, revision, content_text, content_hash, change_summary=None):
        revision.content_text = content_text
        revision.content_hash = content_hash
        document.updated_at = _now()
        return revision

    repo.update_revision_in_place.side_effect = _in_place
    svc = CoWorkspaceService(repo=repo, s3_service=None)

    # A) Same user typing within 10-min window -> coalesced IN PLACE (stays v1, normalizes LaTeX!)
    res1 = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(
            content_text=r"# Essay\n$$PE\_{i} = \\sin(x)$$",
            base_hash=rev_v1.content_hash,
        ),
    )
    assert res1.coalesced is True
    assert res1.deduplicated is False
    assert res1.version_number == 1
    assert r"$$PE_{i} = \sin(x)$$" in rev_v1.content_text
    repo.update_revision_in_place.assert_awaited_once()
    repo.create_revision.assert_not_awaited()

    # B) Identical auto-save -> deduplicated (zero extra DB writes)
    res_dup = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(
            content_text=rev_v1.content_text,
            base_hash=res1.content_hash,
        ),
    )
    assert res_dup.deduplicated is True
    assert repo.update_revision_in_place.await_count == 1

    # C) Stale base_hash -> 409 DRAFT_CONFLICT
    with pytest.raises(ConflictException) as conflict_exc:
        await svc.autosave_draft(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=AutoSaveDraftRequest(
                content_text="Stale tab overwrite",
                base_hash="0" * 64,
            ),
        )
    assert conflict_exc.value.error_code == "DRAFT_CONFLICT"

    # D) Author switch (latest revision authored by AGENT) -> creates new immutable v2!
    rev_ai = _make_rev(
        doc_id=doc_id,
        version_number=2,
        content_text="# Essay\nExpanded by AI.",
        author_type=DocAuthorType.AGENT,
        author_user_id=None,
    )
    doc.current_revision = rev_ai
    doc.current_version = 2
    rev_v3 = _make_rev(
        doc_id=doc_id,
        version_number=3,
        content_text="# Essay\nExpanded by AI + User tweak.",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    repo.create_revision.return_value = rev_v3

    res_switch = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(
            content_text="# Essay\nExpanded by AI + User tweak.",
        ),
    )
    assert res_switch.coalesced is False
    assert res_switch.version_number == 3
    repo.create_revision.assert_awaited_once()

    # E) Idle window expired (> COWORK_AUTOSAVE_COALESCE_SEC) -> creates new snapshot v4!
    doc.current_revision = rev_v3
    doc.current_version = 3
    doc.updated_at = _now() - timedelta(seconds=settings.COWORK_AUTOSAVE_COALESCE_SEC + 120)
    rev_v4 = _make_rev(
        doc_id=doc_id,
        version_number=4,
        content_text="# Essay\nNext-day session.",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    repo.create_revision.return_value = rev_v4
    res_idle = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(content_text="# Essay\nNext-day session."),
    )
    assert res_idle.coalesced is False
    assert res_idle.version_number == 4


# =====================================================================
# 3. Native FastAPI WebSocket Room: Auth, Yjs Binary Relay, Presence & AI Push
# =====================================================================


def test_coworkspace_websocket_auth_yjs_relay_presence_and_ai_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    doc_id = uuid4()
    token = jwt.encode(
        {
            "sub": str(user_id),
            "sid": str(uuid4()),
            "type": "access-token",
        },
        key=str(settings.ACCESS_JWT_SECRET_KEY),
        algorithm=str(settings.JWT_ALGORITHM),
    )

    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "ENABLE_REDIS", False)
    monkeypatch.setattr("modules.coworkspace.router.postgres_session", lambda: None)

    app = FastAPI()
    app.include_router(cowork_router)

    # Verify PUT and POST /draft (sendBeacon / keepalive alias) are registered in OpenAPI
    draft_path = app.openapi()["paths"]["/api/private/chat/documents/{document_id}/draft"]
    assert "put" in draft_path
    assert "post" in draft_path

    with TestClient(app) as client:
        # 1. Missing token rejected with 4401
        with pytest.raises(Exception):
            with client.websocket_connect(f"/api/private/chat/documents/{doc_id}/ws") as ws_bad:
                ws_bad.receive_json()

        # 2. Two authenticated peers join the same document room
        with client.websocket_connect(
            f"/api/private/chat/documents/{doc_id}/ws?token={token}&display_name=Alice"
        ) as ws1:
            init1 = ws1.receive_json()
            assert init1["type"] == "presence_state"
            assert len(init1["peers"]) == 1
            assert init1["peers"][0]["displayName"] == "Alice"

            # Peer 1 sends a binary Yjs CRDT update BEFORE Peer 2 joins (buffered for late joiner!)
            yjs_frame_1 = b"\x00\x02yjs-initial-delta"
            ws1.send_bytes(yjs_frame_1)

            with client.websocket_connect(
                f"/api/private/chat/documents/{doc_id}/ws?token={token}&display_name=Bob"
            ) as ws2:
                init2 = ws2.receive_json()
                assert init2["type"] == "presence_state"
                assert len(init2["peers"]) == 2
                # Late joiner receives buffered binary Yjs frame immediately!
                replayed = ws2.receive_bytes()
                assert replayed == yjs_frame_1

                # Peer 1 receives peer_joined for Bob
                joined_ev = ws1.receive_json()
                assert joined_ev["type"] == "peer_joined"
                assert joined_ev["peer"]["displayName"] == "Bob"

                # Live binary Yjs relay from Bob -> Alice
                yjs_frame_2 = b"\x00\x02yjs-live-keystroke"
                ws2.send_bytes(yjs_frame_2)
                assert ws1.receive_bytes() == yjs_frame_2

                # Live cursor JSON relay from Alice -> Bob
                ws1.send_json({"type": "cursor_update", "cursor": {"from": 12, "to": 18}})
                cur_ev = ws2.receive_json()
                assert cur_ev["type"] == "cursor_update"
                assert cur_ev["cursor"] == {"from": 12, "to": 18}

                # Heartbeat ping -> pong
                ws1.send_json({"type": "ping"})
                assert ws1.receive_json() == {"type": "pong"}

        # Room cleaned up completely after all peers disconnect
        assert cowork_realtime_hub.active_peer_count(doc_id) == 0


@pytest.mark.asyncio
async def test_agent_revision_broadcasts_live_ai_document_updated_to_ws_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_rev(doc_id=doc_id, version_number=1, content_text="# Draft\nOld.")
    rev_v2 = _make_rev(
        doc_id=doc_id,
        version_number=2,
        content_text=r"# Draft\n$$PE_{(pos,2i)} = \sin(x)$$",
        author_type=DocAuthorType.AGENT,
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc
    repo.create_revision.return_value = rev_v2

    broadcasts: list[dict] = []

    async def _capture_broadcast(*, document_id, payload, **kwargs):
        broadcasts.append({"document_id": document_id, "payload": payload})

    monkeypatch.setattr(cowork_realtime_hub, "broadcast_json", _capture_broadcast)

    svc = CoWorkspaceService(repo=repo, s3_service=None)
    await svc.create_revision(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=CreateDocumentRevisionRequest(
            content_text=r"# Draft\n$$PE\_{(pos,2i)} = \\sin(x)$$",
            change_summary="Added formula",
        ),
        author_type=DocAuthorType.AGENT,
    )

    # Verify normalized LaTeX was stored AND ai_document_updated was broadcast to WS room
    stored_text = repo.create_revision.call_args.kwargs["content_text"]
    assert r"$$PE_{(pos,2i)} = \sin(x)$$" in stored_text
    assert any(
        b["document_id"] == doc_id and b["payload"]["type"] == "ai_document_updated"
        for b in broadcasts
    )


# =====================================================================
# 4. True Real-Time Persistence Across Immediate Hard Reloads
# =====================================================================


def test_ws_draft_sync_live_broadcast_seq_ordering_and_survives_instant_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    doc_id = uuid4()
    token = jwt.encode(
        {
            "sub": str(user_id),
            "sid": str(uuid4()),
            "type": "access-token",
        },
        key=str(settings.ACCESS_JWT_SECRET_KEY),
        algorithm=str(settings.JWT_ALGORITHM),
    )

    monkeypatch.setattr(settings, "ENABLE_AUTH_MIDDLEWARE", True)
    monkeypatch.setattr(settings, "ENABLE_REDIS", False)
    monkeypatch.setattr("modules.coworkspace.router.postgres_session", lambda: None)
    monkeypatch.setattr("clients.postgres_client.postgres_session", lambda: None)

    app = FastAPI()
    app.include_router(cowork_router)

    try:
        with TestClient(app) as client:
            with client.websocket_connect(
                f"/api/private/chat/documents/{doc_id}/ws?token={token}&display_name=Tab1"
            ) as ws1:
                _ = ws1.receive_json()  # presence_state
                with client.websocket_connect(
                    f"/api/private/chat/documents/{doc_id}/ws?token={token}&display_name=Tab2"
                ) as ws2:
                    _ = ws2.receive_json()  # presence_state
                    _ = ws1.receive_json()  # peer_joined

                    # Tab 1 streams a live keystroke batch (clientSeq=2)
                    ws1.send_json(
                        {
                            "type": "draft_sync",
                            "contentText": "# Live Draft\nTyped 1s before hard reload!",
                            "clientSeq": 2,
                            "baseVersion": 1,
                        }
                    )
                    ack = ws1.receive_json()
                    assert ack["type"] == "draft_synced"
                    assert ack["accepted"] is True
                    assert ack["clientSeq"] == 2

                    # Tab 2 receives instant live broadcast
                    live_ev = ws2.receive_json()
                    assert live_ev["type"] == "draft_live_update"
                    assert live_ev["contentText"] == "# Live Draft\nTyped 1s before hard reload!"

                    # Out-of-order older packet (clientSeq=1) is ignored cleanly
                    ws1.send_json(
                        {
                            "type": "draft_sync",
                            "contentText": "# Live Draft\nStale older text",
                            "clientSeq": 1,
                            "baseVersion": 1,
                        }
                    )
                    stale_ack = ws1.receive_json()
                    assert stale_ack["type"] == "draft_synced"
                    assert stale_ack["accepted"] is False
                    assert stale_ack["clientSeq"] == 2

        # Both tabs disconnected immediately (simulating hard reload before Postgres flush!)
        # Live buffer MUST still hold the latest dirty text for GET read-your-own-writes
        cached = cowork_realtime_hub._live_drafts.get(doc_id)
        assert cached is not None
        assert cached.dirty is True
        assert cached.content_text == "# Live Draft\nTyped 1s before hard reload!"
    finally:
        cowork_realtime_hub._live_drafts.pop(doc_id, None)


@pytest.mark.asyncio
async def test_get_document_hydrates_and_flushes_dirty_live_draft_after_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENABLE_REDIS", False)
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_rev(
        doc_id=doc_id,
        version_number=1,
        content_text="# Old Postgres Content",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc

    async def _in_place(*, document, revision, content_text, content_hash, change_summary=None):
        revision.content_text = content_text
        revision.content_hash = content_hash
        document.updated_at = _now()
        return revision

    repo.update_revision_in_place.side_effect = _in_place
    svc = CoWorkspaceService(repo=repo, s3_service=None)

    try:
        # Simulate user typing via WS live buffer right before hitting Ctrl+Shift+R
        await cowork_realtime_hub.record_live_draft(
            document_id=doc_id,
            owner_user_id=user_id,
            content_text="# Fresh Real-Time Edit\nSurvived 1s hard reload!",
            client_id="tab-1",
            client_seq=5,
            base_version=1,
            schedule_flush=False,
        )

        # Browser reloads and immediately calls GET /api/private/chat/documents/{doc_id}
        detail = await svc.get_document(owner_user_id=user_id, document_id=doc_id)
        assert detail.current_revision is not None
        assert (
            detail.current_revision.content_text
            == "# Fresh Real-Time Edit\nSurvived 1s hard reload!"
        )
        # Flushed into Postgres AND cleared dirty live buffer
        repo.update_revision_in_place.assert_awaited_once()
        repo.db.commit.assert_awaited()
        assert await cowork_realtime_hub.get_live_draft(doc_id) is None
    finally:
        await cowork_realtime_hub.clear_live_draft(doc_id)


@pytest.mark.asyncio
async def test_base_version_allows_rapid_same_user_typing_but_blocks_stale_overwrite_of_ai_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENABLE_REDIS", False)
    user_id = uuid4()
    doc_id = uuid4()
    rev_v1 = _make_rev(
        doc_id=doc_id,
        version_number=1,
        content_text="Hello",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1)

    repo = _make_repo()
    repo.get_document_by_id.return_value = doc

    async def _in_place(*, document, revision, content_text, content_hash, change_summary=None):
        revision.content_text = content_text
        revision.content_hash = content_hash
        document.updated_at = _now()
        return revision

    repo.update_revision_in_place.side_effect = _in_place
    svc = CoWorkspaceService(repo=repo, s3_service=None)

    # Rapid sequential same-user updates sending base_version=1 NEVER self-conflict
    r1 = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(content_text="Hello world", base_version=1, client_seq=1),
    )
    r2 = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(content_text="Hello world!!!", base_version=1, client_seq=2),
    )
    assert r1.version_number == 1
    assert r2.version_number == 1
    assert rev_v1.content_text == "Hello world!!!"

    # Now AI creates v2 -> stale user draft_sync with base_version=1 MUST trigger 409 DRAFT_CONFLICT
    rev_ai = _make_rev(
        doc_id=doc_id,
        version_number=2,
        content_text="Hello world (expanded by AI)",
        author_type=DocAuthorType.AGENT,
        author_user_id=None,
    )
    doc.current_revision = rev_ai
    doc.current_version = 2

    with pytest.raises(ConflictException) as exc_info:
        await svc.autosave_draft(
            owner_user_id=user_id,
            document_id=doc_id,
            payload=AutoSaveDraftRequest(
                content_text="Stale user text before AI edit",
                base_version=1,
            ),
        )
    assert exc_info.value.error_code == "DRAFT_CONFLICT"


@pytest.mark.asyncio
async def test_leave_disconnect_flushes_dirty_live_draft_to_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENABLE_REDIS", False)
    doc_id = uuid4()
    user_id = uuid4()
    flushed_texts: list[str] = []

    async def _fake_flush(state):
        flushed_texts.append(state.content_text)
        return {"saved": True}

    monkeypatch.setattr(cowork_realtime_hub, "_default_flush_callback", _fake_flush)

    fake_ws = MagicMock()
    fake_ws.send_json = AsyncMock()
    fake_ws.send_bytes = AsyncMock()

    peer = await cowork_realtime_hub.join(
        document_id=doc_id,
        websocket=fake_ws,
        user_id=user_id,
        display_name="SoloUser",
    )
    await cowork_realtime_hub.record_live_draft(
        document_id=doc_id,
        owner_user_id=user_id,
        content_text="Typed right before closing tab!",
        client_id=peer.client_id,
        client_seq=1,
        base_version=1,
        flush_delay_sec=60.0,  # Long timer to prove leave() flushes immediately
    )

    # Disconnect immediately before 60s background timer fires
    await cowork_realtime_hub.leave(document_id=doc_id, client_id=peer.client_id)
    assert flushed_texts == ["Typed right before closing tab!"]
    assert cowork_realtime_hub.active_peer_count(doc_id) == 0
    assert doc_id not in cowork_realtime_hub._live_drafts


@pytest.mark.asyncio
async def test_autosave_draft_locks_row_and_recovers_from_concurrent_integrity_error() -> None:
    from sqlalchemy.exc import IntegrityError

    user_id = uuid4()
    doc_id = uuid4()
    rev_v1_agent = _make_rev(
        doc_id=doc_id,
        version_number=1,
        content_text="Initial AI draft",
        author_type=DocAuthorType.AGENT,
        author_user_id=None,
    )
    rev_v2_user = _make_rev(
        doc_id=doc_id,
        version_number=2,
        content_text="User edited text",
        author_type=DocAuthorType.USER,
        author_user_id=user_id,
    )
    doc = _make_doc(owner_user_id=user_id, current_revision=rev_v1_agent)

    repo = _make_repo()
    repo.lock_document_row = AsyncMock()
    repo.get_document_by_id = AsyncMock(return_value=doc)

    # Simulate another concurrent PUT/POST /draft committing v2 right before our INSERT
    def _collide_once(**_kwargs):
        doc.current_revision = rev_v2_user
        doc.current_version = 2
        raise IntegrityError("INSERT", {}, Exception("uq_doc_revisions_doc_version"))

    repo.create_revision = AsyncMock(side_effect=_collide_once)
    svc = CoWorkspaceService(repo=repo, s3_service=None)

    res = await svc.autosave_draft(
        owner_user_id=user_id,
        document_id=doc_id,
        payload=AutoSaveDraftRequest(content_text="User edited text", base_version=1),
    )

    assert res.version_number == 2
    assert res.deduplicated is True
    assert repo.lock_document_row.await_count == 2
    repo.db.rollback.assert_awaited_once()
