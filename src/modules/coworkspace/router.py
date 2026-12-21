import asyncio
import json
from typing import Any
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.postgres_client import postgres_session
from database.db_session import get_async_db
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.coworkspace.model import WorkspaceDocStatus
from modules.coworkspace.realtime import (
    authenticate_cowork_websocket,
    cowork_realtime_hub,
)
from modules.coworkspace.repository import CoWorkspaceRepository
from modules.coworkspace.schema import (
    AutoSaveDraftRequest,
    AutoSaveDraftResponse,
    ClearCoAuthorHistoryResponse,
    CoAuthorHistoryResponse,
    CoAuthorRequest,
    CoAuthorTurnResponse,
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
    DeleteWorkspaceDocumentResponse,
    DocumentDiffResponse,
    DocumentRevisionDetailResponse,
    DocumentRevisionListResponse,
    ExportFormat,
    PublishToRAGResponse,
    RollbackDocumentRequest,
    UpdateWorkspaceDocumentRequest,
    UploadCoWorkspaceImageResponse,
    WorkspaceDocumentDetailResponse,
    WorkspaceDocumentListResponse,
)
from modules.coworkspace.service import CoWorkspaceService

router = APIRouter(
    prefix="/api/private/chat/documents",
    tags=["CoWorkspace: Collaborative Office Documents, Images, CoAuthor & Export"],
)


def _get_ingestion_pipeline_service(
    db: AsyncSession = Depends(get_async_db),
) -> Any:
    """Lazy DI provider avoiding heavy Docling/PyTorch imports during router module load."""
    from modules.rag.ingestion_pipeline.repository import IngestionRepository
    from modules.rag.ingestion_pipeline.service import IngestionPipelineService

    return IngestionPipelineService(ingestion_repo=IngestionRepository(db=db))


@router.post(
    "",
    summary="Create a new conversation-scoped CoWorkspace document",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_workspace_document(
    payload: CreateWorkspaceDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    logger.info("User {} creating CoWorkspace document '{}'.", user_id, payload.title)
    return await service.create_document(owner_user_id=user_id, payload=payload)


@router.post(
    "/import",
    summary="Import an existing .docx, .pdf, or .txt file into a conversation-scoped CoWorkspace document",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def import_workspace_document(
    conversation_id: UUID = Form(...),
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    raw_bytes = await file.read()
    return await service.import_office_document(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        filename=file.filename or "document.docx",
        raw_bytes=raw_bytes,
        title=title,
    )


@router.get(
    "",
    summary="List conversation-scoped CoWorkspace documents owned by current user",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspace_documents(
    conversation_id: UUID | None = Query(default=None),
    doc_status: WorkspaceDocStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> WorkspaceDocumentListResponse:
    return await service.list_documents(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        status=doc_status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    summary="Get a CoWorkspace document with its hydrated current revision",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_workspace_document(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    return await service.get_document(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.patch(
    "/{document_id}",
    summary="Update CoWorkspace document metadata (title, status)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_workspace_document(
    document_id: UUID,
    payload: UpdateWorkspaceDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> WorkspaceDocumentDetailResponse:
    return await service.update_document(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.delete(
    "/{document_id}",
    summary="Delete a CoWorkspace document and all its revisions",
    status_code=status.HTTP_200_OK,
    response_model=DeleteWorkspaceDocumentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_workspace_document(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DeleteWorkspaceDocumentResponse:
    return await service.delete_document(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.post(
    "/{document_id}/images",
    summary="Upload an image to embed inside a CoWorkspace document",
    status_code=status.HTTP_201_CREATED,
    response_model=UploadCoWorkspaceImageResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def upload_workspace_document_image(
    document_id: UUID,
    file: UploadFile = File(...),
    caption: str | None = Form(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> UploadCoWorkspaceImageResponse:
    raw_bytes = await file.read()
    return await service.upload_document_image(
        owner_user_id=user_id,
        document_id=document_id,
        filename=file.filename or "image.png",
        mime_type=file.content_type or "image/png",
        raw_bytes=raw_bytes,
        caption=caption,
    )


@router.post(
    "/{document_id}/revisions",
    summary="Append a new immutable revision v(N+1) from a user edit",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=40, window_sec=60))],
)
async def create_document_revision(
    document_id: UUID,
    payload: CreateDocumentRevisionRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.create_revision(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.get(
    "/{document_id}/revisions",
    summary="List immutable revisions of a CoWorkspace document",
    status_code=status.HTTP_200_OK,
    response_model=DocumentRevisionListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_document_revisions(
    document_id: UUID,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DocumentRevisionListResponse:
    return await service.list_revisions(
        owner_user_id=user_id,
        document_id=document_id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}/revisions/{version_number}",
    summary="Get a specific immutable revision by version number",
    status_code=status.HTTP_200_OK,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_document_revision(
    document_id: UUID,
    version_number: int,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.get_revision(
        owner_user_id=user_id,
        document_id=document_id,
        version_number=version_number,
    )


@router.get(
    "/{document_id}/diff",
    summary="Compute unified diff between two document revisions",
    status_code=status.HTTP_200_OK,
    response_model=DocumentDiffResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_document_diff(
    document_id: UUID,
    from_version: int = Query(..., alias="from", ge=1),
    to_version: int = Query(..., alias="to", ge=1),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DocumentDiffResponse:
    return await service.get_diff(
        owner_user_id=user_id,
        document_id=document_id,
        from_version=from_version,
        to_version=to_version,
    )


@router.post(
    "/{document_id}/rollback",
    summary="Rollback a document to a prior version by appending a new immutable revision",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRevisionDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def rollback_workspace_document(
    document_id: UUID,
    payload: RollbackDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> DocumentRevisionDetailResponse:
    return await service.rollback_document(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.get(
    "/{document_id}/coauthor/messages",
    summary="Get persisted CoAuthor side-panel chat history for this document",
    status_code=status.HTTP_200_OK,
    response_model=CoAuthorHistoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_coauthor_messages(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> CoAuthorHistoryResponse:
    return await service.get_coauthor_history(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.delete(
    "/{document_id}/coauthor/messages",
    summary="Clear persisted CoAuthor side-panel chat history for this document",
    status_code=status.HTTP_200_OK,
    response_model=ClearCoAuthorHistoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def clear_coauthor_messages(
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> ClearCoAuthorHistoryResponse:
    return await service.clear_coauthor_history(
        owner_user_id=user_id,
        document_id=document_id,
    )


@router.post(
    "/{document_id}/coauthor",
    summary="Collaborate live with the RAG-powered CoAuthor agent inside CoWorkspace (SSE or JSON)",
    status_code=status.HTTP_200_OK,
    response_model=None,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def collaborate_with_coauthor(
    document_id: UUID,
    payload: CoAuthorRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> Response | CoAuthorTurnResponse:
    if payload.stream:
        return StreamingResponse(
            service.stream_coauthor_turn(
                owner_user_id=user_id,
                document_id=document_id,
                payload=payload,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return await service.run_coauthor_turn(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.get(
    "/{document_id}/export",
    summary="Download a CoWorkspace document on-demand as .docx, .pdf, or .md (with embedded images)",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def export_workspace_document(
    document_id: UUID,
    fmt: ExportFormat = Query(default="docx", alias="format"),
    version: int | None = Query(default=None, ge=1),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> Response:
    data, media_type, filename = await service.export_document(
        owner_user_id=user_id,
        document_id=document_id,
        fmt=fmt,
        version=version,
    )
    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


def _extract_opt_int(event: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = event.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
    return None


@router.put(
    "/{document_id}/draft",
    summary="Auto-save CoWorkspace draft in place (coalesces within window to prevent version spam)",
    status_code=status.HTTP_200_OK,
    response_model=AutoSaveDraftResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=300, window_sec=60))],
)
async def autosave_workspace_document_draft(
    document_id: UUID,
    payload: AutoSaveDraftRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> AutoSaveDraftResponse:
    return await service.autosave_draft(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.post(
    "/{document_id}/draft",
    summary="Beacon / keepalive alias for real-time CoWorkspace draft flush on pagehide/reload",
    status_code=status.HTTP_200_OK,
    response_model=AutoSaveDraftResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=300, window_sec=60))],
)
async def autosave_workspace_document_draft_beacon(
    document_id: UUID,
    payload: AutoSaveDraftRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
) -> AutoSaveDraftResponse:
    return await service.autosave_draft(
        owner_user_id=user_id,
        document_id=document_id,
        payload=payload,
    )


@router.websocket("/{document_id}/ws")
async def coworkspace_document_websocket(
    websocket: WebSocket,
    document_id: UUID,
) -> None:
    """Real-time Yjs CRDT binary sync, live draft write-through, presence, and AI edit push room.

    Never holds a Postgres session open across the WebSocket lifetime; buffers keystrokes
    in RAM + Redis (<1ms) with throttled (~300ms) and disconnect-shielded Postgres flushes.
    """
    user_id = await authenticate_cowork_websocket(websocket)
    if user_id is None:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    # Verify tenant ownership in a short-lived DB session (closed before accepting socket)
    factory = postgres_session()
    if factory is not None:
        async with factory() as db:
            doc = await CoWorkspaceRepository(db=db).get_document_by_id(
                owner_user_id=user_id,
                document_id=document_id,
                include_current_revision=False,
            )
            if doc is None:
                await websocket.close(code=4404, reason="Document not found")
                return

    await websocket.accept()
    display_name = (websocket.query_params.get("display_name") or "").strip()[:80] or None
    peer = await cowork_realtime_hub.join(
        document_id=document_id,
        websocket=websocket,
        user_id=user_id,
        display_name=display_name,
    )
    try:
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                await cowork_realtime_hub.broadcast_binary(
                    document_id=document_id,
                    data=raw_bytes,
                    exclude_client_id=peer.client_id,
                )
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue
            try:
                event = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue

            ev_type = str(event.get("type") or "").strip().lower()
            content_text = (
                event.get("contentText")
                if isinstance(event.get("contentText"), str)
                else event.get("content_text")
                if isinstance(event.get("content_text"), str)
                else None
            )

            if ev_type == "ping":
                await websocket.send_json({"type": "pong"})
            elif ev_type == "cursor_update":
                await cowork_realtime_hub.broadcast_json(
                    document_id=document_id,
                    payload={
                        "type": "cursor_update",
                        "documentId": str(document_id),
                        "clientId": peer.client_id,
                        "userId": str(user_id),
                        "displayName": peer.display_name,
                        "cursor": event.get("cursor"),
                    },
                    exclude_client_id=peer.client_id,
                )
            elif ev_type == "draft_sync" and content_text is not None:
                client_seq = _extract_opt_int(event, "clientSeq", "client_seq")
                base_version = _extract_opt_int(event, "baseVersion", "base_version")
                state, accepted = await cowork_realtime_hub.record_live_draft(
                    document_id=document_id,
                    owner_user_id=user_id,
                    content_text=content_text,
                    title=event.get("title"),
                    client_id=peer.client_id,
                    client_seq=client_seq,
                    base_version=base_version,
                )
                await websocket.send_json(
                    {
                        "type": "draft_synced",
                        "documentId": str(document_id),
                        "clientSeq": state.client_seq,
                        "accepted": accepted,
                        "updatedAtMs": state.updated_at_ms,
                    }
                )
                if accepted:
                    await cowork_realtime_hub.broadcast_json(
                        document_id=document_id,
                        payload={
                            "type": "draft_live_update",
                            "documentId": str(document_id),
                            "clientId": peer.client_id,
                            "userId": str(user_id),
                            "displayName": peer.display_name,
                            "contentText": state.content_text,
                            "title": state.title,
                            "clientSeq": state.client_seq,
                            "updatedAtMs": state.updated_at_ms,
                        },
                        exclude_client_id=peer.client_id,
                    )
            elif ev_type == "draft_save" and content_text is not None:
                client_seq = _extract_opt_int(event, "clientSeq", "client_seq")
                base_version = _extract_opt_int(event, "baseVersion", "base_version")
                # Buffer immediately in RAM + Redis so even an instant reload never drops it
                state, _ = await cowork_realtime_hub.record_live_draft(
                    document_id=document_id,
                    owner_user_id=user_id,
                    content_text=content_text,
                    title=event.get("title"),
                    client_id=peer.client_id,
                    client_seq=client_seq,
                    base_version=base_version,
                    schedule_flush=False,
                )
                db_factory = postgres_session()
                if db_factory is None:
                    await websocket.send_json(
                        {
                            "type": "draft_synced",
                            "documentId": str(document_id),
                            "clientSeq": state.client_seq,
                            "accepted": True,
                            "updatedAtMs": state.updated_at_ms,
                        }
                    )
                    continue
                try:
                    async def _commit_draft_save() -> AutoSaveDraftResponse:
                        async with db_factory() as db:
                            svc = CoWorkspaceService(repo=CoWorkspaceRepository(db=db))
                            return await svc.autosave_draft(
                                owner_user_id=user_id,
                                document_id=document_id,
                                payload=AutoSaveDraftRequest(
                                    content_text=content_text,
                                    title=event.get("title"),
                                    base_hash=event.get("baseHash") or event.get("base_hash"),
                                    base_version=base_version,
                                    client_seq=client_seq,
                                    force_checkpoint=bool(
                                        event.get("forceCheckpoint")
                                        or event.get("force_checkpoint", False)
                                    ),
                                    change_summary=(
                                        event.get("changeSummary")
                                        or event.get("change_summary")
                                    ),
                                ),
                                exclude_ws_client_id=peer.client_id,
                                from_live_flush=True,
                            )

                    saved = await asyncio.shield(_commit_draft_save())
                    await cowork_realtime_hub.clear_live_draft(
                        document_id,
                        expected_max_updated_at_ms=state.updated_at_ms,
                    )
                    await websocket.send_json(
                        {
                            "type": "draft_saved_ack",
                            "documentId": str(document_id),
                            "versionNumber": saved.version_number,
                            "contentHash": saved.content_hash,
                            "coalesced": saved.coalesced,
                            "deduplicated": saved.deduplicated,
                            "savedAt": saved.saved_at.isoformat(),
                        }
                    )
                except Exception as exc:
                    logger.warning(
                        "CoWork WS draft_save failed for doc={} user={} ({}: {}).",
                        document_id,
                        user_id,
                        type(exc).__name__,
                        exc,
                    )
                    await websocket.send_json(
                        {
                            "type": "draft_save_error",
                            "documentId": str(document_id),
                            "error": getattr(exc, "error_code", type(exc).__name__),
                            "message": getattr(exc, "message", str(exc)),
                        }
                    )
    except WebSocketDisconnect:
        pass
    finally:
        await asyncio.shield(
            cowork_realtime_hub.leave(
                document_id=document_id,
                client_id=peer.client_id,
            )
        )


@router.post(
    "/{document_id}/publish-to-rag",
    summary="Finalize a CoWorkspace document and auto-pin it strictly to its originating conversation's RAG",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PublishToRAGResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=10, window_sec=60))],
)
async def publish_workspace_document_to_rag(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: CoWorkspaceService = Depends(),
    ingestion_service: Any = Depends(_get_ingestion_pipeline_service),
) -> PublishToRAGResponse:
    response, confirmed_docs = await service.publish_to_rag(
        owner_user_id=user_id,
        document_id=document_id,
        ingestion_service=ingestion_service,
    )
    if confirmed_docs:
        background_tasks.add_task(
            ingestion_service.run_ingestion_pipeline,
            documents=confirmed_docs,
            user_id=user_id,
        )
    return response
