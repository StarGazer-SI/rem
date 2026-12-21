from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.coworkspace.model import WorkspaceDocStatus
from modules.coworkspace.schema import (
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
        owner_user_id=owner_user_id if False else user_id,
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
