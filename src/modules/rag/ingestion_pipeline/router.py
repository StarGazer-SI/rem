from fastapi import APIRouter, BackgroundTasks, Depends, Query
from dependencies.current_user import require_user_profile_and_get_id
from modules.rag.ingestion_pipeline.model import IngestionStatus
from modules.rag.ingestion_pipeline.schema import (
    UploadUrlResponse, UploadUrlRequest,
    DocumentResponse, ConfirmUploadRequest, is_image_mime_type,
)
from modules.rag.ingestion_pipeline.service import IngestionPipelineService
from uuid import UUID

router = APIRouter(
    prefix="/api",
    tags=[
        "Generate signed upload URLs",
        "Confirm upload files",
        "Run ingestion pipeline in background",    
    ]
)


@router.post(
    "/public/signed-upload-urls",
    response_model=list[UploadUrlResponse],
    status_code=201,
    description=(
        "Generate upload URL's using S3 service"
        "Generating upload URLs early. Skipping database save."
    ),
)
async def bulk_generate_upload_urls(
    request: list[UploadUrlRequest],
    service: IngestionPipelineService = Depends()
):
    return await service.bulk_generate_upload_urls(uploads=request)


@router.post(
    "/private/confirm-uploads",
    response_model=list[DocumentResponse],
    status_code=201,
    description=(
        "Confirm uploaded files in S3, persist Document records in Postgres, "
        "and automatically link non-image documents to the target conversation or folder "
        "before starting background RAG ingestion. Standalone images are marked completed "
        "immediately for direct multimodal chat vision."
    ),
)
async def bulk_confirm_uploads(
    request: list[ConfirmUploadRequest],
    background_task: BackgroundTasks,
    conversation_id: UUID | None = Query(
        default=None,
        description="Optional conversation UUID to automatically link all confirmed non-image uploads to.",
    ),
    folder_id: UUID | None = Query(
        default=None,
        description="Optional folder UUID to automatically link all confirmed non-image uploads to.",
    ),
    workspace_id: UUID | None = Query(
        default=None,
        description="Optional workspace UUID to index confirmed documents into the shared workspace RAG collection.",
    ),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: IngestionPipelineService = Depends()
):
    confirmed = await service.bulk_confirm_uploads(
        uploads=request,
        user_id=user_id,
        conversation_id=conversation_id,
        folder_id=folder_id,
    )

    if len(confirmed) < 1:
        return []

    docs_to_ingest = [
        doc
        for doc in confirmed
        if doc.status != IngestionStatus.COMPLETED
        and not is_image_mime_type(doc.mime_type)
    ]
    if docs_to_ingest:
        background_task.add_task(
            service.run_ingestion_pipeline,
            documents=docs_to_ingest,
            user_id=user_id,
            workspace_id=workspace_id,
        )

    return confirmed


@router.get(
    "/private/documents/status",
    response_model=list[DocumentResponse],
    status_code=200,
    description=(
        "Poll current ingestion status for a batch of user-owned document UUIDs "
        "(used by chat UI chips while background indexing is in progress)."
    ),
)
async def get_documents_status(
    ids: list[UUID] = Query(
        default_factory=list,
        description="One or more document UUIDs to check status for (repeatable query param).",
    ),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: IngestionPipelineService = Depends(),
):
    if not ids:
        return []
    return await service.get_documents_status(
        document_ids=ids[:50],
        user_id=user_id,
    )
