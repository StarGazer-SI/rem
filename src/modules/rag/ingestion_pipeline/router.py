from fastapi import APIRouter, BackgroundTasks, Depends, Query
from dependencies.current_user import get_current_user_id
from modules.rag.ingestion_pipeline.schema import (
    UploadUrlResponse, UploadUrlRequest,
    DocumentResponse, ConfirmUploadRequest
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
        "and automatically link them to the target conversation or folder when provided."
    ),
)
async def bulk_confirm_uploads(
    request: list[ConfirmUploadRequest],
    background_task: BackgroundTasks,
    conversation_id: UUID | None = Query(
        default=None,
        description="Optional conversation UUID to automatically link all confirmed uploads to.",
    ),
    folder_id: UUID | None = Query(
        default=None,
        description="Optional folder UUID to automatically link all confirmed uploads to.",
    ),
    user_id: UUID = Depends(get_current_user_id),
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
    
    background_task.add_task(
        service.run_ingestion_pipeline,
        documents=confirmed,
        user_id=user_id,
    )
    
    return confirmed
