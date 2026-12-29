from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.rag.document_source.schema import DocumentSourceViewResponse
from modules.rag.document_source.service import DocumentSourceService

router = APIRouter(
    prefix="/api/private/documents",
    tags=["RAG: Document Source Viewer"],
)


@router.get(
    "/{document_id}/source-view",
    summary="Inspect a cited document at the exact source chunk, page, or visual asset",
    status_code=status.HTTP_200_OK,
    response_model=DocumentSourceViewResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_document_source_view(
    document_id: UUID,
    chunk_id: UUID | None = Query(
        default=None,
        description="Optional Qdrant chunk UUID to fetch verbatim content, neighbors, and exact highlight offsets.",
    ),
    page: int | None = Query(
        default=None,
        ge=1,
        description="Optional fallback 1-based page number when chunk_id is omitted.",
    ),
    chunk_asset_id: UUID | None = Query(
        default=None,
        description="Optional extracted ChunkAsset UUID for image/chart citations.",
    ),
    tabular_table_id: UUID | None = Query(
        default=None,
        description="Optional TabularTable UUID for spreadsheet/SQL citations.",
    ),
    include_neighbors: bool = Query(
        default=True,
        description="Include adjacent prevChunk and nextChunk around targetChunk for reading context.",
    ),
    include_document_text: bool = Query(
        default=True,
        description="For text/markdown/code files (<= 512 KB), return documentText + exact line/char highlight offsets.",
    ),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: DocumentSourceService = Depends(),
) -> DocumentSourceViewResponse:
    return await service.get_source_view(
        user_id=user_id,
        document_id=document_id,
        chunk_id=chunk_id,
        page=page,
        chunk_asset_id=chunk_asset_id,
        tabular_table_id=tabular_table_id,
        include_neighbors=include_neighbors,
        include_document_text=include_document_text,
    )
