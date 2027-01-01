from uuid import UUID

from fastapi import APIRouter, Depends, status

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.model_memory.personal_chat.memory_control import (
    ConversationTopicsResponse,
    CreateMemoryEntryRequest,
    DeleteMemoryResponse,
    MemoryControlService,
    MemoryEntryDetailResponse,
    MemoryEntryListResponse,
    UpdateMemoryEntryRequest,
    UserIdentityContextResponse,
)

router = APIRouter(
    prefix="/api/private/memory",
    tags=["Personal Memory: Global, Project & Topic Visibility"],
)


# =====================================================================
# Tier 1: Safe Non-PII User Identity Projection
# =====================================================================


@router.get(
    "/identity",
    summary="View the non-PII identity snippet projected from user profile",
    status_code=status.HTTP_200_OK,
    response_model=UserIdentityContextResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_identity_context(
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> UserIdentityContextResponse:
    return await service.get_identity_context(owner_user_id=user_id)


# =====================================================================
# Tier 2: Private Global User Memory CRUD
# =====================================================================


@router.get(
    "/global",
    summary="List the current user's private global memories",
    status_code=status.HTTP_200_OK,
    response_model=MemoryEntryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_global_memories(
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryListResponse:
    return await service.list_global_memories(owner_user_id=user_id)


@router.post(
    "/global",
    summary="Create a private global memory entry",
    status_code=status.HTTP_201_CREATED,
    response_model=MemoryEntryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_global_memory(
    payload: CreateMemoryEntryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryDetailResponse:
    return await service.create_global_memory(owner_user_id=user_id, payload=payload)


@router.patch(
    "/global/{memory_id}",
    summary="Update a private global memory entry",
    status_code=status.HTTP_200_OK,
    response_model=MemoryEntryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_global_memory(
    memory_id: UUID,
    payload: UpdateMemoryEntryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryDetailResponse:
    return await service.update_global_memory(
        owner_user_id=user_id,
        memory_id=memory_id,
        payload=payload,
    )


@router.delete(
    "/global/{memory_id}",
    summary="Delete a private global memory entry",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMemoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_global_memory(
    memory_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> DeleteMemoryResponse:
    return await service.delete_global_memory(
        owner_user_id=user_id,
        memory_id=memory_id,
    )


# =====================================================================
# Tier 3: Private Project / Folder Memory CRUD
# =====================================================================


@router.get(
    "/folders/{folder_id}",
    summary="List project memories for an owned folder",
    status_code=status.HTTP_200_OK,
    response_model=MemoryEntryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_folder_memories(
    folder_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryListResponse:
    return await service.list_folder_memories(
        owner_user_id=user_id,
        folder_id=folder_id,
    )


@router.post(
    "/folders/{folder_id}",
    summary="Create a project memory entry inside an owned folder",
    status_code=status.HTTP_201_CREATED,
    response_model=MemoryEntryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_folder_memory(
    folder_id: UUID,
    payload: CreateMemoryEntryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryDetailResponse:
    return await service.create_folder_memory(
        owner_user_id=user_id,
        folder_id=folder_id,
        payload=payload,
    )


@router.patch(
    "/folders/{folder_id}/{memory_id}",
    summary="Update a project memory entry inside an owned folder",
    status_code=status.HTTP_200_OK,
    response_model=MemoryEntryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_folder_memory(
    folder_id: UUID,
    memory_id: UUID,
    payload: UpdateMemoryEntryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> MemoryEntryDetailResponse:
    return await service.update_folder_memory(
        owner_user_id=user_id,
        folder_id=folder_id,
        memory_id=memory_id,
        payload=payload,
    )


@router.delete(
    "/folders/{folder_id}/{memory_id}",
    summary="Delete a project memory entry inside an owned folder",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMemoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_folder_memory(
    folder_id: UUID,
    memory_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> DeleteMemoryResponse:
    return await service.delete_folder_memory(
        owner_user_id=user_id,
        folder_id=folder_id,
        memory_id=memory_id,
    )


# =====================================================================
# Tier 4: Conversation Topic Buckets (Read-Only Visibility)
# =====================================================================


@router.get(
    "/conversations/{conversation_id}/topics",
    summary="List Topic Bucket v2 topics tracked for an owned conversation",
    status_code=status.HTTP_200_OK,
    response_model=ConversationTopicsResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_topics(
    conversation_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MemoryControlService = Depends(),
) -> ConversationTopicsResponse:
    return await service.list_conversation_topics(
        owner_user_id=user_id,
        conversation_id=conversation_id,
    )
