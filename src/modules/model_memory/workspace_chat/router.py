from uuid import UUID

from fastapi import APIRouter, Depends, status

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.model_memory.workspace_chat.memory_control import (
    CreateWorkspaceMemoryRequest,
    DeleteWorkspaceMemoryResponse,
    UpdateWorkspaceMemoryRequest,
    WorkspaceMemoryControlService,
    WorkspaceMemoryDetailResponse,
    WorkspaceMemoryListResponse,
    WorkspaceStreamTopicsResponse,
)

router = APIRouter(
    prefix="/api/private/workspaces/{workspace_id}/memory",
    tags=["Workspace Memory: Shared Team Rules & Topic Visibility"],
)


@router.get(
    "",
    summary="List shared Workspace Zone 1 memories",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemoryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspace_memories(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceMemoryControlService = Depends(),
) -> WorkspaceMemoryListResponse:
    return await service.list_workspace_memories(
        workspace_id=workspace_id,
        user_id=user_id,
    )


@router.post(
    "",
    summary="Create a shared Workspace memory entry",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceMemoryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_workspace_memory(
    workspace_id: UUID,
    payload: CreateWorkspaceMemoryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceMemoryControlService = Depends(),
) -> WorkspaceMemoryDetailResponse:
    return await service.create_workspace_memory(
        workspace_id=workspace_id,
        user_id=user_id,
        payload=payload,
    )


@router.patch(
    "/{memory_id}",
    summary="Update a shared Workspace memory entry",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemoryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_workspace_memory(
    workspace_id: UUID,
    memory_id: UUID,
    payload: UpdateWorkspaceMemoryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceMemoryControlService = Depends(),
) -> WorkspaceMemoryDetailResponse:
    return await service.update_workspace_memory(
        workspace_id=workspace_id,
        memory_id=memory_id,
        user_id=user_id,
        payload=payload,
    )


@router.delete(
    "/{memory_id}",
    summary="Delete a shared Workspace memory entry (Admin/Owner only)",
    status_code=status.HTTP_200_OK,
    response_model=DeleteWorkspaceMemoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_workspace_memory(
    workspace_id: UUID,
    memory_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceMemoryControlService = Depends(),
) -> DeleteWorkspaceMemoryResponse:
    return await service.delete_workspace_memory(
        workspace_id=workspace_id,
        memory_id=memory_id,
        user_id=user_id,
    )


@router.get(
    "/streams/{stream_id}/topics",
    summary="List Topic Bucket v2 topics tracked for a workspace channel or thread",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceStreamTopicsResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_stream_topics(
    workspace_id: UUID,
    stream_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceMemoryControlService = Depends(),
) -> WorkspaceStreamTopicsResponse:
    return await service.list_stream_topics(
        workspace_id=workspace_id,
        stream_id=stream_id,
        user_id=user_id,
    )
