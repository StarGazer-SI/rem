import json
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    Query,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from loguru import logger

from clients.postgres_client import postgres_session
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.workspace.model import WorkspaceHILStatus
from modules.workspace.realtime import (
    authenticate_cowork_websocket,
    workspace_realtime_hub,
)
from modules.workspace.repository import WorkspaceRepository
from modules.workspace.schema import (
    AddChannelMemberRequest,
    AddWorkspaceMemberRequest,
    CreateChannelRequest,
    CreateThreadRequest,
    CreateWorkspaceRequest,
    DecideWorkspaceHILRequest,
    SendWorkspaceMessageRequest,
    UpdateChannelRequest,
    UpdateWorkspaceMemberRoleRequest,
    UpdateWorkspaceRequest,
    WorkspaceChannelDetailResponse,
    WorkspaceChannelListResponse,
    WorkspaceDetailResponse,
    WorkspaceHILDetailResponse,
    WorkspaceHILListResponse,
    WorkspaceListResponse,
    WorkspaceMemberListResponse,
    WorkspaceMessageListResponse,
    WorkspaceSendMessageResponse,
    WorkspaceThreadDetailResponse,
    WorkspaceThreadListResponse,
)
from modules.workspace.service import WorkspaceService, get_workspace_service

router = APIRouter(
    prefix="/api/private/workspaces",
    tags=["Workspace: Channels, Threads, Chat & Realtime WebSocket"],
)


# =============================================================================
# WORKSPACES & MEMBERS
# =============================================================================


@router.post(
    "",
    summary="Create a new collaborative Workspace with a default #general channel",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def create_workspace(
    payload: CreateWorkspaceRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceDetailResponse:
    return await service.create_workspace(user_id=user_id, payload=payload)


@router.get(
    "",
    summary="List Workspaces the current user belongs to",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspaces(
    include_archived: bool = Query(default=False),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceListResponse:
    return await service.list_workspaces(
        user_id=user_id, include_archived=include_archived
    )


@router.get(
    "/{workspace_id}",
    summary="Get Workspace details",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_workspace(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceDetailResponse:
    return await service.get_workspace(workspace_id=workspace_id, user_id=user_id)


@router.patch(
    "/{workspace_id}",
    summary="Update Workspace metadata (Admin/Owner only)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_workspace(
    workspace_id: UUID,
    payload: UpdateWorkspaceRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceDetailResponse:
    return await service.update_workspace(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.get(
    "/{workspace_id}/members",
    summary="List Workspace members",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemberListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspace_members(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMemberListResponse:
    return await service.list_members(workspace_id=workspace_id, user_id=user_id)


@router.post(
    "/{workspace_id}/members",
    summary="Add a member to a Workspace (Admin/Owner only)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceMemberListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def add_workspace_member(
    workspace_id: UUID,
    payload: AddWorkspaceMemberRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMemberListResponse:
    return await service.add_member(
        workspace_id=workspace_id, actor_user_id=user_id, payload=payload
    )


@router.patch(
    "/{workspace_id}/members/{target_user_id}",
    summary="Update a Workspace member's role (Admin/Owner only)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemberListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_workspace_member_role(
    workspace_id: UUID,
    target_user_id: UUID,
    payload: UpdateWorkspaceMemberRoleRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMemberListResponse:
    return await service.update_member_role(
        workspace_id=workspace_id,
        target_user_id=target_user_id,
        actor_user_id=user_id,
        payload=payload,
    )


@router.delete(
    "/{workspace_id}/members/{target_user_id}",
    summary="Remove a member from a Workspace (Admin/Owner or self-leave)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemberListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def remove_workspace_member(
    workspace_id: UUID,
    target_user_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMemberListResponse:
    return await service.remove_member(
        workspace_id=workspace_id,
        target_user_id=target_user_id,
        actor_user_id=user_id,
    )


# =============================================================================
# CHANNELS & THREADS
# =============================================================================


@router.post(
    "/{workspace_id}/channels",
    summary="Create a public or private channel inside a Workspace",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceChannelDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_channel(
    workspace_id: UUID,
    payload: CreateChannelRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceChannelDetailResponse:
    return await service.create_channel(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.get(
    "/{workspace_id}/channels",
    summary="List visible channels inside a Workspace",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_channels(
    workspace_id: UUID,
    include_archived: bool = Query(default=False),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceChannelListResponse:
    return await service.list_channels(
        workspace_id=workspace_id,
        user_id=user_id,
        include_archived=include_archived,
    )


@router.patch(
    "/{workspace_id}/channels/{channel_id}",
    summary="Update channel metadata, visibility, or AI participation mode",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_channel(
    workspace_id: UUID,
    channel_id: UUID,
    payload: UpdateChannelRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceChannelDetailResponse:
    return await service.update_channel(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/members",
    summary="Add a workspace member to a private channel",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceChannelDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def add_channel_member(
    workspace_id: UUID,
    channel_id: UUID,
    payload: AddChannelMemberRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceChannelDetailResponse:
    return await service.add_channel_member(
        workspace_id=workspace_id,
        channel_id=channel_id,
        actor_user_id=user_id,
        payload=payload,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/threads",
    summary="Spawn a Discord-style reply thread anchored to a channel message (seeds Topic Bucket memory)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceThreadDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_thread(
    workspace_id: UUID,
    channel_id: UUID,
    payload: CreateThreadRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceThreadDetailResponse:
    return await service.create_thread(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/threads",
    summary="List active reply threads in a channel",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceThreadListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_threads(
    workspace_id: UUID,
    channel_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceThreadListResponse:
    return await service.list_threads(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
    )


# =============================================================================
# MESSAGES & MULTI-USER HIL APPROVALS
# =============================================================================


@router.get(
    "/{workspace_id}/channels/{channel_id}/messages",
    summary="Fetch chronological message history for a channel or thread",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMessageListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=120, window_sec=60))],
)
async def list_messages(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    before_turn_index: int | None = Query(default=None, ge=1),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMessageListResponse:
    return await service.list_messages(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        thread_id=thread_id,
        limit=limit,
        before_turn_index=before_turn_index,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/messages",
    summary="Send a workspace chat message (broadcasts via WS, writes Topic Bucket memory, runs DeBERTa gate)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceSendMessageResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def send_message(
    workspace_id: UUID,
    channel_id: UUID,
    payload: SendWorkspaceMessageRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceSendMessageResponse:
    return await service.send_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


@router.get(
    "/{workspace_id}/hil",
    summary="List HIL approval requests for a Workspace",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceHILListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_hil_approvals(
    workspace_id: UUID,
    status_filter: WorkspaceHILStatus | None = Query(default=None, alias="status"),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceHILListResponse:
    return await service.list_hil_approvals(
        workspace_id=workspace_id,
        user_id=user_id,
        status_filter=status_filter,
    )


@router.post(
    "/{workspace_id}/hil/{approval_id}/decide",
    summary="Approve or reject a Workspace HIL action (ONLY assigned user or Workspace Admin/Owner)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceHILDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def decide_hil_approval(
    workspace_id: UUID,
    approval_id: UUID,
    payload: DecideWorkspaceHILRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceHILDetailResponse:
    return await service.decide_hil_approval(
        workspace_id=workspace_id,
        approval_id=approval_id,
        actor_user_id=user_id,
        payload=payload,
    )


# =============================================================================
# REALTIME WEBSOCKET CHANNEL ROOM
# =============================================================================


@router.websocket("/{workspace_id}/channels/{channel_id}/ws")
async def workspace_channel_websocket(
    websocket: WebSocket,
    workspace_id: UUID,
    channel_id: UUID,
) -> None:
    """Real-time WebSocket room for a Workspace channel (human messages, AI streaming, presence, typing)."""
    user_id = await authenticate_cowork_websocket(websocket)
    if user_id is None:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    factory = postgres_session()
    if factory is None:
        await websocket.close(code=1011, reason="Database unavailable")
        return

    display_name: str | None = None
    try:
        async with factory() as db:
            svc = WorkspaceService(db=db)
            await svc.require_channel_access(
                workspace_id=workspace_id,
                channel_id=channel_id,
                user_id=user_id,
            )
            names = await WorkspaceRepository(db).resolve_display_names([user_id])
            display_name = names.get(user_id)
    except Exception:
        await websocket.close(code=4403, reason="Forbidden")
        return

    peer = await workspace_realtime_hub.connect(
        channel_id=channel_id,
        websocket=websocket,
        user_id=user_id,
        display_name=display_name,
    )
    await workspace_realtime_hub.broadcast_json(
        channel_id,
        {
            "type": "presence",
            "workspaceId": str(workspace_id),
            "channelId": str(channel_id),
            "payload": {"peers": workspace_realtime_hub.list_presence(channel_id)},
        },
    )

    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                frame = json.loads(raw_text)
            except Exception:
                continue
            if not isinstance(frame, dict):
                continue

            msg_type = str(frame.get("type") or "").strip().lower()
            if msg_type == "typing":
                await workspace_realtime_hub.broadcast_json(
                    channel_id,
                    {
                        "type": "typing",
                        "workspaceId": str(workspace_id),
                        "channelId": str(channel_id),
                        "threadId": frame.get("threadId"),
                        "payload": {
                            "userId": str(user_id),
                            "displayName": display_name,
                            "isTyping": bool(frame.get("isTyping", True)),
                        },
                    },
                    exclude_client_id=peer.client_id,
                )
            elif msg_type == "send_message":
                try:
                    req_payload = SendWorkspaceMessageRequest.model_validate(
                        frame.get("payload") or frame
                    )
                    async with factory() as db:
                        svc = WorkspaceService(db=db)
                        await svc.send_message(
                            workspace_id=workspace_id,
                            channel_id=channel_id,
                            user_id=user_id,
                            payload=req_payload,
                        )
                except Exception as exc:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "error",
                                "workspaceId": str(workspace_id),
                                "channelId": str(channel_id),
                                "payload": {"message": str(exc)},
                            }
                        )
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug(
            "Workspace WS closed unexpectedly for channel={} user={} ({}: {}).",
            channel_id,
            user_id,
            type(exc).__name__,
            exc,
        )
    finally:
        await workspace_realtime_hub.disconnect(
            channel_id=channel_id, client_id=peer.client_id
        )
        await workspace_realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "presence",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "payload": {"peers": workspace_realtime_hub.list_presence(channel_id)},
            },
        )
