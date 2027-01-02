import json
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import StreamingResponse
from loguru import logger

from clients.postgres_client import postgres_session
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.workspace.collaboration_service import (
    WorkspaceCollaborationService,
    get_workspace_collaboration_service,
)
from modules.workspace.governance_service import (
    WorkspaceGovernanceService,
    get_workspace_governance_service,
)
from modules.workspace.model import WorkspaceHILStatus
from modules.workspace.realtime import (
    authenticate_cowork_websocket,
    workspace_realtime_hub,
)
from modules.workspace.repository import WorkspaceRepository
from modules.workspace.schema import (
    AddChannelMemberRequest,
    AddWorkspaceMemberRequest,
    AdminDefaultChannelOrderRequest,
    AssignMemberCustomRolesRequest,
    CancelWorkspaceRunResponse,
    CatchMeUpResponse,
    ChannelDocumentDetailResponse,
    ChannelDocumentListResponse,
    ChannelKnowledgeDocumentListResponse,
    ChannelReadStateResponse,
    ChannelRoleAccessResponse,
    CreateChannelCategoryRequest,
    CreateChannelDocumentRequest,
    CreateChannelRequest,
    CreateCustomRoleRequest,
    CreateDMChannelRequest,
    CreateThreadRequest,
    CreateWorkspaceInviteRequest,
    CreateWorkspaceRequest,
    DecideWorkspaceHILRequest,
    DiscussDocumentQuoteRequest,
    EditWorkspaceMessageRequest,
    InsertIntoChannelDocumentRequest,
    LinkChannelKnowledgeDocumentsRequest,
    MarkChannelReadRequest,
    OrgUserDirectoryResponse,
    PinTopicToWorkspaceMemoryRequest,
    PinTopicToWorkspaceMemoryResponse,
    RegenerateWorkspaceMessageRequest,
    SendWorkspaceMessageRequest,
    SetChannelRoleAccessRequest,
    ToggleReactionRequest,
    ToggleReactionResponse,
    TopicPulseListResponse,
    UpdateChannelCategoryRequest,
    UpdateChannelRequest,
    UpdateCustomRoleRequest,
    UpdateThreadRequest,
    UpdateUserSidebarPreferenceRequest,
    UpdateWorkspaceMemberRoleRequest,
    UpdateWorkspaceRequest,
    WorkspaceChannelCategoryDetailResponse,
    WorkspaceChannelCategoryListResponse,
    WorkspaceChannelDetailResponse,
    WorkspaceChannelListResponse,
    WorkspaceCustomRoleDetailResponse,
    WorkspaceCustomRoleListResponse,
    WorkspaceDetailResponse,
    WorkspaceHILDetailResponse,
    WorkspaceHILListResponse,
    WorkspaceInviteDetailResponse,
    WorkspaceInviteListResponse,
    WorkspaceListResponse,
    WorkspaceMemberListResponse,
    WorkspaceMessageAttachmentResponse,
    WorkspaceMessageDetailResponse,
    WorkspaceMessageListResponse,
    WorkspacePinnedMessageListResponse,
    WorkspaceSendMessageResponse,
    WorkspaceThreadDetailResponse,
    WorkspaceThreadListResponse,
    WorkspaceUserSidebarPreferenceResponse,
)
from modules.workspace.service import WorkspaceService, get_workspace_service
from utils.schema_response import SchemaResponseDetails

router = APIRouter(
    prefix="/api/private/workspaces",
    tags=["Workspace: Channels, Roles, Topic Pulse, Docs & Realtime WebSocket"],
)


# =============================================================================
# WORKSPACES, INVITE REDEMPTION & MEMBERS
# =============================================================================


@router.post(
    "",
    summary="Create a new collaborative Workspace with default #general channel & @everyone role",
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


@router.post(
    "/invites/{code}/join",
    summary="Join a Workspace via a shareable invite code",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def redeem_workspace_invite(
    code: str,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceDetailResponse:
    return await governance.redeem_invite(code=code, user_id=user_id)


@router.get(
    "/{workspace_id}",
    summary="Get Workspace details & current user permissions",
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
    summary="Update Workspace metadata (requires manage_workspace)",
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
    summary="List Workspace members with custom roles & effective permissions",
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
    summary="Add a member to a Workspace (requires manage_invites)",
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
    summary="Update a Workspace member's base role (Admin/Owner only)",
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


@router.put(
    "/{workspace_id}/members/{target_user_id}/roles",
    summary="Assign Discord-style custom roles to a Workspace member (requires manage_roles)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMemberListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def assign_member_custom_roles(
    workspace_id: UUID,
    target_user_id: UUID,
    payload: AssignMemberCustomRolesRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceMemberListResponse:
    return await governance.assign_member_custom_roles(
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
# CUSTOM ROLES, ORG DIRECTORY & SHAREABLE INVITES
# =============================================================================


@router.get(
    "/{workspace_id}/roles",
    summary="List Workspace custom roles and their granular permissions",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceCustomRoleListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_custom_roles(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceCustomRoleListResponse:
    return await governance.list_custom_roles(workspace_id=workspace_id, user_id=user_id)


@router.post(
    "/{workspace_id}/roles",
    summary="Create a named custom role with badge color & granular permissions",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceCustomRoleDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_custom_role(
    workspace_id: UUID,
    payload: CreateCustomRoleRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceCustomRoleDetailResponse:
    return await governance.create_custom_role(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.patch(
    "/{workspace_id}/roles/{role_id}",
    summary="Update a custom role's name, color, priority, or permissions",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceCustomRoleDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_custom_role(
    workspace_id: UUID,
    role_id: UUID,
    payload: UpdateCustomRoleRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceCustomRoleDetailResponse:
    return await governance.update_custom_role(
        workspace_id=workspace_id, role_id=role_id, user_id=user_id, payload=payload
    )


@router.delete(
    "/{workspace_id}/roles/{role_id}",
    summary="Delete a custom role (cannot delete @everyone)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceCustomRoleListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_custom_role(
    workspace_id: UUID,
    role_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceCustomRoleListResponse:
    return await governance.delete_custom_role(
        workspace_id=workspace_id, role_id=role_id, user_id=user_id
    )


@router.get(
    "/{workspace_id}/directory",
    summary="Search organization user directory to add teammates",
    status_code=status.HTTP_200_OK,
    response_model=OrgUserDirectoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def search_org_directory(
    workspace_id: UUID,
    q: str = Query(default="", max_length=120),
    limit: int = Query(default=20, ge=1, le=50),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> OrgUserDirectoryResponse:
    return await governance.search_org_directory(
        workspace_id=workspace_id, user_id=user_id, query=q, limit=limit
    )


@router.get(
    "/{workspace_id}/invites",
    summary="List Workspace shareable invites (requires manage_invites)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceInviteListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_workspace_invites(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceInviteListResponse:
    return await governance.list_invites(workspace_id=workspace_id, user_id=user_id)


@router.post(
    "/{workspace_id}/invites",
    summary="Generate an expiring shareable Workspace invite link",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceInviteDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_workspace_invite(
    workspace_id: UUID,
    payload: CreateWorkspaceInviteRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceInviteDetailResponse:
    return await governance.create_invite(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.delete(
    "/{workspace_id}/invites/{invite_id}",
    summary="Revoke a Workspace invite link",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceInviteDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def revoke_workspace_invite(
    workspace_id: UUID,
    invite_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceInviteDetailResponse:
    return await governance.revoke_invite(
        workspace_id=workspace_id, invite_id=invite_id, user_id=user_id
    )


# =============================================================================
# CHANNEL CATEGORIES & PER-USER DRAG-AND-DROP SIDEBAR PREFERENCES
# =============================================================================


@router.get(
    "/{workspace_id}/categories",
    summary="List channel categories in workspace default order",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelCategoryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_categories(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceChannelCategoryListResponse:
    return await governance.list_categories(workspace_id=workspace_id, user_id=user_id)


@router.post(
    "/{workspace_id}/categories",
    summary="Create a collapsible channel category (requires manage_channels)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceChannelCategoryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_category(
    workspace_id: UUID,
    payload: CreateChannelCategoryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceChannelCategoryDetailResponse:
    return await governance.create_category(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.patch(
    "/{workspace_id}/categories/{category_id}",
    summary="Update a channel category (requires manage_channels)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelCategoryDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_category(
    workspace_id: UUID,
    category_id: UUID,
    payload: UpdateChannelCategoryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceChannelCategoryDetailResponse:
    return await governance.update_category(
        workspace_id=workspace_id,
        category_id=category_id,
        user_id=user_id,
        payload=payload,
    )


@router.delete(
    "/{workspace_id}/categories/{category_id}",
    summary="Delete a channel category (channels move to uncategorized)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelCategoryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_category(
    workspace_id: UUID,
    category_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceChannelCategoryListResponse:
    return await governance.delete_category(
        workspace_id=workspace_id, category_id=category_id, user_id=user_id
    )


@router.put(
    "/{workspace_id}/sidebar/default-order",
    summary="Save admin-defined default channel/category ordering for the workspace",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceChannelCategoryListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def set_admin_default_order(
    workspace_id: UUID,
    payload: AdminDefaultChannelOrderRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceChannelCategoryListResponse:
    return await governance.set_admin_default_order(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.get(
    "/{workspace_id}/sidebar/preferences",
    summary="Get current user's personal drag-and-drop sidebar ordering override",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceUserSidebarPreferenceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_user_sidebar_preference(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceUserSidebarPreferenceResponse:
    return await governance.get_user_sidebar_preference(
        workspace_id=workspace_id, user_id=user_id
    )


@router.put(
    "/{workspace_id}/sidebar/preferences",
    summary="Save current user's personal drag-and-drop sidebar ordering (affects ONLY this user)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceUserSidebarPreferenceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def update_user_sidebar_preference(
    workspace_id: UUID,
    payload: UpdateUserSidebarPreferenceRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceUserSidebarPreferenceResponse:
    return await governance.update_user_sidebar_preference(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.delete(
    "/{workspace_id}/sidebar/preferences",
    summary="Reset current user's sidebar ordering back to workspace admin default",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceUserSidebarPreferenceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def reset_user_sidebar_preference(
    workspace_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> WorkspaceUserSidebarPreferenceResponse:
    return await governance.reset_user_sidebar_preference(
        workspace_id=workspace_id, user_id=user_id
    )


# =============================================================================
# CHANNELS, DMs & THREADS
# =============================================================================


@router.post(
    "/{workspace_id}/channels",
    summary="Create a text, announcement, or forum channel inside a Workspace",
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


@router.post(
    "/{workspace_id}/dms",
    summary="Start or reopen a 1-on-1 or Group DM inside a Workspace (AI mention_only default)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceChannelDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_or_get_dm_channel(
    workspace_id: UUID,
    payload: CreateDMChannelRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceChannelDetailResponse:
    return await service.create_or_get_dm_channel(
        workspace_id=workspace_id, user_id=user_id, payload=payload
    )


@router.get(
    "/{workspace_id}/channels",
    summary="List visible channels, categories, DMs, unread counts & user sidebar preference",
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
    summary="Update channel metadata, category, type, visibility, or AI participation mode",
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


@router.put(
    "/{workspace_id}/channels/{channel_id}/roles",
    summary="Set custom roles allowed to access a private channel (requires manage_channels)",
    status_code=status.HTTP_200_OK,
    response_model=ChannelRoleAccessResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def set_channel_role_access(
    workspace_id: UUID,
    channel_id: UUID,
    payload: SetChannelRoleAccessRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    governance: WorkspaceGovernanceService = Depends(get_workspace_governance_service),
) -> ChannelRoleAccessResponse:
    valid_ids = await governance.set_channel_role_access(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )
    return ChannelRoleAccessResponse(
        channel_id=channel_id,
        role_ids=valid_ids,
        response_details=SchemaResponseDetails(
            status=True, description="Channel role access updated.", count=len(valid_ids)
        ),
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/threads",
    summary="Create a channel reply thread or Forum Q&A post (seeds Topic Bucket memory)",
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


@router.patch(
    "/{workspace_id}/channels/{channel_id}/threads/{thread_id}",
    summary="Update a thread's title, Forum tags, archive state, or Solved Answer",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceThreadDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_thread(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID,
    payload: UpdateThreadRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceThreadDetailResponse:
    return await service.update_thread(
        workspace_id=workspace_id,
        channel_id=channel_id,
        thread_id=thread_id,
        user_id=user_id,
        payload=payload,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/threads",
    summary="List active threads / Forum posts in a channel",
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
# MESSAGES, SOCIAL FEATURES, READ CURSORS & ATTACHMENTS
# =============================================================================


@router.get(
    "/{workspace_id}/channels/{channel_id}/messages",
    summary="Fetch chronological message history (hydrated with reactions, pins & attachments)",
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


@router.patch(
    "/{workspace_id}/channels/{channel_id}/messages/{message_id}",
    summary="Edit your own workspace message (broadcasts message_updated)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMessageDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def edit_message(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    payload: EditWorkspaceMessageRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMessageDetailResponse:
    return await service.edit_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        payload=payload,
    )


@router.delete(
    "/{workspace_id}/channels/{channel_id}/messages/{message_id}",
    summary="Soft-delete a workspace message (author or delete_any_message)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspaceMessageDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def delete_message(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMessageDetailResponse:
    return await service.delete_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/messages/{message_id}/regenerate",
    summary="Regenerate an assistant message by creating a NEW flagged message (non-destructive)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceSendMessageResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def regenerate_message(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    payload: RegenerateWorkspaceMessageRequest | None = None,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceSendMessageResponse:
    return await service.regenerate_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        payload=payload,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/runs/{run_id}/stream",
    summary="Subscribe to a Workspace AI run via Server-Sent Events (SSE) with Last-Event-ID replay",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_by_user(max_requests=120, window_sec=60))],
)
async def stream_workspace_run(
    workspace_id: UUID,
    channel_id: UUID,
    run_id: UUID,
    after_seq: int = Query(default=0, ge=0),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> StreamingResponse:
    resolved_after_seq = after_seq
    if last_event_id and last_event_id.strip().isdigit():
        resolved_after_seq = max(resolved_after_seq, int(last_event_id.strip()))
    generator = await service.stream_run_sse(
        workspace_id=workspace_id,
        channel_id=channel_id,
        run_id=run_id,
        user_id=user_id,
        after_seq=resolved_after_seq,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/runs/{run_id}/cancel",
    summary="Cancel an active or queued Workspace AI run",
    status_code=status.HTTP_200_OK,
    response_model=CancelWorkspaceRunResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def cancel_workspace_run(
    workspace_id: UUID,
    channel_id: UUID,
    run_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> CancelWorkspaceRunResponse:
    return await service.cancel_run(
        workspace_id=workspace_id,
        channel_id=channel_id,
        run_id=run_id,
        user_id=user_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/messages/{message_id}/reactions",
    summary="Toggle an emoji reaction on a workspace message",
    status_code=status.HTTP_200_OK,
    response_model=ToggleReactionResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=120, window_sec=60))],
)
async def toggle_reaction(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    payload: ToggleReactionRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> ToggleReactionResponse:
    return await service.toggle_reaction(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        payload=payload,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/messages/{message_id}/attachments",
    summary="Upload a file/image attachment onto a workspace message",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceMessageAttachmentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def upload_message_attachment(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    file: UploadFile = File(...),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceMessageAttachmentResponse:
    content_bytes = await file.read()
    return await service.upload_message_attachment(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
        filename=file.filename or "attachment",
        mime_type=file.content_type,
        content_bytes=content_bytes,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/pins",
    summary="List pinned messages in a channel or thread",
    status_code=status.HTTP_200_OK,
    response_model=WorkspacePinnedMessageListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_pinned_messages(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspacePinnedMessageListResponse:
    return await service.list_pinned_messages(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        thread_id=thread_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/pins/{message_id}",
    summary="Pin a message (requires pin_messages)",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspacePinnedMessageListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def pin_message(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspacePinnedMessageListResponse:
    return await service.pin_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
    )


@router.delete(
    "/{workspace_id}/channels/{channel_id}/pins/{message_id}",
    summary="Unpin a message (requires pin_messages)",
    status_code=status.HTTP_200_OK,
    response_model=WorkspacePinnedMessageListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def unpin_message(
    workspace_id: UUID,
    channel_id: UUID,
    message_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspacePinnedMessageListResponse:
    return await service.unpin_message(
        workspace_id=workspace_id,
        channel_id=channel_id,
        message_id=message_id,
        user_id=user_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/read",
    summary="Mark a channel or thread as read up to a turn index",
    status_code=status.HTTP_200_OK,
    response_model=ChannelReadStateResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=120, window_sec=60))],
)
async def mark_channel_read(
    workspace_id: UUID,
    channel_id: UUID,
    payload: MarkChannelReadRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> ChannelReadStateResponse:
    return await service.mark_channel_read(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


# =============================================================================
# INTERACTIVE TOPIC PULSE & MULTI-DOC COWORKSPACE CANVAS BRIDGE
# =============================================================================


@router.get(
    "/{workspace_id}/channels/{channel_id}/topic-pulse",
    summary="List live Topic Buckets & decisions for Interactive Topic Pulse drawer",
    status_code=status.HTTP_200_OK,
    response_model=TopicPulseListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_topic_pulse(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> TopicPulseListResponse:
    return await collab.list_topic_pulse(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        thread_id=thread_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/catch-me-up",
    summary="Generate instant Catch-Me-Up digest since last read using Topic Buckets",
    status_code=status.HTTP_200_OK,
    response_model=CatchMeUpResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def catch_me_up(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> CatchMeUpResponse:
    return await collab.catch_me_up(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        thread_id=thread_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/topics/{topic_id}/spin-off-thread",
    summary="Spin a noisy Topic Bucket off into its own dedicated Thread",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceThreadDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def spin_off_topic_to_thread(
    workspace_id: UUID,
    channel_id: UUID,
    topic_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> WorkspaceThreadDetailResponse:
    return await collab.spin_off_topic_to_thread(
        workspace_id=workspace_id,
        channel_id=channel_id,
        topic_id=topic_id,
        user_id=user_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/topics/{topic_id}/pin-memory",
    summary="1-click pin a Topic Bucket decision into Workspace Shared Memory (Zone 1)",
    status_code=status.HTTP_201_CREATED,
    response_model=PinTopicToWorkspaceMemoryResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def pin_topic_to_workspace_memory(
    workspace_id: UUID,
    channel_id: UUID,
    topic_id: UUID,
    payload: PinTopicToWorkspaceMemoryRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> PinTopicToWorkspaceMemoryResponse:
    return await collab.pin_topic_to_workspace_memory(
        workspace_id=workspace_id,
        channel_id=channel_id,
        topic_id=topic_id,
        user_id=user_id,
        payload=payload,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/knowledge-documents",
    summary="List RAG-indexed knowledge documents scoped to a Workspace channel",
    status_code=status.HTTP_200_OK,
    response_model=ChannelKnowledgeDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_channel_knowledge_documents(
    workspace_id: UUID,
    channel_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> ChannelKnowledgeDocumentListResponse:
    return await service.list_channel_knowledge_documents(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/knowledge-documents",
    summary="Link uploaded RAG documents into a Workspace channel's shared AI scope",
    status_code=status.HTTP_201_CREATED,
    response_model=ChannelKnowledgeDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def link_channel_knowledge_documents(
    workspace_id: UUID,
    channel_id: UUID,
    payload: LinkChannelKnowledgeDocumentsRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> ChannelKnowledgeDocumentListResponse:
    return await service.link_channel_knowledge_documents(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


@router.delete(
    "/{workspace_id}/channels/{channel_id}/knowledge-documents/{document_id}",
    summary="Unlink a RAG knowledge document from a Workspace channel",
    status_code=status.HTTP_200_OK,
    response_model=ChannelKnowledgeDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def unlink_channel_knowledge_document(
    workspace_id: UUID,
    channel_id: UUID,
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: WorkspaceService = Depends(get_workspace_service),
) -> ChannelKnowledgeDocumentListResponse:
    return await service.unlink_channel_knowledge_document(
        workspace_id=workspace_id,
        channel_id=channel_id,
        document_id=document_id,
        user_id=user_id,
    )


@router.get(
    "/{workspace_id}/channels/{channel_id}/documents",
    summary="List collaborative CoWorkspace docs attached to a channel or thread",
    status_code=status.HTTP_200_OK,
    response_model=ChannelDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_channel_documents(
    workspace_id: UUID,
    channel_id: UUID,
    thread_id: UUID | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> ChannelDocumentListResponse:
    return await collab.list_channel_documents(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        thread_id=thread_id,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/documents",
    summary="Create a multi-user collaborative CoWorkspace document attached to a channel",
    status_code=status.HTTP_201_CREATED,
    response_model=ChannelDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_channel_document(
    workspace_id: UUID,
    channel_id: UUID,
    payload: CreateChannelDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> ChannelDocumentDetailResponse:
    return await collab.create_channel_document(
        workspace_id=workspace_id,
        channel_id=channel_id,
        user_id=user_id,
        payload=payload,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/documents/{document_id}/insert",
    summary="Chat/Topic -> Doc bridge: insert a chat message, Topic brief, or markdown into a channel doc",
    status_code=status.HTTP_200_OK,
    response_model=ChannelDocumentDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def insert_into_channel_document(
    workspace_id: UUID,
    channel_id: UUID,
    document_id: UUID,
    payload: InsertIntoChannelDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> ChannelDocumentDetailResponse:
    return await collab.insert_into_channel_document(
        workspace_id=workspace_id,
        channel_id=channel_id,
        document_id=document_id,
        user_id=user_id,
        payload=payload,
    )


@router.post(
    "/{workspace_id}/channels/{channel_id}/documents/{document_id}/discuss",
    summary="Doc -> Chat bridge: open a dedicated discussion thread from a highlighted doc quote",
    status_code=status.HTTP_201_CREATED,
    response_model=WorkspaceThreadDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def discuss_doc_quote_in_thread(
    workspace_id: UUID,
    channel_id: UUID,
    document_id: UUID,
    payload: DiscussDocumentQuoteRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    collab: WorkspaceCollaborationService = Depends(get_workspace_collaboration_service),
) -> WorkspaceThreadDetailResponse:
    return await collab.discuss_doc_quote_in_thread(
        workspace_id=workspace_id,
        channel_id=channel_id,
        document_id=document_id,
        user_id=user_id,
        quote=payload.quote,
        title=payload.title,
    )


# =============================================================================
# MULTI-USER HIL APPROVALS
# =============================================================================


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
    summary="Approve or reject a Workspace HIL action (assigned user, approve_hil role, or Admin/Owner)",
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
    """Real-time WebSocket room for a Workspace channel (messages, reactions, AI streaming, presence, typing)."""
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
            elif msg_type == "toggle_reaction":
                try:
                    body = frame.get("payload") or frame
                    target_msg_id = UUID(str(body.get("messageId") or body.get("message_id")))
                    req_payload = ToggleReactionRequest.model_validate(body)
                    async with factory() as db:
                        svc = WorkspaceService(db=db)
                        await svc.toggle_reaction(
                            workspace_id=workspace_id,
                            channel_id=channel_id,
                            message_id=target_msg_id,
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
            elif msg_type == "mark_read":
                try:
                    req_payload = MarkChannelReadRequest.model_validate(
                        frame.get("payload") or frame
                    )
                    async with factory() as db:
                        svc = WorkspaceService(db=db)
                        await svc.mark_channel_read(
                            workspace_id=workspace_id,
                            channel_id=channel_id,
                            user_id=user_id,
                            payload=req_payload,
                        )
                except Exception:
                    pass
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
