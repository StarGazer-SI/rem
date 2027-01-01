from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta, timezone
import re
import time
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from clients.langgraph_checkpointer import get_langgraph_checkpointer
from clients.postgres_client import postgres_session
from clients.s3_client import s3_client, s3_presigner_client
from core.runtime_config import get_runtime_config
from core.settings import settings
from database.db_session import get_async_db
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
)
from modules.model_memory.workspace_chat.memory_control import (
    build_workspace_zone1_memory_prefix,
)
from modules.model_memory.workspace_chat.model import WorkspaceMemory
from modules.model_memory.workspace_chat.service import (
    WorkspaceMemoryService,
    get_workspace_memory_service,
)
from modules.router.shared.schema import (
    HILResumeDecision,
    RouterDispatchRequest,
)
from modules.router.workspace_chat.engagement_gate import (
    EngagementContextMessage,
    EngagementRequest,
    detect_ai_mention,
)
from modules.router.workspace_chat.query_router import WorkspaceQueryRouter
from modules.workspace.model import (
    ChannelAIMode,
    ChannelType,
    ChannelVisibility,
    WorkspaceChannel,
    WorkspaceHILStatus,
    WorkspaceMember,
    WorkspaceMessage,
    WorkspaceMessageAttachment,
    WorkspaceMessageReaction,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspacePermission,
    WorkspaceRole,
    WorkspaceRunStatus,
    WorkspaceThread,
)
from modules.workspace.realtime import (
    WorkspaceRealtimeHub,
    workspace_realtime_hub,
)
from modules.workspace.repository import WorkspaceRepository, build_dm_key
from modules.workspace.schema import (
    AddChannelMemberRequest,
    AddWorkspaceMemberRequest,
    ChannelReadStateResponse,
    CreateChannelRequest,
    CreateDMChannelRequest,
    CreateThreadRequest,
    CreateWorkspaceRequest,
    DecideWorkspaceHILRequest,
    EditWorkspaceMessageRequest,
    MarkChannelReadRequest,
    MessageReactionSummaryItem,
    SendWorkspaceMessageRequest,
    ToggleReactionRequest,
    ToggleReactionResponse,
    UpdateChannelRequest,
    UpdateThreadRequest,
    UpdateWorkspaceMemberRoleRequest,
    UpdateWorkspaceRequest,
    WorkspaceChannelCategoryItem,
    WorkspaceChannelDetailResponse,
    WorkspaceChannelItem,
    WorkspaceChannelListResponse,
    WorkspaceCustomRoleItem,
    WorkspaceDetailResponse,
    WorkspaceHILApprovalItem,
    WorkspaceHILDetailResponse,
    WorkspaceHILListResponse,
    WorkspaceItem,
    WorkspaceListResponse,
    WorkspaceMemberItem,
    WorkspaceMemberListResponse,
    WorkspaceMessageAttachmentItem,
    WorkspaceMessageAttachmentResponse,
    WorkspaceMessageDetailResponse,
    WorkspaceMessageItem,
    WorkspaceMessageListResponse,
    WorkspacePinnedMessageListResponse,
    WorkspaceSendMessageResponse,
    WorkspaceThreadDetailResponse,
    WorkspaceThreadItem,
    WorkspaceThreadListResponse,
    WorkspaceUserSidebarPreferenceItem,
)
from shares.route_enums import PipelineRoute
from utils.schema_response import SchemaResponseDetails
from utils.tokenizer import count_tokens

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _is_admin_or_owner(role: WorkspaceRole) -> bool:
    return role in (WorkspaceRole.OWNER, WorkspaceRole.ADMIN)


class WorkspaceService:
    """Core service for Rem Workspaces: channels, DMs, threads, social chat, WS broadcasts, and serialized AI runs."""

    def __init__(
        self,
        db: AsyncSession = Depends(get_async_db),
        *,
        memory_service: WorkspaceMemoryService | None = None,
        query_router: WorkspaceQueryRouter | None = None,
        realtime_hub: WorkspaceRealtimeHub | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.db = db
        self.repo = WorkspaceRepository(db)
        self._memory_service = memory_service
        self._query_router = query_router
        self._realtime_hub = realtime_hub or workspace_realtime_hub
        self._session_factory = session_factory

    def _get_memory_service(self) -> WorkspaceMemoryService:
        if self._memory_service is None:
            self._memory_service = get_workspace_memory_service()
        return self._memory_service

    def _get_query_router(self) -> WorkspaceQueryRouter:
        if self._query_router is None:
            self._query_router = WorkspaceQueryRouter(
                memory_service=self._get_memory_service(),
                checkpointer=get_langgraph_checkpointer(),
            )
        return self._query_router

    def _open_session(self) -> AbstractAsyncContextManager[AsyncSession]:
        factory = self._session_factory if self._session_factory is not None else postgres_session()
        if factory is None:
            raise RuntimeError("PostgreSQL session factory is not initialized.")
        return factory()

    def _spawn_background(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
        return task

    # ------------------------------------------------------------------
    # Authorization Guards
    # ------------------------------------------------------------------

    async def require_membership(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        require_admin: bool = False,
        required_permission: WorkspacePermission | None = None,
    ) -> WorkspaceMember:
        member = await self.repo.get_membership(workspace_id, user_id)
        if member is None:
            raise ForbiddenException(
                message="You are not a member of this workspace.",
                error_code="WORKSPACE_ACCESS_DENIED",
            )
        if require_admin and not _is_admin_or_owner(member.role):
            raise ForbiddenException(
                message="Workspace admin or owner privileges are required.",
                error_code="WORKSPACE_ADMIN_REQUIRED",
            )
        if required_permission is not None:
            perms, _ = await self.repo.resolve_effective_permissions(
                workspace_id=workspace_id, member=member
            )
            if required_permission.value not in perms:
                raise ForbiddenException(
                    message=f"Missing required workspace permission: '{required_permission.value}'.",
                    error_code="WORKSPACE_PERMISSION_DENIED",
                )
        return member

    async def require_channel_access(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
    ) -> tuple[WorkspaceMember, WorkspaceChannel]:
        member = await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        channel = await self.repo.get_channel(workspace_id, channel_id)
        if channel is None:
            raise NotFoundException(
                message="Workspace channel not found.",
                error_code="WORKSPACE_CHANNEL_NOT_FOUND",
            )

        # DMs are strictly participant-scoped (even Workspace Admins/Owners cannot snoop)
        if channel.channel_type == ChannelType.DM:
            if not await self.repo.is_channel_member(channel.id, user_id):
                raise ForbiddenException(
                    message="You are not a participant in this direct message.",
                    error_code="WORKSPACE_DM_FORBIDDEN",
                )
            return member, channel

        if channel.visibility == ChannelVisibility.PRIVATE and not _is_admin_or_owner(member.role):
            is_explicit_member = await self.repo.is_channel_member(channel.id, user_id)
            if not is_explicit_member:
                _, role_ids = await self.repo.resolve_effective_permissions(
                    workspace_id=workspace_id, member=member
                )
                has_role_grant = await self.repo.has_channel_role_access(channel.id, role_ids)
                if not has_role_grant:
                    raise ForbiddenException(
                        message="You do not have access to this private channel.",
                        error_code="WORKSPACE_CHANNEL_FORBIDDEN",
                    )
        return member, channel

    # ------------------------------------------------------------------
    # Workspaces & Members CRUD
    # ------------------------------------------------------------------

    async def create_workspace(
        self,
        *,
        user_id: UUID,
        payload: CreateWorkspaceRequest,
    ) -> WorkspaceDetailResponse:
        ws, owner = await self.repo.create_workspace(
            name=payload.name,
            slug=payload.slug,
            description=payload.description,
            default_model=payload.default_model,
            created_by_user_id=user_id,
        )
        # Provision default #general channel
        await self.repo.create_channel(
            workspace_id=ws.id,
            name="general",
            description="General team conversation",
            custom_instructions=None,
            visibility=ChannelVisibility.PUBLIC,
            ai_mode=ChannelAIMode.AUTO_ASSIST,
            created_by_user_id=user_id,
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=ws.id, member=owner
        )
        await self.db.commit()
        await self.db.refresh(ws)

        item = WorkspaceItem.model_validate(ws).model_copy(
            update={"my_role": owner.role, "my_permissions": sorted(perms)}
        )
        return WorkspaceDetailResponse(
            workspace=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace created successfully.",
                count=1,
            ),
        )

    async def list_workspaces(
        self,
        *,
        user_id: UUID,
        include_archived: bool = False,
    ) -> WorkspaceListResponse:
        rows = await self.repo.list_workspaces_for_user(
            user_id, include_archived=include_archived
        )
        items: list[WorkspaceItem] = []
        for ws, role in rows:
            member = await self.repo.get_membership(ws.id, user_id)
            perms: set[str] = set()
            if member is not None:
                perms, _ = await self.repo.resolve_effective_permissions(
                    workspace_id=ws.id, member=member
                )
            items.append(
                WorkspaceItem.model_validate(ws).model_copy(
                    update={"my_role": role, "my_permissions": sorted(perms)}
                )
            )
        return WorkspaceListResponse(
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspaces retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_workspace(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> WorkspaceDetailResponse:
        member = await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        ws = await self.repo.get_workspace_by_id(workspace_id)
        if ws is None:
            raise NotFoundException(
                message="Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        item = WorkspaceItem.model_validate(ws).model_copy(
            update={"my_role": member.role, "my_permissions": sorted(perms)}
        )
        return WorkspaceDetailResponse(
            workspace=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace retrieved successfully.",
                count=1,
            ),
        )

    async def update_workspace(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: UpdateWorkspaceRequest,
    ) -> WorkspaceDetailResponse:
        member = await self.require_membership(
            workspace_id=workspace_id,
            user_id=user_id,
            required_permission=WorkspacePermission.MANAGE_WORKSPACE,
        )
        ws = await self.repo.get_workspace_by_id(workspace_id)
        if ws is None:
            raise NotFoundException(
                message="Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        if payload.name is not None:
            ws.name = payload.name.strip()
        if payload.description is not None:
            ws.description = payload.description
        if payload.default_model is not None:
            ws.default_model = payload.default_model
        if payload.is_archived is not None:
            ws.is_archived = payload.is_archived
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        await self.db.commit()
        await self.db.refresh(ws)

        item = WorkspaceItem.model_validate(ws).model_copy(
            update={"my_role": member.role, "my_permissions": sorted(perms)}
        )
        return WorkspaceDetailResponse(
            workspace=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace updated successfully.",
                count=1,
            ),
        )

    async def list_members(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
    ) -> WorkspaceMemberListResponse:
        await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        members = await self.repo.list_members(workspace_id)
        member_uids = [m.user_id for m in members]
        names = await self.repo.resolve_display_names(member_uids)
        avatars = await self.repo.resolve_avatar_urls(member_uids)
        roles_map = await self.repo.get_member_custom_roles_map(
            workspace_id, [m.id for m in members]
        )
        items: list[WorkspaceMemberItem] = []
        for m in members:
            eff_perms, _ = await self.repo.resolve_effective_permissions(
                workspace_id=workspace_id, member=m
            )
            items.append(
                WorkspaceMemberItem(
                    id=m.id,
                    workspace_id=m.workspace_id,
                    user_id=m.user_id,
                    role=m.role,
                    display_name=names.get(m.user_id),
                    avatar_url=avatars.get(m.user_id),
                    custom_roles=[
                        WorkspaceCustomRoleItem.model_validate(r)
                        for r in roles_map.get(m.id, [])
                    ],
                    effective_permissions=sorted(eff_perms),
                    joined_at=m.joined_at,
                )
            )
        return WorkspaceMemberListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace members retrieved successfully.",
                count=len(items),
            ),
        )

    async def add_member(
        self,
        *,
        workspace_id: UUID,
        actor_user_id: UUID,
        payload: AddWorkspaceMemberRequest,
    ) -> WorkspaceMemberListResponse:
        await self.require_membership(
            workspace_id=workspace_id,
            user_id=actor_user_id,
            required_permission=WorkspacePermission.MANAGE_INVITES,
        )
        member = await self.repo.upsert_member(
            workspace_id=workspace_id,
            user_id=payload.user_id,
            role=payload.role,
        )
        if payload.custom_role_ids:
            await self.repo.set_member_custom_roles(
                workspace_id=workspace_id,
                member_id=member.id,
                role_ids=payload.custom_role_ids,
            )
        await self.db.commit()
        return await self.list_members(workspace_id=workspace_id, user_id=actor_user_id)

    async def update_member_role(
        self,
        *,
        workspace_id: UUID,
        target_user_id: UUID,
        actor_user_id: UUID,
        payload: UpdateWorkspaceMemberRoleRequest,
    ) -> WorkspaceMemberListResponse:
        await self.require_membership(
            workspace_id=workspace_id,
            user_id=actor_user_id,
            require_admin=True,
        )
        existing = await self.repo.get_membership(workspace_id, target_user_id)
        if existing is None:
            raise NotFoundException(
                message="Workspace member not found.",
                error_code="WORKSPACE_MEMBER_NOT_FOUND",
            )
        existing.role = payload.role
        await self.db.commit()
        return await self.list_members(workspace_id=workspace_id, user_id=actor_user_id)

    async def remove_member(
        self,
        *,
        workspace_id: UUID,
        target_user_id: UUID,
        actor_user_id: UUID,
    ) -> WorkspaceMemberListResponse:
        if target_user_id != actor_user_id:
            await self.require_membership(
                workspace_id=workspace_id,
                user_id=actor_user_id,
                require_admin=True,
            )
        members = await self.repo.list_members(workspace_id)
        owners = [m for m in members if m.role == WorkspaceRole.OWNER]
        if len(owners) == 1 and owners[0].user_id == target_user_id:
            raise BadRequestException(
                message="Cannot remove the sole workspace owner.",
                error_code="CANNOT_REMOVE_LAST_OWNER",
            )
        removed = await self.repo.remove_member(workspace_id, target_user_id)
        if not removed:
            raise NotFoundException(
                message="Workspace member not found.",
                error_code="WORKSPACE_MEMBER_NOT_FOUND",
            )
        await self.db.commit()
        return await self.list_members(workspace_id=workspace_id, user_id=actor_user_id)

    # ------------------------------------------------------------------
    # Channels, DMs & Threads CRUD
    # ------------------------------------------------------------------

    async def create_channel(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateChannelRequest,
    ) -> WorkspaceChannelDetailResponse:
        if payload.channel_type == ChannelType.DM:
            raise BadRequestException(
                message="Use the DM endpoint to start direct messages.",
                error_code="USE_DM_ENDPOINT",
            )
        if payload.channel_type == ChannelType.ANNOUNCEMENT:
            await self.require_membership(
                workspace_id=workspace_id,
                user_id=user_id,
                required_permission=WorkspacePermission.MANAGE_CHANNELS,
            )
        else:
            await self.require_membership(workspace_id=workspace_id, user_id=user_id)

        if payload.category_id is not None:
            cat = await self.repo.get_category(workspace_id, payload.category_id)
            if cat is None:
                raise NotFoundException(
                    message="Channel category not found.",
                    error_code="WORKSPACE_CATEGORY_NOT_FOUND",
                )

        channel = await self.repo.create_channel(
            workspace_id=workspace_id,
            name=payload.name,
            description=payload.description,
            custom_instructions=payload.custom_instructions,
            category_id=payload.category_id,
            channel_type=payload.channel_type,
            visibility=payload.visibility,
            ai_mode=payload.ai_mode,
            sort_order=payload.sort_order,
            available_tags=[t.model_dump() for t in payload.available_tags],
            created_by_user_id=user_id,
            member_user_ids=payload.member_user_ids,
            allowed_role_ids=payload.allowed_role_ids,
        )
        await self.db.commit()
        await self.db.refresh(channel)
        role_map = await self.repo.get_channel_role_access_map([channel.id])
        item = WorkspaceChannelItem.model_validate(channel).model_copy(
            update={"allowed_role_ids": role_map.get(channel.id, [])}
        )
        return WorkspaceChannelDetailResponse(
            channel=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Channel created successfully.",
                count=1,
            ),
        )

    async def create_or_get_dm_channel(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateDMChannelRequest,
    ) -> WorkspaceChannelDetailResponse:
        """Create or reopen a 1-on-1 or Group DM inside a Workspace (AI defaults to mention_only)."""
        await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        participants = list(dict.fromkeys([user_id, *payload.participant_user_ids]))
        if len(participants) < 2:
            raise BadRequestException(
                message="A direct message requires at least one other workspace member.",
                error_code="DM_NEEDS_OTHER_PARTICIPANT",
            )
        for pid in participants:
            if await self.repo.get_membership(workspace_id, pid) is None:
                raise BadRequestException(
                    message="All DM participants must be members of this workspace.",
                    error_code="TARGET_NOT_WORKSPACE_MEMBER",
                )

        dm_key = build_dm_key(participants)
        existing = await self.repo.get_dm_channel_by_key(workspace_id, dm_key)
        names = await self.repo.resolve_display_names(participants)

        if existing is not None:
            channel = existing
        else:
            auto_label = (
                payload.name.strip()[:80]
                if payload.name and payload.name.strip()
                else f"dm-{generate_uuid().hex[:8]}"
            )
            channel = await self.repo.create_channel(
                workspace_id=workspace_id,
                name=auto_label,
                description=None,
                custom_instructions=None,
                channel_type=ChannelType.DM,
                visibility=ChannelVisibility.PRIVATE,
                ai_mode=ChannelAIMode.MENTION_ONLY,
                dm_key=dm_key,
                created_by_user_id=user_id,
                member_user_ids=participants,
            )
            await self.db.commit()
            await self.db.refresh(channel)

        other_names = [names.get(pid, "Teammate") for pid in participants if pid != user_id]
        viewer_desc = ", ".join(other_names)[:500] if other_names else "Direct message"
        item = WorkspaceChannelItem.model_validate(channel).model_copy(
            update={
                "description": viewer_desc,
                "dm_participant_ids": participants,
                "dm_participant_names": [names.get(pid, "Teammate") for pid in participants],
            }
        )
        return WorkspaceChannelDetailResponse(
            channel=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Direct message channel ready.",
                count=1,
            ),
        )

    async def list_channels(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        include_archived: bool = False,
    ) -> WorkspaceChannelListResponse:
        member = await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        _, role_ids = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        rows = await self.repo.list_visible_channels(
            workspace_id=workspace_id,
            user_id=user_id,
            is_admin_or_owner=_is_admin_or_owner(member.role),
            user_role_ids=role_ids,
            include_archived=include_archived,
        )
        categories = await self.repo.list_categories(workspace_id)
        read_map = await self.repo.get_channel_read_states_map(
            workspace_id=workspace_id, user_id=user_id
        )
        role_access_map = await self.repo.get_channel_role_access_map([c.id for c in rows])
        dm_channels = [c for c in rows if c.channel_type == ChannelType.DM]
        dm_members_map = await self.repo.get_channel_member_ids_map([c.id for c in dm_channels])
        all_dm_uids = [uid for uids in dm_members_map.values() for uid in uids]
        dm_names_map = await self.repo.resolve_display_names(all_dm_uids)

        pref = await self.repo.get_user_sidebar_preference(workspace_id, user_id)
        pref_item = (
            WorkspaceUserSidebarPreferenceItem(
                workspace_id=workspace_id,
                user_id=user_id,
                category_order=list(pref.category_order or []),
                channel_orders=dict(pref.channel_orders or {}),
                dm_order=list(pref.dm_order or []),
                collapsed_category_ids=list(pref.collapsed_category_ids or []),
                has_custom_override=True,
            )
            if pref is not None
            else WorkspaceUserSidebarPreferenceItem(
                workspace_id=workspace_id,
                user_id=user_id,
                has_custom_override=False,
            )
        )

        items: list[WorkspaceChannelItem] = []
        dms: list[WorkspaceChannelItem] = []
        for c in rows:
            last_read = read_map.get(c.id, 0)
            unread = max(0, int(c.turn_counter or 0) - last_read)
            base_item = WorkspaceChannelItem.model_validate(c).model_copy(
                update={
                    "allowed_role_ids": role_access_map.get(c.id, []),
                    "last_read_turn_index": last_read,
                    "unread_count": unread,
                }
            )
            if c.channel_type == ChannelType.DM:
                p_ids = dm_members_map.get(c.id, [])
                other_names = [
                    dm_names_map.get(uid, "Teammate")
                    for uid in p_ids
                    if uid != user_id
                ]
                viewer_desc = (
                    ", ".join(other_names)[:500] if other_names else "Direct message"
                )
                dms.append(
                    base_item.model_copy(
                        update={
                            "description": viewer_desc,
                            "dm_participant_ids": p_ids,
                            "dm_participant_names": [
                                dm_names_map.get(uid, "Teammate") for uid in p_ids
                            ],
                        }
                    )
                )
            else:
                items.append(base_item)

        return WorkspaceChannelListResponse(
            workspace_id=workspace_id,
            categories=[WorkspaceChannelCategoryItem.model_validate(cat) for cat in categories],
            items=items,
            dms=dms,
            sidebar_preference=pref_item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Channels retrieved successfully.",
                count=len(items) + len(dms),
            ),
        )

    async def update_channel(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: UpdateChannelRequest,
    ) -> WorkspaceChannelDetailResponse:
        member, channel = await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        can_manage = (
            WorkspacePermission.MANAGE_CHANNELS.value in perms
            or channel.created_by_user_id == user_id
        )
        if not can_manage:
            raise ForbiddenException(
                message="Only members with manage_channels permission or the channel creator can update channel settings.",
                error_code="WORKSPACE_CHANNEL_UPDATE_FORBIDDEN",
            )
        if payload.name is not None:
            channel.name = payload.name.strip().lower().replace(" ", "-")[:80]
        if payload.description is not None:
            channel.description = payload.description
        if payload.custom_instructions is not None:
            channel.custom_instructions = payload.custom_instructions
        if payload.clear_category:
            channel.category_id = None
        elif payload.category_id is not None:
            channel.category_id = payload.category_id
        if payload.channel_type is not None and payload.channel_type != ChannelType.DM:
            channel.channel_type = payload.channel_type
        if payload.visibility is not None:
            channel.visibility = payload.visibility
        if payload.ai_mode is not None:
            channel.ai_mode = payload.ai_mode
        if payload.sort_order is not None:
            channel.sort_order = payload.sort_order
        if payload.available_tags is not None:
            channel.available_tags = [t.model_dump() for t in payload.available_tags]
        if payload.is_archived is not None:
            channel.is_archived = payload.is_archived
        await self.db.commit()
        await self.db.refresh(channel)
        role_map = await self.repo.get_channel_role_access_map([channel.id])
        item = WorkspaceChannelItem.model_validate(channel).model_copy(
            update={"allowed_role_ids": role_map.get(channel.id, [])}
        )
        return WorkspaceChannelDetailResponse(
            channel=item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Channel updated successfully.",
                count=1,
            ),
        )

    async def add_channel_member(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        actor_user_id: UUID,
        payload: AddChannelMemberRequest,
    ) -> WorkspaceChannelDetailResponse:
        member, channel = await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=actor_user_id,
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if (
            WorkspacePermission.MANAGE_CHANNELS.value not in perms
            and channel.created_by_user_id != actor_user_id
        ):
            raise ForbiddenException(
                message="Only admins, manage_channels holders, or the channel creator can add private channel members.",
                error_code="WORKSPACE_CHANNEL_ADMIN_REQUIRED",
            )
        target_ws_member = await self.repo.get_membership(workspace_id, payload.user_id)
        if target_ws_member is None:
            raise BadRequestException(
                message="Target user must be a workspace member before joining a private channel.",
                error_code="TARGET_NOT_WORKSPACE_MEMBER",
            )
        await self.repo.add_channel_member(
            channel_id=channel.id,
            user_id=payload.user_id,
            added_by_user_id=actor_user_id,
        )
        await self.db.commit()
        return WorkspaceChannelDetailResponse(
            channel=WorkspaceChannelItem.model_validate(channel),
            response_details=SchemaResponseDetails(
                status=True,
                description="Member added to channel.",
                count=1,
            ),
        )

    async def create_thread(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: CreateThreadRequest,
    ) -> WorkspaceThreadDetailResponse:
        _, channel = await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )

        anchor_msg: WorkspaceMessage | None = None
        if payload.parent_message_id is not None:
            anchor_msg = await self.repo.get_message(workspace_id, payload.parent_message_id)
            if anchor_msg is None or anchor_msg.channel_id != channel.id:
                raise NotFoundException(
                    message="Parent message not found in this channel.",
                    error_code="WORKSPACE_PARENT_MESSAGE_NOT_FOUND",
                )
        elif not (payload.title and payload.title.strip()):
            raise BadRequestException(
                message="Provide either parent_message_id or a thread title.",
                error_code="WORKSPACE_THREAD_TITLE_REQUIRED",
            )

        derived_title = (
            payload.title.strip()[:160]
            if payload.title and payload.title.strip()
            else (
                " ".join(anchor_msg.content.split()[:8])[:120]
                if anchor_msg is not None
                else "Thread"
            )
            or "Thread"
        )
        thread = await self.repo.create_thread(
            workspace_id=workspace_id,
            channel_id=channel.id,
            parent_message_id=anchor_msg.id if anchor_msg is not None else None,
            title=derived_title,
            created_by_user_id=user_id,
            ai_mode=payload.ai_mode or channel.ai_mode,
            tags=payload.tags,
            source_document_id=payload.source_document_id,
            source_document_quote=payload.source_document_quote,
        )

        # For Forum posts / standalone threads, persist optional opening message inside the thread
        if payload.initial_content and payload.initial_content.strip():
            await self.repo.create_message(
                workspace_id=workspace_id,
                channel_id=channel.id,
                thread_id=thread.id,
                sender_type=WorkspaceMessageSenderType.HUMAN,
                sender_user_id=user_id,
                reply_to_message_id=None,
                content=payload.initial_content.strip(),
                status=WorkspaceMessageStatus.COMPLETED,
                mentions_ai=detect_ai_mention(payload.initial_content),
            )

        anchor_sender_name: str | None = None
        anchor_text = ""
        if anchor_msg is not None:
            names = (
                await self.repo.resolve_display_names([anchor_msg.sender_user_id])
                if anchor_msg.sender_user_id
                else {}
            )
            anchor_sender_name = (
                "Rem"
                if anchor_msg.sender_type == WorkspaceMessageSenderType.ASSISTANT
                else names.get(anchor_msg.sender_user_id) if anchor_msg.sender_user_id else None
            )
            anchor_text = anchor_msg.content
        elif payload.initial_content and payload.initial_content.strip():
            names = await self.repo.resolve_display_names([user_id])
            anchor_sender_name = names.get(user_id)
            anchor_text = payload.initial_content.strip()

        await self.db.commit()
        await self.db.refresh(thread)

        if anchor_text:
            try:
                await self._get_memory_service().seed_thread_memory(
                    workspace_id=workspace_id,
                    channel_id=channel.id,
                    thread_id=thread.id,
                    thread_title=thread.title,
                    anchor_message_text=anchor_text,
                    anchor_sender_name=anchor_sender_name,
                )
            except Exception as exc:
                logger.warning(
                    "Thread memory seed skipped for thread={} ({}: {}).",
                    thread.id,
                    type(exc).__name__,
                    exc,
                )

        thread_item = WorkspaceThreadItem.model_validate(thread)
        await self._realtime_hub.broadcast_json(
            channel.id,
            {
                "type": "thread_created",
                "workspaceId": str(workspace_id),
                "channelId": str(channel.id),
                "threadId": str(thread.id),
                "payload": thread_item.model_dump(mode="json", by_alias=True),
            },
        )
        return WorkspaceThreadDetailResponse(
            thread=thread_item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Thread created successfully.",
                count=1,
            ),
        )

    async def update_thread(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID,
        user_id: UUID,
        payload: UpdateThreadRequest,
    ) -> WorkspaceThreadDetailResponse:
        """Update Forum/channel thread title, tags, archive state, or mark a message as Solved (+ optional pin to Workspace Memory)."""
        member, channel = await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )
        thread = await self.repo.get_thread(workspace_id, channel.id, thread_id)
        if thread is None:
            raise NotFoundException(
                message="Workspace thread not found.",
                error_code="WORKSPACE_THREAD_NOT_FOUND",
            )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if (
            thread.created_by_user_id != user_id
            and WorkspacePermission.MANAGE_CHANNELS.value not in perms
        ):
            raise ForbiddenException(
                message="Only the thread author or channel managers can update this thread.",
                error_code="WORKSPACE_THREAD_UPDATE_FORBIDDEN",
            )

        if payload.title is not None:
            thread.title = payload.title.strip()[:160]
        if payload.tags is not None:
            thread.tags = list(dict.fromkeys(t.strip() for t in payload.tags if t.strip()))
        if payload.is_archived is not None:
            thread.is_archived = payload.is_archived

        solved_msg: WorkspaceMessage | None = None
        if payload.clear_solved:
            thread.solved_message_id = None
        elif payload.solved_message_id is not None:
            solved_msg = await self.repo.get_message(workspace_id, payload.solved_message_id)
            if solved_msg is None or solved_msg.thread_id != thread.id:
                raise NotFoundException(
                    message="Solved message not found inside this thread.",
                    error_code="WORKSPACE_MESSAGE_NOT_FOUND",
                )
            thread.solved_message_id = solved_msg.id

            if payload.pin_solved_to_workspace_memory and (solved_msg.content or "").strip():
                content = f"[Solved: {thread.title}] {solved_msg.content.strip()}"[:600]
                self.db.add(
                    WorkspaceMemory(
                        id=generate_uuid(),
                        workspace_id=workspace_id,
                        created_by_user_id=user_id,
                        source_channel_id=channel.id,
                        category="fact",
                        content=content,
                        token_count=max(1, count_tokens(content)),
                        is_pinned=True,
                    )
                )

        await self.db.commit()
        await self.db.refresh(thread)
        thread_item = WorkspaceThreadItem.model_validate(thread)
        await self._realtime_hub.broadcast_json(
            channel.id,
            {
                "type": "thread_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel.id),
                "threadId": str(thread.id),
                "payload": thread_item.model_dump(mode="json", by_alias=True),
            },
        )
        return WorkspaceThreadDetailResponse(
            thread=thread_item,
            response_details=SchemaResponseDetails(
                status=True,
                description="Thread updated successfully.",
                count=1,
            ),
        )

    async def list_threads(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
    ) -> WorkspaceThreadListResponse:
        await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )
        rows = await self.repo.list_threads(workspace_id, channel_id)
        items = [WorkspaceThreadItem.model_validate(t) for t in rows]
        return WorkspaceThreadListResponse(
            channel_id=channel_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Threads retrieved successfully.",
                count=len(items),
            ),
        )

    # ------------------------------------------------------------------
    # Message Hydration Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _summarize_reactions(
        rows: list[WorkspaceMessageReaction],
        *,
        viewer_user_id: UUID,
    ) -> list[MessageReactionSummaryItem]:
        grouped: dict[str, list[UUID]] = {}
        for r in rows:
            grouped.setdefault(r.emoji, []).append(r.user_id)
        return [
            MessageReactionSummaryItem(
                emoji=emoji,
                count=len(uids),
                reacted_by_me=viewer_user_id in uids,
                user_ids=uids,
            )
            for emoji, uids in grouped.items()
        ]

    @staticmethod
    def _attachment_to_item(att: WorkspaceMessageAttachment) -> WorkspaceMessageAttachmentItem:
        return WorkspaceMessageAttachmentItem(
            id=att.id,
            message_id=att.message_id,
            filename=att.filename,
            mime_type=att.mime_type,
            file_size_bytes=att.file_size_bytes,
            storage_key=att.storage_key,
            download_url=None,
            ingestion_document_id=att.ingestion_document_id,
            created_at=att.created_at,
        )

    @classmethod
    def _message_to_item(
        cls,
        msg: WorkspaceMessage,
        display_names: dict[UUID, str],
        *,
        avatar_urls: dict[UUID, str] | None = None,
        viewer_user_id: UUID | None = None,
        reactions: list[WorkspaceMessageReaction] | None = None,
        attachments: list[WorkspaceMessageAttachment] | None = None,
        is_pinned: bool = False,
    ) -> WorkspaceMessageItem:
        if msg.sender_type == WorkspaceMessageSenderType.ASSISTANT:
            sender_name = "Rem"
            sender_avatar_url = None
        elif msg.sender_user_id is not None:
            sender_name = display_names.get(msg.sender_user_id)
            sender_avatar_url = (avatar_urls or {}).get(msg.sender_user_id)
        else:
            sender_name = None
            sender_avatar_url = None

        reaction_items = (
            cls._summarize_reactions(reactions, viewer_user_id=viewer_user_id)
            if reactions and viewer_user_id is not None
            else []
        )
        attachment_items = [cls._attachment_to_item(a) for a in (attachments or [])]

        return WorkspaceMessageItem(
            id=msg.id,
            workspace_id=msg.workspace_id,
            channel_id=msg.channel_id,
            thread_id=msg.thread_id,
            sender_type=msg.sender_type,
            sender_user_id=msg.sender_user_id,
            sender_name=sender_name,
            sender_avatar_url=sender_avatar_url,
            reply_to_message_id=msg.reply_to_message_id,
            content="" if msg.is_deleted else msg.content,
            status=msg.status,
            turn_index=msg.turn_index,
            mentions_ai=msg.mentions_ai,
            mentioned_user_ids=list(msg.mentioned_user_ids or []),
            mentioned_role_ids=list(msg.mentioned_role_ids or []),
            edited_at=msg.edited_at,
            is_deleted=msg.is_deleted,
            deleted_at=msg.deleted_at,
            reactions=reaction_items,
            attachments=attachment_items,
            is_pinned=is_pinned,
            citations_json=list(msg.citations_json or []),
            metadata_json=dict(msg.metadata_json or {}),
            created_at=msg.created_at,
            updated_at=msg.updated_at,
        )

    async def _hydrate_messages(
        self,
        *,
        channel_id: UUID,
        messages: list[WorkspaceMessage],
        viewer_user_id: UUID,
    ) -> list[WorkspaceMessageItem]:
        if not messages:
            return []
        msg_ids = [m.id for m in messages]
        sender_uids = [m.sender_user_id for m in messages if m.sender_user_id is not None]
        names = await self.repo.resolve_display_names(sender_uids)
        avatars = await self.repo.resolve_avatar_urls(sender_uids)
        reactions_map = await self.repo.get_reactions_for_messages(msg_ids)
        attachments_map = await self.repo.get_attachments_for_messages(msg_ids)
        pinned_ids = await self.repo.get_pinned_message_ids(channel_id, msg_ids)
        return [
            self._message_to_item(
                m,
                names,
                avatar_urls=avatars,
                viewer_user_id=viewer_user_id,
                reactions=reactions_map.get(m.id, []),
                attachments=attachments_map.get(m.id, []),
                is_pinned=m.id in pinned_ids,
            )
            for m in messages
        ]

    # ------------------------------------------------------------------
    # Messages, Topic Bucket Memory Write & DeBERTa Engagement Gate
    # ------------------------------------------------------------------

    async def list_messages(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        thread_id: UUID | None = None,
        limit: int = 50,
        before_turn_index: int | None = None,
    ) -> WorkspaceMessageListResponse:
        await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )
        rows = await self.repo.list_messages(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            limit=max(1, min(limit, 200)),
            before_turn_index=before_turn_index,
        )
        items = await self._hydrate_messages(
            channel_id=channel_id, messages=rows, viewer_user_id=user_id
        )
        return WorkspaceMessageListResponse(
            channel_id=channel_id,
            thread_id=thread_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Messages retrieved successfully.",
                count=len(items),
            ),
        )

    async def send_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: SendWorkspaceMessageRequest,
        schedule_background: bool = True,
    ) -> WorkspaceSendMessageResponse:
        member, channel = await self.require_channel_access(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
        )

        # Announcement channel top-level posting restriction (replies inside threads remain open!)
        if channel.channel_type == ChannelType.ANNOUNCEMENT and payload.thread_id is None:
            perms, _ = await self.repo.resolve_effective_permissions(
                workspace_id=workspace_id, member=member
            )
            if (
                WorkspacePermission.POST_ANNOUNCEMENTS.value not in perms
                and WorkspacePermission.MANAGE_CHANNELS.value not in perms
            ):
                raise ForbiddenException(
                    message="Only permitted roles can post top-level announcements. You can still react or reply in a thread.",
                    error_code="WORKSPACE_ANNOUNCEMENT_POST_FORBIDDEN",
                )

        thread: WorkspaceThread | None = None
        if payload.thread_id is not None:
            thread = await self.repo.get_thread(workspace_id, channel.id, payload.thread_id)
            if thread is None:
                raise NotFoundException(
                    message="Workspace thread not found.",
                    error_code="WORKSPACE_THREAD_NOT_FOUND",
                )

        stream_id = thread.id if thread is not None else channel.id
        active_ai_mode = thread.ai_mode if thread is not None else channel.ai_mode
        explicit_ai_mention = bool(
            payload.mentions_ai
            if payload.mentions_ai is not None
            else detect_ai_mention(payload.content)
        )

        # Fetch recent window BEFORE inserting current message for DeBERTa context
        prior_msgs = await self.repo.list_messages(
            workspace_id=workspace_id,
            channel_id=channel.id,
            thread_id=thread.id if thread else None,
            limit=5,
        )

        reply_to_sender_type: str | None = None
        if payload.reply_to_message_id is not None:
            replied_msg = await self.repo.get_message(workspace_id, payload.reply_to_message_id)
            if replied_msg is not None:
                reply_to_sender_type = replied_msg.sender_type.value

        pending_hil = await self.repo.get_pending_hil_for_stream(
            workspace_id=workspace_id,
            channel_id=channel.id,
            thread_id=thread.id if thread else None,
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        has_pending_hil_for_sender = bool(
            pending_hil is not None
            and (
                pending_hil.assigned_to_user_id == user_id
                or WorkspacePermission.APPROVE_HIL.value in perms
            )
        )

        human_msg = await self.repo.create_message(
            workspace_id=workspace_id,
            channel_id=channel.id,
            thread_id=thread.id if thread else None,
            sender_type=WorkspaceMessageSenderType.HUMAN,
            sender_user_id=user_id,
            reply_to_message_id=payload.reply_to_message_id,
            content=payload.content,
            status=WorkspaceMessageStatus.COMPLETED,
            mentions_ai=explicit_ai_mention,
            mentioned_user_ids=payload.mentioned_user_ids,
            mentioned_role_ids=payload.mentioned_role_ids,
        )

        # Advance sender's own read cursor so they don't count their own message as unread
        await self.repo.upsert_read_state(
            workspace_id=workspace_id,
            channel_id=channel.id,
            thread_id=thread.id if thread else None,
            user_id=user_id,
            last_read_turn_index=human_msg.turn_index,
        )

        all_uids = [user_id, *[m.sender_user_id for m in prior_msgs if m.sender_user_id]]
        display_names = await self.repo.resolve_display_names(all_uids)
        avatar_urls = await self.repo.resolve_avatar_urls([user_id])
        sender_name = display_names.get(user_id)
        human_item = self._message_to_item(
            human_msg,
            display_names,
            avatar_urls=avatar_urls,
            viewer_user_id=user_id,
        )

        # Stage-0 Engagement Gate (0ms overrides + DeBERTa zero-shot NLI)
        # Note: @role mentions (e.g. @Finance) suppress unsolicited auto-engage just like @member mentions
        ctx_messages = [
            EngagementContextMessage(
                speaker_type=m.sender_type.value,  # type: ignore[arg-type]
                sender_name=(
                    "Rem"
                    if m.sender_type == WorkspaceMessageSenderType.ASSISTANT
                    else (display_names.get(m.sender_user_id) if m.sender_user_id else None)
                ),
                content=m.content,
            )
            for m in prior_msgs[-3:]
            if not m.is_deleted
        ]
        decision = await self._get_query_router().evaluate_engagement(
            EngagementRequest(
                stream_id=stream_id,
                message_text=payload.content,
                sender_name=sender_name,
                ai_mode=active_ai_mode.value,  # type: ignore[arg-type]
                mentions_ai=explicit_ai_mention,
                has_human_mentions=bool(
                    payload.mentioned_user_ids or payload.mentioned_role_ids
                )
                and not explicit_ai_mention,
                reply_to_sender_type=reply_to_sender_type,  # type: ignore[arg-type]
                has_pending_hil_for_sender=has_pending_hil_for_sender,
                recent_messages=ctx_messages,
            )
        )
        logger.info(
            "Workspace engagement gate channel={} stream={} engage={} source={} confidence={:.3f} reason={}",
            channel.id,
            stream_id,
            decision.engage,
            decision.source,
            decision.confidence,
            decision.reason,
        )

        run_id: UUID | None = None
        assistant_msg_id: UUID | None = None
        if decision.engage:
            assistant_placeholder = await self.repo.create_message(
                workspace_id=workspace_id,
                channel_id=channel.id,
                thread_id=thread.id if thread else None,
                sender_type=WorkspaceMessageSenderType.ASSISTANT,
                sender_user_id=None,
                reply_to_message_id=human_msg.id,
                content="",
                status=WorkspaceMessageStatus.STREAMING,
            )
            run = await self.repo.create_agent_run(
                workspace_id=workspace_id,
                channel_id=channel.id,
                thread_id=thread.id if thread else None,
                trigger_message_id=human_msg.id,
                response_message_id=assistant_placeholder.id,
                triggered_by_user_id=user_id,
                trigger_source=decision.source,
                trigger_confidence=decision.confidence,
                model_name=payload.model_name,
            )
            run_id = run.id
            assistant_msg_id = assistant_placeholder.id

        await self.db.commit()

        # Broadcast human message immediately to all WS room peers
        await self._realtime_hub.broadcast_json(
            channel.id,
            {
                "type": "message_created",
                "workspaceId": str(workspace_id),
                "channelId": str(channel.id),
                "threadId": str(thread.id) if thread else None,
                "payload": human_item.model_dump(mode="json", by_alias=True),
            },
        )

        if schedule_background:
            self._spawn_background(
                self._get_memory_service().record_workspace_message(
                    workspace_id=workspace_id,
                    stream_id=stream_id,
                    turn_index=human_msg.turn_index,
                    message_id=human_msg.id,
                    speaker_type="human",
                    content=human_msg.content,
                    sender_user_id=user_id,
                    sender_name=sender_name,
                    reply_to_message_id=human_msg.reply_to_message_id,
                )
            )

            if decision.engage and run_id is not None and assistant_msg_id is not None:
                queue_pos = self._realtime_hub.enqueue_stream_job(
                    stream_id,
                    lambda: self._execute_ai_run(
                        workspace_id=workspace_id,
                        channel_id=channel.id,
                        thread_id=thread.id if thread else None,
                        stream_id=stream_id,
                        run_id=run_id,
                        assistant_message_id=assistant_msg_id,
                        triggered_by_user_id=user_id,
                        sender_name=sender_name,
                        query_text=payload.content,
                        channel_instructions=channel.custom_instructions,
                        model_name=payload.model_name,
                        has_pending_hil=has_pending_hil_for_sender,
                    ),
                )
                await self._realtime_hub.broadcast_json(
                    channel.id,
                    {
                        "type": "ai_run_queued",
                        "workspaceId": str(workspace_id),
                        "channelId": str(channel.id),
                        "threadId": str(thread.id) if thread else None,
                        "payload": {
                            "runId": str(run_id),
                            "messageId": str(assistant_msg_id),
                            "queuePosition": queue_pos,
                            "triggerSource": decision.source,
                            "triggerConfidence": decision.confidence,
                        },
                    },
                )

        return WorkspaceSendMessageResponse(
            message=human_item,
            ai_engaged=decision.engage,
            ai_run_id=run_id,
            engagement_reason=decision.reason,
            engagement_confidence=decision.confidence,
            response_details=SchemaResponseDetails(
                status=True,
                description="Message sent successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Social Chat Actions: Edit, Soft-Delete, Reactions, Pins, Read State & Attachments
    # ------------------------------------------------------------------

    async def edit_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
        payload: EditWorkspaceMessageRequest,
    ) -> WorkspaceMessageDetailResponse:
        await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        msg = await self.repo.get_message(workspace_id, message_id)
        if msg is None or msg.channel_id != channel_id:
            raise NotFoundException(
                message="Workspace message not found.",
                error_code="WORKSPACE_MESSAGE_NOT_FOUND",
            )
        if msg.is_deleted:
            raise BadRequestException(
                message="Cannot edit a deleted message.",
                error_code="WORKSPACE_MESSAGE_DELETED",
            )
        if msg.sender_user_id != user_id or msg.sender_type != WorkspaceMessageSenderType.HUMAN:
            raise ForbiddenException(
                message="Only the original author can edit this message.",
                error_code="WORKSPACE_MESSAGE_EDIT_FORBIDDEN",
            )
        await self.repo.update_message_content(
            message_id=msg.id,
            content=payload.content,
            status=msg.status,
            mark_edited=True,
        )
        await self.db.commit()
        await self.db.refresh(msg)
        hydrated = (
            await self._hydrate_messages(
                channel_id=channel_id, messages=[msg], viewer_user_id=user_id
            )
        )[0]
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "message_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(msg.thread_id) if msg.thread_id else None,
                "payload": hydrated.model_dump(mode="json", by_alias=True),
            },
        )
        return WorkspaceMessageDetailResponse(
            message=hydrated,
            response_details=SchemaResponseDetails(
                status=True, description="Message edited successfully.", count=1
            ),
        )

    async def delete_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
    ) -> WorkspaceMessageDetailResponse:
        member, _ = await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        msg = await self.repo.get_message(workspace_id, message_id)
        if msg is None or msg.channel_id != channel_id:
            raise NotFoundException(
                message="Workspace message not found.",
                error_code="WORKSPACE_MESSAGE_NOT_FOUND",
            )
        if msg.sender_user_id != user_id:
            perms, _ = await self.repo.resolve_effective_permissions(
                workspace_id=workspace_id, member=member
            )
            if WorkspacePermission.DELETE_ANY_MESSAGE.value not in perms:
                raise ForbiddenException(
                    message="You can only delete your own messages unless granted delete_any_message.",
                    error_code="WORKSPACE_MESSAGE_DELETE_FORBIDDEN",
                )
        await self.repo.soft_delete_message(msg)
        await self.db.commit()
        await self.db.refresh(msg)
        hydrated = (
            await self._hydrate_messages(
                channel_id=channel_id, messages=[msg], viewer_user_id=user_id
            )
        )[0]
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "message_deleted",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(msg.thread_id) if msg.thread_id else None,
                "payload": {
                    "id": str(msg.id),
                    "isDeleted": True,
                    "deletedAt": msg.deleted_at.isoformat() if msg.deleted_at else None,
                },
            },
        )
        return WorkspaceMessageDetailResponse(
            message=hydrated,
            response_details=SchemaResponseDetails(
                status=True, description="Message deleted.", count=1
            ),
        )

    async def toggle_reaction(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
        payload: ToggleReactionRequest,
    ) -> ToggleReactionResponse:
        await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        msg = await self.repo.get_message(workspace_id, message_id)
        if msg is None or msg.channel_id != channel_id:
            raise NotFoundException(
                message="Workspace message not found.",
                error_code="WORKSPACE_MESSAGE_NOT_FOUND",
            )
        emoji = payload.emoji.strip()[:32]
        added = await self.repo.toggle_reaction(
            workspace_id=workspace_id,
            channel_id=channel_id,
            message_id=msg.id,
            user_id=user_id,
            emoji=emoji,
        )
        rows = (await self.repo.get_reactions_for_messages([msg.id])).get(msg.id, [])
        await self.db.commit()

        summary = self._summarize_reactions(rows, viewer_user_id=user_id)
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "reaction_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(msg.thread_id) if msg.thread_id else None,
                "payload": {
                    "messageId": str(msg.id),
                    "emoji": emoji,
                    "added": added,
                    "userId": str(user_id),
                    "reactions": [s.model_dump(mode="json", by_alias=True) for s in summary],
                },
            },
        )
        return ToggleReactionResponse(
            message_id=msg.id,
            emoji=emoji,
            added=added,
            reactions=summary,
            response_details=SchemaResponseDetails(
                status=True,
                description="Reaction added." if added else "Reaction removed.",
                count=len(summary),
            ),
        )

    async def pin_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
    ) -> WorkspacePinnedMessageListResponse:
        member, _ = await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if WorkspacePermission.PIN_MESSAGES.value not in perms:
            raise ForbiddenException(
                message="Missing required workspace permission: 'pin_messages'.",
                error_code="WORKSPACE_PERMISSION_DENIED",
            )
        msg = await self.repo.get_message(workspace_id, message_id)
        if msg is None or msg.channel_id != channel_id:
            raise NotFoundException(
                message="Workspace message not found.",
                error_code="WORKSPACE_MESSAGE_NOT_FOUND",
            )
        await self.repo.pin_message(
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=msg.thread_id,
            message_id=msg.id,
            pinned_by_user_id=user_id,
        )
        await self.db.commit()
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "pin_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(msg.thread_id) if msg.thread_id else None,
                "payload": {"messageId": str(msg.id), "isPinned": True},
            },
        )
        return await self.list_pinned_messages(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
            thread_id=msg.thread_id,
        )

    async def unpin_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
    ) -> WorkspacePinnedMessageListResponse:
        member, _ = await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if WorkspacePermission.PIN_MESSAGES.value not in perms:
            raise ForbiddenException(
                message="Missing required workspace permission: 'pin_messages'.",
                error_code="WORKSPACE_PERMISSION_DENIED",
            )
        msg = await self.repo.get_message(workspace_id, message_id)
        thread_id = msg.thread_id if msg is not None else None
        await self.repo.unpin_message(channel_id=channel_id, message_id=message_id)
        await self.db.commit()
        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "pin_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(thread_id) if thread_id else None,
                "payload": {"messageId": str(message_id), "isPinned": False},
            },
        )
        return await self.list_pinned_messages(
            workspace_id=workspace_id,
            channel_id=channel_id,
            user_id=user_id,
            thread_id=thread_id,
        )

    async def list_pinned_messages(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        thread_id: UUID | None = None,
    ) -> WorkspacePinnedMessageListResponse:
        await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        rows = await self.repo.list_pinned_messages(
            workspace_id=workspace_id, channel_id=channel_id, thread_id=thread_id
        )
        items = await self._hydrate_messages(
            channel_id=channel_id, messages=rows, viewer_user_id=user_id
        )
        return WorkspacePinnedMessageListResponse(
            channel_id=channel_id,
            thread_id=thread_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Pinned messages retrieved.", count=len(items)
            ),
        )

    async def mark_channel_read(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: MarkChannelReadRequest,
    ) -> ChannelReadStateResponse:
        _, channel = await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        current_counter = int(channel.turn_counter or 0)
        if payload.thread_id is not None:
            thread = await self.repo.get_thread(workspace_id, channel.id, payload.thread_id)
            if thread is None:
                raise NotFoundException(
                    message="Workspace thread not found.",
                    error_code="WORKSPACE_THREAD_NOT_FOUND",
                )
            current_counter = int(thread.turn_counter or 0)

        target_turn = (
            payload.last_read_turn_index
            if payload.last_read_turn_index is not None
            else current_counter
        )
        row = await self.repo.upsert_read_state(
            workspace_id=workspace_id,
            channel_id=channel.id,
            thread_id=payload.thread_id,
            user_id=user_id,
            last_read_turn_index=target_turn,
        )
        await self.db.commit()
        unread = max(0, current_counter - int(row.last_read_turn_index or 0))
        return ChannelReadStateResponse(
            channel_id=channel.id,
            thread_id=payload.thread_id,
            last_read_turn_index=row.last_read_turn_index,
            unread_count=unread,
            response_details=SchemaResponseDetails(
                status=True, description="Channel read state updated.", count=1
            ),
        )

    async def upload_message_attachment(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
        filename: str,
        mime_type: str | None,
        content_bytes: bytes,
    ) -> WorkspaceMessageAttachmentResponse:
        """Upload a file/image attachment onto a workspace message (S3 when configured)."""
        await self.require_channel_access(
            workspace_id=workspace_id, channel_id=channel_id, user_id=user_id
        )
        msg = await self.repo.get_message(workspace_id, message_id)
        if msg is None or msg.channel_id != channel_id:
            raise NotFoundException(
                message="Workspace message not found.",
                error_code="WORKSPACE_MESSAGE_NOT_FOUND",
            )

        safe_name = _SAFE_FILENAME_RE.sub("_", (filename or "attachment").strip())[:120] or "file"
        storage_key = f"workspaces/{workspace_id}/channels/{channel_id}/attachments/{generate_uuid().hex}/{safe_name}"

        download_url: str | None = None
        client = s3_client()
        if client is not None:
            try:
                await client.put_object(
                    Bucket=settings.S3_BUCKET_NAME,
                    Key=storage_key,
                    Body=content_bytes,
                    ContentType=mime_type or "application/octet-stream",
                )
                presigner = s3_presigner_client()
                if presigner is not None:
                    download_url = await presigner.generate_presigned_url(
                        "get_object",
                        Params={"Bucket": settings.S3_BUCKET_NAME, "Key": storage_key},
                        ExpiresIn=3600,
                    )
            except Exception as exc:
                logger.warning(
                    "S3 upload failed for workspace attachment key={} ({}: {}); recording key only.",
                    storage_key,
                    type(exc).__name__,
                    exc,
                )

        att = await self.repo.create_attachment(
            workspace_id=workspace_id,
            channel_id=channel_id,
            message_id=msg.id,
            uploaded_by_user_id=user_id,
            filename=filename[:255] or safe_name,
            mime_type=mime_type,
            file_size_bytes=len(content_bytes),
            storage_key=storage_key,
        )
        await self.db.commit()
        await self.db.refresh(att)
        item = self._attachment_to_item(att).model_copy(
            update={"download_url": download_url}
        )
        return WorkspaceMessageAttachmentResponse(
            attachment=item,
            response_details=SchemaResponseDetails(
                status=True, description="Attachment uploaded successfully.", count=1
            ),
        )

    # ------------------------------------------------------------------
    # Serialized AI Run Execution (Streams RouterStreamEvents over WS)
    # ------------------------------------------------------------------

    async def _execute_ai_run(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        stream_id: UUID,
        run_id: UUID,
        assistant_message_id: UUID,
        triggered_by_user_id: UUID,
        sender_name: str | None,
        query_text: str,
        channel_instructions: str | None,
        model_name: str | None,
        has_pending_hil: bool = False,
        resume_route: PipelineRoute | None = None,
        hil_decision: HILResumeDecision | None = None,
        checkpoint_state: dict[str, Any] | None = None,
    ) -> None:
        started_perf = time.perf_counter()
        zone1_instructions: str | None = None
        assistant_turn_index = 1

        async with self._open_session() as db:
            repo = WorkspaceRepository(db)
            run = await repo.get_agent_run(run_id)
            if run is not None:
                run.status = WorkspaceRunStatus.RUNNING
                run.started_at = datetime.now(timezone.utc)
            asst_msg = await repo.get_message(workspace_id, assistant_message_id)
            if asst_msg is not None:
                assistant_turn_index = asst_msg.turn_index
            zone1_instructions = await build_workspace_zone1_memory_prefix(
                db,
                workspace_id=workspace_id,
                channel_instructions=channel_instructions,
            )
            await db.commit()

        dispatch_req = RouterDispatchRequest(
            query=query_text,
            user_id=triggered_by_user_id,
            workspace_id=workspace_id,
            thread_id=str(stream_id),
            graph_thread_id=str(run_id),
            resume_from_checkpoint=resume_route is not None,
            has_pending_hil=has_pending_hil,
            custom_instructions=zone1_instructions,
            sender_name=sender_name,
            model_name=model_name,
            checkpoint_state=checkpoint_state,
            hil_decision=hil_decision,
        )

        router = self._get_query_router()
        memory_svc = self._get_memory_service()

        answer_parts: list[str] = []
        selected_route: str | None = resume_route.value if resume_route else None
        router_reason: str | None = None
        final_citations: list[dict[str, Any]] = []
        pending_hil_payload: dict[str, Any] | None = None
        run_error: str | None = None
        final_answer_from_done: str | None = None

        try:
            event_stream = (
                router.stream_resume(route=resume_route, request=dispatch_req)
                if resume_route is not None
                else router.stream_route(dispatch_req, memory_service=memory_svc)
            )
            async for ev in event_stream:
                if ev.event == "route_selected":
                    selected_route = str(ev.data.get("route") or (ev.route.value if ev.route else ""))
                    router_reason = str(ev.data.get("reason") or "")[:500] or None
                elif ev.event == "token":
                    delta = str(ev.data.get("delta") or "")
                    if delta:
                        answer_parts.append(delta)
                elif ev.event == "citations":
                    cits = ev.data.get("citations")
                    if isinstance(cits, list):
                        final_citations = cits
                elif ev.event == "hil_required":
                    pending_hil_payload = dict(ev.data or {})
                elif ev.event == "done":
                    done_ans = ev.data.get("model_answer")
                    if isinstance(done_ans, str) and done_ans.strip():
                        final_answer_from_done = done_ans.strip()
                    if ev.data.get("status") == "waiting_hil" and isinstance(
                        ev.data.get("pending_hil"), dict
                    ):
                        pending_hil_payload = dict(ev.data["pending_hil"])

                await self._realtime_hub.broadcast_json(
                    channel_id,
                    {
                        "type": "ai_run_event",
                        "workspaceId": str(workspace_id),
                        "channelId": str(channel_id),
                        "threadId": str(thread_id) if thread_id else None,
                        "payload": {
                            "runId": str(run_id),
                            "messageId": str(assistant_message_id),
                            "event": ev.event,
                            "route": ev.route.value if ev.route else selected_route,
                            "data": ev.data,
                        },
                    },
                )
        except Exception as exc:
            logger.exception("Workspace AI run={} failed: {}", run_id, exc)
            run_error = f"{type(exc).__name__}: {exc}"

        final_text = final_answer_from_done or "".join(answer_parts).strip()
        latency_ms = (time.perf_counter() - started_perf) * 1000.0
        created_approval: WorkspaceHILApprovalItem | None = None

        async with self._open_session() as db:
            repo = WorkspaceRepository(db)
            run = await repo.get_agent_run(run_id)
            if pending_hil_payload is not None:
                ttl = get_runtime_config().agent_guardrails.hil_approval_ttl_sec
                approval = await repo.create_hil_approval(
                    workspace_id=workspace_id,
                    channel_id=channel_id,
                    thread_id=thread_id,
                    run_id=run_id,
                    assigned_to_user_id=triggered_by_user_id,
                    tool_name=str(pending_hil_payload.get("tool_name") or "workspace_action"),
                    action_summary=str(
                        pending_hil_payload.get("action_summary")
                        or pending_hil_payload.get("message")
                        or "Approval required before executing action."
                    ),
                    payload_json=pending_hil_payload,
                    expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl),
                )
                if run is not None:
                    run.status = WorkspaceRunStatus.WAITING_HIL
                    run.route = selected_route
                    run.router_reason = router_reason
                    run.checkpoint_state = {
                        "langgraph_thread_id": str(run_id),
                        "resumable": True,
                        "pause_reason": "waiting_hil",
                    }
                    run.latency_ms = latency_ms
                await repo.update_message_content(
                    message_id=assistant_message_id,
                    content=final_text or approval.action_summary,
                    status=WorkspaceMessageStatus.COMPLETED,
                    citations_json=final_citations,
                )
                await db.commit()
                await db.refresh(approval)
                created_approval = WorkspaceHILApprovalItem.model_validate(approval)
            elif run_error is not None:
                if run is not None:
                    run.status = WorkspaceRunStatus.FAILED
                    run.route = selected_route
                    run.error_message = run_error
                    run.latency_ms = latency_ms
                    run.completed_at = datetime.now(timezone.utc)
                await repo.update_message_content(
                    message_id=assistant_message_id,
                    content=final_text or "I ran into an error while generating a response.",
                    status=WorkspaceMessageStatus.FAILED,
                )
                await db.commit()
            else:
                if run is not None:
                    run.status = WorkspaceRunStatus.COMPLETED
                    run.route = selected_route
                    run.router_reason = router_reason
                    run.latency_ms = latency_ms
                    run.completed_at = datetime.now(timezone.utc)
                await repo.update_message_content(
                    message_id=assistant_message_id,
                    content=final_text,
                    status=WorkspaceMessageStatus.COMPLETED,
                    citations_json=final_citations,
                )
                await db.commit()

        if created_approval is not None:
            await self._realtime_hub.broadcast_json(
                channel_id,
                {
                    "type": "hil_required",
                    "workspaceId": str(workspace_id),
                    "channelId": str(channel_id),
                    "threadId": str(thread_id) if thread_id else None,
                    "payload": created_approval.model_dump(mode="json", by_alias=True),
                },
            )
            return

        await self._realtime_hub.broadcast_json(
            channel_id,
            {
                "type": "message_updated",
                "workspaceId": str(workspace_id),
                "channelId": str(channel_id),
                "threadId": str(thread_id) if thread_id else None,
                "payload": {
                    "id": str(assistant_message_id),
                    "content": final_text,
                    "status": (
                        WorkspaceMessageStatus.FAILED.value
                        if run_error
                        else WorkspaceMessageStatus.COMPLETED.value
                    ),
                    "citations": final_citations,
                },
            },
        )

        # Record completed assistant reply into Workspace Topic Bucket memory
        if run_error is None and final_text:
            await memory_svc.record_workspace_message(
                workspace_id=workspace_id,
                stream_id=stream_id,
                turn_index=assistant_turn_index,
                message_id=assistant_message_id,
                speaker_type="assistant",
                content=final_text,
                sender_name="Rem",
                route_used=selected_route,
            )

    # ------------------------------------------------------------------
    # Multi-User HIL Approvals (Assigned User OR `approve_hil` / Admin / Owner)
    # ------------------------------------------------------------------

    async def list_hil_approvals(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        status_filter: WorkspaceHILStatus | None = None,
    ) -> WorkspaceHILListResponse:
        await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        rows = await self.repo.list_hil_approvals(
            workspace_id, status_filter=status_filter
        )
        items = [WorkspaceHILApprovalItem.model_validate(r) for r in rows]
        return WorkspaceHILListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Workspace HIL approvals retrieved.",
                count=len(items),
            ),
        )

    async def decide_hil_approval(
        self,
        *,
        workspace_id: UUID,
        approval_id: UUID,
        actor_user_id: UUID,
        payload: DecideWorkspaceHILRequest,
        schedule_resume: bool = True,
    ) -> WorkspaceHILDetailResponse:
        member = await self.require_membership(
            workspace_id=workspace_id,
            user_id=actor_user_id,
        )
        approval = await self.repo.get_hil_approval(workspace_id, approval_id)
        if approval is None:
            raise NotFoundException(
                message="Workspace HIL approval not found.",
                error_code="WORKSPACE_HIL_NOT_FOUND",
            )

        # Strict governance: ONLY assigned user OR member with `approve_hil` (Owner, Admin, or custom role)
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if (
            approval.assigned_to_user_id != actor_user_id
            and WorkspacePermission.APPROVE_HIL.value not in perms
        ):
            raise ForbiddenException(
                message="Only the assigned user, a workspace admin/owner, or a role with approve_hil permission can decide this action.",
                error_code="WORKSPACE_HIL_FORBIDDEN",
            )

        if approval.status != WorkspaceHILStatus.PENDING:
            raise BadRequestException(
                message=f"HIL approval is already '{approval.status.value}'.",
                error_code="WORKSPACE_HIL_ALREADY_DECIDED",
            )

        approval.status = (
            WorkspaceHILStatus.APPROVED
            if payload.approved
            else WorkspaceHILStatus.REJECTED
        )
        approval.decided_by_user_id = actor_user_id
        approval.user_feedback = payload.user_feedback
        approval.decided_at = datetime.now(timezone.utc)

        run = await self.repo.get_agent_run(approval.run_id)
        channel = await self.repo.get_channel(workspace_id, approval.channel_id)
        await self.db.commit()
        await self.db.refresh(approval)

        approval_item = WorkspaceHILApprovalItem.model_validate(approval)
        await self._realtime_hub.broadcast_json(
            approval.channel_id,
            {
                "type": "hil_decided",
                "workspaceId": str(workspace_id),
                "channelId": str(approval.channel_id),
                "threadId": str(approval.thread_id) if approval.thread_id else None,
                "payload": approval_item.model_dump(mode="json", by_alias=True),
            },
        )

        resumed_run_id: UUID | None = None
        if schedule_resume and run is not None and run.response_message_id is not None:
            stream_id = approval.thread_id or approval.channel_id
            resumed_run_id = run.id
            route_enum = (
                PipelineRoute(run.route)
                if run.route in {r.value for r in PipelineRoute}
                else PipelineRoute.AGENTIC
            )
            self._realtime_hub.enqueue_stream_job(
                stream_id,
                lambda: self._execute_ai_run(
                    workspace_id=workspace_id,
                    channel_id=approval.channel_id,
                    thread_id=approval.thread_id,
                    stream_id=stream_id,
                    run_id=run.id,
                    assistant_message_id=run.response_message_id,
                    triggered_by_user_id=run.triggered_by_user_id,
                    sender_name=None,
                    query_text=payload.user_feedback or "",
                    channel_instructions=(
                        channel.custom_instructions if channel is not None else None
                    ),
                    model_name=run.model_name,
                    resume_route=route_enum,
                    hil_decision=HILResumeDecision(
                        approved=payload.approved,
                        user_feedback=payload.user_feedback,
                    ),
                    checkpoint_state=run.checkpoint_state,
                ),
            )

        return WorkspaceHILDetailResponse(
            approval=approval_item,
            resumed_run_id=resumed_run_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="HIL decision recorded.",
                count=1,
            ),
        )


def get_workspace_service(
    db: AsyncSession = Depends(get_async_db),
) -> WorkspaceService:
    """FastAPI dependency provider for WorkspaceService."""
    return WorkspaceService(db=db)


__all__ = ["WorkspaceService", "get_workspace_service"]
