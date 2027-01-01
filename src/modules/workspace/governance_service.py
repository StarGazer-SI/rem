from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from database.db_session import get_async_db
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
)
from modules.workspace.model import (
    WorkspaceMember,
    WorkspacePermission,
    WorkspaceRole,
)
from modules.workspace.repository import WorkspaceRepository
from modules.workspace.schema import (
    AdminDefaultChannelOrderRequest,
    AssignMemberCustomRolesRequest,
    CreateChannelCategoryRequest,
    CreateCustomRoleRequest,
    CreateWorkspaceInviteRequest,
    OrgUserDirectoryItem,
    OrgUserDirectoryResponse,
    SetChannelRoleAccessRequest,
    UpdateChannelCategoryRequest,
    UpdateCustomRoleRequest,
    UpdateUserSidebarPreferenceRequest,
    WorkspaceChannelCategoryDetailResponse,
    WorkspaceChannelCategoryItem,
    WorkspaceChannelCategoryListResponse,
    WorkspaceCustomRoleDetailResponse,
    WorkspaceCustomRoleItem,
    WorkspaceCustomRoleListResponse,
    WorkspaceDetailResponse,
    WorkspaceInviteDetailResponse,
    WorkspaceInviteItem,
    WorkspaceInviteListResponse,
    WorkspaceItem,
    WorkspaceMemberItem,
    WorkspaceMemberListResponse,
    WorkspaceUserSidebarPreferenceItem,
    WorkspaceUserSidebarPreferenceResponse,
)
from utils.schema_response import SchemaResponseDetails


class WorkspaceGovernanceService:
    """Custom roles, granular permissions, invite links, org directory, categories, and per-user sidebar order."""

    def __init__(self, db: AsyncSession = Depends(get_async_db)) -> None:
        self.db = db
        self.repo = WorkspaceRepository(db)

    async def require_permission(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        permission: WorkspacePermission | None = None,
    ) -> tuple[WorkspaceMember, set[str]]:
        member = await self.repo.get_membership(workspace_id, user_id)
        if member is None:
            raise ForbiddenException(
                message="You are not a member of this workspace.",
                error_code="WORKSPACE_ACCESS_DENIED",
            )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        if permission is not None and permission.value not in perms:
            raise ForbiddenException(
                message=f"Missing required workspace permission: '{permission.value}'.",
                error_code="WORKSPACE_PERMISSION_DENIED",
            )
        return member, perms

    # ------------------------------------------------------------------
    # Custom Roles CRUD & Member Role Assignment
    # ------------------------------------------------------------------

    async def list_custom_roles(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceCustomRoleListResponse:
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        rows = await self.repo.list_custom_roles(workspace_id)
        items = [WorkspaceCustomRoleItem.model_validate(r) for r in rows]
        return WorkspaceCustomRoleListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Custom roles retrieved.", count=len(items)
            ),
        )

    async def create_custom_role(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateCustomRoleRequest,
    ) -> WorkspaceCustomRoleDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_ROLES,
        )
        role = await self.repo.create_custom_role(
            workspace_id=workspace_id,
            name=payload.name,
            color=payload.color,
            position=payload.position,
            is_mentionable=payload.is_mentionable,
            permissions=[p.value for p in payload.permissions],
        )
        await self.db.commit()
        await self.db.refresh(role)
        return WorkspaceCustomRoleDetailResponse(
            role=WorkspaceCustomRoleItem.model_validate(role),
            response_details=SchemaResponseDetails(
                status=True, description="Custom role created.", count=1
            ),
        )

    async def update_custom_role(
        self,
        *,
        workspace_id: UUID,
        role_id: UUID,
        user_id: UUID,
        payload: UpdateCustomRoleRequest,
    ) -> WorkspaceCustomRoleDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_ROLES,
        )
        role = await self.repo.get_custom_role(workspace_id, role_id)
        if role is None:
            raise NotFoundException(
                message="Custom role not found.", error_code="WORKSPACE_ROLE_NOT_FOUND"
            )
        if payload.name is not None and not role.is_default:
            role.name = payload.name.strip()[:64]
        if payload.color is not None:
            role.color = payload.color
        if payload.position is not None:
            role.position = payload.position
        if payload.is_mentionable is not None:
            role.is_mentionable = payload.is_mentionable
        if payload.permissions is not None:
            role.permissions = list(dict.fromkeys(p.value for p in payload.permissions))
        await self.db.commit()
        await self.db.refresh(role)
        return WorkspaceCustomRoleDetailResponse(
            role=WorkspaceCustomRoleItem.model_validate(role),
            response_details=SchemaResponseDetails(
                status=True, description="Custom role updated.", count=1
            ),
        )

    async def delete_custom_role(
        self, *, workspace_id: UUID, role_id: UUID, user_id: UUID
    ) -> WorkspaceCustomRoleListResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_ROLES,
        )
        deleted = await self.repo.delete_custom_role(workspace_id, role_id)
        if not deleted:
            raise BadRequestException(
                message="Custom role not found or cannot delete default @everyone role.",
                error_code="WORKSPACE_ROLE_DELETE_FORBIDDEN",
            )
        await self.db.commit()
        return await self.list_custom_roles(workspace_id=workspace_id, user_id=user_id)

    async def assign_member_custom_roles(
        self,
        *,
        workspace_id: UUID,
        target_user_id: UUID,
        actor_user_id: UUID,
        payload: AssignMemberCustomRolesRequest,
    ) -> WorkspaceMemberListResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=actor_user_id,
            permission=WorkspacePermission.MANAGE_ROLES,
        )
        target_member = await self.repo.get_membership(workspace_id, target_user_id)
        if target_member is None:
            raise NotFoundException(
                message="Workspace member not found.",
                error_code="WORKSPACE_MEMBER_NOT_FOUND",
            )
        await self.repo.set_member_custom_roles(
            workspace_id=workspace_id,
            member_id=target_member.id,
            role_ids=payload.role_ids,
        )
        await self.db.commit()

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
                status=True, description="Member custom roles updated.", count=len(items)
            ),
        )

    async def set_channel_role_access(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        user_id: UUID,
        payload: SetChannelRoleAccessRequest,
    ) -> list[UUID]:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_CHANNELS,
        )
        channel = await self.repo.get_channel(workspace_id, channel_id)
        if channel is None:
            raise NotFoundException(
                message="Workspace channel not found.",
                error_code="WORKSPACE_CHANNEL_NOT_FOUND",
            )
        valid_ids = await self.repo.set_channel_role_access(
            workspace_id=workspace_id,
            channel_id=channel.id,
            role_ids=payload.role_ids,
        )
        await self.db.commit()
        return valid_ids

    # ------------------------------------------------------------------
    # Shareable Invite Links & Org User Directory Search
    # ------------------------------------------------------------------

    async def search_org_directory(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        query: str,
        limit: int = 20,
    ) -> OrgUserDirectoryResponse:
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        rows = await self.repo.search_org_directory(
            workspace_id=workspace_id, query=query, limit=limit
        )
        items = [
            OrgUserDirectoryItem(
                user_id=u.id,
                username=u.username,
                display_name=(
                    ((p.nickname or p.first_name) or "").strip() or None
                    if p is not None
                    else None
                ),
                avatar_s3_key=p.avatar_s3_key if p is not None else None,
                avatar_url=(
                    f"/api/private/profile/{u.id}/avatar"
                    if p is not None and p.avatar_s3_key
                    else None
                ),
                is_workspace_member=is_member,
            )
            for u, p, is_member in rows
        ]
        return OrgUserDirectoryResponse(
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Directory search completed.", count=len(items)
            ),
        )

    async def create_invite(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateWorkspaceInviteRequest,
    ) -> WorkspaceInviteDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_INVITES,
        )
        expires_at = (
            datetime.now(timezone.utc) + timedelta(hours=payload.expires_in_hours)
            if payload.expires_in_hours is not None
            else None
        )
        inv = await self.repo.create_invite(
            workspace_id=workspace_id,
            created_by_user_id=user_id,
            default_role_id=payload.default_role_id,
            max_uses=payload.max_uses,
            expires_at=expires_at,
        )
        await self.db.commit()
        await self.db.refresh(inv)
        return WorkspaceInviteDetailResponse(
            invite=WorkspaceInviteItem.model_validate(inv),
            response_details=SchemaResponseDetails(
                status=True, description="Workspace invite created.", count=1
            ),
        )

    async def list_invites(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceInviteListResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_INVITES,
        )
        rows = await self.repo.list_invites(workspace_id)
        items = [WorkspaceInviteItem.model_validate(r) for r in rows]
        return WorkspaceInviteListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Workspace invites retrieved.", count=len(items)
            ),
        )

    async def revoke_invite(
        self, *, workspace_id: UUID, invite_id: UUID, user_id: UUID
    ) -> WorkspaceInviteDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_INVITES,
        )
        inv = await self.repo.get_invite(workspace_id, invite_id)
        if inv is None:
            raise NotFoundException(
                message="Invite not found.", error_code="WORKSPACE_INVITE_NOT_FOUND"
            )
        inv.is_revoked = True
        await self.db.commit()
        await self.db.refresh(inv)
        return WorkspaceInviteDetailResponse(
            invite=WorkspaceInviteItem.model_validate(inv),
            response_details=SchemaResponseDetails(
                status=True, description="Workspace invite revoked.", count=1
            ),
        )

    async def redeem_invite(
        self, *, code: str, user_id: UUID
    ) -> WorkspaceDetailResponse:
        inv = await self.repo.get_invite_by_code(code.strip())
        if inv is None or inv.is_revoked:
            raise NotFoundException(
                message="Invite link is invalid or revoked.",
                error_code="WORKSPACE_INVITE_INVALID",
            )
        now_utc = datetime.now(timezone.utc)
        if inv.expires_at is not None and inv.expires_at < now_utc:
            raise BadRequestException(
                message="Invite link has expired.",
                error_code="WORKSPACE_INVITE_EXPIRED",
            )
        if inv.max_uses is not None and inv.uses_count >= inv.max_uses:
            raise BadRequestException(
                message="Invite link has reached its maximum number of uses.",
                error_code="WORKSPACE_INVITE_EXHAUSTED",
            )

        existing = await self.repo.get_membership(inv.workspace_id, user_id)
        if existing is None:
            member = await self.repo.upsert_member(
                workspace_id=inv.workspace_id,
                user_id=user_id,
                role=WorkspaceRole.MEMBER,
            )
            if inv.default_role_id is not None:
                await self.repo.set_member_custom_roles(
                    workspace_id=inv.workspace_id,
                    member_id=member.id,
                    role_ids=[inv.default_role_id],
                )
            inv.uses_count += 1
            await self.db.commit()
        else:
            member = existing

        ws = await self.repo.get_workspace_by_id(inv.workspace_id)
        if ws is None:
            raise NotFoundException(
                message="Workspace not found.", error_code="WORKSPACE_NOT_FOUND"
            )
        perms, _ = await self.repo.resolve_effective_permissions(
            workspace_id=ws.id, member=member
        )
        item = WorkspaceItem.model_validate(ws).model_copy(
            update={"my_role": member.role, "my_permissions": sorted(perms)}
        )
        return WorkspaceDetailResponse(
            workspace=item,
            response_details=SchemaResponseDetails(
                status=True, description="Joined workspace via invite.", count=1
            ),
        )

    # ------------------------------------------------------------------
    # Channel Categories, Admin Default Order & Per-User Sidebar Ordering
    # ------------------------------------------------------------------

    async def list_categories(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceChannelCategoryListResponse:
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        rows = await self.repo.list_categories(workspace_id)
        items = [WorkspaceChannelCategoryItem.model_validate(c) for c in rows]
        return WorkspaceChannelCategoryListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True, description="Categories retrieved.", count=len(items)
            ),
        )

    async def create_category(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateChannelCategoryRequest,
    ) -> WorkspaceChannelCategoryDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_CHANNELS,
        )
        cat = await self.repo.create_category(
            workspace_id=workspace_id,
            name=payload.name,
            sort_order=payload.sort_order,
            is_collapsed_default=payload.is_collapsed_default,
        )
        await self.db.commit()
        await self.db.refresh(cat)
        return WorkspaceChannelCategoryDetailResponse(
            category=WorkspaceChannelCategoryItem.model_validate(cat),
            response_details=SchemaResponseDetails(
                status=True, description="Category created.", count=1
            ),
        )

    async def update_category(
        self,
        *,
        workspace_id: UUID,
        category_id: UUID,
        user_id: UUID,
        payload: UpdateChannelCategoryRequest,
    ) -> WorkspaceChannelCategoryDetailResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_CHANNELS,
        )
        cat = await self.repo.get_category(workspace_id, category_id)
        if cat is None:
            raise NotFoundException(
                message="Channel category not found.",
                error_code="WORKSPACE_CATEGORY_NOT_FOUND",
            )
        if payload.name is not None:
            cat.name = payload.name.strip()[:80]
        if payload.sort_order is not None:
            cat.sort_order = payload.sort_order
        if payload.is_collapsed_default is not None:
            cat.is_collapsed_default = payload.is_collapsed_default
        await self.db.commit()
        await self.db.refresh(cat)
        return WorkspaceChannelCategoryDetailResponse(
            category=WorkspaceChannelCategoryItem.model_validate(cat),
            response_details=SchemaResponseDetails(
                status=True, description="Category updated.", count=1
            ),
        )

    async def delete_category(
        self, *, workspace_id: UUID, category_id: UUID, user_id: UUID
    ) -> WorkspaceChannelCategoryListResponse:
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_CHANNELS,
        )
        deleted = await self.repo.delete_category(workspace_id, category_id)
        if not deleted:
            raise NotFoundException(
                message="Channel category not found.",
                error_code="WORKSPACE_CATEGORY_NOT_FOUND",
            )
        await self.db.commit()
        return await self.list_categories(workspace_id=workspace_id, user_id=user_id)

    async def set_admin_default_order(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: AdminDefaultChannelOrderRequest,
    ) -> WorkspaceChannelCategoryListResponse:
        """Admin-defined workspace default ordering for new members & 'Reset to Default'."""
        await self.require_permission(
            workspace_id=workspace_id,
            user_id=user_id,
            permission=WorkspacePermission.MANAGE_CHANNELS,
        )
        for idx, cat_id in enumerate(payload.category_order):
            cat = await self.repo.get_category(workspace_id, cat_id)
            if cat is not None:
                cat.sort_order = idx
        for raw_cat_key, ch_ids in payload.channel_orders.items():
            target_cat_id: UUID | None = None
            if raw_cat_key not in ("", "uncategorized", "none", "null"):
                try:
                    target_cat_id = UUID(raw_cat_key)
                except ValueError:
                    target_cat_id = None
            for idx, ch_id in enumerate(ch_ids):
                ch = await self.repo.get_channel(workspace_id, ch_id)
                if ch is not None:
                    ch.category_id = target_cat_id
                    ch.sort_order = idx
        await self.db.commit()
        return await self.list_categories(workspace_id=workspace_id, user_id=user_id)

    async def get_user_sidebar_preference(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceUserSidebarPreferenceResponse:
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        pref = await self.repo.get_user_sidebar_preference(workspace_id, user_id)
        if pref is None:
            item = WorkspaceUserSidebarPreferenceItem(
                workspace_id=workspace_id,
                user_id=user_id,
                has_custom_override=False,
            )
        else:
            item = WorkspaceUserSidebarPreferenceItem(
                workspace_id=workspace_id,
                user_id=user_id,
                category_order=list(pref.category_order or []),
                channel_orders=dict(pref.channel_orders or {}),
                dm_order=list(pref.dm_order or []),
                collapsed_category_ids=list(pref.collapsed_category_ids or []),
                has_custom_override=True,
            )
        return WorkspaceUserSidebarPreferenceResponse(
            preference=item,
            response_details=SchemaResponseDetails(
                status=True, description="Sidebar preference loaded.", count=1
            ),
        )

    async def update_user_sidebar_preference(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: UpdateUserSidebarPreferenceRequest,
    ) -> WorkspaceUserSidebarPreferenceResponse:
        """Save drag-and-drop sidebar ordering strictly for the current user account."""
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        pref = await self.repo.upsert_user_sidebar_preference(
            workspace_id=workspace_id,
            user_id=user_id,
            category_order=payload.category_order,
            channel_orders=payload.channel_orders,
            dm_order=payload.dm_order,
            collapsed_category_ids=payload.collapsed_category_ids,
        )
        await self.db.commit()
        item = WorkspaceUserSidebarPreferenceItem(
            workspace_id=workspace_id,
            user_id=user_id,
            category_order=list(pref.category_order or []),
            channel_orders=dict(pref.channel_orders or {}),
            dm_order=list(pref.dm_order or []),
            collapsed_category_ids=list(pref.collapsed_category_ids or []),
            has_custom_override=True,
        )
        return WorkspaceUserSidebarPreferenceResponse(
            preference=item,
            response_details=SchemaResponseDetails(
                status=True, description="Personal sidebar layout saved.", count=1
            ),
        )

    async def reset_user_sidebar_preference(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceUserSidebarPreferenceResponse:
        """Reset current user's drag-and-drop sidebar layout back to workspace admin default."""
        await self.require_permission(workspace_id=workspace_id, user_id=user_id)
        await self.repo.delete_user_sidebar_preference(workspace_id, user_id)
        await self.db.commit()
        return WorkspaceUserSidebarPreferenceResponse(
            preference=WorkspaceUserSidebarPreferenceItem(
                workspace_id=workspace_id,
                user_id=user_id,
                has_custom_override=False,
            ),
            response_details=SchemaResponseDetails(
                status=True, description="Sidebar layout reset to workspace default.", count=1
            ),
        )


def get_workspace_governance_service(
    db: AsyncSession = Depends(get_async_db),
) -> WorkspaceGovernanceService:
    return WorkspaceGovernanceService(db=db)


__all__ = ["WorkspaceGovernanceService", "get_workspace_governance_service"]
