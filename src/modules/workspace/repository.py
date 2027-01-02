from datetime import datetime, timezone
import re
import secrets
from typing import Any, Sequence
from uuid import UUID

from sqlalchemy import and_, delete, desc, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from core.settings import settings
from modules.rag.ingestion_pipeline.model import Document, IngestedDocument, IngestionStatus
from modules.system.authentication.auth_model import User, UserStatus
from modules.system.profile.user_profile_model import UserProfile
from modules.workspace.model import (
    ALL_WORKSPACE_PERMISSIONS,
    ChannelAIMode,
    ChannelType,
    ChannelVisibility,
    Workspace,
    WorkspaceAgentRun,
    WorkspaceChannel,
    WorkspaceChannelCategory,
    WorkspaceChannelMember,
    WorkspaceChannelReadState,
    WorkspaceChannelRoleAccess,
    WorkspaceCustomRole,
    WorkspaceHILApproval,
    WorkspaceHILStatus,
    WorkspaceInvite,
    WorkspaceMCPConnection,
    WorkspaceMember,
    WorkspaceMemberRole,
    WorkspaceMessage,
    WorkspaceMessageAttachment,
    WorkspaceMessageReaction,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspacePinnedMessage,
    WorkspaceRole,
    WorkspaceRunStatus,
    WorkspaceThread,
    WorkspaceUserSidebarPreference,
)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9-]+")
_DUPLICATE_EXISTING_DOC_RE = re.compile(
    r"Duplicate\s*\([^)]*\)\s*of\s+([0-9a-fA-F-]{36})"
)


def slugify_workspace_name(name: str) -> str:
    base = _SLUG_CLEAN_RE.sub("-", name.strip().lower()).strip("-")
    return (base or "workspace")[:96]


def build_dm_key(user_ids: Sequence[UUID]) -> str:
    sorted_ids = sorted(str(uid) for uid in set(user_ids))
    return "dm:" + ":".join(sorted_ids)


class WorkspaceRepository:
    """Async SQLAlchemy 2.0 flush-only repository for Workspace domain, roles, channels, social features, DMs, and HIL."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Safe Non-PII Speaker Display Names & Org User Directory Search
    # ------------------------------------------------------------------

    async def resolve_display_names(self, user_ids: Sequence[UUID]) -> dict[UUID, str]:
        """Resolve non-PII preferred display names (`nickname` or `first_name`) for speaker attribution."""
        uniq = list(dict.fromkeys(uid for uid in user_ids if uid is not None))
        if not uniq:
            return {}
        stmt = select(UserProfile).where(UserProfile.user_id.in_(uniq))
        profiles = list((await self.db.execute(stmt)).scalars().all())
        out: dict[UUID, str] = {}
        for p in profiles:
            name = (p.nickname or p.first_name or "").strip()
            if name:
                out[p.user_id] = name
        return out

    async def resolve_avatar_urls(self, user_ids: Sequence[UUID]) -> dict[UUID, str]:
        """Resolve authenticated API avatar URLs for users who have uploaded a profile photo."""
        uniq = list(dict.fromkeys(uid for uid in user_ids if uid is not None))
        if not uniq or not hasattr(self.db, "execute"):
            return {}
        stmt = select(UserProfile.user_id).where(
            UserProfile.user_id.in_(uniq),
            UserProfile.avatar_s3_key.is_not(None),
        )
        uids = (await self.db.execute(stmt)).scalars().all()
        return {uid: f"/api/private/profile/{uid}/avatar" for uid in uids}

    async def search_org_directory(
        self,
        *,
        workspace_id: UUID,
        query: str,
        limit: int = 20,
    ) -> list[tuple[User, UserProfile | None, bool]]:
        """Search organization users by username or non-PII display name to invite into a workspace."""
        pattern = f"%{query.strip()}%" if query.strip() else "%"
        stmt = (
            select(User, UserProfile)
            .outerjoin(UserProfile, UserProfile.user_id == User.id)
            .where(
                User.status == UserStatus.ACTIVE,
                or_(
                    User.username.ilike(pattern),
                    UserProfile.nickname.ilike(pattern),
                    UserProfile.first_name.ilike(pattern),
                ),
            )
            .order_by(User.username.asc())
            .limit(max(1, min(limit, 50)))
        )
        rows = (await self.db.execute(stmt)).all()
        if not rows:
            return []
        existing_members = set(
            (
                await self.db.execute(
                    select(WorkspaceMember.user_id).where(
                        WorkspaceMember.workspace_id == workspace_id
                    )
                )
            )
            .scalars()
            .all()
        )
        return [(u, p, u.id in existing_members) for u, p in rows]

    # ------------------------------------------------------------------
    # Workspaces, Members & Custom Role Permissions
    # ------------------------------------------------------------------

    async def create_workspace(
        self,
        *,
        name: str,
        slug: str | None,
        description: str | None,
        default_model: str | None,
        created_by_user_id: UUID,
    ) -> tuple[Workspace, WorkspaceMember]:
        raw_slug = slugify_workspace_name(slug or name)
        existing = (
            await self.db.execute(
                select(Workspace.id).where(Workspace.slug == raw_slug).limit(1)
            )
        ).scalar_one_or_none()
        final_slug = (
            f"{raw_slug[:88]}-{generate_uuid().hex[:6]}"
            if existing is not None
            else raw_slug
        )

        ws = Workspace(
            id=generate_uuid(),
            name=name.strip(),
            slug=final_slug,
            description=description,
            default_model=default_model,
            created_by_user_id=created_by_user_id,
            is_archived=False,
        )
        self.db.add(ws)
        await self.db.flush()

        owner_member = WorkspaceMember(
            id=generate_uuid(),
            workspace_id=ws.id,
            user_id=created_by_user_id,
            role=WorkspaceRole.OWNER,
        )
        self.db.add(owner_member)

        # Provision default @everyone custom role for Discord-style role baseline
        everyone_role = WorkspaceCustomRole(
            id=generate_uuid(),
            workspace_id=ws.id,
            name="everyone",
            color="#94a3b8",
            position=0,
            is_default=True,
            is_mentionable=True,
            permissions=[],
        )
        self.db.add(everyone_role)
        await self.db.flush()
        return ws, owner_member

    async def get_workspace_by_id(self, workspace_id: UUID) -> Workspace | None:
        stmt = select(Workspace).where(Workspace.id == workspace_id).limit(1)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_workspaces_for_user(
        self,
        user_id: UUID,
        *,
        include_archived: bool = False,
    ) -> list[tuple[Workspace, WorkspaceRole]]:
        stmt = (
            select(Workspace, WorkspaceMember.role)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user_id)
            .order_by(desc(Workspace.updated_at))
        )
        if not include_archived:
            stmt = stmt.where(Workspace.is_archived.is_(False))
        rows = (await self.db.execute(stmt)).all()
        return [(ws, role) for ws, role in rows]

    async def get_membership(
        self,
        workspace_id: UUID,
        user_id: UUID,
    ) -> WorkspaceMember | None:
        stmt = (
            select(WorkspaceMember)
            .where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_members(self, workspace_id: UUID) -> list[WorkspaceMember]:
        stmt = (
            select(WorkspaceMember)
            .where(WorkspaceMember.workspace_id == workspace_id)
            .order_by(WorkspaceMember.joined_at.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def upsert_member(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        role: WorkspaceRole,
    ) -> WorkspaceMember:
        existing = await self.get_membership(workspace_id, user_id)
        if existing is not None:
            existing.role = role
            await self.db.flush()
            return existing
        member = WorkspaceMember(
            id=generate_uuid(),
            workspace_id=workspace_id,
            user_id=user_id,
            role=role,
        )
        self.db.add(member)
        await self.db.flush()
        return member

    async def remove_member(self, workspace_id: UUID, user_id: UUID) -> bool:
        member = await self.get_membership(workspace_id, user_id)
        if member is None:
            return False
        await self.db.delete(member)
        await self.db.flush()
        return True

    # ------------------------------------------------------------------
    # Discord-Style Custom Roles & Effective Permission Resolution
    # ------------------------------------------------------------------

    async def create_custom_role(
        self,
        *,
        workspace_id: UUID,
        name: str,
        color: str,
        position: int,
        is_mentionable: bool,
        permissions: Sequence[str],
    ) -> WorkspaceCustomRole:
        role = WorkspaceCustomRole(
            id=generate_uuid(),
            workspace_id=workspace_id,
            name=name.strip(),
            color=color,
            position=position,
            is_default=False,
            is_mentionable=is_mentionable,
            permissions=list(dict.fromkeys(permissions)),
        )
        self.db.add(role)
        await self.db.flush()
        return role

    async def get_custom_role(
        self,
        workspace_id: UUID,
        role_id: UUID,
    ) -> WorkspaceCustomRole | None:
        stmt = (
            select(WorkspaceCustomRole)
            .where(
                WorkspaceCustomRole.id == role_id,
                WorkspaceCustomRole.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_custom_roles(self, workspace_id: UUID) -> list[WorkspaceCustomRole]:
        stmt = (
            select(WorkspaceCustomRole)
            .where(WorkspaceCustomRole.workspace_id == workspace_id)
            .order_by(desc(WorkspaceCustomRole.position), WorkspaceCustomRole.name.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_custom_role(self, workspace_id: UUID, role_id: UUID) -> bool:
        role = await self.get_custom_role(workspace_id, role_id)
        if role is None or role.is_default:
            return False
        await self.db.delete(role)
        await self.db.flush()
        return True

    async def set_member_custom_roles(
        self,
        *,
        workspace_id: UUID,
        member_id: UUID,
        role_ids: Sequence[UUID],
    ) -> list[WorkspaceCustomRole]:
        await self.db.execute(
            delete(WorkspaceMemberRole).where(
                WorkspaceMemberRole.workspace_id == workspace_id,
                WorkspaceMemberRole.member_id == member_id,
            )
        )
        uniq_ids = list(dict.fromkeys(role_ids))
        valid_roles: list[WorkspaceCustomRole] = []
        if uniq_ids:
            valid_roles = list(
                (
                    await self.db.execute(
                        select(WorkspaceCustomRole).where(
                            WorkspaceCustomRole.workspace_id == workspace_id,
                            WorkspaceCustomRole.id.in_(uniq_ids),
                        )
                    )
                )
                .scalars()
                .all()
            )
            for r in valid_roles:
                self.db.add(
                    WorkspaceMemberRole(
                        id=generate_uuid(),
                        workspace_id=workspace_id,
                        member_id=member_id,
                        role_id=r.id,
                    )
                )
        await self.db.flush()
        return valid_roles

    async def get_member_custom_roles_map(
        self,
        workspace_id: UUID,
        member_ids: Sequence[UUID],
    ) -> dict[UUID, list[WorkspaceCustomRole]]:
        if not member_ids:
            return {}
        stmt = (
            select(WorkspaceMemberRole.member_id, WorkspaceCustomRole)
            .join(WorkspaceCustomRole, WorkspaceCustomRole.id == WorkspaceMemberRole.role_id)
            .where(
                WorkspaceMemberRole.workspace_id == workspace_id,
                WorkspaceMemberRole.member_id.in_(list(member_ids)),
            )
            .order_by(desc(WorkspaceCustomRole.position))
        )
        result: dict[UUID, list[WorkspaceCustomRole]] = {mid: [] for mid in member_ids}
        for mid, role in (await self.db.execute(stmt)).all():
            result.setdefault(mid, []).append(role)
        return result

    async def resolve_effective_permissions(
        self,
        *,
        workspace_id: UUID,
        member: WorkspaceMember,
    ) -> tuple[set[str], list[UUID]]:
        """Return `(effective_permission_codes, assigned_custom_role_ids)` for `member`."""
        roles_map = await self.get_member_custom_roles_map(workspace_id, [member.id])
        assigned_roles = roles_map.get(member.id, [])
        role_ids = [r.id for r in assigned_roles]

        if member.role in (WorkspaceRole.OWNER, WorkspaceRole.ADMIN):
            return set(ALL_WORKSPACE_PERMISSIONS), role_ids

        # Include default (@everyone) role permissions + assigned custom roles
        default_roles = list(
            (
                await self.db.execute(
                    select(WorkspaceCustomRole).where(
                        WorkspaceCustomRole.workspace_id == workspace_id,
                        WorkspaceCustomRole.is_default.is_(True),
                    )
                )
            )
            .scalars()
            .all()
        )
        perms: set[str] = set()
        for r in (*default_roles, *assigned_roles):
            for p in r.permissions or []:
                perms.add(str(p))
        return perms, role_ids

    # ------------------------------------------------------------------
    # Shareable Invite Links
    # ------------------------------------------------------------------

    async def create_invite(
        self,
        *,
        workspace_id: UUID,
        created_by_user_id: UUID,
        default_role_id: UUID | None = None,
        max_uses: int | None = None,
        expires_at: datetime | None = None,
    ) -> WorkspaceInvite:
        code = secrets.token_urlsafe(9).replace("-", "").replace("_", "")[:12]
        inv = WorkspaceInvite(
            id=generate_uuid(),
            workspace_id=workspace_id,
            code=code,
            created_by_user_id=created_by_user_id,
            default_role_id=default_role_id,
            max_uses=max_uses,
            uses_count=0,
            expires_at=expires_at,
            is_revoked=False,
        )
        self.db.add(inv)
        await self.db.flush()
        return inv

    async def get_invite_by_code(self, code: str) -> WorkspaceInvite | None:
        stmt = select(WorkspaceInvite).where(WorkspaceInvite.code == code).limit(1)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_invite(
        self, workspace_id: UUID, invite_id: UUID
    ) -> WorkspaceInvite | None:
        stmt = (
            select(WorkspaceInvite)
            .where(
                WorkspaceInvite.id == invite_id,
                WorkspaceInvite.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_invites(self, workspace_id: UUID) -> list[WorkspaceInvite]:
        stmt = (
            select(WorkspaceInvite)
            .where(WorkspaceInvite.workspace_id == workspace_id)
            .order_by(desc(WorkspaceInvite.created_at))
        )
        return list((await self.db.execute(stmt)).scalars().all())

    # ------------------------------------------------------------------
    # Categories & Per-User Sidebar Preferences
    # ------------------------------------------------------------------

    async def create_category(
        self,
        *,
        workspace_id: UUID,
        name: str,
        sort_order: int = 0,
        is_collapsed_default: bool = False,
    ) -> WorkspaceChannelCategory:
        cat = WorkspaceChannelCategory(
            id=generate_uuid(),
            workspace_id=workspace_id,
            name=name.strip(),
            sort_order=sort_order,
            is_collapsed_default=is_collapsed_default,
        )
        self.db.add(cat)
        await self.db.flush()
        return cat

    async def get_category(
        self, workspace_id: UUID, category_id: UUID
    ) -> WorkspaceChannelCategory | None:
        stmt = (
            select(WorkspaceChannelCategory)
            .where(
                WorkspaceChannelCategory.id == category_id,
                WorkspaceChannelCategory.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_categories(self, workspace_id: UUID) -> list[WorkspaceChannelCategory]:
        stmt = (
            select(WorkspaceChannelCategory)
            .where(WorkspaceChannelCategory.workspace_id == workspace_id)
            .order_by(WorkspaceChannelCategory.sort_order.asc(), WorkspaceChannelCategory.name.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_category(self, workspace_id: UUID, category_id: UUID) -> bool:
        cat = await self.get_category(workspace_id, category_id)
        if cat is None:
            return False
        await self.db.delete(cat)
        await self.db.flush()
        return True

    async def get_user_sidebar_preference(
        self, workspace_id: UUID, user_id: UUID
    ) -> WorkspaceUserSidebarPreference | None:
        stmt = (
            select(WorkspaceUserSidebarPreference)
            .where(
                WorkspaceUserSidebarPreference.workspace_id == workspace_id,
                WorkspaceUserSidebarPreference.user_id == user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def upsert_user_sidebar_preference(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        category_order: list[str],
        channel_orders: dict[str, list[str]],
        dm_order: list[str],
        collapsed_category_ids: list[str],
    ) -> WorkspaceUserSidebarPreference:
        pref = await self.get_user_sidebar_preference(workspace_id, user_id)
        if pref is None:
            pref = WorkspaceUserSidebarPreference(
                id=generate_uuid(),
                workspace_id=workspace_id,
                user_id=user_id,
                category_order=list(category_order),
                channel_orders=dict(channel_orders),
                dm_order=list(dm_order),
                collapsed_category_ids=list(collapsed_category_ids),
            )
            self.db.add(pref)
        else:
            pref.category_order = list(category_order)
            pref.channel_orders = dict(channel_orders)
            pref.dm_order = list(dm_order)
            pref.collapsed_category_ids = list(collapsed_category_ids)
        await self.db.flush()
        return pref

    async def delete_user_sidebar_preference(
        self, workspace_id: UUID, user_id: UUID
    ) -> bool:
        pref = await self.get_user_sidebar_preference(workspace_id, user_id)
        if pref is None:
            return False
        await self.db.delete(pref)
        await self.db.flush()
        return True

    # ------------------------------------------------------------------
    # Channels, DMs, Private Channel Member & Role Access
    # ------------------------------------------------------------------

    async def create_channel(
        self,
        *,
        workspace_id: UUID,
        name: str,
        description: str | None,
        custom_instructions: str | None,
        visibility: ChannelVisibility,
        ai_mode: ChannelAIMode,
        created_by_user_id: UUID,
        category_id: UUID | None = None,
        channel_type: ChannelType = ChannelType.TEXT,
        sort_order: int = 0,
        dm_key: str | None = None,
        available_tags: Sequence[dict[str, Any]] = (),
        member_user_ids: Sequence[UUID] = (),
        allowed_role_ids: Sequence[UUID] = (),
    ) -> WorkspaceChannel:
        channel = WorkspaceChannel(
            id=generate_uuid(),
            workspace_id=workspace_id,
            category_id=category_id,
            name=name,
            description=description,
            custom_instructions=custom_instructions,
            channel_type=channel_type,
            visibility=visibility,
            ai_mode=ai_mode,
            sort_order=sort_order,
            dm_key=dm_key,
            available_tags=list(available_tags),
            created_by_user_id=created_by_user_id,
            turn_counter=0,
            is_archived=False,
        )
        self.db.add(channel)
        await self.db.flush()

        if visibility == ChannelVisibility.PRIVATE or channel_type == ChannelType.DM:
            uids = list(dict.fromkeys([created_by_user_id, *member_user_ids]))
            for uid in uids:
                self.db.add(
                    WorkspaceChannelMember(
                        id=generate_uuid(),
                        channel_id=channel.id,
                        user_id=uid,
                        added_by_user_id=created_by_user_id,
                    )
                )
            if allowed_role_ids and channel_type != ChannelType.DM:
                for rid in dict.fromkeys(allowed_role_ids):
                    self.db.add(
                        WorkspaceChannelRoleAccess(
                            id=generate_uuid(),
                            channel_id=channel.id,
                            role_id=rid,
                        )
                    )
            await self.db.flush()
        return channel

    async def get_channel(
        self,
        workspace_id: UUID,
        channel_id: UUID,
    ) -> WorkspaceChannel | None:
        stmt = (
            select(WorkspaceChannel)
            .where(
                WorkspaceChannel.id == channel_id,
                WorkspaceChannel.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_dm_channel_by_key(
        self,
        workspace_id: UUID,
        dm_key: str,
    ) -> WorkspaceChannel | None:
        stmt = (
            select(WorkspaceChannel)
            .where(
                WorkspaceChannel.workspace_id == workspace_id,
                WorkspaceChannel.channel_type == ChannelType.DM,
                WorkspaceChannel.dm_key == dm_key,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def is_channel_member(self, channel_id: UUID, user_id: UUID) -> bool:
        stmt = (
            select(WorkspaceChannelMember.id)
            .where(
                WorkspaceChannelMember.channel_id == channel_id,
                WorkspaceChannelMember.user_id == user_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none() is not None

    async def get_channel_member_ids_map(
        self, channel_ids: Sequence[UUID]
    ) -> dict[UUID, list[UUID]]:
        if not channel_ids:
            return {}
        stmt = select(
            WorkspaceChannelMember.channel_id, WorkspaceChannelMember.user_id
        ).where(WorkspaceChannelMember.channel_id.in_(list(channel_ids)))
        out: dict[UUID, list[UUID]] = {cid: [] for cid in channel_ids}
        for cid, uid in (await self.db.execute(stmt)).all():
            out.setdefault(cid, []).append(uid)
        return out

    async def get_channel_role_access_map(
        self, channel_ids: Sequence[UUID]
    ) -> dict[UUID, list[UUID]]:
        if not channel_ids:
            return {}
        stmt = select(
            WorkspaceChannelRoleAccess.channel_id, WorkspaceChannelRoleAccess.role_id
        ).where(WorkspaceChannelRoleAccess.channel_id.in_(list(channel_ids)))
        out: dict[UUID, list[UUID]] = {cid: [] for cid in channel_ids}
        for cid, rid in (await self.db.execute(stmt)).all():
            out.setdefault(cid, []).append(rid)
        return out

    async def has_channel_role_access(
        self, channel_id: UUID, user_role_ids: Sequence[UUID]
    ) -> bool:
        if not user_role_ids:
            return False
        stmt = (
            select(WorkspaceChannelRoleAccess.id)
            .where(
                WorkspaceChannelRoleAccess.channel_id == channel_id,
                WorkspaceChannelRoleAccess.role_id.in_(list(user_role_ids)),
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none() is not None

    async def set_channel_role_access(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        role_ids: Sequence[UUID],
    ) -> list[UUID]:
        await self.db.execute(
            delete(WorkspaceChannelRoleAccess).where(
                WorkspaceChannelRoleAccess.channel_id == channel_id
            )
        )
        uniq = list(dict.fromkeys(role_ids))
        valid_ids: list[UUID] = []
        if uniq:
            valid_ids = list(
                (
                    await self.db.execute(
                        select(WorkspaceCustomRole.id).where(
                            WorkspaceCustomRole.workspace_id == workspace_id,
                            WorkspaceCustomRole.id.in_(uniq),
                        )
                    )
                )
                .scalars()
                .all()
            )
            for rid in valid_ids:
                self.db.add(
                    WorkspaceChannelRoleAccess(
                        id=generate_uuid(),
                        channel_id=channel_id,
                        role_id=rid,
                    )
                )
        await self.db.flush()
        return valid_ids

    async def add_channel_member(
        self,
        *,
        channel_id: UUID,
        user_id: UUID,
        added_by_user_id: UUID,
    ) -> WorkspaceChannelMember:
        existing = (
            await self.db.execute(
                select(WorkspaceChannelMember)
                .where(
                    WorkspaceChannelMember.channel_id == channel_id,
                    WorkspaceChannelMember.user_id == user_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing
        row = WorkspaceChannelMember(
            id=generate_uuid(),
            channel_id=channel_id,
            user_id=user_id,
            added_by_user_id=added_by_user_id,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def list_visible_channels(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        is_admin_or_owner: bool,
        user_role_ids: Sequence[UUID] = (),
        include_archived: bool = False,
    ) -> list[WorkspaceChannel]:
        stmt = select(WorkspaceChannel).where(
            WorkspaceChannel.workspace_id == workspace_id
        )
        if not include_archived:
            stmt = stmt.where(WorkspaceChannel.is_archived.is_(False))

        member_channel_ids = select(WorkspaceChannelMember.channel_id).where(
            WorkspaceChannelMember.user_id == user_id
        )

        # DMs are ALWAYS restricted to explicit participants (even for Admins)
        dm_clause = and_(
            WorkspaceChannel.channel_type == ChannelType.DM,
            WorkspaceChannel.id.in_(member_channel_ids),
        )
        if is_admin_or_owner:
            non_dm_clause = WorkspaceChannel.channel_type != ChannelType.DM
        else:
            access_or = [
                WorkspaceChannel.visibility == ChannelVisibility.PUBLIC,
                WorkspaceChannel.id.in_(member_channel_ids),
            ]
            if user_role_ids:
                role_channel_ids = select(WorkspaceChannelRoleAccess.channel_id).where(
                    WorkspaceChannelRoleAccess.role_id.in_(list(user_role_ids))
                )
                access_or.append(WorkspaceChannel.id.in_(role_channel_ids))
            non_dm_clause = and_(
                WorkspaceChannel.channel_type != ChannelType.DM,
                or_(*access_or),
            )

        stmt = stmt.where(or_(dm_clause, non_dm_clause)).order_by(
            WorkspaceChannel.sort_order.asc(), WorkspaceChannel.name.asc()
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def can_user_access_workspace_doc(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID | None,
        user_id: UUID,
    ) -> bool:
        """Authorization helper used by CoWorkspaceRepository for workspace-scoped docs."""
        member = await self.get_membership(workspace_id, user_id)
        if member is None:
            return False
        if channel_id is None:
            return True
        channel = await self.get_channel(workspace_id, channel_id)
        if channel is None:
            return False
        if channel.channel_type == ChannelType.DM:
            return await self.is_channel_member(channel.id, user_id)
        if channel.visibility == ChannelVisibility.PUBLIC:
            return True
        if member.role in (WorkspaceRole.OWNER, WorkspaceRole.ADMIN):
            return True
        if await self.is_channel_member(channel.id, user_id):
            return True
        _, role_ids = await self.resolve_effective_permissions(
            workspace_id=workspace_id, member=member
        )
        return await self.has_channel_role_access(channel.id, role_ids)

    # ------------------------------------------------------------------
    # Threads (including Forum Tags, Solved Answer & Doc Quote Anchors)
    # ------------------------------------------------------------------

    async def create_thread(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        parent_message_id: UUID | None,
        title: str,
        created_by_user_id: UUID,
        ai_mode: ChannelAIMode,
        tags: Sequence[str] = (),
        source_document_id: UUID | None = None,
        source_document_quote: str | None = None,
    ) -> WorkspaceThread:
        thread = WorkspaceThread(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            parent_message_id=parent_message_id,
            title=title[:160],
            created_by_user_id=created_by_user_id,
            ai_mode=ai_mode,
            turn_counter=0,
            tags=list(dict.fromkeys(t.strip() for t in tags if t.strip())),
            source_document_id=source_document_id,
            source_document_quote=source_document_quote,
            is_archived=False,
        )
        self.db.add(thread)
        await self.db.flush()
        return thread

    async def get_thread(
        self,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID,
    ) -> WorkspaceThread | None:
        stmt = (
            select(WorkspaceThread)
            .where(
                WorkspaceThread.id == thread_id,
                WorkspaceThread.channel_id == channel_id,
                WorkspaceThread.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_threads(
        self,
        workspace_id: UUID,
        channel_id: UUID,
        *,
        limit: int = 50,
    ) -> list[WorkspaceThread]:
        stmt = (
            select(WorkspaceThread)
            .where(
                WorkspaceThread.workspace_id == workspace_id,
                WorkspaceThread.channel_id == channel_id,
                WorkspaceThread.is_archived.is_(False),
            )
            .order_by(desc(WorkspaceThread.last_message_at), desc(WorkspaceThread.created_at))
            .limit(limit)
        )
        return list((await self.db.execute(stmt)).scalars().all())

    # ------------------------------------------------------------------
    # Messages, Reactions, Pins, Read Cursors & Attachments
    # ------------------------------------------------------------------

    async def allocate_next_turn_index(
        self,
        *,
        channel_id: UUID,
        thread_id: UUID | None = None,
    ) -> int:
        now_utc = datetime.now(timezone.utc)
        if thread_id is not None:
            stmt = (
                update(WorkspaceThread)
                .where(WorkspaceThread.id == thread_id)
                .values(
                    turn_counter=WorkspaceThread.turn_counter + 1,
                    last_message_at=now_utc,
                )
                .returning(WorkspaceThread.turn_counter)
            )
            return int((await self.db.execute(stmt)).scalar_one())

        stmt = (
            update(WorkspaceChannel)
            .where(WorkspaceChannel.id == channel_id)
            .values(
                turn_counter=WorkspaceChannel.turn_counter + 1,
                last_message_at=now_utc,
            )
            .returning(WorkspaceChannel.turn_counter)
        )
        return int((await self.db.execute(stmt)).scalar_one())

    async def create_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        sender_type: WorkspaceMessageSenderType,
        sender_user_id: UUID | None,
        reply_to_message_id: UUID | None,
        content: str,
        status: WorkspaceMessageStatus = WorkspaceMessageStatus.COMPLETED,
        mentions_ai: bool = False,
        mentioned_user_ids: Sequence[UUID] = (),
        mentioned_role_ids: Sequence[UUID] = (),
        citations_json: list[dict[str, Any]] | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> WorkspaceMessage:
        turn_index = await self.allocate_next_turn_index(
            channel_id=channel_id,
            thread_id=thread_id,
        )
        msg = WorkspaceMessage(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            sender_type=sender_type,
            sender_user_id=sender_user_id,
            reply_to_message_id=reply_to_message_id,
            content=content,
            status=status,
            turn_index=turn_index,
            mentions_ai=mentions_ai,
            mentioned_user_ids=[str(uid) for uid in mentioned_user_ids],
            mentioned_role_ids=[str(rid) for rid in mentioned_role_ids],
            citations_json=list(citations_json or []),
            metadata_json=dict(metadata_json or {}),
        )
        self.db.add(msg)
        await self.db.flush()
        return msg

    async def get_message(
        self,
        workspace_id: UUID,
        message_id: UUID,
    ) -> WorkspaceMessage | None:
        stmt = (
            select(WorkspaceMessage)
            .where(
                WorkspaceMessage.id == message_id,
                WorkspaceMessage.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_messages(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None = None,
        limit: int = 50,
        before_turn_index: int | None = None,
        after_turn_index: int | None = None,
    ) -> list[WorkspaceMessage]:
        conditions = [
            WorkspaceMessage.workspace_id == workspace_id,
            WorkspaceMessage.channel_id == channel_id,
            or_(
                WorkspaceMessage.sender_type != WorkspaceMessageSenderType.SYSTEM,
                WorkspaceMessage.is_deleted.is_(False),
            ),
        ]
        if thread_id is not None:
            conditions.append(WorkspaceMessage.thread_id == thread_id)
        else:
            conditions.append(WorkspaceMessage.thread_id.is_(None))
        if before_turn_index is not None:
            conditions.append(WorkspaceMessage.turn_index < before_turn_index)
        if after_turn_index is not None:
            conditions.append(WorkspaceMessage.turn_index > after_turn_index)

        stmt = (
            select(WorkspaceMessage)
            .where(and_(*conditions))
            .order_by(WorkspaceMessage.turn_index.desc())
            .limit(limit)
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    async def update_message_content(
        self,
        *,
        message_id: UUID,
        content: str,
        status: WorkspaceMessageStatus,
        citations_json: list[dict[str, Any]] | None = None,
        metadata_json: dict[str, Any] | None = None,
        merge_metadata: bool = True,
        mark_edited: bool = False,
    ) -> WorkspaceMessage | None:
        msg = (
            await self.db.execute(
                select(WorkspaceMessage).where(WorkspaceMessage.id == message_id).limit(1)
            )
        ).scalar_one_or_none()
        if msg is None:
            return None
        msg.content = content
        msg.status = status
        if mark_edited:
            msg.edited_at = datetime.now(timezone.utc)
        if citations_json is not None:
            msg.citations_json = list(citations_json)
        if metadata_json is not None:
            if merge_metadata and isinstance(msg.metadata_json, dict):
                merged = dict(msg.metadata_json)
                merged.update(metadata_json)
                msg.metadata_json = merged
            else:
                msg.metadata_json = dict(metadata_json)
        await self.db.flush()
        return msg

    async def get_latest_preceding_human_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        before_turn_index: int,
    ) -> WorkspaceMessage | None:
        conditions = [
            WorkspaceMessage.workspace_id == workspace_id,
            WorkspaceMessage.channel_id == channel_id,
            WorkspaceMessage.sender_type == WorkspaceMessageSenderType.HUMAN,
            WorkspaceMessage.is_deleted.is_(False),
            WorkspaceMessage.turn_index < before_turn_index,
        ]
        if thread_id is not None:
            conditions.append(WorkspaceMessage.thread_id == thread_id)
        else:
            conditions.append(WorkspaceMessage.thread_id.is_(None))
        stmt = (
            select(WorkspaceMessage)
            .where(and_(*conditions))
            .order_by(WorkspaceMessage.turn_index.desc())
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def soft_delete_message(self, message: WorkspaceMessage) -> WorkspaceMessage:
        message.is_deleted = True
        message.deleted_at = datetime.now(timezone.utc)
        message.content = ""
        await self.db.flush()
        return message

    async def toggle_reaction(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        user_id: UUID,
        emoji: str,
    ) -> bool:
        """Toggle an emoji reaction; returns True if added, False if removed."""
        existing = (
            await self.db.execute(
                select(WorkspaceMessageReaction)
                .where(
                    WorkspaceMessageReaction.message_id == message_id,
                    WorkspaceMessageReaction.user_id == user_id,
                    WorkspaceMessageReaction.emoji == emoji,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing is not None:
            await self.db.delete(existing)
            await self.db.flush()
            return False

        row = WorkspaceMessageReaction(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            message_id=message_id,
            user_id=user_id,
            emoji=emoji,
        )
        self.db.add(row)
        await self.db.flush()
        return True

    async def get_reactions_for_messages(
        self, message_ids: Sequence[UUID]
    ) -> dict[UUID, list[WorkspaceMessageReaction]]:
        if not message_ids:
            return {}
        stmt = (
            select(WorkspaceMessageReaction)
            .where(WorkspaceMessageReaction.message_id.in_(list(message_ids)))
            .order_by(WorkspaceMessageReaction.created_at.asc())
        )
        out: dict[UUID, list[WorkspaceMessageReaction]] = {mid: [] for mid in message_ids}
        for r in (await self.db.execute(stmt)).scalars().all():
            out.setdefault(r.message_id, []).append(r)
        return out

    async def pin_message(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        message_id: UUID,
        pinned_by_user_id: UUID,
    ) -> WorkspacePinnedMessage:
        existing = (
            await self.db.execute(
                select(WorkspacePinnedMessage)
                .where(
                    WorkspacePinnedMessage.channel_id == channel_id,
                    WorkspacePinnedMessage.message_id == message_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing
        row = WorkspacePinnedMessage(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            message_id=message_id,
            pinned_by_user_id=pinned_by_user_id,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def unpin_message(self, *, channel_id: UUID, message_id: UUID) -> bool:
        existing = (
            await self.db.execute(
                select(WorkspacePinnedMessage)
                .where(
                    WorkspacePinnedMessage.channel_id == channel_id,
                    WorkspacePinnedMessage.message_id == message_id,
                )
                .limit(1)
            )
        ).scalar_one_or_none()
        if existing is None:
            return False
        await self.db.delete(existing)
        await self.db.flush()
        return True

    async def get_pinned_message_ids(
        self, channel_id: UUID, message_ids: Sequence[UUID]
    ) -> set[UUID]:
        if not message_ids:
            return set()
        stmt = select(WorkspacePinnedMessage.message_id).where(
            WorkspacePinnedMessage.channel_id == channel_id,
            WorkspacePinnedMessage.message_id.in_(list(message_ids)),
        )
        return set((await self.db.execute(stmt)).scalars().all())

    async def list_pinned_messages(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None = None,
    ) -> list[WorkspaceMessage]:
        stmt = (
            select(WorkspaceMessage)
            .join(
                WorkspacePinnedMessage,
                WorkspacePinnedMessage.message_id == WorkspaceMessage.id,
            )
            .where(
                WorkspacePinnedMessage.workspace_id == workspace_id,
                WorkspacePinnedMessage.channel_id == channel_id,
            )
            .order_by(desc(WorkspacePinnedMessage.created_at))
        )
        if thread_id is not None:
            stmt = stmt.where(WorkspacePinnedMessage.thread_id == thread_id)
        else:
            stmt = stmt.where(WorkspacePinnedMessage.thread_id.is_(None))
        return list((await self.db.execute(stmt)).scalars().all())

    async def upsert_read_state(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        user_id: UUID,
        last_read_turn_index: int,
    ) -> WorkspaceChannelReadState:
        conditions = [
            WorkspaceChannelReadState.channel_id == channel_id,
            WorkspaceChannelReadState.user_id == user_id,
        ]
        if thread_id is not None:
            conditions.append(WorkspaceChannelReadState.thread_id == thread_id)
        else:
            conditions.append(WorkspaceChannelReadState.thread_id.is_(None))

        existing = (
            await self.db.execute(
                select(WorkspaceChannelReadState).where(and_(*conditions)).limit(1)
            )
        ).scalar_one_or_none()
        now_utc = datetime.now(timezone.utc)
        if existing is None:
            row = WorkspaceChannelReadState(
                id=generate_uuid(),
                workspace_id=workspace_id,
                channel_id=channel_id,
                thread_id=thread_id,
                user_id=user_id,
                last_read_turn_index=max(0, last_read_turn_index),
                last_read_at=now_utc,
            )
            self.db.add(row)
            await self.db.flush()
            return row
        existing.last_read_turn_index = max(existing.last_read_turn_index, last_read_turn_index)
        existing.last_read_at = now_utc
        await self.db.flush()
        return existing

    async def get_channel_read_states_map(
        self, *, workspace_id: UUID, user_id: UUID
    ) -> dict[UUID, int]:
        """Return `{channel_id: last_read_turn_index}` for main channels in `workspace_id`."""
        stmt = select(
            WorkspaceChannelReadState.channel_id,
            WorkspaceChannelReadState.last_read_turn_index,
        ).where(
            WorkspaceChannelReadState.workspace_id == workspace_id,
            WorkspaceChannelReadState.user_id == user_id,
            WorkspaceChannelReadState.thread_id.is_(None),
        )
        return {cid: int(idx or 0) for cid, idx in (await self.db.execute(stmt)).all()}

    async def create_attachment(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        message_id: UUID,
        uploaded_by_user_id: UUID,
        filename: str,
        mime_type: str | None,
        file_size_bytes: int | None,
        storage_key: str,
        ingestion_document_id: UUID | None = None,
    ) -> WorkspaceMessageAttachment:
        row = WorkspaceMessageAttachment(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            message_id=message_id,
            uploaded_by_user_id=uploaded_by_user_id,
            filename=filename[:255],
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            storage_key=storage_key,
            ingestion_document_id=ingestion_document_id,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def get_attachments_for_messages(
        self, message_ids: Sequence[UUID]
    ) -> dict[UUID, list[WorkspaceMessageAttachment]]:
        if not message_ids:
            return {}
        stmt = (
            select(WorkspaceMessageAttachment)
            .where(WorkspaceMessageAttachment.message_id.in_(list(message_ids)))
            .order_by(WorkspaceMessageAttachment.created_at.asc())
        )
        out: dict[UUID, list[WorkspaceMessageAttachment]] = {mid: [] for mid in message_ids}
        for att in (await self.db.execute(stmt)).scalars().all():
            out.setdefault(att.message_id, []).append(att)
        return out

    # ------------------------------------------------------------------
    # Agent Runs & Multi-User HIL Approvals
    # ------------------------------------------------------------------

    async def create_agent_run(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        trigger_message_id: UUID | None,
        response_message_id: UUID | None,
        triggered_by_user_id: UUID,
        trigger_source: str,
        trigger_confidence: float,
        model_name: str | None = None,
    ) -> WorkspaceAgentRun:
        run = WorkspaceAgentRun(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            trigger_message_id=trigger_message_id,
            response_message_id=response_message_id,
            triggered_by_user_id=triggered_by_user_id,
            trigger_source=trigger_source,
            trigger_confidence=trigger_confidence,
            status=WorkspaceRunStatus.QUEUED,
            model_name=model_name,
        )
        self.db.add(run)
        await self.db.flush()
        return run

    async def resolve_canonical_workspace_document_ids(
        self,
        *,
        workspace_id: UUID,
        document_ids: Sequence[UUID],
    ) -> dict[UUID, UUID]:
        """Map any deduplicated workspace document IDs to their canonical indexed Document ID.

        Handles race conditions where background deduplication completes before
        or after ``WorkspaceMessageAttachment`` rows are created in Postgres.
        """
        uniq = list(dict.fromkeys(document_ids))
        if not uniq:
            return {}

        collection_name = settings.workspace_collection_name(workspace_id)
        dup_rows = (
            await self.db.execute(
                select(
                    IngestedDocument.document_id,
                    IngestedDocument.content_hash,
                    IngestedDocument.error_message,
                ).where(
                    IngestedDocument.document_id.in_(uniq),
                    IngestedDocument.collection_name == collection_name,
                    IngestedDocument.ingested_at.is_(None),
                )
            )
        ).all()
        if not dup_rows:
            return {}

        hashes = list(
            dict.fromkeys(h for _, h, _ in dup_rows if isinstance(h, str) and h.strip())
        )
        canonical_by_hash: dict[str, UUID] = {}
        if hashes:
            indexed_rows = (
                await self.db.execute(
                    select(
                        IngestedDocument.content_hash,
                        IngestedDocument.document_id,
                    )
                    .join(Document, Document.id == IngestedDocument.document_id)
                    .where(
                        IngestedDocument.collection_name == collection_name,
                        IngestedDocument.content_hash.in_(hashes),
                        IngestedDocument.ingested_at.is_not(None),
                        Document.status == IngestionStatus.COMPLETED,
                    )
                )
            ).all()
            for content_hash, canon_id in indexed_rows:
                canonical_by_hash.setdefault(content_hash, canon_id)

        resolved: dict[UUID, UUID] = {}
        fallback_candidates: dict[UUID, UUID] = {}
        for dup_doc_id, content_hash, error_message in dup_rows:
            canon_id = canonical_by_hash.get(content_hash) if content_hash else None
            if canon_id is not None and canon_id != dup_doc_id:
                resolved[dup_doc_id] = canon_id
                continue
            if isinstance(error_message, str):
                m = _DUPLICATE_EXISTING_DOC_RE.search(error_message)
                if m:
                    try:
                        parsed = UUID(m.group(1))
                        if parsed != dup_doc_id:
                            fallback_candidates[dup_doc_id] = parsed
                    except ValueError:
                        pass

        if fallback_candidates:
            valid_targets = set(
                (
                    await self.db.execute(
                        select(Document.id).where(
                            Document.id.in_(list(set(fallback_candidates.values()))),
                            Document.status == IngestionStatus.COMPLETED,
                        )
                    )
                )
                .scalars()
                .all()
            )
            for dup_doc_id, cand_id in fallback_candidates.items():
                if cand_id in valid_targets:
                    resolved[dup_doc_id] = cand_id

        return resolved

    async def list_channel_knowledge_documents(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
    ) -> list[tuple[Document, UUID | None]]:
        """List all RAG Document rows linked to `channel_id` via WorkspaceMessageAttachment.

        Self-heals any attachments pointing at a deduplicated FAILED upload by
        repointing them to the canonical COMPLETED document in the workspace collection.
        """
        stmt = (
            select(Document, WorkspaceMessageAttachment.uploaded_by_user_id)
            .join(
                WorkspaceMessageAttachment,
                WorkspaceMessageAttachment.ingestion_document_id == Document.id,
            )
            .where(
                WorkspaceMessageAttachment.workspace_id == workspace_id,
                WorkspaceMessageAttachment.channel_id == channel_id,
            )
            .order_by(desc(WorkspaceMessageAttachment.created_at))
        )
        rows = (await self.db.execute(stmt)).all()

        failed_ids = [
            doc.id
            for doc, _ in rows
            if doc.status == IngestionStatus.FAILED
        ]
        repoint_map: dict[UUID, UUID] = {}
        canonical_docs: dict[UUID, Document] = {}
        if failed_ids:
            repoint_map = await self.resolve_canonical_workspace_document_ids(
                workspace_id=workspace_id,
                document_ids=failed_ids,
            )
            if repoint_map:
                for dup_id, canon_id in repoint_map.items():
                    await self.db.execute(
                        update(WorkspaceMessageAttachment)
                        .where(
                            WorkspaceMessageAttachment.workspace_id == workspace_id,
                            WorkspaceMessageAttachment.channel_id == channel_id,
                            WorkspaceMessageAttachment.ingestion_document_id == dup_id,
                        )
                        .values(ingestion_document_id=canon_id)
                    )
                await self.db.flush()
                canon_list = await self.get_documents_by_ids(list(repoint_map.values()))
                canonical_docs = {d.id: d for d in canon_list}

        seen: set[UUID] = set()
        out: list[tuple[Document, UUID | None]] = []
        for doc, uploader_id in rows:
            effective_doc = canonical_docs.get(repoint_map.get(doc.id, doc.id), doc)
            if effective_doc.id in seen:
                continue
            seen.add(effective_doc.id)
            out.append((effective_doc, uploader_id or effective_doc.user_id))
        return out

    async def unlink_channel_knowledge_document(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        document_id: UUID,
    ) -> int:
        """Remove a RAG document link from channel attachments."""
        stmt = select(WorkspaceMessageAttachment).where(
            WorkspaceMessageAttachment.workspace_id == workspace_id,
            WorkspaceMessageAttachment.channel_id == channel_id,
            WorkspaceMessageAttachment.ingestion_document_id == document_id,
        )
        rows = list((await self.db.execute(stmt)).scalars().all())
        for row in rows:
            row.ingestion_document_id = None
        await self.db.flush()
        return len(rows)

    async def get_documents_by_ids(self, document_ids: Sequence[UUID]) -> list[Document]:
        uniq = list(dict.fromkeys(document_ids))
        if not uniq:
            return []
        stmt = select(Document).where(Document.id.in_(uniq))
        return list((await self.db.execute(stmt)).scalars().all())

    async def get_agent_run(self, run_id: UUID) -> WorkspaceAgentRun | None:
        stmt = select(WorkspaceAgentRun).where(WorkspaceAgentRun.id == run_id).limit(1)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_agent_run_by_response_message(
        self, response_message_id: UUID
    ) -> WorkspaceAgentRun | None:
        stmt = (
            select(WorkspaceAgentRun)
            .where(WorkspaceAgentRun.response_message_id == response_message_id)
            .order_by(desc(WorkspaceAgentRun.created_at))
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_pending_hil_for_stream(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None = None,
    ) -> WorkspaceHILApproval | None:
        conditions = [
            WorkspaceHILApproval.workspace_id == workspace_id,
            WorkspaceHILApproval.channel_id == channel_id,
            WorkspaceHILApproval.status == WorkspaceHILStatus.PENDING,
        ]
        if thread_id is not None:
            conditions.append(WorkspaceHILApproval.thread_id == thread_id)
        else:
            conditions.append(WorkspaceHILApproval.thread_id.is_(None))
        stmt = (
            select(WorkspaceHILApproval)
            .where(and_(*conditions))
            .order_by(desc(WorkspaceHILApproval.created_at))
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def create_hil_approval(
        self,
        *,
        workspace_id: UUID,
        channel_id: UUID,
        thread_id: UUID | None,
        run_id: UUID,
        assigned_to_user_id: UUID,
        tool_name: str,
        action_summary: str,
        payload_json: dict[str, Any],
        expires_at: datetime | None = None,
    ) -> WorkspaceHILApproval:
        row = WorkspaceHILApproval(
            id=generate_uuid(),
            workspace_id=workspace_id,
            channel_id=channel_id,
            thread_id=thread_id,
            run_id=run_id,
            assigned_to_user_id=assigned_to_user_id,
            tool_name=tool_name,
            action_summary=action_summary,
            payload_json=dict(payload_json or {}),
            status=WorkspaceHILStatus.PENDING,
            expires_at=expires_at,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def get_hil_approval(
        self,
        workspace_id: UUID,
        approval_id: UUID,
    ) -> WorkspaceHILApproval | None:
        stmt = (
            select(WorkspaceHILApproval)
            .where(
                WorkspaceHILApproval.id == approval_id,
                WorkspaceHILApproval.workspace_id == workspace_id,
            )
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_hil_approvals(
        self,
        workspace_id: UUID,
        *,
        status_filter: WorkspaceHILStatus | None = None,
        limit: int = 50,
    ) -> list[WorkspaceHILApproval]:
        stmt = select(WorkspaceHILApproval).where(
            WorkspaceHILApproval.workspace_id == workspace_id
        )
        if status_filter is not None:
            stmt = stmt.where(WorkspaceHILApproval.status == status_filter)
        stmt = stmt.order_by(desc(WorkspaceHILApproval.created_at)).limit(limit)
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_enabled_workspace_mcp_connections(
        self,
        workspace_id: UUID,
    ) -> list[WorkspaceMCPConnection]:
        stmt = select(WorkspaceMCPConnection).where(
            WorkspaceMCPConnection.workspace_id == workspace_id,
            WorkspaceMCPConnection.is_enabled.is_(True),
        )
        return list((await self.db.execute(stmt)).scalars().all())


__all__ = ["WorkspaceRepository", "slugify_workspace_name", "build_dm_key"]
