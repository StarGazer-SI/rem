from datetime import datetime, timezone
import re
from typing import Any, Sequence
from uuid import UUID

from sqlalchemy import and_, desc, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from base.postgres_base import generate_uuid
from modules.system.profile.user_profile_model import UserProfile
from modules.workspace.model import (
    ChannelAIMode,
    ChannelVisibility,
    Workspace,
    WorkspaceAgentRun,
    WorkspaceChannel,
    WorkspaceChannelMember,
    WorkspaceHILApproval,
    WorkspaceHILStatus,
    WorkspaceMCPConnection,
    WorkspaceMember,
    WorkspaceMessage,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspaceRole,
    WorkspaceRunStatus,
    WorkspaceThread,
)

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9-]+")


def slugify_workspace_name(name: str) -> str:
    base = _SLUG_CLEAN_RE.sub("-", name.strip().lower()).strip("-")
    return (base or "workspace")[:96]


class WorkspaceRepository:
    """Async SQLAlchemy 2.0 flush-only repository for Workspace domain, channels, threads, messages, runs, and HIL."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Safe Non-PII Speaker Display Names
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

    # ------------------------------------------------------------------
    # Workspaces & Members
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
        # Ensure slug uniqueness by suffixing short UUID fragment on collision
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
    # Channels & Private Channel Membership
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
        member_user_ids: Sequence[UUID] = (),
    ) -> WorkspaceChannel:
        channel = WorkspaceChannel(
            id=generate_uuid(),
            workspace_id=workspace_id,
            name=name,
            description=description,
            custom_instructions=custom_instructions,
            visibility=visibility,
            ai_mode=ai_mode,
            created_by_user_id=created_by_user_id,
            turn_counter=0,
            is_archived=False,
        )
        self.db.add(channel)
        await self.db.flush()

        if visibility == ChannelVisibility.PRIVATE:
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
        include_archived: bool = False,
    ) -> list[WorkspaceChannel]:
        stmt = select(WorkspaceChannel).where(
            WorkspaceChannel.workspace_id == workspace_id
        )
        if not include_archived:
            stmt = stmt.where(WorkspaceChannel.is_archived.is_(False))
        if not is_admin_or_owner:
            member_channel_ids = select(WorkspaceChannelMember.channel_id).where(
                WorkspaceChannelMember.user_id == user_id
            )
            stmt = stmt.where(
                or_(
                    WorkspaceChannel.visibility == ChannelVisibility.PUBLIC,
                    WorkspaceChannel.id.in_(member_channel_ids),
                )
            )
        stmt = stmt.order_by(WorkspaceChannel.name.asc())
        return list((await self.db.execute(stmt)).scalars().all())

    # ------------------------------------------------------------------
    # Threads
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
    # Messages & Atomic Turn Index Allocation
    # ------------------------------------------------------------------

    async def allocate_next_turn_index(
        self,
        *,
        channel_id: UUID,
        thread_id: UUID | None = None,
    ) -> int:
        """Atomically increment and return the monotonic turn counter for a channel or thread."""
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
    ) -> list[WorkspaceMessage]:
        """Return messages in chronological order (oldest first)."""
        conditions = [
            WorkspaceMessage.workspace_id == workspace_id,
            WorkspaceMessage.channel_id == channel_id,
        ]
        if thread_id is not None:
            conditions.append(WorkspaceMessage.thread_id == thread_id)
        else:
            conditions.append(WorkspaceMessage.thread_id.is_(None))
        if before_turn_index is not None:
            conditions.append(WorkspaceMessage.turn_index < before_turn_index)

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
        if citations_json is not None:
            msg.citations_json = list(citations_json)
        if metadata_json is not None:
            msg.metadata_json = dict(metadata_json)
        await self.db.flush()
        return msg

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

    async def get_agent_run(self, run_id: UUID) -> WorkspaceAgentRun | None:
        stmt = select(WorkspaceAgentRun).where(WorkspaceAgentRun.id == run_id).limit(1)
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


__all__ = ["WorkspaceRepository", "slugify_workspace_name"]
