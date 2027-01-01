from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta, timezone
import time
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from clients.langgraph_checkpointer import get_langgraph_checkpointer
from clients.postgres_client import postgres_session
from core.runtime_config import get_runtime_config
from database.db_session import get_async_db
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
)
from modules.model_memory.workspace_chat.memory_control import (
    build_workspace_zone1_memory_prefix,
)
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
    ChannelVisibility,
    Workspace,
    WorkspaceChannel,
    WorkspaceHILApproval,
    WorkspaceHILStatus,
    WorkspaceMember,
    WorkspaceMessage,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspaceRole,
    WorkspaceRunStatus,
    WorkspaceThread,
)
from modules.workspace.realtime import (
    WorkspaceRealtimeHub,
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
    WorkspaceChannelItem,
    WorkspaceChannelListResponse,
    WorkspaceDetailResponse,
    WorkspaceHILApprovalItem,
    WorkspaceHILDetailResponse,
    WorkspaceHILListResponse,
    WorkspaceItem,
    WorkspaceListResponse,
    WorkspaceMemberItem,
    WorkspaceMemberListResponse,
    WorkspaceMessageItem,
    WorkspaceMessageListResponse,
    WorkspaceSendMessageResponse,
    WorkspaceThreadDetailResponse,
    WorkspaceThreadItem,
    WorkspaceThreadListResponse,
)
from shares.route_enums import PipelineRoute
from utils.schema_response import SchemaResponseDetails

SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


def _is_admin_or_owner(role: WorkspaceRole) -> bool:
    return role in (WorkspaceRole.OWNER, WorkspaceRole.ADMIN)


class WorkspaceService:
    """Core service for Discord-style Workspaces, channels, threads, WS broadcasts, and serialized AI runs."""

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
        self._background_tasks: set[asyncio.Task[Any]] = set()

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
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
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
        if (
            channel.visibility == ChannelVisibility.PRIVATE
            and not _is_admin_or_owner(member.role)
            and not await self.repo.is_channel_member(channel.id, user_id)
        ):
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
        # Provision default #general channel (Discord-style)
        await self.repo.create_channel(
            workspace_id=ws.id,
            name="general",
            description="General team conversation",
            custom_instructions=None,
            visibility=ChannelVisibility.PUBLIC,
            ai_mode=ChannelAIMode.AUTO_ASSIST,
            created_by_user_id=user_id,
        )
        await self.db.commit()
        await self.db.refresh(ws)

        item = WorkspaceItem.model_validate(ws).model_copy(update={"my_role": owner.role})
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
        items = [
            WorkspaceItem.model_validate(ws).model_copy(update={"my_role": role})
            for ws, role in rows
        ]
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
        item = WorkspaceItem.model_validate(ws).model_copy(update={"my_role": member.role})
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
            require_admin=True,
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
        await self.db.commit()
        await self.db.refresh(ws)

        item = WorkspaceItem.model_validate(ws).model_copy(update={"my_role": member.role})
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
        names = await self.repo.resolve_display_names([m.user_id for m in members])
        items = [
            WorkspaceMemberItem(
                id=m.id,
                workspace_id=m.workspace_id,
                user_id=m.user_id,
                role=m.role,
                display_name=names.get(m.user_id),
                joined_at=m.joined_at,
            )
            for m in members
        ]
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
            require_admin=True,
        )
        await self.repo.upsert_member(
            workspace_id=workspace_id,
            user_id=payload.user_id,
            role=payload.role,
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
    # Channels & Threads CRUD
    # ------------------------------------------------------------------

    async def create_channel(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        payload: CreateChannelRequest,
    ) -> WorkspaceChannelDetailResponse:
        await self.require_membership(workspace_id=workspace_id, user_id=user_id)
        channel = await self.repo.create_channel(
            workspace_id=workspace_id,
            name=payload.name,
            description=payload.description,
            custom_instructions=payload.custom_instructions,
            visibility=payload.visibility,
            ai_mode=payload.ai_mode,
            created_by_user_id=user_id,
            member_user_ids=payload.member_user_ids,
        )
        await self.db.commit()
        await self.db.refresh(channel)
        return WorkspaceChannelDetailResponse(
            channel=WorkspaceChannelItem.model_validate(channel),
            response_details=SchemaResponseDetails(
                status=True,
                description="Channel created successfully.",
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
        rows = await self.repo.list_visible_channels(
            workspace_id=workspace_id,
            user_id=user_id,
            is_admin_or_owner=_is_admin_or_owner(member.role),
            include_archived=include_archived,
        )
        items = [WorkspaceChannelItem.model_validate(c) for c in rows]
        return WorkspaceChannelListResponse(
            workspace_id=workspace_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Channels retrieved successfully.",
                count=len(items),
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
        if not _is_admin_or_owner(member.role) and channel.created_by_user_id != user_id:
            raise ForbiddenException(
                message="Only workspace admins or the channel creator can update channel settings.",
                error_code="WORKSPACE_CHANNEL_UPDATE_FORBIDDEN",
            )
        if payload.name is not None:
            channel.name = payload.name.strip().lower().replace(" ", "-")[:80]
        if payload.description is not None:
            channel.description = payload.description
        if payload.custom_instructions is not None:
            channel.custom_instructions = payload.custom_instructions
        if payload.visibility is not None:
            channel.visibility = payload.visibility
        if payload.ai_mode is not None:
            channel.ai_mode = payload.ai_mode
        if payload.is_archived is not None:
            channel.is_archived = payload.is_archived
        await self.db.commit()
        await self.db.refresh(channel)
        return WorkspaceChannelDetailResponse(
            channel=WorkspaceChannelItem.model_validate(channel),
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
        if not _is_admin_or_owner(member.role) and channel.created_by_user_id != actor_user_id:
            raise ForbiddenException(
                message="Only admins or the channel creator can add private channel members.",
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
        anchor_msg = await self.repo.get_message(workspace_id, payload.parent_message_id)
        if anchor_msg is None or anchor_msg.channel_id != channel.id:
            raise NotFoundException(
                message="Parent message not found in this channel.",
                error_code="WORKSPACE_PARENT_MESSAGE_NOT_FOUND",
            )

        derived_title = (
            payload.title.strip()
            if payload.title and payload.title.strip()
            else " ".join(anchor_msg.content.split()[:8])[:120] or "Thread"
        )
        thread = await self.repo.create_thread(
            workspace_id=workspace_id,
            channel_id=channel.id,
            parent_message_id=anchor_msg.id,
            title=derived_title,
            created_by_user_id=user_id,
            ai_mode=payload.ai_mode or channel.ai_mode,
        )
        names = (
            await self.repo.resolve_display_names([anchor_msg.sender_user_id])
            if anchor_msg.sender_user_id
            else {}
        )
        anchor_sender_name = (
            "Assistant"
            if anchor_msg.sender_type == WorkspaceMessageSenderType.ASSISTANT
            else names.get(anchor_msg.sender_user_id) if anchor_msg.sender_user_id else None
        )
        await self.db.commit()
        await self.db.refresh(thread)

        # Seed thread Topic Bucket from parent anchor message + parent Topic Brief snapshot
        try:
            await self._get_memory_service().seed_thread_memory(
                workspace_id=workspace_id,
                channel_id=channel.id,
                thread_id=thread.id,
                thread_title=thread.title,
                anchor_message_text=anchor_msg.content,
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
        names = await self.repo.resolve_display_names(
            [m.sender_user_id for m in rows if m.sender_user_id is not None]
        )
        items = [
            self._message_to_item(m, names)
            for m in rows
        ]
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

    @staticmethod
    def _message_to_item(
        msg: WorkspaceMessage,
        display_names: dict[UUID, str],
    ) -> WorkspaceMessageItem:
        if msg.sender_type == WorkspaceMessageSenderType.ASSISTANT:
            sender_name = "Assistant"
        elif msg.sender_user_id is not None:
            sender_name = display_names.get(msg.sender_user_id)
        else:
            sender_name = None
        return WorkspaceMessageItem(
            id=msg.id,
            workspace_id=msg.workspace_id,
            channel_id=msg.channel_id,
            thread_id=msg.thread_id,
            sender_type=msg.sender_type,
            sender_user_id=msg.sender_user_id,
            sender_name=sender_name,
            reply_to_message_id=msg.reply_to_message_id,
            content=msg.content,
            status=msg.status,
            turn_index=msg.turn_index,
            mentions_ai=msg.mentions_ai,
            mentioned_user_ids=list(msg.mentioned_user_ids or []),
            citations_json=list(msg.citations_json or []),
            metadata_json=dict(msg.metadata_json or {}),
            created_at=msg.created_at,
            updated_at=msg.updated_at,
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
        has_pending_hil_for_sender = bool(
            pending_hil is not None
            and (
                pending_hil.assigned_to_user_id == user_id
                or _is_admin_or_owner(member.role)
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
        )

        all_uids = [user_id, *[m.sender_user_id for m in prior_msgs if m.sender_user_id]]
        display_names = await self.repo.resolve_display_names(all_uids)
        sender_name = display_names.get(user_id)
        human_item = self._message_to_item(human_msg, display_names)

        # Stage-0 Engagement Gate (0ms overrides + DeBERTa zero-shot NLI)
        ctx_messages = [
            EngagementContextMessage(
                speaker_type=m.sender_type.value,  # type: ignore[arg-type]
                sender_name=(
                    "Assistant"
                    if m.sender_type == WorkspaceMessageSenderType.ASSISTANT
                    else (display_names.get(m.sender_user_id) if m.sender_user_id else None)
                ),
                content=m.content,
            )
            for m in prior_msgs[-3:]
        ]
        decision = await self._get_query_router().evaluate_engagement(
            EngagementRequest(
                stream_id=stream_id,
                message_text=payload.content,
                sender_name=sender_name,
                ai_mode=active_ai_mode.value,  # type: ignore[arg-type]
                mentions_ai=explicit_ai_mention,
                has_human_mentions=bool(payload.mentioned_user_ids) and not explicit_ai_mention,
                reply_to_sender_type=reply_to_sender_type,  # type: ignore[arg-type]
                has_pending_hil_for_sender=has_pending_hil_for_sender,
                recent_messages=ctx_messages,
            )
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
            # Per-message async Topic Bucket write (serialized per-stream queue!)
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
                sender_name="Assistant",
                route_used=selected_route,
            )

    # ------------------------------------------------------------------
    # Multi-User HIL Approvals (Assigned User OR Workspace Admin/Owner ONLY)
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

        # Strict governance rule: ONLY the assigned user or a Workspace Admin/Owner can decide!
        if (
            approval.assigned_to_user_id != actor_user_id
            and not _is_admin_or_owner(member.role)
        ):
            raise ForbiddenException(
                message="Only the assigned user or a workspace admin/owner can approve or reject this action.",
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
