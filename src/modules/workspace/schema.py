from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from modules.workspace.model import (
    ChannelAIMode,
    ChannelVisibility,
    WorkspaceHILStatus,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspaceRole,
    WorkspaceRunStatus,
)
from utils.schema_response import SchemaResponseDetails


class _CamelModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )


# =============================================================================
# WORKSPACE & MEMBER DTOs
# =============================================================================


class CreateWorkspaceRequest(_CamelModel):
    name: str = Field(min_length=1, max_length=120)
    slug: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    default_model: str | None = Field(default=None, max_length=128)

    @field_validator("name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Workspace name cannot be blank.")
        return cleaned


class UpdateWorkspaceRequest(_CamelModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    default_model: str | None = Field(default=None, max_length=128)
    is_archived: bool | None = None


class AddWorkspaceMemberRequest(_CamelModel):
    user_id: UUID
    role: WorkspaceRole = WorkspaceRole.MEMBER


class UpdateWorkspaceMemberRoleRequest(_CamelModel):
    role: WorkspaceRole


class WorkspaceMemberItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    user_id: UUID
    role: WorkspaceRole
    display_name: str | None = None
    joined_at: datetime


class WorkspaceItem(_CamelModel):
    id: UUID
    name: str
    slug: str
    description: str | None = None
    created_by_user_id: UUID
    default_model: str | None = None
    is_archived: bool = False
    my_role: WorkspaceRole | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceDetailResponse(_CamelModel):
    workspace: WorkspaceItem
    response_details: SchemaResponseDetails


class WorkspaceListResponse(_CamelModel):
    items: list[WorkspaceItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceMemberListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceMemberItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


# =============================================================================
# CHANNEL & THREAD DTOs
# =============================================================================


class CreateChannelRequest(_CamelModel):
    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    custom_instructions: str | None = Field(default=None, max_length=4000)
    visibility: ChannelVisibility = ChannelVisibility.PUBLIC
    ai_mode: ChannelAIMode = ChannelAIMode.AUTO_ASSIST
    member_user_ids: list[UUID] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def normalize_channel_name(cls, v: str) -> str:
        cleaned = v.strip().lower().replace(" ", "-")
        if not cleaned:
            raise ValueError("Channel name cannot be blank.")
        return cleaned[:80]


class UpdateChannelRequest(_CamelModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    custom_instructions: str | None = Field(default=None, max_length=4000)
    visibility: ChannelVisibility | None = None
    ai_mode: ChannelAIMode | None = None
    is_archived: bool | None = None


class AddChannelMemberRequest(_CamelModel):
    user_id: UUID


class WorkspaceChannelItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    name: str
    description: str | None = None
    custom_instructions: str | None = None
    visibility: ChannelVisibility
    ai_mode: ChannelAIMode
    created_by_user_id: UUID
    turn_counter: int = 0
    is_archived: bool = False
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceChannelDetailResponse(_CamelModel):
    channel: WorkspaceChannelItem
    response_details: SchemaResponseDetails


class WorkspaceChannelListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceChannelItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class CreateThreadRequest(_CamelModel):
    parent_message_id: UUID
    title: str | None = Field(default=None, max_length=160)
    ai_mode: ChannelAIMode | None = None


class WorkspaceThreadItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    parent_message_id: UUID | None = None
    title: str
    created_by_user_id: UUID
    ai_mode: ChannelAIMode
    turn_counter: int = 0
    is_archived: bool = False
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceThreadDetailResponse(_CamelModel):
    thread: WorkspaceThreadItem
    response_details: SchemaResponseDetails


class WorkspaceThreadListResponse(_CamelModel):
    channel_id: UUID
    items: list[WorkspaceThreadItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


# =============================================================================
# MESSAGE, AGENT RUN & HIL DTOs
# =============================================================================


class SendWorkspaceMessageRequest(_CamelModel):
    content: str = Field(min_length=1, max_length=16000)
    thread_id: UUID | None = None
    reply_to_message_id: UUID | None = None
    mentioned_user_ids: list[UUID] = Field(default_factory=list)
    mentions_ai: bool | None = None
    model_name: str | None = Field(default=None, max_length=128)

    @field_validator("content")
    @classmethod
    def clean_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message content cannot be blank.")
        return cleaned


class WorkspaceMessageItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    sender_type: WorkspaceMessageSenderType
    sender_user_id: UUID | None = None
    sender_name: str | None = None
    reply_to_message_id: UUID | None = None
    content: str
    status: WorkspaceMessageStatus
    turn_index: int
    mentions_ai: bool = False
    mentioned_user_ids: list[str] = Field(default_factory=list)
    citations_json: list[dict[str, Any]] = Field(default_factory=list)
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class WorkspaceMessageListResponse(_CamelModel):
    channel_id: UUID
    thread_id: UUID | None = None
    items: list[WorkspaceMessageItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceSendMessageResponse(_CamelModel):
    message: WorkspaceMessageItem
    ai_engaged: bool = False
    ai_run_id: UUID | None = None
    engagement_reason: str | None = None
    engagement_confidence: float | None = None
    response_details: SchemaResponseDetails


class WorkspaceHILApprovalItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    run_id: UUID
    assigned_to_user_id: UUID
    decided_by_user_id: UUID | None = None
    tool_name: str
    action_summary: str
    payload_json: dict[str, Any] = Field(default_factory=dict)
    status: WorkspaceHILStatus
    user_feedback: str | None = None
    expires_at: datetime | None = None
    decided_at: datetime | None = None
    created_at: datetime


class DecideWorkspaceHILRequest(_CamelModel):
    approved: bool
    user_feedback: str | None = Field(default=None, max_length=2000)


class WorkspaceHILDetailResponse(_CamelModel):
    approval: WorkspaceHILApprovalItem
    resumed_run_id: UUID | None = None
    response_details: SchemaResponseDetails


class WorkspaceHILListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceHILApprovalItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceAgentRunItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    trigger_message_id: UUID | None = None
    response_message_id: UUID | None = None
    triggered_by_user_id: UUID
    trigger_source: str
    trigger_confidence: float
    route: str | None = None
    status: WorkspaceRunStatus
    router_reason: str | None = None
    model_name: str | None = None
    error_message: str | None = None
    latency_ms: float | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


WorkspaceWSEventType = Literal[
    "presence",
    "typing",
    "message_created",
    "message_updated",
    "thread_created",
    "ai_run_queued",
    "ai_run_event",
    "hil_required",
    "hil_decided",
    "error",
]


class WorkspaceWSEvent(_CamelModel):
    type: WorkspaceWSEventType
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    seq: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
