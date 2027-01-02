from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from modules.workspace.model import (
    ChannelAIMode,
    ChannelType,
    ChannelVisibility,
    WorkspaceHILStatus,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspacePermission,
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
# CUSTOM ROLES, MEMBERS, DIRECTORY SEARCH & INVITES
# =============================================================================


class CreateCustomRoleRequest(_CamelModel):
    name: str = Field(min_length=1, max_length=64)
    color: str = Field(default="#6366f1", min_length=4, max_length=16)
    position: int = Field(default=0, ge=0, le=1000)
    is_mentionable: bool = True
    permissions: list[WorkspacePermission] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def clean_role_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Role name cannot be blank.")
        return cleaned[:64]


class UpdateCustomRoleRequest(_CamelModel):
    name: str | None = Field(default=None, min_length=1, max_length=64)
    color: str | None = Field(default=None, min_length=4, max_length=16)
    position: int | None = Field(default=None, ge=0, le=1000)
    is_mentionable: bool | None = None
    permissions: list[WorkspacePermission] | None = None


class WorkspaceCustomRoleItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    name: str
    color: str = "#6366f1"
    position: int = 0
    is_default: bool = False
    is_mentionable: bool = True
    permissions: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class WorkspaceCustomRoleDetailResponse(_CamelModel):
    role: WorkspaceCustomRoleItem
    response_details: SchemaResponseDetails


class WorkspaceCustomRoleListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceCustomRoleItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class AssignMemberCustomRolesRequest(_CamelModel):
    role_ids: list[UUID] = Field(default_factory=list)


class CreateWorkspaceInviteRequest(_CamelModel):
    default_role_id: UUID | None = None
    max_uses: int | None = Field(default=None, ge=1, le=10000)
    expires_in_hours: int | None = Field(default=168, ge=1, le=8760)


class WorkspaceInviteItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    code: str
    created_by_user_id: UUID | None = None
    default_role_id: UUID | None = None
    max_uses: int | None = None
    uses_count: int = 0
    expires_at: datetime | None = None
    is_revoked: bool = False
    created_at: datetime


class WorkspaceInviteDetailResponse(_CamelModel):
    invite: WorkspaceInviteItem
    response_details: SchemaResponseDetails


class WorkspaceInviteListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceInviteItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class OrgUserDirectoryItem(_CamelModel):
    user_id: UUID
    username: str
    display_name: str | None = None
    avatar_s3_key: str | None = None
    avatar_url: str | None = None
    is_workspace_member: bool = False


class OrgUserDirectoryResponse(_CamelModel):
    items: list[OrgUserDirectoryItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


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
    custom_role_ids: list[UUID] = Field(default_factory=list)


class UpdateWorkspaceMemberRoleRequest(_CamelModel):
    role: WorkspaceRole


class WorkspaceMemberItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    user_id: UUID
    role: WorkspaceRole
    display_name: str | None = None
    avatar_url: str | None = None
    custom_roles: list[WorkspaceCustomRoleItem] = Field(default_factory=list)
    effective_permissions: list[str] = Field(default_factory=list)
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
    my_permissions: list[str] = Field(default_factory=list)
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
# CATEGORIES, CHANNELS, DMs, SIDEBAR PREFERENCES & THREADS
# =============================================================================


class CreateChannelCategoryRequest(_CamelModel):
    name: str = Field(min_length=1, max_length=80)
    sort_order: int = Field(default=0, ge=0, le=10000)
    is_collapsed_default: bool = False

    @field_validator("name")
    @classmethod
    def clean_cat_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Category name cannot be blank.")
        return cleaned[:80]


class UpdateChannelCategoryRequest(_CamelModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    sort_order: int | None = Field(default=None, ge=0, le=10000)
    is_collapsed_default: bool | None = None


class WorkspaceChannelCategoryItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    name: str
    sort_order: int = 0
    is_collapsed_default: bool = False
    created_at: datetime
    updated_at: datetime


class WorkspaceChannelCategoryDetailResponse(_CamelModel):
    category: WorkspaceChannelCategoryItem
    response_details: SchemaResponseDetails


class WorkspaceChannelCategoryListResponse(_CamelModel):
    workspace_id: UUID
    items: list[WorkspaceChannelCategoryItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class AdminDefaultChannelOrderRequest(_CamelModel):
    """Admin-defined workspace default ordering for categories and channels."""

    category_order: list[UUID] = Field(default_factory=list)
    channel_orders: dict[str, list[UUID]] = Field(default_factory=dict)


class UpdateUserSidebarPreferenceRequest(_CamelModel):
    """Per-user drag-and-drop sidebar ordering override (strictly scoped to current user)."""

    category_order: list[str] = Field(default_factory=list)
    channel_orders: dict[str, list[str]] = Field(default_factory=dict)
    dm_order: list[str] = Field(default_factory=list)
    collapsed_category_ids: list[str] = Field(default_factory=list)


class WorkspaceUserSidebarPreferenceItem(_CamelModel):
    workspace_id: UUID
    user_id: UUID
    category_order: list[str] = Field(default_factory=list)
    channel_orders: dict[str, list[str]] = Field(default_factory=dict)
    dm_order: list[str] = Field(default_factory=list)
    collapsed_category_ids: list[str] = Field(default_factory=list)
    has_custom_override: bool = False


class WorkspaceUserSidebarPreferenceResponse(_CamelModel):
    preference: WorkspaceUserSidebarPreferenceItem
    response_details: SchemaResponseDetails


class ForumTagItem(_CamelModel):
    id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=40)
    color: str = Field(default="#6366f1", min_length=4, max_length=16)


class CreateChannelRequest(_CamelModel):
    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    custom_instructions: str | None = Field(default=None, max_length=4000)
    category_id: UUID | None = None
    channel_type: ChannelType = ChannelType.TEXT
    visibility: ChannelVisibility = ChannelVisibility.PUBLIC
    ai_mode: ChannelAIMode = ChannelAIMode.AUTO_ASSIST
    sort_order: int = Field(default=0, ge=0, le=10000)
    available_tags: list[ForumTagItem] = Field(default_factory=list)
    member_user_ids: list[UUID] = Field(default_factory=list)
    allowed_role_ids: list[UUID] = Field(default_factory=list)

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
    category_id: UUID | None = None
    clear_category: bool = False
    channel_type: ChannelType | None = None
    visibility: ChannelVisibility | None = None
    ai_mode: ChannelAIMode | None = None
    sort_order: int | None = Field(default=None, ge=0, le=10000)
    available_tags: list[ForumTagItem] | None = None
    is_archived: bool | None = None


class AddChannelMemberRequest(_CamelModel):
    user_id: UUID


class SetChannelRoleAccessRequest(_CamelModel):
    role_ids: list[UUID] = Field(default_factory=list)


class CreateDMChannelRequest(_CamelModel):
    """Create or reopen a 1-on-1 or Group DM between workspace teammates (AI mention_only default)."""

    participant_user_ids: list[UUID] = Field(min_length=1, max_length=12)
    name: str | None = Field(default=None, max_length=80)


class WorkspaceChannelItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    category_id: UUID | None = None
    name: str
    description: str | None = None
    custom_instructions: str | None = None
    channel_type: ChannelType = ChannelType.TEXT
    visibility: ChannelVisibility
    ai_mode: ChannelAIMode
    sort_order: int = 0
    available_tags: list[dict[str, Any]] = Field(default_factory=list)
    allowed_role_ids: list[UUID] = Field(default_factory=list)
    dm_participant_ids: list[UUID] = Field(default_factory=list)
    dm_participant_names: list[str] = Field(default_factory=list)
    created_by_user_id: UUID
    turn_counter: int = 0
    unread_count: int = 0
    mention_count: int = 0
    last_read_turn_index: int = 0
    is_archived: bool = False
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceChannelDetailResponse(_CamelModel):
    channel: WorkspaceChannelItem
    response_details: SchemaResponseDetails


class WorkspaceChannelListResponse(_CamelModel):
    workspace_id: UUID
    categories: list[WorkspaceChannelCategoryItem] = Field(default_factory=list)
    items: list[WorkspaceChannelItem] = Field(default_factory=list)
    dms: list[WorkspaceChannelItem] = Field(default_factory=list)
    sidebar_preference: WorkspaceUserSidebarPreferenceItem | None = None
    response_details: SchemaResponseDetails


class CreateThreadRequest(_CamelModel):
    parent_message_id: UUID | None = None
    title: str | None = Field(default=None, max_length=160)
    initial_content: str | None = Field(default=None, max_length=16000)
    ai_mode: ChannelAIMode | None = None
    tags: list[str] = Field(default_factory=list)
    source_document_id: UUID | None = None
    source_document_quote: str | None = Field(default=None, max_length=2000)


class UpdateThreadRequest(_CamelModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    tags: list[str] | None = None
    solved_message_id: UUID | None = None
    clear_solved: bool = False
    pin_solved_to_workspace_memory: bool = False
    is_archived: bool | None = None


class WorkspaceThreadItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    parent_message_id: UUID | None = None
    title: str
    created_by_user_id: UUID
    ai_mode: ChannelAIMode
    turn_counter: int = 0
    tags: list[str] = Field(default_factory=list)
    solved_message_id: UUID | None = None
    source_document_id: UUID | None = None
    source_document_quote: str | None = None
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
# MESSAGES, REACTIONS, PINS, READ CURSORS, ATTACHMENTS & HIL
# =============================================================================


class MessageReactionSummaryItem(_CamelModel):
    emoji: str
    count: int
    reacted_by_me: bool = False
    user_ids: list[UUID] = Field(default_factory=list)


class ToggleReactionRequest(_CamelModel):
    emoji: str = Field(min_length=1, max_length=32)


class ToggleReactionResponse(_CamelModel):
    message_id: UUID
    emoji: str
    added: bool
    reactions: list[MessageReactionSummaryItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceMessageAttachmentItem(_CamelModel):
    id: UUID
    message_id: UUID
    filename: str
    mime_type: str | None = None
    file_size_bytes: int | None = None
    storage_key: str
    download_url: str | None = None
    ingestion_document_id: UUID | None = None
    created_at: datetime


class SendWorkspaceMessageRequest(_CamelModel):
    content: str = Field(min_length=1, max_length=16000)
    thread_id: UUID | None = None
    reply_to_message_id: UUID | None = None
    mentioned_user_ids: list[UUID] = Field(default_factory=list)
    mentioned_role_ids: list[UUID] = Field(default_factory=list)
    mentions_ai: bool | None = None
    model_name: str | None = Field(default=None, max_length=128)
    attachment_ids: list[UUID] = Field(default_factory=list)

    @field_validator("content")
    @classmethod
    def clean_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message content cannot be blank.")
        return cleaned


class EditWorkspaceMessageRequest(_CamelModel):
    content: str = Field(min_length=1, max_length=16000)

    @field_validator("content")
    @classmethod
    def clean_edit_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message content cannot be blank.")
        return cleaned


class RegenerateWorkspaceMessageRequest(_CamelModel):
    model_name: str | None = Field(default=None, max_length=128)


class CancelWorkspaceRunResponse(_CamelModel):
    run_id: UUID
    cancelled: bool = False
    response_details: SchemaResponseDetails


class WorkspaceMessageItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    sender_type: WorkspaceMessageSenderType
    sender_user_id: UUID | None = None
    sender_name: str | None = None
    sender_avatar_url: str | None = None
    reply_to_message_id: UUID | None = None
    content: str
    status: WorkspaceMessageStatus
    turn_index: int
    mentions_ai: bool = False
    mentioned_user_ids: list[str] = Field(default_factory=list)
    mentioned_role_ids: list[str] = Field(default_factory=list)
    edited_at: datetime | None = None
    is_deleted: bool = False
    deleted_at: datetime | None = None
    reactions: list[MessageReactionSummaryItem] = Field(default_factory=list)
    attachments: list[WorkspaceMessageAttachmentItem] = Field(default_factory=list)
    is_pinned: bool = False
    model_name: str | None = None
    is_regenerated: bool = False
    regenerated_from_message_id: UUID | None = None
    regenerated_by_name: str | None = None
    citations_json: list[dict[str, Any]] = Field(default_factory=list)
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class WorkspaceMessageListResponse(_CamelModel):
    channel_id: UUID
    thread_id: UUID | None = None
    items: list[WorkspaceMessageItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceMessageDetailResponse(_CamelModel):
    message: WorkspaceMessageItem
    response_details: SchemaResponseDetails


class WorkspaceSendMessageResponse(_CamelModel):
    message: WorkspaceMessageItem
    ai_engaged: bool = False
    ai_run_id: UUID | None = None
    engagement_reason: str | None = None
    engagement_confidence: float | None = None
    response_details: SchemaResponseDetails


class MarkChannelReadRequest(_CamelModel):
    thread_id: UUID | None = None
    last_read_turn_index: int | None = Field(default=None, ge=0)


class ChannelReadStateResponse(_CamelModel):
    channel_id: UUID
    thread_id: UUID | None = None
    last_read_turn_index: int
    unread_count: int = 0
    response_details: SchemaResponseDetails


class WorkspacePinnedMessageListResponse(_CamelModel):
    channel_id: UUID
    thread_id: UUID | None = None
    items: list[WorkspaceMessageItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


# =============================================================================
# INTERACTIVE TOPIC PULSE & BIDIRECTIONAL CHAT <-> DOC BRIDGE
# =============================================================================


class TopicPulseItem(_CamelModel):
    id: UUID
    stream_id: UUID
    title: str
    summary_brief: str = ""
    turn_count: int = 0
    uncompacted_token_est: int = 0
    last_turn_index: int = 0
    is_active: bool = True
    is_current_focus: bool = False
    last_touched_at: datetime
    sample_message_ids: list[UUID] = Field(default_factory=list)


class TopicPulseListResponse(_CamelModel):
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    topics: list[TopicPulseItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class CatchMeUpResponse(_CamelModel):
    workspace_id: UUID
    channel_id: UUID
    thread_id: UUID | None = None
    since_turn_index: int
    latest_turn_index: int
    missed_message_count: int
    summary_markdown: str
    active_topics: list[TopicPulseItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class PinTopicToWorkspaceMemoryRequest(_CamelModel):
    content: str | None = Field(default=None, max_length=600)
    category: Literal["preference", "rule", "fact", "workflow"] = "fact"
    is_pinned: bool = True


class CreateChannelDocumentRequest(_CamelModel):
    title: str = Field(min_length=1, max_length=255)
    content_text: str = Field(default="")
    thread_id: UUID | None = None
    doc_type: Literal["document", "markdown", "code"] = "document"


class InsertIntoChannelDocumentRequest(_CamelModel):
    markdown_block: str | None = Field(default=None, max_length=30000)
    source_message_id: UUID | None = None
    source_topic_id: UUID | None = None
    heading: str | None = Field(default=None, max_length=200)


class ChannelDocumentItem(_CamelModel):
    id: UUID
    workspace_id: UUID
    channel_id: UUID | None = None
    thread_id: UUID | None = None
    title: str
    doc_type: str
    status: str
    current_version: int
    content_text: str = ""
    owner_user_id: UUID
    created_at: datetime
    updated_at: datetime


class ChannelDocumentDetailResponse(_CamelModel):
    document: ChannelDocumentItem
    response_details: SchemaResponseDetails


class ChannelDocumentListResponse(_CamelModel):
    workspace_id: UUID
    channel_id: UUID
    items: list[ChannelDocumentItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class ChannelKnowledgeDocumentItem(_CamelModel):
    document_id: UUID
    filename: str
    file_type: str
    mime_type: str | None = None
    file_size_bytes: int | None = None
    status: str
    uploaded_by_user_id: UUID | None = None
    uploaded_by_name: str | None = None
    created_at: datetime


class ChannelKnowledgeDocumentListResponse(_CamelModel):
    workspace_id: UUID
    channel_id: UUID
    items: list[ChannelKnowledgeDocumentItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class LinkChannelKnowledgeDocumentsRequest(_CamelModel):
    document_ids: list[UUID] = Field(min_length=1, max_length=25)


class DiscussDocumentQuoteRequest(_CamelModel):
    quote: str = Field(min_length=1, max_length=2000)
    title: str | None = Field(default=None, max_length=160)


class ChannelRoleAccessResponse(_CamelModel):
    channel_id: UUID
    role_ids: list[UUID] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class WorkspaceMessageAttachmentResponse(_CamelModel):
    attachment: WorkspaceMessageAttachmentItem
    response_details: SchemaResponseDetails


class PinTopicToWorkspaceMemoryResponse(_CamelModel):
    memory_id: UUID
    content: str
    response_details: SchemaResponseDetails


# =============================================================================
# HIL APPROVALS, AGENT RUNS & WEBSOCKET ENVELOPE
# =============================================================================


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
    "message_deleted",
    "reaction_updated",
    "pin_updated",
    "thread_created",
    "thread_updated",
    "document_updated",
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
