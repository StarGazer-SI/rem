from datetime import datetime, timezone
from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from modules.mcp_server.model import MCPServer
    from modules.system.authentication.auth_model import User

WORKSPACE_SCHEMA = "workspace"


class WorkspaceRole(str, PyEnum):
    """Workspace-scoped membership role (independent of global system RBAC)."""

    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"


class ChannelVisibility(str, PyEnum):
    """Channel access policy inside a workspace."""

    PUBLIC = "public"
    PRIVATE = "private"


class ChannelType(str, PyEnum):
    """Functional type of a workspace channel."""

    TEXT = "text"
    ANNOUNCEMENT = "announcement"
    FORUM = "forum"
    DM = "dm"


class WorkspacePermission(str, PyEnum):
    """Granular permission flags assignable to Discord-style Workspace custom roles."""

    MANAGE_WORKSPACE = "manage_workspace"
    MANAGE_CHANNELS = "manage_channels"
    MANAGE_ROLES = "manage_roles"
    MANAGE_AI_RULES = "manage_ai_rules"
    APPROVE_HIL = "approve_hil"
    PIN_MESSAGES = "pin_messages"
    DELETE_ANY_MESSAGE = "delete_any_message"
    MANAGE_KNOWLEDGE = "manage_knowledge"
    POST_ANNOUNCEMENTS = "post_announcements"
    MANAGE_INVITES = "manage_invites"


ALL_WORKSPACE_PERMISSIONS: tuple[str, ...] = tuple(p.value for p in WorkspacePermission)


class ChannelAIMode(str, PyEnum):
    """Controls how the AI participates in a workspace channel or thread."""

    AUTO_ASSIST = "auto_assist"
    MENTION_ONLY = "mention_only"


class WorkspaceMessageSenderType(str, PyEnum):
    """Author type for a workspace chat message."""

    HUMAN = "human"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class WorkspaceMessageStatus(str, PyEnum):
    """Delivery/generation lifecycle status for a workspace message."""

    STREAMING = "streaming"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkspaceRunStatus(str, PyEnum):
    """Execution lifecycle status for a serialized workspace AI run."""

    QUEUED = "queued"
    RUNNING = "running"
    WAITING_HIL = "waiting_hil"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkspaceHILStatus(str, PyEnum):
    """Approval lifecycle state for a workspace agent HIL request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


WORKSPACE_ROLE_ENUM = SAEnum(
    WorkspaceRole,
    name="workspace_role_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CHANNEL_VISIBILITY_ENUM = SAEnum(
    ChannelVisibility,
    name="channel_visibility_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CHANNEL_TYPE_ENUM = SAEnum(
    ChannelType,
    name="channel_type_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CHANNEL_AI_MODE_ENUM = SAEnum(
    ChannelAIMode,
    name="channel_ai_mode_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
WS_MESSAGE_SENDER_ENUM = SAEnum(
    WorkspaceMessageSenderType,
    name="ws_message_sender_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
WS_MESSAGE_STATUS_ENUM = SAEnum(
    WorkspaceMessageStatus,
    name="ws_message_status_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
WS_RUN_STATUS_ENUM = SAEnum(
    WorkspaceRunStatus,
    name="ws_run_status_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
WS_HIL_STATUS_ENUM = SAEnum(
    WorkspaceHILStatus,
    name="ws_hil_status_enum",
    schema=WORKSPACE_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class Workspace(Base, TimestampMixin):
    """Collaborative multi-user team workspace owning Discord-style channels, threads, and shared AI memory."""

    __tablename__ = "workspaces"
    __table_args__ = (
        UniqueConstraint("slug", name="uq_workspaces_slug"),
        Index("ix_ws_created_by", "created_by_user_id"),
        Index("ix_ws_archived", "is_archived"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    slug: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    default_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_archived: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )

    members: Mapped[list["WorkspaceMember"]] = relationship(
        "WorkspaceMember",
        back_populates="workspace",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    channels: Mapped[list["WorkspaceChannel"]] = relationship(
        "WorkspaceChannel",
        back_populates="workspace",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class WorkspaceMember(Base, TimestampMixin):
    """Membership & role binding connecting a user to a workspace."""

    __tablename__ = "workspace_members"
    __table_args__ = (
        UniqueConstraint("workspace_id", "user_id", name="uq_ws_member_workspace_user"),
        Index("ix_ws_members_user", "user_id"),
        Index("ix_ws_members_ws_role", "workspace_id", "role"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[WorkspaceRole] = mapped_column(
        WORKSPACE_ROLE_ENUM,
        default=WorkspaceRole.MEMBER,
        server_default=text("'member'"),
        nullable=False,
    )
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )

    workspace: Mapped["Workspace"] = relationship("Workspace", back_populates="members")
    user: Mapped["User"] = relationship("User", foreign_keys=[user_id], viewonly=True)


class WorkspaceChannel(Base, TimestampMixin):
    """Discord-style channel inside a workspace (public or private) with configurable AI participation mode."""

    __tablename__ = "channels"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_ws_channels_workspace_name"),
        CheckConstraint("turn_counter >= 0", name="ws_channel_turn_counter_non_negative"),
        Index("ix_ws_channels_workspace_archived", "workspace_id", "is_archived"),
        Index("ix_ws_channels_last_msg", "workspace_id", desc("last_message_at")),
        Index("ix_ws_channels_category_order", "workspace_id", "category_id", "sort_order"),
        Index(
            "ix_ws_channels_dm_key",
            "workspace_id",
            "dm_key",
            unique=True,
            postgresql_where=text("dm_key IS NOT NULL"),
        ),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    category_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channel_categories.id", ondelete="SET NULL"),
        nullable=True,
    )
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)
    custom_instructions: Mapped[str | None] = mapped_column(Text, nullable=True)
    channel_type: Mapped[ChannelType] = mapped_column(
        CHANNEL_TYPE_ENUM,
        default=ChannelType.TEXT,
        server_default=text("'text'"),
        nullable=False,
    )
    visibility: Mapped[ChannelVisibility] = mapped_column(
        CHANNEL_VISIBILITY_ENUM,
        default=ChannelVisibility.PUBLIC,
        server_default=text("'public'"),
        nullable=False,
    )
    ai_mode: Mapped[ChannelAIMode] = mapped_column(
        CHANNEL_AI_MODE_ENUM,
        default=ChannelAIMode.AUTO_ASSIST,
        server_default=text("'auto_assist'"),
        nullable=False,
    )
    sort_order: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    dm_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    available_tags: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    created_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    turn_counter: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    is_archived: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    workspace: Mapped["Workspace"] = relationship("Workspace", back_populates="channels")
    channel_members: Mapped[list["WorkspaceChannelMember"]] = relationship(
        "WorkspaceChannelMember",
        back_populates="channel",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    threads: Mapped[list["WorkspaceThread"]] = relationship(
        "WorkspaceThread",
        back_populates="channel",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class WorkspaceChannelMember(Base, TimestampMixin):
    """Explicit member list granting access to private channels inside a workspace."""

    __tablename__ = "channel_members"
    __table_args__ = (
        UniqueConstraint("channel_id", "user_id", name="uq_ws_channel_member_channel_user"),
        Index("ix_ws_channel_members_user", "user_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    added_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )

    channel: Mapped["WorkspaceChannel"] = relationship(
        "WorkspaceChannel", back_populates="channel_members"
    )


class WorkspaceThread(Base, TimestampMixin):
    """Discord-style reply thread anchored to a channel message with its own Topic Buckets."""

    __tablename__ = "threads"
    __table_args__ = (
        CheckConstraint("turn_counter >= 0", name="ws_thread_turn_counter_non_negative"),
        Index("ix_ws_threads_channel_last_msg", "channel_id", desc("last_message_at")),
        Index("ix_ws_threads_parent_msg", "parent_message_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            f"{WORKSPACE_SCHEMA}.messages.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_ws_threads_parent_message_id",
        ),
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    created_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    ai_mode: Mapped[ChannelAIMode] = mapped_column(
        CHANNEL_AI_MODE_ENUM,
        default=ChannelAIMode.AUTO_ASSIST,
        server_default=text("'auto_assist'"),
        nullable=False,
    )
    turn_counter: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    tags: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    solved_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            f"{WORKSPACE_SCHEMA}.messages.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_ws_threads_solved_message_id",
        ),
        nullable=True,
    )
    source_document_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.workspace_documents.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_document_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_archived: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    channel: Mapped["WorkspaceChannel"] = relationship("WorkspaceChannel", back_populates="threads")


class WorkspaceMessage(Base, TimestampMixin):
    """Persisted human, assistant, or system message in a workspace channel or thread."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("turn_index >= 1", name="ws_msg_turn_index_positive"),
        Index(
            "ix_ws_messages_channel_thread_created",
            "channel_id",
            "thread_id",
            desc("created_at"),
        ),
        Index(
            "ix_ws_messages_channel_thread_turn",
            "channel_id",
            "thread_id",
            desc("turn_index"),
        ),
        Index("ix_ws_messages_workspace", "workspace_id"),
        Index("ix_ws_messages_sender", "sender_user_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    sender_type: Mapped[WorkspaceMessageSenderType] = mapped_column(
        WS_MESSAGE_SENDER_ENUM,
        default=WorkspaceMessageSenderType.HUMAN,
        server_default=text("'human'"),
        nullable=False,
    )
    sender_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    reply_to_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    content: Mapped[str] = mapped_column(Text, default="", server_default=text("''"), nullable=False)
    status: Mapped[WorkspaceMessageStatus] = mapped_column(
        WS_MESSAGE_STATUS_ENUM,
        default=WorkspaceMessageStatus.COMPLETED,
        server_default=text("'completed'"),
        nullable=False,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    mentions_ai: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    mentioned_user_ids: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    mentioned_role_ids: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    edited_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    is_deleted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )


class WorkspaceAgentRun(Base, TimestampMixin):
    """Execution ledger for a serialized AI turn inside a workspace channel or thread."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("ix_ws_runs_stream_status", "channel_id", "thread_id", "status"),
        Index("ix_ws_runs_workspace", "workspace_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    trigger_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    response_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    triggered_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    trigger_source: Mapped[str] = mapped_column(String(32), nullable=False)
    trigger_confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    route: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[WorkspaceRunStatus] = mapped_column(
        WS_RUN_STATUS_ENUM,
        default=WorkspaceRunStatus.QUEUED,
        server_default=text("'queued'"),
        nullable=False,
    )
    router_reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    checkpoint_state: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WorkspaceHILApproval(Base, TimestampMixin):
    """Multi-user HIL gate approvable ONLY by `assigned_to_user_id` or a Workspace Admin/Owner."""

    __tablename__ = "hil_approvals"
    __table_args__ = (
        Index("ix_ws_hil_stream_status", "channel_id", "thread_id", "status"),
        Index("ix_ws_hil_assigned", "assigned_to_user_id", "status"),
        Index("ix_ws_hil_run", "run_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    run_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.agent_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    assigned_to_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    decided_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    tool_name: Mapped[str] = mapped_column(String(160), nullable=False)
    action_summary: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    status: Mapped[WorkspaceHILStatus] = mapped_column(
        WS_HIL_STATUS_ENUM,
        default=WorkspaceHILStatus.PENDING,
        server_default=text("'pending'"),
        nullable=False,
    )
    user_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WorkspaceMCPConnection(Base, TimestampMixin):
    """Workspace-level shared external MCP server connection (governed by triggering user RBAC)."""

    __tablename__ = "mcp_connections"
    __table_args__ = (
        UniqueConstraint("workspace_id", "mcp_server_id", name="uq_ws_mcp_conn_ws_server"),
        Index("ix_ws_mcp_conn_workspace", "workspace_id", "is_enabled"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    mcp_server_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("mcp.mcp_servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    configured_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    encrypted_credentials: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    is_enabled: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )

    mcp_server: Mapped["MCPServer"] = relationship("MCPServer", viewonly=True)


class WorkspaceCustomRole(Base, TimestampMixin):
    """Discord-style custom named role with badge color, priority rank, and granular permissions."""

    __tablename__ = "custom_roles"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_ws_custom_roles_ws_name"),
        Index("ix_ws_custom_roles_ws_pos", "workspace_id", desc("position")),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    color: Mapped[str] = mapped_column(
        String(16),
        default="#6366f1",
        server_default=text("'#6366f1'"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    is_default: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    is_mentionable: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    permissions: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )


class WorkspaceMemberRole(Base, TimestampMixin):
    """Many-to-many assignment linking WorkspaceMembers to custom roles."""

    __tablename__ = "member_roles"
    __table_args__ = (
        UniqueConstraint("member_id", "role_id", name="uq_ws_member_roles_member_role"),
        Index("ix_ws_member_roles_workspace", "workspace_id"),
        Index("ix_ws_member_roles_role", "role_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    member_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspace_members.id", ondelete="CASCADE"),
        nullable=False,
    )
    role_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.custom_roles.id", ondelete="CASCADE"),
        nullable=False,
    )


class WorkspaceChannelRoleAccess(Base, TimestampMixin):
    """Role-based access grant for private channels (e.g. @Finance -> #finance-ops)."""

    __tablename__ = "channel_role_access"
    __table_args__ = (
        UniqueConstraint("channel_id", "role_id", name="uq_ws_channel_role_access"),
        Index("ix_ws_channel_role_access_role", "role_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    role_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.custom_roles.id", ondelete="CASCADE"),
        nullable=False,
    )


class WorkspaceInvite(Base, TimestampMixin):
    """Shareable invite code with optional expiry, max-uses cap, and default custom role."""

    __tablename__ = "invites"
    __table_args__ = (
        UniqueConstraint("code", name="uq_ws_invites_code"),
        CheckConstraint("uses_count >= 0", name="ws_invite_uses_non_negative"),
        Index("ix_ws_invites_workspace", "workspace_id", "is_revoked"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    code: Mapped[str] = mapped_column(String(32), nullable=False)
    created_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    default_role_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.custom_roles.id", ondelete="SET NULL"),
        nullable=True,
    )
    max_uses: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uses_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    is_revoked: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )


class WorkspaceChannelCategory(Base, TimestampMixin):
    """Collapsible channel folder/category with admin-controlled workspace default sort_order."""

    __tablename__ = "channel_categories"
    __table_args__ = (
        UniqueConstraint("workspace_id", "name", name="uq_ws_categories_ws_name"),
        Index("ix_ws_categories_ws_order", "workspace_id", "sort_order"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    sort_order: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    is_collapsed_default: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )


class WorkspaceUserSidebarPreference(Base, TimestampMixin):
    """Per-user drag-and-drop sidebar ordering override (strictly scoped to one user account)."""

    __tablename__ = "user_sidebar_preferences"
    __table_args__ = (
        UniqueConstraint("workspace_id", "user_id", name="uq_ws_sidebar_pref_ws_user"),
        Index("ix_ws_sidebar_pref_user", "user_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    category_order: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    channel_orders: Mapped[dict[str, list[str]]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    dm_order: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )
    collapsed_category_ids: Mapped[list[str]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )


class WorkspaceMessageReaction(Base, TimestampMixin):
    """Emoji reaction on a workspace message."""

    __tablename__ = "message_reactions"
    __table_args__ = (
        UniqueConstraint("message_id", "user_id", "emoji", name="uq_ws_reaction_msg_user_emoji"),
        Index("ix_ws_reactions_message", "message_id"),
        Index("ix_ws_reactions_channel", "channel_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    emoji: Mapped[str] = mapped_column(String(32), nullable=False)


class WorkspacePinnedMessage(Base, TimestampMixin):
    """Pinned message inside a workspace channel or thread."""

    __tablename__ = "pinned_messages"
    __table_args__ = (
        UniqueConstraint("channel_id", "message_id", name="uq_ws_pinned_channel_msg"),
        Index("ix_ws_pinned_channel_thread", "channel_id", "thread_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    pinned_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )


class WorkspaceChannelReadState(Base, TimestampMixin):
    """Per-user last-read cursor for computing unread counts, mention badges, and Catch-Me-Up windows."""

    __tablename__ = "channel_read_states"
    __table_args__ = (
        CheckConstraint("last_read_turn_index >= 0", name="ws_read_turn_non_negative"),
        Index(
            "ix_ws_read_state_channel_user",
            "channel_id",
            "user_id",
            unique=True,
            postgresql_where=text("thread_id IS NULL"),
        ),
        Index(
            "ix_ws_read_state_thread_user",
            "thread_id",
            "user_id",
            unique=True,
            postgresql_where=text("thread_id IS NOT NULL"),
        ),
        Index("ix_ws_read_state_ws_user", "workspace_id", "user_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    last_read_turn_index: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    last_read_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )


class WorkspaceMessageAttachment(Base, TimestampMixin):
    """S3-backed file/image attachment on a workspace message with optional Knowledge indexing hook."""

    __tablename__ = "message_attachments"
    __table_args__ = (
        Index("ix_ws_attachments_message", "message_id"),
        Index("ix_ws_attachments_workspace", "workspace_id"),
        {"schema": WORKSPACE_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{WORKSPACE_SCHEMA}.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    uploaded_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    ingestion_document_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.documents.id", ondelete="SET NULL"),
        nullable=True,
    )


__all__ = [
    "WORKSPACE_SCHEMA",
    "WorkspaceRole",
    "ChannelVisibility",
    "ChannelType",
    "ChannelAIMode",
    "WorkspacePermission",
    "ALL_WORKSPACE_PERMISSIONS",
    "WorkspaceMessageSenderType",
    "WorkspaceMessageStatus",
    "WorkspaceRunStatus",
    "WorkspaceHILStatus",
    "Workspace",
    "WorkspaceMember",
    "WorkspaceChannel",
    "WorkspaceChannelMember",
    "WorkspaceThread",
    "WorkspaceMessage",
    "WorkspaceAgentRun",
    "WorkspaceHILApproval",
    "WorkspaceMCPConnection",
    "WorkspaceCustomRole",
    "WorkspaceMemberRole",
    "WorkspaceChannelRoleAccess",
    "WorkspaceInvite",
    "WorkspaceChannelCategory",
    "WorkspaceUserSidebarPreference",
    "WorkspaceMessageReaction",
    "WorkspacePinnedMessage",
    "WorkspaceChannelReadState",
    "WorkspaceMessageAttachment",
]
