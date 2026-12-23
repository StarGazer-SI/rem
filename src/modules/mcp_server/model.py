from datetime import datetime
from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from modules.system.authentication.auth_model import User
    from modules.system.rbac.rbac_model import Permission, Role

MCP_SCHEMA = "mcp"


class MCPServerType(str, PyEnum):
    """Deployment origin of an admin-registered MCP server."""

    INTERNAL = "internal"
    SELF_HOSTED = "self_hosted"
    PROVIDER = "provider"


class MCPTransport(str, PyEnum):
    """Network or in-process transport used to communicate with an MCP server."""

    IN_PROCESS = "in_process"
    STREAMABLE_HTTP = "streamable_http"
    SSE = "sse"


class MCPAuthType(str, PyEnum):
    """Authentication mechanism required for user connections to an MCP server."""

    NONE = "none"
    API_KEY = "api_key"
    BEARER_TOKEN = "bearer_token"
    OAUTH2 = "oauth2"


class MCPToolRisk(str, PyEnum):
    """Risk classification of an MCP tool for HIL governance."""

    READ_ONLY = "read_only"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


class MCPApprovalMode(str, PyEnum):
    """Execution approval policy applied when an agent invokes an MCP tool."""

    AUTO_APPROVE = "auto_approve"
    REQUIRE_HIL = "require_hil"
    DISABLED = "disabled"


class MCPConnectionStatus(str, PyEnum):
    """Health/lifecycle status of a user's MCP connection."""

    CONNECTED = "connected"
    EXPIRED = "expired"
    REVOKED = "revoked"
    ERROR = "error"


class MCPAccessScope(str, PyEnum):
    """Distribution visibility policy for an MCP server or individual tool."""

    SHARED_DEFAULT = "shared_default"
    ASSIGNED_ONLY = "assigned_only"


SERVER_TYPE_ENUM = SAEnum(
    MCPServerType,
    name="server_type_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
TRANSPORT_ENUM = SAEnum(
    MCPTransport,
    name="transport_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
AUTH_TYPE_ENUM = SAEnum(
    MCPAuthType,
    name="auth_type_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
TOOL_RISK_ENUM = SAEnum(
    MCPToolRisk,
    name="tool_risk_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
APPROVAL_MODE_ENUM = SAEnum(
    MCPApprovalMode,
    name="approval_mode_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CONNECTION_STATUS_ENUM = SAEnum(
    MCPConnectionStatus,
    name="connection_status_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
ACCESS_SCOPE_ENUM = SAEnum(
    MCPAccessScope,
    name="access_scope_enum",
    schema=MCP_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class MCPServer(Base, TimestampMixin):
    """Admin-registered catalog of approved internal, self-hosted, and provider MCP servers."""

    __tablename__ = "mcp_servers"
    __table_args__ = (
        UniqueConstraint("slug", name="uq_mcp_servers_slug"),
        CheckConstraint(
            "transport = 'in_process' OR endpoint_url IS NOT NULL",
            name="endpoint_url_required",
        ),
        Index("ix_mcp_servers_type_active", "server_type", "is_active"),
        Index("ix_mcp_servers_req_perm", "required_permission_id"),
        Index("ix_mcp_servers_reg_by", "registered_by_user_id"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    slug: Mapped[str] = mapped_column(String(80), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)
    server_type: Mapped[MCPServerType] = mapped_column(SERVER_TYPE_ENUM, nullable=False)
    transport: Mapped[MCPTransport] = mapped_column(TRANSPORT_ENUM, nullable=False)
    endpoint_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    auth_type: Mapped[MCPAuthType] = mapped_column(
        AUTH_TYPE_ENUM,
        default=MCPAuthType.NONE,
        server_default=text("'none'"),
        nullable=False,
    )
    oauth_config_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    required_permission_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("rbac.permissions.id", ondelete="SET NULL"),
        nullable=True,
    )
    registered_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    access_scope: Mapped[MCPAccessScope] = mapped_column(
        ACCESS_SCOPE_ENUM,
        default=MCPAccessScope.SHARED_DEFAULT,
        server_default=text("'shared_default'"),
        nullable=False,
    )
    last_synced_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Relationships
    required_permission: Mapped["Permission | None"] = relationship(
        "Permission",
        foreign_keys=[required_permission_id],
        viewonly=True,
    )
    registered_by: Mapped["User | None"] = relationship(
        "User",
        foreign_keys=[registered_by_user_id],
        viewonly=True,
    )
    tools: Mapped[list["MCPTool"]] = relationship(
        "MCPTool",
        back_populates="server",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    user_connections: Mapped[list["UserMCPConnection"]] = relationship(
        "UserMCPConnection",
        back_populates="server",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assignments: Mapped[list["MCPServerAssignment"]] = relationship(
        "MCPServerAssignment",
        back_populates="server",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MCPTool(Base, TimestampMixin):
    """Synced catalog of individual tools exposed by an admin-registered MCP server."""

    __tablename__ = "mcp_tools"
    __table_args__ = (
        UniqueConstraint("server_id", "tool_name", name="uq_mcp_tools_server_name"),
        Index("ix_mcp_tools_risk", "risk_level"),
        Index("ix_mcp_tools_req_perm", "required_permission_id"),
        Index("ix_mcp_tools_server_enabled", "server_id", "is_enabled_globally"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    server_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.mcp_servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    input_schema: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    risk_level: Mapped[MCPToolRisk] = mapped_column(
        TOOL_RISK_ENUM,
        default=MCPToolRisk.READ_ONLY,
        server_default=text("'read_only'"),
        nullable=False,
    )
    default_approval_mode: Mapped[MCPApprovalMode] = mapped_column(
        APPROVAL_MODE_ENUM,
        default=MCPApprovalMode.REQUIRE_HIL,
        server_default=text("'require_hil'"),
        nullable=False,
    )
    required_permission_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("rbac.permissions.id", ondelete="SET NULL"),
        nullable=True,
    )
    is_enabled_globally: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    access_scope: Mapped[MCPAccessScope] = mapped_column(
        ACCESS_SCOPE_ENUM,
        default=MCPAccessScope.SHARED_DEFAULT,
        server_default=text("'shared_default'"),
        nullable=False,
    )

    # Relationships
    server: Mapped["MCPServer"] = relationship("MCPServer", back_populates="tools")
    required_permission: Mapped["Permission | None"] = relationship(
        "Permission",
        foreign_keys=[required_permission_id],
        viewonly=True,
    )
    user_policies: Mapped[list["UserToolPolicy"]] = relationship(
        "UserToolPolicy",
        back_populates="tool",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    assignments: Mapped[list["MCPToolAssignment"]] = relationship(
        "MCPToolAssignment",
        back_populates="tool",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class UserMCPConnection(Base, TimestampMixin):
    """Per-user plug-in binding and envelope-encrypted credentials for an approved MCP server."""

    __tablename__ = "user_mcp_connections"
    __table_args__ = (
        UniqueConstraint("user_id", "server_id", name="uq_user_mcp_conn_user_server"),
        Index("ix_mcp_uconn_user_status", "user_id", "status"),
        Index("ix_mcp_uconn_server", "server_id"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    server_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.mcp_servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[MCPConnectionStatus] = mapped_column(
        CONNECTION_STATUS_ENUM,
        default=MCPConnectionStatus.CONNECTED,
        server_default=text("'connected'"),
        nullable=False,
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    encrypted_credentials: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    key_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    token_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    external_account_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Relationships
    user: Mapped["User"] = relationship("User", foreign_keys=[user_id], viewonly=True)
    server: Mapped["MCPServer"] = relationship("MCPServer", back_populates="user_connections")
    tool_policies: Mapped[list["UserToolPolicy"]] = relationship(
        "UserToolPolicy",
        back_populates="connection",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class UserToolPolicy(Base, TimestampMixin):
    """Per-user tool availability switch and HIL approval mode override."""

    __tablename__ = "user_tool_policies"
    __table_args__ = (
        UniqueConstraint("user_id", "tool_id", name="uq_user_tool_policy_user_tool"),
        Index("ix_mcp_utp_user_enabled", "user_id", "is_enabled"),
        Index("ix_mcp_utp_conn", "connection_id"),
        Index("ix_mcp_utp_tool", "tool_id"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    connection_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.user_mcp_connections.id", ondelete="CASCADE"),
        nullable=False,
    )
    tool_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.mcp_tools.id", ondelete="CASCADE"),
        nullable=False,
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    approval_mode: Mapped[MCPApprovalMode] = mapped_column(
        APPROVAL_MODE_ENUM,
        default=MCPApprovalMode.REQUIRE_HIL,
        server_default=text("'require_hil'"),
        nullable=False,
    )

    # Relationships
    user: Mapped["User"] = relationship("User", foreign_keys=[user_id], viewonly=True)
    connection: Mapped["UserMCPConnection"] = relationship(
        "UserMCPConnection",
        back_populates="tool_policies",
    )
    tool: Mapped["MCPTool"] = relationship("MCPTool", back_populates="user_policies")


class MCPServerAssignment(Base, TimestampMixin):
    """Explicit individual-user or role assignment granting access to an MCP server."""

    __tablename__ = "mcp_server_assignments"
    __table_args__ = (
        CheckConstraint(
            "(user_id IS NOT NULL AND role_id IS NULL) OR (user_id IS NULL AND role_id IS NOT NULL)",
            name="mcp_srv_assign_single_target",
        ),
        Index(
            "uq_mcp_srv_assign_server_user",
            "server_id",
            "user_id",
            unique=True,
            postgresql_where=text("user_id IS NOT NULL"),
        ),
        Index(
            "uq_mcp_srv_assign_server_role",
            "server_id",
            "role_id",
            unique=True,
            postgresql_where=text("role_id IS NOT NULL"),
        ),
        Index("ix_mcp_srv_assign_server", "server_id"),
        Index("ix_mcp_srv_assign_user", "user_id"),
        Index("ix_mcp_srv_assign_role", "role_id"),
        Index("ix_mcp_srv_assign_assigned_by", "assigned_by_user_id"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    server_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.mcp_servers.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
    )
    role_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("rbac.roles.id", ondelete="CASCADE"),
        nullable=True,
    )
    assigned_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Relationships
    server: Mapped["MCPServer"] = relationship("MCPServer", back_populates="assignments")
    user: Mapped["User | None"] = relationship("User", foreign_keys=[user_id], viewonly=True)
    role: Mapped["Role | None"] = relationship("Role", foreign_keys=[role_id], viewonly=True)
    assigned_by: Mapped["User | None"] = relationship(
        "User", foreign_keys=[assigned_by_user_id], viewonly=True
    )


class MCPToolAssignment(Base, TimestampMixin):
    """Explicit individual-user or role assignment granting access to an individual MCP tool."""

    __tablename__ = "mcp_tool_assignments"
    __table_args__ = (
        CheckConstraint(
            "(user_id IS NOT NULL AND role_id IS NULL) OR (user_id IS NULL AND role_id IS NOT NULL)",
            name="mcp_tool_assign_single_target",
        ),
        Index(
            "uq_mcp_tool_assign_tool_user",
            "tool_id",
            "user_id",
            unique=True,
            postgresql_where=text("user_id IS NOT NULL"),
        ),
        Index(
            "uq_mcp_tool_assign_tool_role",
            "tool_id",
            "role_id",
            unique=True,
            postgresql_where=text("role_id IS NOT NULL"),
        ),
        Index("ix_mcp_tool_assign_tool", "tool_id"),
        Index("ix_mcp_tool_assign_user", "user_id"),
        Index("ix_mcp_tool_assign_role", "role_id"),
        Index("ix_mcp_tool_assign_assigned_by", "assigned_by_user_id"),
        {"schema": MCP_SCHEMA},
    )

    id: Mapped[uuid_pk]
    tool_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MCP_SCHEMA}.mcp_tools.id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=True,
    )
    role_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("rbac.roles.id", ondelete="CASCADE"),
        nullable=True,
    )
    assigned_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Relationships
    tool: Mapped["MCPTool"] = relationship("MCPTool", back_populates="assignments")
    user: Mapped["User | None"] = relationship("User", foreign_keys=[user_id], viewonly=True)
    role: Mapped["Role | None"] = relationship("Role", foreign_keys=[role_id], viewonly=True)
    assigned_by: Mapped["User | None"] = relationship(
        "User", foreign_keys=[assigned_by_user_id], viewonly=True
    )


__all__ = [
    "MCP_SCHEMA",
    "MCPServerType",
    "MCPTransport",
    "MCPAuthType",
    "MCPToolRisk",
    "MCPApprovalMode",
    "MCPConnectionStatus",
    "MCPAccessScope",
    "MCPServer",
    "MCPTool",
    "UserMCPConnection",
    "UserToolPolicy",
    "MCPServerAssignment",
    "MCPToolAssignment",
]
