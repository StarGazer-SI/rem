from datetime import datetime
import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

from base.schema import BaseSchema
from modules.mcp_server.model import (
    MCPAccessScope,
    MCPApprovalMode,
    MCPAuthType,
    MCPConnectionStatus,
    MCPServerType,
    MCPToolRisk,
    MCPTransport,
)
from utils.schema_response import SchemaResponseDetails

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,79}$")


# =====================================================================
# Admin MCP Server & Tool Governance DTOs (BaseSchema -> camelCase JSON)
# =====================================================================


class CreateMCPServerRequest(BaseSchema):
    """Admin payload to register a new internal, self-hosted, or provider MCP server."""

    slug: str = Field(
        min_length=2,
        max_length=80,
        description="Unique lowercase identifier slug (e.g. 'slack-mcp', 'jira-cloud').",
    )
    name: str = Field(min_length=1, max_length=120, description="Display name.")
    description: str | None = Field(default=None, max_length=500)
    server_type: MCPServerType
    transport: MCPTransport
    endpoint_url: str | None = Field(default=None, max_length=512)
    auth_type: MCPAuthType = Field(default=MCPAuthType.NONE)
    oauth_config_json: dict[str, Any] | None = Field(default=None)
    required_permission_id: UUID | None = Field(
        default=None,
        description="Optional `rbac.permissions.id` required to connect/use this server.",
    )
    access_scope: MCPAccessScope | None = Field(
        default=None,
        description=(
            "Distribution policy ('shared_default' | 'assigned_only'). "
            "Defaults to 'shared_default' for internal servers and 'assigned_only' for external servers."
        ),
    )
    is_active: bool = Field(default=True)

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _SLUG_RE.match(cleaned):
            raise ValueError(
                "slug must be 2-80 lowercase letters, digits, hyphens, or underscores."
            )
        return cleaned

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Server name must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def check_transport_endpoint(self) -> "CreateMCPServerRequest":
        if self.transport != MCPTransport.IN_PROCESS and not (
            self.endpoint_url and self.endpoint_url.strip()
        ):
            raise ValueError(
                "endpoint_url is required unless transport is 'in_process'."
            )
        return self


class UpdateMCPServerRequest(BaseSchema):
    """Admin partial update payload for an MCP server."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    endpoint_url: str | None = Field(default=None, max_length=512)
    auth_type: MCPAuthType | None = Field(default=None)
    oauth_config_json: dict[str, Any] | None = Field(default=None)
    required_permission_id: UUID | None = Field(default=None)
    access_scope: MCPAccessScope | None = Field(default=None)
    is_active: bool | None = Field(default=None)

    @field_validator("name")
    @classmethod
    def clean_optional_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Server name must not be blank.")
        return cleaned


class UpdateMCPToolRequest(BaseSchema):
    """Admin governance update for a synced MCP tool."""

    display_name: str | None = Field(default=None, max_length=128)
    risk_level: MCPToolRisk | None = Field(default=None)
    default_approval_mode: MCPApprovalMode | None = Field(default=None)
    required_permission_id: UUID | None = Field(default=None)
    access_scope: MCPAccessScope | None = Field(default=None)
    is_enabled_globally: bool | None = Field(default=None)


class MCPToolResponse(BaseSchema):
    """Client/admin metadata representation of a synced MCP tool (zero secrets, no internal tool_name)."""

    id: UUID
    server_id: UUID
    display_name: str
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    risk_level: MCPToolRisk
    default_approval_mode: MCPApprovalMode
    required_permission_id: UUID | None = None
    required_permission_code: str | None = None
    access_scope: MCPAccessScope = MCPAccessScope.SHARED_DEFAULT
    assigned_user_count: int = 0
    assigned_role_count: int = 0
    is_enabled_globally: bool
    created_at: datetime
    updated_at: datetime


class MCPServerResponse(BaseSchema):
    """Public/admin representation of a registered MCP server."""

    id: UUID
    slug: str
    name: str
    description: str | None = None
    server_type: MCPServerType
    transport: MCPTransport
    endpoint_url: str | None = None
    auth_type: MCPAuthType
    required_permission_id: UUID | None = None
    required_permission_code: str | None = None
    registered_by_user_id: UUID | None = None
    access_scope: MCPAccessScope = MCPAccessScope.SHARED_DEFAULT
    assigned_user_count: int = 0
    assigned_role_count: int = 0
    is_active: bool
    last_synced_at: datetime | None = None
    tool_count: int = 0
    created_at: datetime
    updated_at: datetime


class MCPServerDetailResponse(BaseSchema):
    server: MCPServerResponse
    tools: list[MCPToolResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class MCPServerListResponse(BaseSchema):
    servers: list[MCPServerResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class MCPToolDetailResponse(BaseSchema):
    tool: MCPToolResponse
    response_details: SchemaResponseDetails


class SyncToolsResponse(BaseSchema):
    server_id: UUID
    synced_count: int = Field(ge=0)
    tools: list[MCPToolResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DeleteMCPResourceResponse(BaseSchema):
    deleted: bool = True
    resource_id: UUID
    response_details: SchemaResponseDetails


class UpsertMCPAssignmentsRequest(BaseSchema):
    """Admin payload to assign an MCP server or individual tool to specific users and/or roles."""

    mode: Literal["replace", "add"] = Field(
        default="replace",
        description="'replace' sets the exact assigned targets; 'add' appends targets idempotently.",
    )
    user_ids: list[UUID] = Field(default_factory=list)
    role_ids: list[UUID] = Field(default_factory=list)


class MCPAssignmentItemResponse(BaseSchema):
    """Serialized individual-user or role assignment on an MCP server or tool."""

    id: UUID
    target_type: Literal["user", "role"]
    user_id: UUID | None = None
    username: str | None = None
    email: str | None = None
    role_id: UUID | None = None
    role_name: str | None = None
    assigned_by_user_id: UUID | None = None
    created_at: datetime


class MCPServerAssignmentsResponse(BaseSchema):
    server_id: UUID
    access_scope: MCPAccessScope
    assignments: list[MCPAssignmentItemResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class MCPToolAssignmentsResponse(BaseSchema):
    tool_id: UUID
    server_id: UUID
    display_name: str
    access_scope: MCPAccessScope
    assignments: list[MCPAssignmentItemResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


# =====================================================================
# User Catalog, Connections & Per-Tool Policies (ZERO Secrets Returned)
# =====================================================================


class UserCatalogServerItem(BaseSchema):
    """Authorized MCP server entry shown to a user in GET /api/private/mcp/catalog."""

    server: MCPServerResponse
    tools: list[MCPToolResponse] = Field(default_factory=list)
    is_connected: bool = False
    connection_id: UUID | None = None


class UserCatalogResponse(BaseSchema):
    servers: list[UserCatalogServerItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class CreateMCPConnectionRequest(BaseSchema):
    """User payload to plug personal credentials into an authorized MCP server."""

    server_id: UUID
    api_key: SecretStr | None = Field(default=None)
    bearer_token: SecretStr | None = Field(default=None)
    oauth_tokens: dict[str, Any] | None = Field(default=None)
    token_expires_at: datetime | None = Field(default=None)
    external_account_label: str | None = Field(default=None, max_length=255)


class UpdateMCPConnectionRequest(BaseSchema):
    """User payload to toggle connection state or rotate credentials."""

    is_enabled: bool | None = Field(default=None)
    api_key: SecretStr | None = Field(default=None)
    bearer_token: SecretStr | None = Field(default=None)
    oauth_tokens: dict[str, Any] | None = Field(default=None)
    token_expires_at: datetime | None = Field(default=None)
    external_account_label: str | None = Field(default=None, max_length=255)


class UpsertUserToolPolicyRequest(BaseSchema):
    """User payload to enable/disable a specific tool or set its HIL approval mode."""

    is_enabled: bool = Field(default=True)
    approval_mode: MCPApprovalMode = Field(default=MCPApprovalMode.REQUIRE_HIL)


class UserToolPolicyResponse(BaseSchema):
    """Per-user tool enablement & HIL policy (never exposes internal tool_name)."""

    id: UUID
    user_id: UUID
    connection_id: UUID
    tool_id: UUID
    display_name: str | None = None
    risk_level: MCPToolRisk | None = None
    is_enabled: bool
    approval_mode: MCPApprovalMode
    updated_at: datetime


class UserMCPConnectionResponse(BaseSchema):
    """User connection metadata — NEVER exposes encrypted_credentials or plaintext secrets."""

    id: UUID
    user_id: UUID
    server_id: UUID
    server_slug: str | None = None
    server_name: str | None = None
    status: MCPConnectionStatus
    is_enabled: bool
    has_credentials: bool = False
    key_version: str | None = None
    token_expires_at: datetime | None = None
    external_account_label: str | None = None
    last_used_at: datetime | None = None
    tool_policies: list[UserToolPolicyResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class UserMCPConnectionDetailResponse(BaseSchema):
    connection: UserMCPConnectionResponse
    response_details: SchemaResponseDetails


class UserMCPConnectionListResponse(BaseSchema):
    connections: list[UserMCPConnectionResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class UserToolPolicyDetailResponse(BaseSchema):
    policy: UserToolPolicyResponse
    response_details: SchemaResponseDetails


# =====================================================================
# Internal Server-Side Runtime Resolver Output (Never Returned Over HTTP)
# =====================================================================


class ResolvedToolEntry(BaseModel):
    """Internal runtime descriptor for one authorized, active MCP tool."""

    tool_id: UUID
    server_id: UUID
    server_slug: str
    server_name: str = ""
    transport: MCPTransport
    endpoint_url: str | None = None
    auth_type: MCPAuthType = MCPAuthType.NONE
    tool_name: str
    display_name: str | None = None
    description: str = ""
    risk_level: MCPToolRisk
    effective_approval_mode: MCPApprovalMode
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ResolvedUserTools(BaseModel):
    """Server-side runtime resolution passed into QueryRouter / AgenticRouter."""

    user_id: UUID
    allowed_tool_names: set[str] = Field(default_factory=set)
    approval_required_tools: set[str] = Field(default_factory=set)
    tools: list[ResolvedToolEntry] = Field(default_factory=list)
    server_credentials: dict[UUID, dict[str, Any]] = Field(
        default_factory=dict,
        repr=False,
        description="In-memory decrypted credentials keyed by server_id (never logged or returned).",
    )
