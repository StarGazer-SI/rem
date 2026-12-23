from typing import Any
from uuid import UUID

from fastapi import Depends
from fastapi.params import Depends as DependsParam
from fastmcp import Client
from loguru import logger
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import IntegrityError, NoInspectionAvailable

from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    NotFoundException,
)
from modules.mcp_server.crypto import MCPCredentialCipher, validate_mcp_endpoint_url
from modules.mcp_server.dispatcher import build_external_transport
from modules.mcp_server.model import (
    MCPAccessScope,
    MCPApprovalMode,
    MCPAuthType,
    MCPConnectionStatus,
    MCPServer,
    MCPServerAssignment,
    MCPServerType,
    MCPTool,
    MCPToolAssignment,
    MCPToolRisk,
    MCPTransport,
    UserMCPConnection,
    UserToolPolicy,
)
from modules.mcp_server.registry.repository import MCPRegistryRepository
from modules.mcp_server.registry.schema import (
    CreateMCPConnectionRequest,
    CreateMCPServerRequest,
    DeleteMCPResourceResponse,
    MCPAssignmentItemResponse,
    MCPServerAssignmentsResponse,
    MCPServerDetailResponse,
    MCPServerListResponse,
    MCPServerResponse,
    MCPToolAssignmentsResponse,
    MCPToolDetailResponse,
    MCPToolResponse,
    ResolvedToolEntry,
    ResolvedUserTools,
    SyncToolsResponse,
    UpdateMCPConnectionRequest,
    UpdateMCPServerRequest,
    UpdateMCPToolRequest,
    UpsertMCPAssignmentsRequest,
    UpsertUserToolPolicyRequest,
    UserCatalogResponse,
    UserCatalogServerItem,
    UserMCPConnectionDetailResponse,
    UserMCPConnectionListResponse,
    UserMCPConnectionResponse,
    UserToolPolicyDetailResponse,
    UserToolPolicyResponse,
)
from modules.mcp_server.tool_retrieval.indexer import (
    ToolCatalogIndexer,
    orm_tool_to_catalog_item,
)
from modules.system.rbac.rbac_service import RBACService
from shares.rbac_enums import RoleName, SystemPermission
from utils.schema_response import SchemaResponseDetails

BUILTIN_MCP_SLUG = "builtin-mcp"
BUILTIN_MCP_NAME = "Built-in MCP Tools"

_UPPER_ACRONYMS: dict[str, str] = {
    "sql": "SQL",
    "pdf": "PDF",
    "rag": "RAG",
    "api": "API",
    "url": "URL",
    "id": "ID",
    "ids": "IDs",
    "csv": "CSV",
    "json": "JSON",
    "html": "HTML",
    "mcp": "MCP",
    "hil": "HIL",
    "duckdb": "DuckDB",
    "vlm": "VLM",
    "llm": "LLM",
    "s3": "S3",
}


def humanize_tool_name(raw_name: str | None) -> str:
    """Convert an internal snake_case/namespaced tool identifier into a human-friendly title."""
    cleaned = (raw_name or "").strip()
    if not cleaned:
        return "Action"
    if "__" in cleaned:
        cleaned = cleaned.split("__", 1)[1].strip() or cleaned
    parts = [p for p in cleaned.replace("-", "_").split("_") if p]
    if not parts:
        return "Action"
    words = [_UPPER_ACRONYMS.get(p.lower(), p.capitalize()) for p in parts]
    return " ".join(words)


def resolve_tool_display_name(tool: Any) -> str:
    """Return a guaranteed human-friendly display name without exposing internal tool_name."""
    explicit = (getattr(tool, "display_name", None) or "").strip()
    if explicit:
        return explicit
    return humanize_tool_name(getattr(tool, "tool_name", None))


def _get_access_scope(obj: Any) -> MCPAccessScope:
    scope = getattr(obj, "access_scope", None)
    if isinstance(scope, MCPAccessScope):
        return scope
    if isinstance(scope, str):
        try:
            return MCPAccessScope(scope)
        except ValueError:
            pass
    return MCPAccessScope.SHARED_DEFAULT


def _assignment_counts(obj: Any) -> tuple[int, int]:
    rows = _safe_rel(obj, "assignments") or []
    user_count = sum(1 for row in rows if getattr(row, "user_id", None) is not None)
    role_count = sum(1 for row in rows if getattr(row, "role_id", None) is not None)
    return user_count, role_count


def _assignment_to_response(
    assignment: MCPServerAssignment | MCPToolAssignment,
) -> MCPAssignmentItemResponse:
    is_user = assignment.user_id is not None
    user_obj = _safe_rel(assignment, "user") if is_user else None
    role_obj = _safe_rel(assignment, "role") if not is_user else None
    return MCPAssignmentItemResponse(
        id=assignment.id,
        target_type="user" if is_user else "role",
        user_id=assignment.user_id,
        username=getattr(user_obj, "username", None) if user_obj is not None else None,
        email=getattr(user_obj, "email", None) if user_obj is not None else None,
        role_id=assignment.role_id,
        role_name=getattr(role_obj, "name", None) if role_obj is not None else None,
        assigned_by_user_id=assignment.assigned_by_user_id,
        created_at=assignment.created_at,
    )


def get_mcp_credential_cipher() -> MCPCredentialCipher:
    """FastAPI DI provider for MCPCredentialCipher."""
    return MCPCredentialCipher()


def get_tool_catalog_indexer() -> ToolCatalogIndexer:
    """FastAPI DI provider for ToolCatalogIndexer."""
    return ToolCatalogIndexer()


def _safe_rel(obj: Any, attr: str, default: Any = None) -> Any:
    """Read an ORM relationship only if already loaded (prevents async MissingGreenlet)."""
    try:
        state = sa_inspect(obj)
        if attr in state.unloaded:
            return default
    except NoInspectionAvailable:
        pass
    return getattr(obj, attr, default)


def _permission_code(perm_obj: Any) -> str | None:
    return getattr(perm_obj, "code", None) if perm_obj is not None else None


def _tool_to_response(tool: MCPTool) -> MCPToolResponse:
    assigned_users, assigned_roles = _assignment_counts(tool)
    return MCPToolResponse(
        id=tool.id,
        server_id=tool.server_id,
        display_name=resolve_tool_display_name(tool),
        description=tool.description,
        input_schema=dict(tool.input_schema or {}),
        risk_level=tool.risk_level,
        default_approval_mode=tool.default_approval_mode,
        required_permission_id=tool.required_permission_id,
        required_permission_code=_permission_code(
            _safe_rel(tool, "required_permission")
        ),
        access_scope=_get_access_scope(tool),
        assigned_user_count=assigned_users,
        assigned_role_count=assigned_roles,
        is_enabled_globally=tool.is_enabled_globally,
        created_at=tool.created_at,
        updated_at=tool.updated_at,
    )


def _server_to_response(
    server: MCPServer,
    *,
    tool_count: int | None = None,
) -> MCPServerResponse:
    count = (
        tool_count
        if tool_count is not None
        else len(_safe_rel(server, "tools") or [])
    )
    assigned_users, assigned_roles = _assignment_counts(server)
    return MCPServerResponse(
        id=server.id,
        slug=server.slug,
        name=server.name,
        description=server.description,
        server_type=server.server_type,
        transport=server.transport,
        endpoint_url=server.endpoint_url,
        auth_type=server.auth_type,
        required_permission_id=server.required_permission_id,
        required_permission_code=_permission_code(
            _safe_rel(server, "required_permission")
        ),
        registered_by_user_id=server.registered_by_user_id,
        access_scope=_get_access_scope(server),
        assigned_user_count=assigned_users,
        assigned_role_count=assigned_roles,
        is_active=server.is_active,
        last_synced_at=server.last_synced_at,
        tool_count=count,
        created_at=server.created_at,
        updated_at=server.updated_at,
    )


def _policy_to_response(policy: UserToolPolicy) -> UserToolPolicyResponse:
    tool_obj = _safe_rel(policy, "tool")
    return UserToolPolicyResponse(
        id=policy.id,
        user_id=policy.user_id,
        connection_id=policy.connection_id,
        tool_id=policy.tool_id,
        display_name=resolve_tool_display_name(tool_obj) if tool_obj is not None else None,
        risk_level=getattr(tool_obj, "risk_level", None),
        is_enabled=policy.is_enabled,
        approval_mode=policy.approval_mode,
        updated_at=policy.updated_at,
    )


def _connection_to_response(conn: UserMCPConnection) -> UserMCPConnectionResponse:
    server_obj = _safe_rel(conn, "server")
    policies = [
        _policy_to_response(p) for p in (_safe_rel(conn, "tool_policies") or [])
    ]
    return UserMCPConnectionResponse(
        id=conn.id,
        user_id=conn.user_id,
        server_id=conn.server_id,
        server_slug=getattr(server_obj, "slug", None),
        server_name=getattr(server_obj, "name", None),
        status=conn.status,
        is_enabled=conn.is_enabled,
        has_credentials=bool(conn.encrypted_credentials),
        key_version=conn.key_version,
        token_expires_at=conn.token_expires_at,
        external_account_label=conn.external_account_label,
        last_used_at=conn.last_used_at,
        tool_policies=policies,
        created_at=conn.created_at,
        updated_at=conn.updated_at,
    )


def _user_has_permission(
    user_roles: set[str],
    user_perms: set[str],
    required_code: str | None,
) -> bool:
    if not required_code:
        return True
    if RoleName.SUPER_ADMIN.value in user_roles:
        return True
    return required_code in user_perms


def _extract_credential_dict(
    *,
    auth_type: MCPAuthType,
    api_key: Any,
    bearer_token: Any,
    oauth_tokens: dict[str, Any] | None,
    require_for_auth_type: bool,
) -> dict[str, Any] | None:
    secret_payload: dict[str, Any] = {}
    if api_key is not None:
        val = api_key.get_secret_value().strip()
        if val:
            secret_payload["api_key"] = val
    if bearer_token is not None:
        val = bearer_token.get_secret_value().strip()
        if val:
            secret_payload["bearer_token"] = val
    if oauth_tokens:
        secret_payload["oauth_tokens"] = oauth_tokens

    if not secret_payload:
        if require_for_auth_type and auth_type != MCPAuthType.NONE:
            raise BadRequestException(
                message=f"Credentials are required for MCP server auth_type '{auth_type.value}'.",
                error_code="MCP_CREDENTIALS_REQUIRED",
            )
        return None

    if auth_type == MCPAuthType.API_KEY and "api_key" not in secret_payload:
        raise BadRequestException(
            message="api_key is required for this MCP server.",
            error_code="MCP_CREDENTIALS_INVALID",
        )
    if auth_type == MCPAuthType.BEARER_TOKEN and "bearer_token" not in secret_payload:
        raise BadRequestException(
            message="bearer_token is required for this MCP server.",
            error_code="MCP_CREDENTIALS_INVALID",
        )
    if auth_type == MCPAuthType.OAUTH2 and "oauth_tokens" not in secret_payload:
        raise BadRequestException(
            message="oauth_tokens are required for this MCP server.",
            error_code="MCP_CREDENTIALS_INVALID",
        )
    return secret_payload


class MCPRegistryService:
    """2-tier MCP governance: Admin catalog management, encrypted user plug-ins & live RBAC resolution."""

    def __init__(
        self,
        repo: MCPRegistryRepository = Depends(),
        rbac_service: RBACService = Depends(),
        cipher: MCPCredentialCipher = Depends(get_mcp_credential_cipher),
        tool_indexer: ToolCatalogIndexer | None = Depends(get_tool_catalog_indexer),
    ) -> None:
        self.repo = repo
        self.rbac_service = rbac_service
        self.cipher = cipher
        self.tool_indexer: ToolCatalogIndexer | None = (
            None if isinstance(tool_indexer, DependsParam) else tool_indexer
        )

    def _get_tool_indexer(self) -> ToolCatalogIndexer:
        if self.tool_indexer is None:
            self.tool_indexer = ToolCatalogIndexer()
        return self.tool_indexer

    # ------------------------------------------------------------------
    # Admin Server & Tool Governance
    # ------------------------------------------------------------------

    async def register_server(
        self,
        *,
        admin_user_id: UUID,
        payload: CreateMCPServerRequest,
    ) -> MCPServerDetailResponse:
        endpoint = payload.endpoint_url
        if payload.transport != MCPTransport.IN_PROCESS:
            endpoint = validate_mcp_endpoint_url(endpoint or "")

        existing = await self.repo.get_server_by_slug(payload.slug)
        if existing is not None:
            raise ConflictException(
                message=f"An MCP server with slug '{payload.slug}' already exists.",
                error_code="MCP_SERVER_SLUG_CONFLICT",
            )

        if payload.required_permission_id is not None:
            perm = await self.repo.get_permission_by_id(payload.required_permission_id)
            if perm is None:
                raise NotFoundException(
                    message="Referenced RBAC permission not found.",
                    error_code="PERMISSION_NOT_FOUND",
                )

        resolved_access_scope = (
            payload.access_scope
            if payload.access_scope is not None
            else (
                MCPAccessScope.SHARED_DEFAULT
                if payload.server_type == MCPServerType.INTERNAL
                else MCPAccessScope.ASSIGNED_ONLY
            )
        )

        try:
            server = await self.repo.create_server(
                slug=payload.slug,
                name=payload.name,
                description=payload.description,
                server_type=payload.server_type,
                transport=payload.transport,
                endpoint_url=endpoint,
                auth_type=payload.auth_type,
                oauth_config_json=payload.oauth_config_json,
                required_permission_id=payload.required_permission_id,
                registered_by_user_id=admin_user_id,
                is_active=payload.is_active,
                access_scope=resolved_access_scope,
            )
            await self.repo.db.commit()
            await self.repo.db.refresh(server)
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message=f"An MCP server with slug '{payload.slug}' already exists.",
                error_code="MCP_SERVER_SLUG_CONFLICT",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        hydrated = (
            await self.repo.get_server_by_id(server.id, include_tools=True) or server
        )
        return MCPServerDetailResponse(
            server=_server_to_response(hydrated, tool_count=0),
            tools=[],
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server registered successfully.",
                count=1,
            ),
        )

    async def list_servers(self) -> MCPServerListResponse:
        rows = await self.repo.list_servers(active_only=False, include_tools=False)
        items = [_server_to_response(row) for row in rows]
        return MCPServerListResponse(
            servers=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP servers retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_server_detail(self, *, server_id: UUID) -> MCPServerDetailResponse:
        server = await self.repo.get_server_by_id(server_id, include_tools=True)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )
        tools = [_tool_to_response(t) for t in (server.tools or [])]
        return MCPServerDetailResponse(
            server=_server_to_response(server, tool_count=len(tools)),
            tools=tools,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server retrieved successfully.",
                count=1,
            ),
        )

    async def update_server(
        self,
        *,
        server_id: UUID,
        payload: UpdateMCPServerRequest,
    ) -> MCPServerDetailResponse:
        server = await self.repo.get_server_by_id(server_id, include_tools=True)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )

        updates = payload.model_dump(exclude_unset=True)
        if "endpoint_url" in updates and server.transport != MCPTransport.IN_PROCESS:
            updates["endpoint_url"] = validate_mcp_endpoint_url(
                updates["endpoint_url"] or ""
            )

        if (
            "required_permission_id" in updates
            and updates["required_permission_id"] is not None
        ):
            perm = await self.repo.get_permission_by_id(
                updates["required_permission_id"]
            )
            if perm is None:
                raise NotFoundException(
                    message="Referenced RBAC permission not found.",
                    error_code="PERMISSION_NOT_FOUND",
                )

        if updates:
            try:
                server = await self.repo.update_server(server, updates)
                await self.repo.db.commit()
            except Exception:
                await self.repo.db.rollback()
                raise

        hydrated = (
            await self.repo.get_server_by_id(server.id, include_tools=True) or server
        )
        tools = [_tool_to_response(t) for t in (hydrated.tools or [])]
        return MCPServerDetailResponse(
            server=_server_to_response(hydrated, tool_count=len(tools)),
            tools=tools,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server updated successfully.",
                count=1,
            ),
        )

    async def delete_server(self, *, server_id: UUID) -> DeleteMCPResourceResponse:
        server = await self.repo.get_server_by_id(server_id)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )

        try:
            await self.repo.delete_server(server)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        await self._get_tool_indexer().delete_server_tools(server_id)

        return DeleteMCPResourceResponse(
            deleted=True,
            resource_id=server_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server deleted successfully.",
                count=1,
            ),
        )

    async def _fetch_live_tool_definitions(
        self,
        server: MCPServer,
    ) -> list[dict[str, Any]]:
        if server.transport == MCPTransport.IN_PROCESS:
            from modules.mcp_server.server import mcp

            target: Any = mcp
        else:
            target = build_external_transport(
                transport=server.transport,
                endpoint_url=server.endpoint_url or "",
            )

        async with Client(target) as mcp_client:
            raw_tools = await mcp_client.list_tools()

        definitions: list[dict[str, Any]] = []
        for tool in raw_tools:
            schema = (
                getattr(tool, "input_schema", None)
                or getattr(tool, "inputSchema", None)
                or {"type": "object", "properties": {}}
            )
            definitions.append(
                {
                    "tool_name": tool.name,
                    "display_name": (getattr(tool, "title", None) or "").strip()
                    or humanize_tool_name(tool.name),
                    "description": (getattr(tool, "description", None) or "").strip()
                    or humanize_tool_name(tool.name),
                    "input_schema": schema,
                }
            )
        return definitions

    async def sync_server_tools(self, *, server_id: UUID) -> SyncToolsResponse:
        server = await self.repo.get_server_by_id(server_id, include_tools=True)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )

        prev_tool_ids = {t.id for t in (server.tools or [])}
        definitions = await self._fetch_live_tool_definitions(server)
        default_approval = (
            MCPApprovalMode.AUTO_APPROVE
            if server.transport == MCPTransport.IN_PROCESS
            else MCPApprovalMode.REQUIRE_HIL
        )
        try:
            synced = await self.repo.upsert_synced_tools(
                server=server,
                tool_definitions=definitions,
                default_risk=MCPToolRisk.READ_ONLY,
                default_approval=default_approval,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        synced_ids = {t.id for t in synced}
        removed_ids = [tid for tid in prev_tool_ids if tid not in synced_ids]
        await self._get_tool_indexer().upsert_tools(
            [orm_tool_to_catalog_item(t, server=server) for t in synced],
            removed_tool_ids=removed_ids,
        )

        tool_items = [_tool_to_response(t) for t in synced]
        return SyncToolsResponse(
            server_id=server.id,
            synced_count=len(tool_items),
            tools=tool_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server tools synced successfully.",
                count=len(tool_items),
            ),
        )

    async def update_tool(
        self,
        *,
        tool_id: UUID,
        payload: UpdateMCPToolRequest,
    ) -> MCPToolDetailResponse:
        tool = await self.repo.get_tool_by_id(tool_id)
        if tool is None:
            raise NotFoundException(
                message="MCP tool not found.",
                error_code="MCP_TOOL_NOT_FOUND",
            )

        updates = payload.model_dump(exclude_unset=True)
        eff_risk = updates.get("risk_level", tool.risk_level)
        eff_mode = updates.get("default_approval_mode", tool.default_approval_mode)
        if (
            eff_risk == MCPToolRisk.DESTRUCTIVE
            and eff_mode == MCPApprovalMode.AUTO_APPROVE
        ):
            raise BadRequestException(
                message="Destructive MCP tools cannot default to auto_approve; use require_hil or disabled.",
                error_code="DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN",
            )

        if (
            "required_permission_id" in updates
            and updates["required_permission_id"] is not None
        ):
            perm = await self.repo.get_permission_by_id(
                updates["required_permission_id"]
            )
            if perm is None:
                raise NotFoundException(
                    message="Referenced RBAC permission not found.",
                    error_code="PERMISSION_NOT_FOUND",
                )

        if updates:
            try:
                tool = await self.repo.update_tool(tool, updates)
                await self.repo.db.commit()
            except Exception:
                await self.repo.db.rollback()
                raise

        hydrated = await self.repo.get_tool_by_id(tool.id) or tool
        if updates:
            await self._get_tool_indexer().upsert_tools(
                [orm_tool_to_catalog_item(hydrated)]
            )
        return MCPToolDetailResponse(
            tool=_tool_to_response(hydrated),
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP tool updated successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Admin Server & Tool Distribution Assignments (Users & Roles)
    # ------------------------------------------------------------------

    async def _validate_assignment_targets(
        self,
        *,
        user_ids: list[UUID],
        role_ids: list[UUID],
    ) -> None:
        if user_ids:
            existing_users = await self.repo.get_existing_user_ids(user_ids)
            missing_users = [str(uid) for uid in dict.fromkeys(user_ids) if uid not in existing_users]
            if missing_users:
                raise NotFoundException(
                    message=f"Target user(s) not found: {', '.join(missing_users)}.",
                    error_code="USER_NOT_FOUND",
                )
        if role_ids:
            existing_roles = await self.repo.get_existing_role_ids(role_ids)
            missing_roles = [str(rid) for rid in dict.fromkeys(role_ids) if rid not in existing_roles]
            if missing_roles:
                raise NotFoundException(
                    message=f"Target role(s) not found: {', '.join(missing_roles)}.",
                    error_code="ROLE_NOT_FOUND",
                )

    async def list_server_assignments(
        self,
        *,
        server_id: UUID,
    ) -> MCPServerAssignmentsResponse:
        server = await self.repo.get_server_by_id(server_id)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )
        rows = await self.repo.list_server_assignments(server_id=server_id)
        items = [_assignment_to_response(row) for row in rows]
        return MCPServerAssignmentsResponse(
            server_id=server.id,
            access_scope=_get_access_scope(server),
            assignments=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server assignments retrieved successfully.",
                count=len(items),
            ),
        )

    async def upsert_server_assignments(
        self,
        *,
        server_id: UUID,
        admin_user_id: UUID,
        payload: UpsertMCPAssignmentsRequest,
    ) -> MCPServerAssignmentsResponse:
        server = await self.repo.get_server_by_id(server_id)
        if server is None:
            raise NotFoundException(
                message="MCP server not found.",
                error_code="MCP_SERVER_NOT_FOUND",
            )
        await self._validate_assignment_targets(
            user_ids=payload.user_ids,
            role_ids=payload.role_ids,
        )
        try:
            rows = await self.repo.upsert_server_assignments(
                server_id=server.id,
                user_ids=payload.user_ids,
                role_ids=payload.role_ids,
                assigned_by_user_id=admin_user_id,
                replace=(payload.mode == "replace"),
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        items = [_assignment_to_response(row) for row in rows]
        return MCPServerAssignmentsResponse(
            server_id=server.id,
            access_scope=_get_access_scope(server),
            assignments=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server assignments updated successfully.",
                count=len(items),
            ),
        )

    async def delete_server_assignment(
        self,
        *,
        server_id: UUID,
        assignment_id: UUID,
    ) -> DeleteMCPResourceResponse:
        assignment = await self.repo.get_server_assignment_by_id(
            server_id=server_id,
            assignment_id=assignment_id,
        )
        if assignment is None:
            raise NotFoundException(
                message="MCP server assignment not found.",
                error_code="MCP_ASSIGNMENT_NOT_FOUND",
            )
        try:
            await self.repo.delete_server_assignment(assignment)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteMCPResourceResponse(
            deleted=True,
            resource_id=assignment_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server assignment revoked successfully.",
                count=1,
            ),
        )

    async def list_tool_assignments(
        self,
        *,
        tool_id: UUID,
    ) -> MCPToolAssignmentsResponse:
        tool = await self.repo.get_tool_by_id(tool_id)
        if tool is None:
            raise NotFoundException(
                message="MCP tool not found.",
                error_code="MCP_TOOL_NOT_FOUND",
            )
        rows = await self.repo.list_tool_assignments(tool_id=tool_id)
        items = [_assignment_to_response(row) for row in rows]
        return MCPToolAssignmentsResponse(
            tool_id=tool.id,
            server_id=tool.server_id,
            display_name=resolve_tool_display_name(tool),
            access_scope=_get_access_scope(tool),
            assignments=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP tool assignments retrieved successfully.",
                count=len(items),
            ),
        )

    async def upsert_tool_assignments(
        self,
        *,
        tool_id: UUID,
        admin_user_id: UUID,
        payload: UpsertMCPAssignmentsRequest,
    ) -> MCPToolAssignmentsResponse:
        tool = await self.repo.get_tool_by_id(tool_id)
        if tool is None:
            raise NotFoundException(
                message="MCP tool not found.",
                error_code="MCP_TOOL_NOT_FOUND",
            )
        await self._validate_assignment_targets(
            user_ids=payload.user_ids,
            role_ids=payload.role_ids,
        )
        try:
            rows = await self.repo.upsert_tool_assignments(
                tool_id=tool.id,
                user_ids=payload.user_ids,
                role_ids=payload.role_ids,
                assigned_by_user_id=admin_user_id,
                replace=(payload.mode == "replace"),
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        items = [_assignment_to_response(row) for row in rows]
        return MCPToolAssignmentsResponse(
            tool_id=tool.id,
            server_id=tool.server_id,
            display_name=resolve_tool_display_name(tool),
            access_scope=_get_access_scope(tool),
            assignments=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP tool assignments updated successfully.",
                count=len(items),
            ),
        )

    async def delete_tool_assignment(
        self,
        *,
        tool_id: UUID,
        assignment_id: UUID,
    ) -> DeleteMCPResourceResponse:
        assignment = await self.repo.get_tool_assignment_by_id(
            tool_id=tool_id,
            assignment_id=assignment_id,
        )
        if assignment is None:
            raise NotFoundException(
                message="MCP tool assignment not found.",
                error_code="MCP_ASSIGNMENT_NOT_FOUND",
            )
        try:
            await self.repo.delete_tool_assignment(assignment)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteMCPResourceResponse(
            deleted=True,
            resource_id=assignment_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP tool assignment revoked successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Idempotent Startup Seeding for Built-In FastMCP Server (`mcp`)
    # ------------------------------------------------------------------

    async def seed_internal_mcp(self) -> MCPServer:
        """Idempotently register the built-in in-process `mcp` server and sync its tools."""
        server = await self.repo.get_server_by_slug(
            BUILTIN_MCP_SLUG,
            include_tools=True,
        )
        prev_tool_ids: set[UUID] = (
            {t.id for t in (_safe_rel(server, "tools") or [])}
            if server is not None
            else set()
        )
        try:
            if server is None:
                server = await self.repo.create_server(
                    slug=BUILTIN_MCP_SLUG,
                    name=BUILTIN_MCP_NAME,
                    description="Built-in guardrailed read-only RAG, DuckDB SQL, Vision, and Turn Memory tools.",
                    server_type=MCPServerType.INTERNAL,
                    transport=MCPTransport.IN_PROCESS,
                    endpoint_url=None,
                    auth_type=MCPAuthType.NONE,
                    oauth_config_json=None,
                    required_permission_id=None,
                    registered_by_user_id=None,
                    is_active=True,
                    access_scope=MCPAccessScope.SHARED_DEFAULT,
                )

            definitions = await self._fetch_live_tool_definitions(server)
            synced = await self.repo.upsert_synced_tools(
                server=server,
                tool_definitions=definitions,
                default_risk=MCPToolRisk.READ_ONLY,
                default_approval=MCPApprovalMode.AUTO_APPROVE,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        synced_list = list(synced) if isinstance(synced, (list, tuple)) else []
        synced_ids = {t.id for t in synced_list}
        removed_ids = [tid for tid in prev_tool_ids if tid not in synced_ids]
        if synced_list or removed_ids:
            await self._get_tool_indexer().upsert_tools(
                [orm_tool_to_catalog_item(t, server=server) for t in synced_list],
                removed_tool_ids=removed_ids,
            )
        return server

    # ------------------------------------------------------------------
    # User Catalog, Connections & Per-Tool Policies
    # ------------------------------------------------------------------

    async def _load_user_rbac(self, user_id: UUID) -> tuple[set[str], set[str]]:
        perms_payload = await self.rbac_service.get_or_cache_user_permissions(user_id)
        return set(perms_payload.roles), set(perms_payload.permissions)

    async def _load_user_distribution_grants(
        self,
        *,
        user_id: UUID,
        user_roles: set[str],
        servers: list[MCPServer],
    ) -> tuple[bool, set[UUID], set[UUID]]:
        """Return `(is_super_admin, assigned_server_ids, assigned_tool_ids)`.

        Avoids unnecessary DB lookups for SUPER_ADMIN or when all active servers/tools
        are `shared_default`. Queries `rbac.user_roles` directly so custom admin-created
        roles work seamlessly alongside system roles.
        """
        is_super_admin = RoleName.SUPER_ADMIN.value in user_roles
        if is_super_admin:
            return True, set(), set()

        needs_assignment_lookup = any(
            _get_access_scope(srv) == MCPAccessScope.ASSIGNED_ONLY
            or any(
                _get_access_scope(tool) == MCPAccessScope.ASSIGNED_ONLY
                for tool in (srv.tools or [])
            )
            for srv in servers
        )
        if not needs_assignment_lookup:
            return False, set(), set()

        role_ids = await self.repo.list_user_role_ids(user_id)
        assigned_server_ids, assigned_tool_ids = (
            await self.repo.list_effective_assignments_for_user(
                user_id=user_id,
                role_ids=role_ids,
            )
        )
        return False, assigned_server_ids, assigned_tool_ids

    @staticmethod
    def _is_tool_distributed_to_user(
        *,
        is_super_admin: bool,
        has_server_grant: bool,
        tool: MCPTool,
        assigned_tool_ids: set[UUID],
    ) -> bool:
        if is_super_admin:
            return True
        has_tool_grant = tool.id in assigned_tool_ids
        if _get_access_scope(tool) == MCPAccessScope.ASSIGNED_ONLY:
            return has_tool_grant
        return has_server_grant or has_tool_grant

    async def get_user_catalog(self, *, user_id: UUID) -> UserCatalogResponse:
        user_roles, user_perms = await self._load_user_rbac(user_id)
        servers = await self.repo.list_servers(active_only=True, include_tools=True)
        connections = await self.repo.list_user_connections(user_id=user_id)
        conn_by_server = {c.server_id: c for c in connections}
        is_super_admin, assigned_server_ids, assigned_tool_ids = (
            await self._load_user_distribution_grants(
                user_id=user_id,
                user_roles=user_roles,
                servers=servers,
            )
        )

        catalog_items: list[UserCatalogServerItem] = []
        for srv in servers:
            srv_perm_code = _permission_code(getattr(srv, "required_permission", None))
            if not _user_has_permission(user_roles, user_perms, srv_perm_code):
                continue

            has_server_grant = (
                is_super_admin
                or _get_access_scope(srv) == MCPAccessScope.SHARED_DEFAULT
                or srv.id in assigned_server_ids
            )

            authorized_tools: list[MCPToolResponse] = []
            for tool in srv.tools or []:
                if not tool.is_enabled_globally:
                    continue
                tool_perm_code = _permission_code(
                    getattr(tool, "required_permission", None)
                )
                if not _user_has_permission(user_roles, user_perms, tool_perm_code):
                    continue
                if not self._is_tool_distributed_to_user(
                    is_super_admin=is_super_admin,
                    has_server_grant=has_server_grant,
                    tool=tool,
                    assigned_tool_ids=assigned_tool_ids,
                ):
                    continue
                authorized_tools.append(_tool_to_response(tool))

            if not has_server_grant and not authorized_tools:
                continue

            existing_conn = conn_by_server.get(srv.id)
            is_builtin_open = (
                srv.transport == MCPTransport.IN_PROCESS
                and srv.auth_type == MCPAuthType.NONE
            )
            if existing_conn is not None:
                is_connected = (
                    existing_conn.status == MCPConnectionStatus.CONNECTED
                    and existing_conn.is_enabled
                )
            else:
                is_connected = is_builtin_open

            catalog_items.append(
                UserCatalogServerItem(
                    server=_server_to_response(srv, tool_count=len(authorized_tools)),
                    tools=authorized_tools,
                    is_connected=is_connected,
                    connection_id=existing_conn.id if existing_conn else None,
                )
            )

        return UserCatalogResponse(
            servers=catalog_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Authorized MCP catalog retrieved successfully.",
                count=len(catalog_items),
            ),
        )

    async def create_connection(
        self,
        *,
        user_id: UUID,
        payload: CreateMCPConnectionRequest,
    ) -> UserMCPConnectionDetailResponse:
        server = await self.repo.get_server_by_id(payload.server_id, include_tools=True)
        if server is None or not server.is_active:
            raise NotFoundException(
                message="MCP server not found or inactive.",
                error_code="MCP_SERVER_NOT_FOUND",
            )

        user_roles, user_perms = await self._load_user_rbac(user_id)
        srv_perm_code = _permission_code(getattr(server, "required_permission", None))
        if not _user_has_permission(user_roles, user_perms, srv_perm_code):
            raise ForbiddenException(
                message="You do not have permission to connect to this MCP server.",
                error_code="MCP_SERVER_PERMISSION_DENIED",
            )

        is_super_admin, assigned_server_ids, assigned_tool_ids = (
            await self._load_user_distribution_grants(
                user_id=user_id,
                user_roles=user_roles,
                servers=[server],
            )
        )
        has_server_grant = (
            is_super_admin
            or _get_access_scope(server) == MCPAccessScope.SHARED_DEFAULT
            or server.id in assigned_server_ids
        )
        eligible_tools: list[MCPTool] = []
        for tool in server.tools or []:
            if not tool.is_enabled_globally:
                continue
            tool_perm_code = _permission_code(
                getattr(tool, "required_permission", None)
            )
            if not _user_has_permission(user_roles, user_perms, tool_perm_code):
                continue
            if not self._is_tool_distributed_to_user(
                is_super_admin=is_super_admin,
                has_server_grant=has_server_grant,
                tool=tool,
                assigned_tool_ids=assigned_tool_ids,
            ):
                continue
            eligible_tools.append(tool)

        if not has_server_grant and not eligible_tools:
            raise ForbiddenException(
                message="This MCP server has not been assigned to your account or role.",
                error_code="MCP_SERVER_NOT_ASSIGNED",
            )

        existing = await self.repo.get_user_connection_by_server(
            user_id=user_id,
            server_id=server.id,
        )
        if existing is not None:
            raise ConflictException(
                message="You already have a connection to this MCP server.",
                error_code="MCP_CONNECTION_EXISTS",
            )

        cred_dict = _extract_credential_dict(
            auth_type=server.auth_type,
            api_key=payload.api_key,
            bearer_token=payload.bearer_token,
            oauth_tokens=payload.oauth_tokens,
            require_for_auth_type=True,
        )
        encrypted_creds: bytes | None = None
        key_version: str | None = None
        if cred_dict is not None:
            encrypted_creds, key_version = self.cipher.encrypt_credentials(cred_dict)

        try:
            conn = await self.repo.create_user_connection(
                user_id=user_id,
                server_id=server.id,
                encrypted_credentials=encrypted_creds,
                key_version=key_version,
                token_expires_at=payload.token_expires_at,
                external_account_label=payload.external_account_label,
            )
            # Initialize default per-tool policies for all currently authorized tools on this server
            for tool in eligible_tools:
                default_mode = (
                    MCPApprovalMode.REQUIRE_HIL
                    if tool.risk_level == MCPToolRisk.DESTRUCTIVE
                    and tool.default_approval_mode == MCPApprovalMode.AUTO_APPROVE
                    else tool.default_approval_mode
                )
                await self.repo.upsert_user_tool_policy(
                    user_id=user_id,
                    connection_id=conn.id,
                    tool_id=tool.id,
                    is_enabled=default_mode != MCPApprovalMode.DISABLED,
                    approval_mode=default_mode,
                )
            await self.repo.db.commit()
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message="You already have a connection to this MCP server.",
                error_code="MCP_CONNECTION_EXISTS",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        hydrated = (
            await self.repo.get_user_connection_by_id(
                user_id=user_id,
                connection_id=conn.id,
            )
            or conn
        )
        return UserMCPConnectionDetailResponse(
            connection=_connection_to_response(hydrated),
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP server connected successfully.",
                count=1,
            ),
        )

    async def list_connections(self, *, user_id: UUID) -> UserMCPConnectionListResponse:
        rows = await self.repo.list_user_connections(user_id=user_id)
        items = [_connection_to_response(row) for row in rows]
        return UserMCPConnectionListResponse(
            connections=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="User MCP connections retrieved successfully.",
                count=len(items),
            ),
        )

    async def update_connection(
        self,
        *,
        user_id: UUID,
        connection_id: UUID,
        payload: UpdateMCPConnectionRequest,
    ) -> UserMCPConnectionDetailResponse:
        conn = await self.repo.get_user_connection_by_id(
            user_id=user_id,
            connection_id=connection_id,
        )
        if conn is None:
            raise NotFoundException(
                message="MCP connection not found.",
                error_code="MCP_CONNECTION_NOT_FOUND",
            )

        updates: dict[str, Any] = {}
        provided = payload.model_dump(exclude_unset=True)
        if "is_enabled" in provided and provided["is_enabled"] is not None:
            updates["is_enabled"] = provided["is_enabled"]
        if "external_account_label" in provided:
            updates["external_account_label"] = provided["external_account_label"]
        if "token_expires_at" in provided:
            updates["token_expires_at"] = provided["token_expires_at"]

        auth_type = (
            conn.server.auth_type if conn.server is not None else MCPAuthType.NONE
        )
        cred_dict = _extract_credential_dict(
            auth_type=auth_type,
            api_key=payload.api_key,
            bearer_token=payload.bearer_token,
            oauth_tokens=payload.oauth_tokens,
            require_for_auth_type=False,
        )
        if cred_dict is not None:
            encrypted_creds, key_version = self.cipher.encrypt_credentials(cred_dict)
            updates["encrypted_credentials"] = encrypted_creds
            updates["key_version"] = key_version
            updates["status"] = MCPConnectionStatus.CONNECTED

        if updates:
            try:
                await self.repo.update_user_connection(conn, updates)
                await self.repo.db.commit()
            except Exception:
                await self.repo.db.rollback()
                raise

        hydrated = (
            await self.repo.get_user_connection_by_id(
                user_id=user_id,
                connection_id=connection_id,
            )
            or conn
        )
        return UserMCPConnectionDetailResponse(
            connection=_connection_to_response(hydrated),
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP connection updated successfully.",
                count=1,
            ),
        )

    async def delete_connection(
        self,
        *,
        user_id: UUID,
        connection_id: UUID,
    ) -> DeleteMCPResourceResponse:
        conn = await self.repo.get_user_connection_by_id(
            user_id=user_id,
            connection_id=connection_id,
        )
        if conn is None:
            raise NotFoundException(
                message="MCP connection not found.",
                error_code="MCP_CONNECTION_NOT_FOUND",
            )

        try:
            await self.repo.delete_user_connection(conn)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteMCPResourceResponse(
            deleted=True,
            resource_id=connection_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP connection deleted successfully.",
                count=1,
            ),
        )

    async def upsert_tool_policy(
        self,
        *,
        user_id: UUID,
        connection_id: UUID,
        tool_id: UUID,
        payload: UpsertUserToolPolicyRequest,
    ) -> UserToolPolicyDetailResponse:
        conn = await self.repo.get_user_connection_by_id(
            user_id=user_id,
            connection_id=connection_id,
        )
        if conn is None:
            raise NotFoundException(
                message="MCP connection not found.",
                error_code="MCP_CONNECTION_NOT_FOUND",
            )

        tool = await self.repo.get_tool_by_id(tool_id)
        if tool is None or tool.server_id != conn.server_id:
            raise NotFoundException(
                message="MCP tool not found on this connection's server.",
                error_code="MCP_TOOL_NOT_FOUND",
            )

        if (
            tool.risk_level == MCPToolRisk.DESTRUCTIVE
            and payload.approval_mode == MCPApprovalMode.AUTO_APPROVE
        ):
            raise BadRequestException(
                message="Destructive MCP tools cannot be set to auto_approve; use require_hil or disabled.",
                error_code="DESTRUCTIVE_AUTO_APPROVE_FORBIDDEN",
            )

        try:
            policy = await self.repo.upsert_user_tool_policy(
                user_id=user_id,
                connection_id=conn.id,
                tool_id=tool.id,
                is_enabled=payload.is_enabled,
                approval_mode=payload.approval_mode,
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        hydrated = (
            await self.repo.get_user_tool_policy(user_id=user_id, tool_id=tool.id)
            or policy
        )
        return UserToolPolicyDetailResponse(
            policy=_policy_to_response(hydrated),
            response_details=SchemaResponseDetails(
                status=True,
                description="MCP tool policy updated successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Runtime Resolver (`resolve_user_tools`) — 5 Mandatory Security Gates
    # ------------------------------------------------------------------

    async def resolve_user_tools(self, *, user_id: UUID) -> ResolvedUserTools:
        """Resolve all MCP tools authorized and enabled for `user_id` right now.

        Enforces all 5 security gates live on every turn:
        1. Global Admin Switch (`server.is_active` and `tool.is_enabled_globally`).
        2. Live Redis-cached RBAC check (`MCP:MCP_TOOL:EXECUTE` + server/tool `required_permission_id`).
        2.5. Distribution Scope & User/Role Assignment (`shared_default` vs `assigned_only`
             at both server and individual tool levels, matching individual `user_id` or `role_id`).
        3. User Connection check (`in_process` + `auth_type=none` unless explicitly disabled,
           OR active `UserMCPConnection`).
        4. User Policy & Destructive Risk Floor (policy `is_enabled` + `approval_mode != disabled`;
           `risk_level == destructive` ALWAYS forces HIL approval).
        """
        user_roles, user_perms = await self._load_user_rbac(user_id)

        # Gate 2a: Baseline MCP tool execution permission (SUPER_ADMIN bypasses)
        if not _user_has_permission(
            user_roles,
            user_perms,
            SystemPermission.MCP_TOOL_EXECUTE.value,
        ):
            return ResolvedUserTools(user_id=user_id)

        servers = await self.repo.list_servers(active_only=True, include_tools=True)
        connections = await self.repo.list_user_connections(user_id=user_id)
        conn_by_server = {c.server_id: c for c in connections}
        is_super_admin, assigned_server_ids, assigned_tool_ids = (
            await self._load_user_distribution_grants(
                user_id=user_id,
                user_roles=user_roles,
                servers=servers,
            )
        )

        policy_by_tool: dict[UUID, UserToolPolicy] = {}
        for conn in connections:
            for pol in conn.tool_policies or []:
                policy_by_tool[pol.tool_id] = pol

        allowed_names: set[str] = set()
        hil_names: set[str] = set()
        resolved_entries: list[ResolvedToolEntry] = []
        server_creds: dict[UUID, dict[str, Any]] = {}

        for srv in servers:
            # Gate 1a: Global server switch
            if not srv.is_active:
                continue

            # Gate 2b: Server-level RBAC gate (instant revocation even if previously connected!)
            srv_perm_code = _permission_code(getattr(srv, "required_permission", None))
            if not _user_has_permission(user_roles, user_perms, srv_perm_code):
                continue

            # Gate 2.5a: Server-level distribution scope check
            has_server_grant = (
                is_super_admin
                or _get_access_scope(srv) == MCPAccessScope.SHARED_DEFAULT
                or srv.id in assigned_server_ids
            )

            # Gate 3: Connection check
            is_builtin_open = (
                srv.transport == MCPTransport.IN_PROCESS
                and srv.auth_type == MCPAuthType.NONE
            )
            conn = conn_by_server.get(srv.id)
            if is_builtin_open:
                if conn is not None and (
                    not conn.is_enabled
                    or conn.status != MCPConnectionStatus.CONNECTED
                ):
                    continue
            else:
                if (
                    conn is None
                    or not conn.is_enabled
                    or conn.status != MCPConnectionStatus.CONNECTED
                ):
                    continue

            srv_had_tool = False
            for tool in srv.tools or []:
                # Gate 1b: Global tool switch
                if not tool.is_enabled_globally:
                    continue

                # Gate 2c: Tool-level RBAC gate
                tool_perm_code = _permission_code(
                    getattr(tool, "required_permission", None)
                )
                if not _user_has_permission(user_roles, user_perms, tool_perm_code):
                    continue

                # Gate 2.5b: Tool-level distribution scope & user/role assignment gate
                if not self._is_tool_distributed_to_user(
                    is_super_admin=is_super_admin,
                    has_server_grant=has_server_grant,
                    tool=tool,
                    assigned_tool_ids=assigned_tool_ids,
                ):
                    continue

                # Gate 4: User tool policy & destructive risk floor
                policy = policy_by_tool.get(tool.id)
                if policy is not None:
                    if (
                        not policy.is_enabled
                        or policy.approval_mode == MCPApprovalMode.DISABLED
                    ):
                        continue
                    eff_mode = policy.approval_mode
                else:
                    if tool.default_approval_mode == MCPApprovalMode.DISABLED:
                        continue
                    eff_mode = tool.default_approval_mode

                if tool.risk_level == MCPToolRisk.DESTRUCTIVE:
                    eff_mode = MCPApprovalMode.REQUIRE_HIL

                allowed_names.add(tool.tool_name)
                if eff_mode == MCPApprovalMode.REQUIRE_HIL:
                    hil_names.add(tool.tool_name)

                resolved_entries.append(
                    ResolvedToolEntry(
                        tool_id=tool.id,
                        server_id=srv.id,
                        server_slug=srv.slug,
                        server_name=str(getattr(srv, "name", "") or ""),
                        transport=srv.transport,
                        endpoint_url=srv.endpoint_url,
                        auth_type=getattr(srv, "auth_type", MCPAuthType.NONE),
                        tool_name=tool.tool_name,
                        display_name=resolve_tool_display_name(tool),
                        description=str(getattr(tool, "description", "") or resolve_tool_display_name(tool)),
                        risk_level=tool.risk_level,
                        effective_approval_mode=eff_mode,
                        input_schema=dict(tool.input_schema or {}),
                    )
                )
                srv_had_tool = True

            # Decrypt server credentials on-demand strictly in-memory when server has authorized tools
            if (
                srv_had_tool
                and conn is not None
                and conn.encrypted_credentials is not None
            ):
                try:
                    server_creds[srv.id] = self.cipher.decrypt_credentials(
                        conn.encrypted_credentials
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to decrypt MCP credentials for user={} server={} ({}); skipping server tools.",
                        user_id,
                        srv.id,
                        type(exc).__name__,
                    )
                    # Roll back any tools added for this broken-credential server
                    broken_names = {
                        e.tool_name for e in resolved_entries if e.server_id == srv.id
                    }
                    allowed_names -= broken_names
                    hil_names -= broken_names
                    resolved_entries = [
                        e for e in resolved_entries if e.server_id != srv.id
                    ]

        return ResolvedUserTools(
            user_id=user_id,
            allowed_tool_names=allowed_names,
            approval_required_tools=hil_names,
            tools=resolved_entries,
            server_credentials=server_creds,
        )
