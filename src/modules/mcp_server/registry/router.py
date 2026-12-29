from uuid import UUID

from fastapi import APIRouter, Depends, status
from loguru import logger

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from dependencies.rbac_guard import (
    require_permission,
    require_role_or_any_permission,
)
from modules.mcp_server.registry.schema import (
    CreateMCPConnectionRequest,
    CreateMCPServerRequest,
    DeleteMCPResourceResponse,
    MCPServerAssignmentsResponse,
    MCPServerDetailResponse,
    MCPServerListResponse,
    MCPToolAssignmentsResponse,
    MCPToolDetailResponse,
    SyncToolsResponse,
    UpdateMCPConnectionRequest,
    UpdateMCPServerRequest,
    UpdateMCPToolRequest,
    UpsertMCPAssignmentsRequest,
    UpsertUserToolPolicyRequest,
    UserCatalogResponse,
    UserMCPConnectionDetailResponse,
    UserMCPConnectionListResponse,
    UserToolPolicyDetailResponse,
)
from modules.mcp_server.registry.service import MCPRegistryService
from shares.rbac_enums import RoleName, SystemPermission

router = APIRouter(tags=["MCP Registry, Governance & User Connections"])

# Prevents regular STAFF_USERs (who legitimately hold MCP_SERVER_READ / MCP_TOOL_READ
# for their personal `/api/private/mcp/catalog`) from calling org-wide admin registry
# and user-assignment read endpoints unless they are ADMIN/SUPER_ADMIN or explicitly
# delegated an MCP governance permission.
_require_mcp_governance_access = require_role_or_any_permission(
    roles=(RoleName.ADMIN, RoleName.SUPER_ADMIN),
    permissions=(
        SystemPermission.MCP_SERVER_CREATE,
        SystemPermission.MCP_SERVER_UPDATE,
        SystemPermission.MCP_SERVER_DELETE,
        SystemPermission.MCP_TOOL_UPDATE,
    ),
)


# =====================================================================
# Admin MCP Catalog & Tool Governance (`/api/private/admin/mcp/...`)
# =====================================================================


@router.post(
    "/api/private/admin/mcp/servers",
    summary="Admin: Register a new MCP server",
    status_code=status.HTTP_201_CREATED,
    response_model=MCPServerDetailResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_SERVER_CREATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def register_mcp_server(
    payload: CreateMCPServerRequest,
    admin_user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> MCPServerDetailResponse:
    logger.info("Admin {} registering MCP server '{}'.", admin_user_id, payload.slug)
    return await service.register_server(admin_user_id=admin_user_id, payload=payload)


@router.get(
    "/api/private/admin/mcp/servers",
    summary="Admin: List all registered MCP servers",
    status_code=status.HTTP_200_OK,
    response_model=MCPServerListResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(_require_mcp_governance_access),
        Depends(require_permission(SystemPermission.MCP_SERVER_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_admin_mcp_servers(
    service: MCPRegistryService = Depends(),
) -> MCPServerListResponse:
    return await service.list_servers()


@router.get(
    "/api/private/admin/mcp/servers/{server_id}",
    summary="Admin: Get one registered MCP server with its tools and assignment counts",
    status_code=status.HTTP_200_OK,
    response_model=MCPServerDetailResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(_require_mcp_governance_access),
        Depends(require_permission(SystemPermission.MCP_SERVER_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def get_admin_mcp_server(
    server_id: UUID,
    service: MCPRegistryService = Depends(),
) -> MCPServerDetailResponse:
    return await service.get_server_detail(server_id=server_id)


@router.patch(
    "/api/private/admin/mcp/servers/{server_id}",
    summary="Admin: Update an MCP server configuration",
    status_code=status.HTTP_200_OK,
    response_model=MCPServerDetailResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_SERVER_UPDATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def update_mcp_server(
    server_id: UUID,
    payload: UpdateMCPServerRequest,
    service: MCPRegistryService = Depends(),
) -> MCPServerDetailResponse:
    return await service.update_server(server_id=server_id, payload=payload)


@router.delete(
    "/api/private/admin/mcp/servers/{server_id}",
    summary="Admin: Delete a registered MCP server",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMCPResourceResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_SERVER_DELETE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def delete_mcp_server(
    server_id: UUID,
    service: MCPRegistryService = Depends(),
) -> DeleteMCPResourceResponse:
    return await service.delete_server(server_id=server_id)


@router.post(
    "/api/private/admin/mcp/servers/{server_id}/sync-tools",
    summary="Admin: Sync live tool schemas from an MCP server",
    status_code=status.HTTP_200_OK,
    response_model=SyncToolsResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_SERVER_UPDATE)),
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def sync_mcp_server_tools(
    server_id: UUID,
    service: MCPRegistryService = Depends(),
) -> SyncToolsResponse:
    return await service.sync_server_tools(server_id=server_id)


@router.patch(
    "/api/private/admin/mcp/tools/{tool_id}",
    summary="Admin: Configure tool risk tier, HIL default, access scope, permission gate, or global toggle",
    status_code=status.HTTP_200_OK,
    response_model=MCPToolDetailResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_TOOL_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def update_mcp_tool(
    tool_id: UUID,
    payload: UpdateMCPToolRequest,
    service: MCPRegistryService = Depends(),
) -> MCPToolDetailResponse:
    return await service.update_tool(tool_id=tool_id, payload=payload)


# =====================================================================
# Admin Distribution Assignments — Users & Roles (Server & Tool Level)
# =====================================================================


@router.get(
    "/api/private/admin/mcp/servers/{server_id}/assignments",
    summary="Admin: List individual users and roles assigned to an MCP server",
    status_code=status.HTTP_200_OK,
    response_model=MCPServerAssignmentsResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(_require_mcp_governance_access),
        Depends(require_permission(SystemPermission.MCP_SERVER_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_mcp_server_assignments(
    server_id: UUID,
    service: MCPRegistryService = Depends(),
) -> MCPServerAssignmentsResponse:
    return await service.list_server_assignments(server_id=server_id)


@router.put(
    "/api/private/admin/mcp/servers/{server_id}/assignments",
    summary="Admin: Assign an MCP server to specific users and/or roles",
    status_code=status.HTTP_200_OK,
    response_model=MCPServerAssignmentsResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_SERVER_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def upsert_mcp_server_assignments(
    server_id: UUID,
    payload: UpsertMCPAssignmentsRequest,
    admin_user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> MCPServerAssignmentsResponse:
    return await service.upsert_server_assignments(
        server_id=server_id,
        admin_user_id=admin_user_id,
        payload=payload,
    )


@router.delete(
    "/api/private/admin/mcp/servers/{server_id}/assignments/{assignment_id}",
    summary="Admin: Revoke one user or role assignment from an MCP server",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMCPResourceResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_SERVER_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def delete_mcp_server_assignment(
    server_id: UUID,
    assignment_id: UUID,
    service: MCPRegistryService = Depends(),
) -> DeleteMCPResourceResponse:
    return await service.delete_server_assignment(
        server_id=server_id,
        assignment_id=assignment_id,
    )


@router.get(
    "/api/private/admin/mcp/tools/{tool_id}/assignments",
    summary="Admin: List individual users and roles assigned to an individual MCP tool",
    status_code=status.HTTP_200_OK,
    response_model=MCPToolAssignmentsResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(_require_mcp_governance_access),
        Depends(require_permission(SystemPermission.MCP_TOOL_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_mcp_tool_assignments(
    tool_id: UUID,
    service: MCPRegistryService = Depends(),
) -> MCPToolAssignmentsResponse:
    return await service.list_tool_assignments(tool_id=tool_id)


@router.put(
    "/api/private/admin/mcp/tools/{tool_id}/assignments",
    summary="Admin: Assign an individual MCP tool to specific users and/or roles",
    status_code=status.HTTP_200_OK,
    response_model=MCPToolAssignmentsResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_TOOL_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def upsert_mcp_tool_assignments(
    tool_id: UUID,
    payload: UpsertMCPAssignmentsRequest,
    admin_user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> MCPToolAssignmentsResponse:
    return await service.upsert_tool_assignments(
        tool_id=tool_id,
        admin_user_id=admin_user_id,
        payload=payload,
    )


@router.delete(
    "/api/private/admin/mcp/tools/{tool_id}/assignments/{assignment_id}",
    summary="Admin: Revoke one user or role assignment from an individual MCP tool",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMCPResourceResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_permission(SystemPermission.MCP_TOOL_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def delete_mcp_tool_assignment(
    tool_id: UUID,
    assignment_id: UUID,
    service: MCPRegistryService = Depends(),
) -> DeleteMCPResourceResponse:
    return await service.delete_tool_assignment(
        tool_id=tool_id,
        assignment_id=assignment_id,
    )


# =====================================================================
# User Catalog, Encrypted Connections & Per-Tool Policies (`/api/private/mcp/...`)
# =====================================================================


@router.get(
    "/api/private/mcp/catalog",
    summary="List active MCP servers & tools authorized for the current user",
    status_code=status.HTTP_200_OK,
    response_model=UserCatalogResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_SERVER_READ)),
        Depends(require_permission(SystemPermission.MCP_TOOL_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def get_user_mcp_catalog(
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> UserCatalogResponse:
    return await service.get_user_catalog(user_id=user_id)


@router.post(
    "/api/private/mcp/connections",
    summary="Connect user credentials to an authorized MCP server",
    status_code=status.HTTP_201_CREATED,
    response_model=UserMCPConnectionDetailResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_CONNECTION_CREATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def create_user_mcp_connection(
    payload: CreateMCPConnectionRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> UserMCPConnectionDetailResponse:
    return await service.create_connection(user_id=user_id, payload=payload)


@router.get(
    "/api/private/mcp/connections",
    summary="List the current user's MCP connections",
    status_code=status.HTTP_200_OK,
    response_model=UserMCPConnectionListResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_CONNECTION_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_user_mcp_connections(
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> UserMCPConnectionListResponse:
    return await service.list_connections(user_id=user_id)


@router.patch(
    "/api/private/mcp/connections/{connection_id}",
    summary="Update a user's MCP connection status or rotate credentials",
    status_code=status.HTTP_200_OK,
    response_model=UserMCPConnectionDetailResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_CONNECTION_UPDATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def update_user_mcp_connection(
    connection_id: UUID,
    payload: UpdateMCPConnectionRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> UserMCPConnectionDetailResponse:
    return await service.update_connection(
        user_id=user_id,
        connection_id=connection_id,
        payload=payload,
    )


@router.delete(
    "/api/private/mcp/connections/{connection_id}",
    summary="Disconnect and delete a user's MCP connection",
    status_code=status.HTTP_200_OK,
    response_model=DeleteMCPResourceResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_CONNECTION_DELETE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def delete_user_mcp_connection(
    connection_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> DeleteMCPResourceResponse:
    return await service.delete_connection(
        user_id=user_id,
        connection_id=connection_id,
    )


@router.put(
    "/api/private/mcp/connections/{connection_id}/policies/{tool_id}",
    summary="Configure per-tool enablement and HIL approval mode on a user connection",
    status_code=status.HTTP_200_OK,
    response_model=UserToolPolicyDetailResponse,
    dependencies=[
        Depends(require_permission(SystemPermission.MCP_CONNECTION_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def upsert_user_tool_policy(
    connection_id: UUID,
    tool_id: UUID,
    payload: UpsertUserToolPolicyRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: MCPRegistryService = Depends(),
) -> UserToolPolicyDetailResponse:
    return await service.upsert_tool_policy(
        user_id=user_id,
        connection_id=connection_id,
        tool_id=tool_id,
        payload=payload,
    )
