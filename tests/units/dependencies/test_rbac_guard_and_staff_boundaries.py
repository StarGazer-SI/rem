"""Security regression tests enforcing STAFF_USER least-privilege & fine-grained RBAC guards."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from database.cache_session import get_async_cache
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rbac_guard import (
    require_permission,
    require_role,
    require_role_or_any_permission,
)
from exceptions.app_exception import AppException, ForbiddenException, UnauthorizedException
from modules.mcp_server.registry.router import (
    _require_mcp_governance_access,
    router as mcp_registry_router,
)
from modules.mcp_server.registry.schema import UserCatalogResponse
from modules.mcp_server.registry.service import MCPRegistryService
from modules.system.audit_trail.audit_trail_router import router as audit_trail_router
from modules.system.authentication.auth_router import router as auth_router
from modules.system.config.router import router as system_config_router
from modules.system.rbac.rbac_schema import UserPermissionsCachePayload
from modules.system.rbac.rbac_service import RBACService
from modules.system.session.session_router import router as session_router
from shares.rbac_enums import ROLE_DEFAULT_PERMISSIONS, RoleName, SystemPermission
from utils.schema_response import SchemaResponseDetails


def _fake_request(user_id: UUID | None) -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(user_id=user_id))


def _fake_rbac_service(
    user_id: UUID,
    *,
    roles: list[str],
    permissions: list[str],
) -> AsyncMock:
    svc = AsyncMock(spec=RBACService)
    svc.get_or_cache_user_permissions.return_value = UserPermissionsCachePayload(
        user_id=user_id,
        roles=roles,
        permissions=permissions,
    )
    return svc


# =====================================================================
# 1. Default Role Least-Privilege Matrix
# =====================================================================


def test_staff_user_default_permissions_strict_allowlist():
    """STAFF_USER defaults must contain ONLY self-service profile and personal MCP usage."""
    expected_staff_defaults = {
        SystemPermission.PROFILE_USER_READ,
        SystemPermission.PROFILE_USER_UPDATE,
        SystemPermission.MCP_SERVER_READ,
        SystemPermission.MCP_TOOL_READ,
        SystemPermission.MCP_TOOL_EXECUTE,
        SystemPermission.MCP_CONNECTION_CREATE,
        SystemPermission.MCP_CONNECTION_READ,
        SystemPermission.MCP_CONNECTION_UPDATE,
        SystemPermission.MCP_CONNECTION_DELETE,
    }
    actual = ROLE_DEFAULT_PERMISSIONS[RoleName.STAFF_USER]
    assert actual == expected_staff_defaults

    # Explicitly assert no administrative module permissions leak into STAFF_USER
    forbidden_prefixes = (
        "SYSTEM:CONFIG:",
        "AUTHENTICATION:",
        "RBAC:",
        "SESSION:",
        "AUDIT_TRAIL:",
    )
    for perm in actual:
        assert not perm.value.startswith(forbidden_prefixes), (
            f"STAFF_USER default permissions must not include {perm.value}"
        )

    assert SystemPermission.MCP_SERVER_CREATE not in actual
    assert SystemPermission.MCP_SERVER_UPDATE not in actual
    assert SystemPermission.MCP_SERVER_DELETE not in actual
    assert SystemPermission.MCP_TOOL_UPDATE not in actual


def test_public_user_default_permissions_empty():
    assert ROLE_DEFAULT_PERMISSIONS[RoleName.PUBLIC_USER] == set()


# =====================================================================
# 2. Composite Guard `require_role_or_any_permission`
# =====================================================================


@pytest.mark.asyncio
async def test_require_role_or_any_permission_blocks_default_staff_user():
    uid = uuid4()
    staff_perms = [p.value for p in ROLE_DEFAULT_PERMISSIONS[RoleName.STAFF_USER]]
    rbac_svc = _fake_rbac_service(uid, roles=["STAFF_USER"], permissions=staff_perms)

    with pytest.raises(ForbiddenException):
        await _require_mcp_governance_access(_fake_request(uid), rbac_service=rbac_svc)


@pytest.mark.asyncio
async def test_require_role_or_any_permission_allows_delegated_staff_admin_and_superadmin():
    uid = uuid4()

    # Delegated STAFF_USER with MCP_SERVER_UPDATE
    delegated_svc = _fake_rbac_service(
        uid,
        roles=["STAFF_USER"],
        permissions=[
            SystemPermission.MCP_SERVER_READ.value,
            SystemPermission.MCP_SERVER_UPDATE.value,
        ],
    )
    assert await _require_mcp_governance_access(_fake_request(uid), rbac_service=delegated_svc) == uid

    # ADMIN role
    admin_svc = _fake_rbac_service(uid, roles=["ADMIN"], permissions=[])
    assert await _require_mcp_governance_access(_fake_request(uid), rbac_service=admin_svc) == uid

    # SUPER_ADMIN global bypass
    super_svc = _fake_rbac_service(uid, roles=["SUPER_ADMIN"], permissions=[])
    assert await _require_mcp_governance_access(_fake_request(uid), rbac_service=super_svc) == uid

    # Unauthenticated -> 401
    with pytest.raises(UnauthorizedException):
        await _require_mcp_governance_access(_fake_request(None), rbac_service=admin_svc)


# =====================================================================
# 3. End-to-End Router Guard Verification (MCP Admin vs User Catalog)
# =====================================================================


def test_default_staff_user_blocked_from_all_admin_mcp_routes_but_allowed_user_catalog():
    uid = uuid4()
    staff_perms = [p.value for p in ROLE_DEFAULT_PERMISSIONS[RoleName.STAFF_USER]]

    app = FastAPI()

    @app.exception_handler(AppException)
    async def handle_app_exc(_request: Request, exc: AppException):
        return JSONResponse(status_code=exc.status_code, content={"code": exc.error_code})

    @app.middleware("http")
    async def inject_user_id(request: Request, call_next):
        request.state.user_id = uid
        return await call_next(request)

    app.include_router(mcp_registry_router)

    mock_rbac = _fake_rbac_service(uid, roles=["STAFF_USER"], permissions=staff_perms)
    mock_mcp_service = AsyncMock(spec=MCPRegistryService)
    mock_mcp_service.get_user_catalog.return_value = UserCatalogResponse(
        servers=[],
        response_details=SchemaResponseDetails(status=True, description="ok", count=0),
    )

    mock_redis = AsyncMock()
    mock_redis.incr.return_value = 1
    mock_redis.expire.return_value = True

    app.dependency_overrides[require_user_profile_and_get_id] = lambda: uid
    app.dependency_overrides[RBACService] = lambda: mock_rbac
    app.dependency_overrides[MCPRegistryService] = lambda: mock_mcp_service
    app.dependency_overrides[get_async_cache] = lambda: mock_redis

    client = TestClient(app, raise_server_exceptions=False)

    # Personal catalog MUST work for default STAFF_USER
    catalog_res = client.get("/api/private/mcp/catalog")
    assert catalog_res.status_code == 200

    # All 4 Admin MCP read/assignment endpoints MUST block default STAFF_USER with 403
    for admin_path in (
        "/api/private/admin/mcp/servers",
        f"/api/private/admin/mcp/servers/{uuid4()}",
        f"/api/private/admin/mcp/servers/{uuid4()}/assignments",
        f"/api/private/admin/mcp/tools/{uuid4()}/assignments",
    ):
        res = client.get(admin_path)
        assert res.status_code == 403, f"Expected 403 on {admin_path} for STAFF_USER, got {res.status_code}"


def test_admin_system_config_routes_enforce_profile_and_permission_guards():
    """All /api/private/admin/system/config/* routes must require both profile completion and SYSTEM:CONFIG:*."""
    admin_config_routes = [
        r for r in system_config_router.routes
        if getattr(r, "path", "").startswith("/api/private/admin/system/config")
    ]
    assert len(admin_config_routes) >= 8

    for route in admin_config_routes:
        dep_calls = [d.call for d in route.dependant.dependencies]
        assert require_user_profile_and_get_id in dep_calls, (
            f"Route {route.path} missing require_user_profile_and_get_id"
        )
        assert any(
            getattr(fn, "__name__", "") == "permission_dependency"
            for fn in dep_calls
        ), f"Route {route.path} missing require_permission guard"


def test_admin_routers_enforce_fine_grained_permission_dependencies():
    """Admin routers (auth approvals, sessions, audit trail) enforce per-action require_permission."""
    def _has_perm_guard(router, path: str, method: str) -> bool:
        for route in router.routes:
            if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
                return any(
                    getattr(d.call, "__name__", "") == "permission_dependency"
                    for d in route.dependant.dependencies
                )
        return False

    assert _has_perm_guard(auth_router, "/api/private/admin/users/pending-registrations", "GET")
    assert _has_perm_guard(auth_router, "/api/private/admin/users/{user_id}/approve", "POST")
    assert _has_perm_guard(auth_router, "/api/private/admin/users/{user_id}/reject", "POST")

    assert _has_perm_guard(session_router, "/api/private/admin/sessions/active-sessions", "GET")
    assert _has_perm_guard(session_router, "/api/private/admin/sessions/{session_id}/terminate", "DELETE")
    assert _has_perm_guard(session_router, "/api/private/admin/sessions/terminate-all", "POST")

    assert _has_perm_guard(audit_trail_router, "/api/private/admin/audit-trail/activity-logs", "GET")
    assert _has_perm_guard(audit_trail_router, "/api/private/admin/audit-trail/export-logs", "POST")
    assert _has_perm_guard(audit_trail_router, "/api/private/admin/audit-trail/export-jobs/{job_id}/download", "GET")
