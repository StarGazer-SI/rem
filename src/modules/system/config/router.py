from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response, status

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from dependencies.rbac_guard import require_permission, require_role
from modules.system.config.schema import (
    ConfigExportResponse,
    ConfigHistoryListResponse,
    ConfigImportRequest,
    ConfigImportResponse,
    ConfigMutationActionResponse,
    ConfigPatchRequest,
    ConfigResetRequest,
    ConfigRollbackRequest,
    LocalModelsRefreshResponse,
    SystemCapabilitiesResponse,
    SystemConfigOverviewResponse,
    SystemConfigSingleSectionResponse,
)
from modules.system.config.service import SystemConfigService
from shares.rbac_enums import RoleName, SystemPermission

router = APIRouter(tags=["System Configuration"])


def _request_context(request: Request) -> dict[str, object]:
    return {
        "ip_address": request.client.host if request.client else None,
        "user_agent": request.headers.get("user-agent"),
        "request_id": getattr(request.state, "request_id", None),
        "session_id": getattr(request.state, "session_id", None),
    }


# =============================================================================
# END-USER CAPABILITIES (Read-Only, Strictly Allowlisted, ETag / 304)
# =============================================================================


@router.get(
    "/api/private/system/capabilities",
    summary="Get safe runtime UI capabilities and selectable multimodal models",
    status_code=status.HTTP_200_OK,
    response_model=SystemCapabilitiesResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=120, window_sec=60)),
    ],
)
async def get_system_capabilities(
    request: Request,
    response: Response,
    service: SystemConfigService = Depends(),
) -> SystemCapabilitiesResponse | Response:
    payload = await service.get_capabilities()
    if_none_match = (request.headers.get("if-none-match") or "").strip()
    if if_none_match and if_none_match == payload.etag:
        return Response(
            status_code=status.HTTP_304_NOT_MODIFIED,
            headers={
                "ETag": payload.etag,
                "Cache-Control": "private, no-cache",
            },
        )
    response.headers["ETag"] = payload.etag
    response.headers["Cache-Control"] = "private, no-cache"
    return payload


# =============================================================================
# ADMIN CONTROL PLANE (/api/private/admin/system/config)
# =============================================================================


@router.get(
    "/api/private/admin/system/config",
    summary="List effective Tier 1 runtime configuration sections and read-only Tier 0 status",
    status_code=status.HTTP_200_OK,
    response_model=SystemConfigOverviewResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def get_system_config_overview(
    service: SystemConfigService = Depends(),
) -> SystemConfigOverviewResponse:
    return await service.get_overview()


@router.get(
    "/api/private/admin/system/config/history",
    summary="List immutable Tier 1 configuration version history",
    status_code=status.HTTP_200_OK,
    response_model=ConfigHistoryListResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_system_config_history(
    section: str | None = Query(default=None, description="Optional dotted section filter."),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: SystemConfigService = Depends(),
) -> ConfigHistoryListResponse:
    return await service.list_history(section=section, limit=limit, offset=offset)


@router.get(
    "/api/private/admin/system/config/export",
    summary="Export effective runtime configuration, DB overrides, and secret-safe environment snapshot as JSON",
    status_code=status.HTTP_200_OK,
    response_model=ConfigExportResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_READ)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def export_system_config(
    scope: Literal["effective", "overrides"] = Query(
        default="effective",
        description="'effective' exports all active sections (DB > .env > defaults); 'overrides' exports DB overrides only.",
    ),
    service: SystemConfigService = Depends(),
) -> ConfigExportResponse:
    return await service.export_config(scope=scope)


@router.post(
    "/api/private/admin/system/config/import",
    summary="Import Tier 1 overrides (supports merge/replace modes and dry-run preview)",
    status_code=status.HTTP_200_OK,
    response_model=ConfigImportResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_IMPORT)),
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def import_system_config(
    body: ConfigImportRequest,
    request: Request,
    service: SystemConfigService = Depends(),
) -> ConfigImportResponse:
    actor_id: UUID = request.state.user_id
    ctx = _request_context(request)
    return await service.import_config(
        request=body,
        actor_id=actor_id,
        ip_address=ctx["ip_address"],  # type: ignore[arg-type]
        user_agent=ctx["user_agent"],  # type: ignore[arg-type]
        request_id=ctx["request_id"],  # type: ignore[arg-type]
        session_id=ctx["session_id"],  # type: ignore[arg-type]
    )


@router.post(
    "/api/private/admin/system/config/rollback/{version}",
    summary="Rollback Tier 1 configuration to an immutable historical snapshot version",
    status_code=status.HTTP_200_OK,
    response_model=ConfigMutationActionResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_ROLLBACK)),
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def rollback_system_config(
    version: int,
    body: ConfigRollbackRequest,
    request: Request,
    service: SystemConfigService = Depends(),
) -> ConfigMutationActionResponse:
    actor_id: UUID = request.state.user_id
    ctx = _request_context(request)
    return await service.rollback_to_version(
        target_version=version,
        request=body,
        actor_id=actor_id,
        ip_address=ctx["ip_address"],  # type: ignore[arg-type]
        user_agent=ctx["user_agent"],  # type: ignore[arg-type]
        request_id=ctx["request_id"],  # type: ignore[arg-type]
        session_id=ctx["session_id"],  # type: ignore[arg-type]
    )


@router.post(
    "/api/private/admin/system/config/models/refresh",
    summary="Force refresh of local multimodal model auto-detection cache",
    status_code=status.HTTP_200_OK,
    response_model=LocalModelsRefreshResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_UPDATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def refresh_detected_local_models(
    service: SystemConfigService = Depends(),
) -> LocalModelsRefreshResponse:
    return await service.refresh_local_models()


@router.get(
    "/api/private/admin/system/config/{section}",
    summary="Get a single typed Tier 1 runtime configuration section",
    status_code=status.HTTP_200_OK,
    response_model=SystemConfigSingleSectionResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_READ)),
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def get_system_config_section(
    section: str,
    service: SystemConfigService = Depends(),
) -> SystemConfigSingleSectionResponse:
    return await service.get_section(section)


@router.patch(
    "/api/private/admin/system/config/{section}",
    summary="Update a typed Tier 1 runtime configuration section with atomic validation and hot-reload",
    status_code=status.HTTP_200_OK,
    response_model=ConfigMutationActionResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_UPDATE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def patch_system_config_section(
    section: str,
    body: ConfigPatchRequest,
    request: Request,
    service: SystemConfigService = Depends(),
) -> ConfigMutationActionResponse:
    actor_id: UUID = request.state.user_id
    ctx = _request_context(request)
    return await service.patch_section(
        section=section,
        request=body,
        actor_id=actor_id,
        ip_address=ctx["ip_address"],  # type: ignore[arg-type]
        user_agent=ctx["user_agent"],  # type: ignore[arg-type]
        request_id=ctx["request_id"],  # type: ignore[arg-type]
        session_id=ctx["session_id"],  # type: ignore[arg-type]
    )


@router.delete(
    "/api/private/admin/system/config/{section}",
    summary="Reset a Tier 1 section override back to Tier 0 (.env) or Tier -1 code defaults",
    status_code=status.HTTP_200_OK,
    response_model=ConfigMutationActionResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.ADMIN, RoleName.SUPER_ADMIN)),
        Depends(require_permission(SystemPermission.SYSTEM_CONFIG_UPDATE)),
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def reset_system_config_section(
    section: str,
    body: ConfigResetRequest,
    request: Request,
    service: SystemConfigService = Depends(),
) -> ConfigMutationActionResponse:
    actor_id: UUID = request.state.user_id
    ctx = _request_context(request)
    return await service.reset_section(
        section=section,
        request=body,
        actor_id=actor_id,
        ip_address=ctx["ip_address"],  # type: ignore[arg-type]
        user_agent=ctx["user_agent"],  # type: ignore[arg-type]
        request_id=ctx["request_id"],  # type: ignore[arg-type]
        session_id=ctx["session_id"],  # type: ignore[arg-type]
    )
