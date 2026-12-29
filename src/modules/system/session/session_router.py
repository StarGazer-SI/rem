from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response, status
from loguru import logger

from dependencies.credential_guard import require_sudo_credential
from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from dependencies.rbac_guard import require_permission, require_role
from modules.system.session.session_schema import (
    AdminUserSessionListItemResponse,
    OwnSessionItemResponse,
    SessionLogoutResponse,
)
from modules.system.session.session_service import SessionService
from shares.rbac_enums import RoleName, SystemPermission


router = APIRouter(
    tags=["Session Management & Administrative Overrides"],
)


@router.post(
    "/api/private/session/logout",
    summary="Log out of the current active session and clear HTTP-Only cookies.",
    status_code=status.HTTP_200_OK,
    response_model=SessionLogoutResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def logout_current_session(
    request: Request,
    response: Response,
    service: SessionService = Depends(),
):
    """Gracefully ends the calling user's active session and purges auth cookies."""
    user_id: UUID = getattr(request.state, "user_id", None)
    session_id: UUID = getattr(request.state, "session_id", None)

    logout_res = await service.logout_own_session(user_id=user_id, session_id=session_id)

    # Clear authentication cookies
    response.delete_cookie(key="access_token", path="/")
    response.delete_cookie(key="refresh_token", path="/api/public/auth")

    return logout_res


@router.get(
    "/api/private/session/me/sessions",
    summary="List all active sessions owned by the currently authenticated user.",
    status_code=status.HTTP_200_OK,
    response_model=List[OwnSessionItemResponse],
    dependencies=[
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def list_my_active_sessions(
    request: Request,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: SessionService = Depends(),
) -> List[OwnSessionItemResponse]:
    """Returns all active devices/terminals signed into the caller's own account."""
    current_session_id: UUID | None = getattr(request.state, "session_id", None)
    return await service.list_own_active_sessions(
        user_id=user_id,
        current_session_id=current_session_id,
    )


@router.delete(
    "/api/private/session/me/sessions/{session_id}",
    summary="Revoke one of the authenticated user's own active sessions.",
    status_code=status.HTTP_200_OK,
    response_model=SessionLogoutResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def revoke_my_session(
    session_id: UUID,
    request: Request,
    response: Response,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: SessionService = Depends(),
) -> SessionLogoutResponse:
    """Signs out a specific device owned by the caller. Clears cookies if revoking the current session."""
    current_session_id: UUID | None = getattr(request.state, "session_id", None)
    res = await service.revoke_own_session_by_id(
        user_id=user_id,
        session_id=session_id,
    )
    if current_session_id is not None and current_session_id == session_id:
        response.delete_cookie(key="access_token", path="/")
        response.delete_cookie(key="refresh_token", path="/api/public/auth")
    return res


@router.post(
    "/api/private/session/me/sessions/revoke-others",
    summary="Sign out all other active devices owned by the authenticated user.",
    status_code=status.HTTP_200_OK,
    response_model=SessionLogoutResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def revoke_my_other_sessions(
    request: Request,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: SessionService = Depends(),
) -> SessionLogoutResponse:
    """Signs out all other devices owned by the caller while keeping the current session active."""
    current_session_id: UUID | None = getattr(request.state, "session_id", None)
    if current_session_id is None:
        return await service.revoke_other_own_sessions(
            user_id=user_id,
            current_session_id=UUID(int=0),
        )
    return await service.revoke_other_own_sessions(
        user_id=user_id,
        current_session_id=current_session_id,
    )


@router.get(
    "/api/private/admin/sessions/active-sessions",
    summary="List all active sessions across all users with identity telemetry (Admin only).",
    status_code=status.HTTP_200_OK,
    response_model=List[AdminUserSessionListItemResponse],
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN, RoleName.ADMIN)),
        Depends(require_permission(SystemPermission.SESSION_SESSION_READ)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def get_all_active_sessions(
    service: SessionService = Depends(),
):
    """Retrieve all active terminal sessions enterprise-wide for administrative monitoring and auditing."""
    return await service.get_all_active_sessions()



@router.delete(
    "/api/private/admin/sessions/{session_id}/terminate",
    summary="Admin force-logout a specific session by its UUID.",
    status_code=status.HTTP_200_OK,
    response_model=SessionLogoutResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN, RoleName.ADMIN)),
        Depends(require_permission(SystemPermission.SESSION_SESSION_REVOKE)),
        Depends(rate_limit_by_user(max_requests=30, window_sec=60)),
    ],
)
async def admin_logout_session_by_id(
    session_id: UUID,
    service: SessionService = Depends(),
):
    """Force-terminates a specific active session. Target terminal is immediately revoked."""
    return await service.admin_force_logout_by_session_id(session_id=session_id)


@router.post(
    "/api/private/admin/sessions/terminate-all",
    summary="Admin emergency mass termination of ALL active sessions enterprise-wide (Requires password re-entry).",
    status_code=status.HTTP_200_OK,
    response_model=SessionLogoutResponse,
    dependencies=[
        Depends(require_user_profile_and_get_id),
        Depends(require_role(RoleName.SUPER_ADMIN, RoleName.ADMIN)),
        Depends(require_permission(SystemPermission.SESSION_SESSION_REVOKE)),
        Depends(require_sudo_credential),
        Depends(rate_limit_by_user(max_requests=5, window_sec=300)),
    ],
)
async def admin_logout_all_sessions(
    service: SessionService = Depends(),
):
    """Emergency mass-terminates ALL active sessions enterprise-wide across all terminals with step-up admin verification."""
    return await service.admin_force_logout_all_sessions()
