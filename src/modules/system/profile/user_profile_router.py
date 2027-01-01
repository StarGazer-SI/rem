from uuid import UUID

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile, status

from dependencies.current_user import (
    get_current_user_id,
    require_user_profile_and_get_id,
)
from dependencies.rate_limit import rate_limit_by_user
from modules.system.profile.user_profile_schema import (
    CreateUserProfileRequest,
    ProfilePhotoUploadResponse,
    UpdateUserProfileRequest,
    UserProfileResponse,
)
from modules.system.profile.user_profile_service import UserProfileService

router = APIRouter(
    prefix="/api/private/profile",
    tags=["Private: User Profile Onboarding & Management"],
)


@router.get(
    "/{target_user_id}/avatar",
    summary="Retrieve a user's profile photo for authenticated teammates.",
    status_code=status.HTTP_200_OK,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=240, window_sec=60)),
    ],
)
async def get_user_avatar(
    target_user_id: UUID,
    _viewer_user_id: UUID = Depends(get_current_user_id),
    service: UserProfileService = Depends(),
) -> Response:
    """Streams any user's uploaded profile photo so avatars display globally across Workspaces & Admin views."""
    data, content_type = await service.get_user_avatar_bytes(
        target_user_id=target_user_id
    )
    return Response(
        content=data,
        media_type=content_type,
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.get(
    "/me",
    summary="Retrieve the authenticated user's profile record.",
    status_code=status.HTTP_200_OK,
    response_model=UserProfileResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=60, window_sec=60)),
    ],
)
async def get_my_profile(
    user_id: UUID = Depends(get_current_user_id),
    service: UserProfileService = Depends(),
) -> UserProfileResponse:
    """Returns the caller's profile record (404 PROFILE_NOT_FOUND if onboarding is incomplete)."""
    return await service.get_my_profile(user_id=user_id)


@router.post(
    "/me/photo",
    summary="Upload and verify a profile photo (JPEG, PNG, WebP, or GIF up to 5 MB).",
    status_code=status.HTTP_201_CREATED,
    response_model=ProfilePhotoUploadResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def upload_my_profile_photo(
    file: UploadFile = File(...),
    user_id: UUID = Depends(get_current_user_id),
    service: UserProfileService = Depends(),
) -> ProfilePhotoUploadResponse:
    """
    Validates raw image magic bytes, stores the photo under an isolated user-scoped
    S3 prefix, and returns a presigned display URL + S3 key.
    """
    return await service.upload_profile_photo(user_id=user_id, file=file)


@router.post(
    "/me",
    summary="Create the authenticated user's profile record and unlock workspace access.",
    status_code=status.HTTP_201_CREATED,
    response_model=UserProfileResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=10, window_sec=60)),
    ],
)
async def create_my_profile(
    payload: CreateUserProfileRequest,
    request: Request,
    user_id: UUID = Depends(get_current_user_id),
    service: UserProfileService = Depends(),
) -> UserProfileResponse:
    """
    Creates the 1-to-1 profile record for an ACTIVE verified user who has not yet
    completed onboarding, and immediately unlocks Redis profile-completion caches.
    """
    session_id: UUID | None = getattr(request.state, "session_id", None)
    return await service.create_my_profile(
        user_id=user_id,
        payload=payload,
        session_id=session_id,
    )


@router.patch(
    "/me",
    summary="Update the authenticated user's existing profile record.",
    status_code=status.HTTP_200_OK,
    response_model=UserProfileResponse,
    dependencies=[
        Depends(rate_limit_by_user(max_requests=20, window_sec=60)),
    ],
)
async def update_my_profile(
    payload: UpdateUserProfileRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: UserProfileService = Depends(),
) -> UserProfileResponse:
    """Updates personal details, address, or profile photo for an existing profile."""
    return await service.update_my_profile(user_id=user_id, payload=payload)
