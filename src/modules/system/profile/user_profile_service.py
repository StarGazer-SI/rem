import json
from uuid import UUID, uuid4

from fastapi import Depends, UploadFile
from loguru import logger
from sqlalchemy.exc import IntegrityError

from database.s3_service import S3StorageService
from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
    NotFoundException,
    UnauthorizedException,
)
from modules.system.authentication.auth_model import UserStatus
from modules.system.authentication.auth_repository import AuthenticationRepository
from modules.system.profile.user_profile_model import UserProfile
from modules.system.profile.user_profile_repository import UserProfileRepository
from modules.system.profile.user_profile_schema import (
    CreateUserProfileRequest,
    ProfilePhotoUploadResponse,
    UpdateUserProfileRequest,
    UserProfileResponse,
)
from utils.maintain_cache_key import MaintainCacheKeyUtils

MAX_PROFILE_PHOTO_BYTES = 5 * 1024 * 1024  # 5 MB hard cap
_PHOTO_READ_CHUNK_BYTES = 64 * 1024
_AVATAR_URL_TTL_SECONDS = 3600


def detect_verified_image_format(data: bytes) -> tuple[str, str] | None:
    """
    Inspects raw file magic bytes to verify an uploaded profile photo is a safe
    raster image (JPEG, PNG, WebP, or GIF). Explicitly rejects SVG/HTML/scripts
    and spoofed MIME headers.

    Returns ``(canonical_content_type, file_extension)`` or ``None``.
    """
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return ("image/jpeg", "jpg")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ("image/png", "png")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("image/webp", "webp")
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ("image/gif", "gif")
    return None


def build_user_avatar_prefix(user_id: UUID) -> str:
    return f"avatars/{user_id}/"


def validate_owned_avatar_key(user_id: UUID, avatar_s3_key: str | None) -> str | None:
    """
    Prevents IDOR / path-traversal attacks by requiring any submitted avatar S3 key
    to live strictly under ``avatars/{user_id}/`` with no parent-directory segments.
    """
    if avatar_s3_key is None:
        return None
    cleaned = avatar_s3_key.strip()
    if not cleaned:
        return None
    expected_prefix = build_user_avatar_prefix(user_id)
    if (
        not cleaned.startswith(expected_prefix)
        or ".." in cleaned
        or "\\" in cleaned
        or len(cleaned) <= len(expected_prefix)
    ):
        raise ForbiddenException(
            message="Invalid profile photo reference for this account.",
            error_code="INVALID_AVATAR_KEY",
        )
    return cleaned


class UserProfileService:
    """High-security self-service profile creation, update, and photo upload service."""

    def __init__(
        self,
        profile_repo: UserProfileRepository = Depends(),
        auth_repo: AuthenticationRepository = Depends(),
        cache_utils: MaintainCacheKeyUtils = Depends(),
        s3_service: S3StorageService = Depends(),
    ):
        self._profile_repo = profile_repo
        self._auth_repo = auth_repo
        self._cache_utils = cache_utils
        self._s3_service = s3_service

    async def resolve_avatar_url(self, avatar_s3_key: str | None) -> str | None:
        if not avatar_s3_key:
            return None
        try:
            return await self._s3_service.generate_download_url(
                object_key=avatar_s3_key,
                expires_in=_AVATAR_URL_TTL_SECONDS,
            )
        except Exception as exc:
            logger.warning(f"Failed to presign avatar URL for key '{avatar_s3_key}': {exc}")
            return None

    async def get_user_avatar_bytes(
        self,
        *,
        target_user_id: UUID,
    ) -> tuple[bytes, str]:
        """Fetch verified profile photo bytes for any user so teammates can see each other's avatars."""
        profile = await self._profile_repo.get_by_id(target_user_id)
        if profile is None or not profile.avatar_s3_key:
            raise NotFoundException(
                message="Profile photo not found.",
                error_code="AVATAR_NOT_FOUND",
            )
        try:
            data, content_type = await self._s3_service.download_bytes(
                profile.avatar_s3_key
            )
        except Exception as exc:
            logger.warning(
                f"Failed to download avatar for user={target_user_id} key='{profile.avatar_s3_key}': {exc}"
            )
            raise NotFoundException(
                message="Profile photo unavailable.",
                error_code="AVATAR_NOT_FOUND",
            ) from exc
        return data, (content_type or "image/jpeg")

    async def _to_response(
        self,
        profile: UserProfile,
        *,
        user_code: str | None = None,
    ) -> UserProfileResponse:
        avatar_url = await self.resolve_avatar_url(profile.avatar_s3_key)
        gender_val = (
            profile.gender.value
            if hasattr(profile.gender, "value")
            else str(profile.gender)
        )
        return UserProfileResponse(
            user_id=profile.user_id,
            user_code=user_code,
            first_name=profile.first_name,
            middle_name=profile.middle_name,
            last_name=profile.last_name,
            suffix=profile.suffix,
            nickname=profile.nickname,
            date_of_birth=profile.date_of_birth,
            gender=gender_val,
            cellphone_number=profile.cellphone_number,
            avatar_s3_key=profile.avatar_s3_key,
            avatar_url=avatar_url,
            street=profile.street,
            city=profile.city,
            province_state=profile.province_state,
            postal_code=profile.postal_code,
            country=profile.country,
        )

    async def _mark_profile_completed_in_cache(
        self,
        *,
        user_id: UUID,
        session_id: UUID | None = None,
    ) -> None:
        """
        Atomically updates both the dedicated `user:profile_completed:{user_id}` key
        and the caller's active Redis session payload so all private routes unlock
        immediately without requiring re-login.
        """
        await self._cache_utils.profile_completion_cache(
            user_id=user_id,
            is_profile_completed=True,
        )
        if session_id is None:
            return
        try:
            session_key = self._cache_utils.create_cache_key(
                session_id=str(session_id),
                user_id=str(user_id),
            )
            raw = await self._cache_utils.async_cache.get(session_key)
            if raw is None:
                return
            payload = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
            payload["is_profile_completed"] = True
            ttl = await self._cache_utils.async_cache.ttl(session_key)
            if isinstance(ttl, int) and ttl > 0:
                await self._cache_utils.async_cache.set(
                    name=session_key,
                    value=json.dumps(payload),
                    ex=ttl,
                )
            else:
                await self._cache_utils.async_cache.set(
                    name=session_key,
                    value=json.dumps(payload),
                )
        except Exception as exc:
            logger.warning(
                f"Failed to patch is_profile_completed in Redis session {session_id}: {exc}"
            )

    async def get_my_profile(self, user_id: UUID) -> UserProfileResponse:
        user = await self._auth_repo.get_by_id(user_id)
        if not user:
            raise UnauthorizedException(message="Authenticated user no longer exists.")

        profile = await self._profile_repo.get_by_id(user_id)
        if not profile:
            raise NotFoundException(
                message="Profile has not been created yet.",
                error_code="PROFILE_NOT_FOUND",
            )
        return await self._to_response(profile, user_code=user.user_code)

    async def upload_profile_photo(
        self,
        *,
        user_id: UUID,
        file: UploadFile,
    ) -> ProfilePhotoUploadResponse:
        user = await self._auth_repo.get_by_id(user_id)
        if not user:
            raise UnauthorizedException(message="Authenticated user no longer exists.")
        if user.status != UserStatus.ACTIVE:
            raise ForbiddenException(
                message="Only active verified accounts can upload a profile photo.",
                error_code="ACCOUNT_NOT_ACTIVE",
            )

        # Read with a strict upper bound so oversized payloads cannot exhaust RAM.
        chunks: list[bytes] = []
        total_size = 0
        while True:
            chunk = await file.read(_PHOTO_READ_CHUNK_BYTES)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_PROFILE_PHOTO_BYTES:
                raise BadRequestException(
                    message="Profile photo must be 5 MB or smaller.",
                    error_code="PROFILE_PHOTO_TOO_LARGE",
                )
            chunks.append(chunk)

        raw_bytes = b"".join(chunks)
        detected = detect_verified_image_format(raw_bytes)
        if detected is None:
            raise BadRequestException(
                message="Invalid image file. Please upload a JPEG, PNG, WebP, or GIF image.",
                error_code="INVALID_PROFILE_PHOTO",
            )

        canonical_mime, ext = detected
        object_key = f"{build_user_avatar_prefix(user_id)}{uuid4().hex}.{ext}"

        await self._s3_service.upload_bytes(
            object_key=object_key,
            data=raw_bytes,
            content_type=canonical_mime,
        )

        # If the user already has a profile record, attach the new photo immediately.
        existing = await self._profile_repo.get_by_id(user_id)
        if existing is not None:
            existing.avatar_s3_key = object_key
            self._profile_repo.db.add(existing)
            await self._profile_repo.db.commit()

        avatar_url = await self._s3_service.generate_download_url(
            object_key=object_key,
            expires_in=_AVATAR_URL_TTL_SECONDS,
        )

        return ProfilePhotoUploadResponse(
            avatar_s3_key=object_key,
            avatar_url=avatar_url,
            content_type=canonical_mime,
            size_bytes=total_size,
        )

    async def create_my_profile(
        self,
        *,
        user_id: UUID,
        payload: CreateUserProfileRequest,
        session_id: UUID | None = None,
    ) -> UserProfileResponse:
        user = await self._auth_repo.get_by_id(user_id)
        if not user:
            raise UnauthorizedException(message="Authenticated user no longer exists.")

        if user.status != UserStatus.ACTIVE:
            raise ForbiddenException(
                message="Account must be verified and active before creating a profile.",
                error_code="ACCOUNT_NOT_ACTIVE",
            )

        existing = await self._profile_repo.get_by_id(user_id)
        if existing is not None:
            # Ensure cache is consistent even if caller retries after an earlier commit.
            await self._mark_profile_completed_in_cache(
                user_id=user_id,
                session_id=session_id,
            )
            raise ConflictException(
                message="Profile already exists for this account.",
                error_code="PROFILE_ALREADY_EXISTS",
            )

        verified_avatar_key = validate_owned_avatar_key(user_id, payload.avatar_s3_key)
        if verified_avatar_key is not None:
            byte_size = await self._s3_service.get_file_byte_size(verified_avatar_key)
            if byte_size is None:
                raise BadRequestException(
                    message="Uploaded profile photo could not be found. Please upload it again.",
                    error_code="PROFILE_PHOTO_NOT_FOUND",
                )

        profile_data = payload.model_dump()
        profile_data["user_id"] = user_id
        profile_data["avatar_s3_key"] = verified_avatar_key

        try:
            created = await self._profile_repo.create(data=profile_data, commit=True)
        except IntegrityError:
            await self._profile_repo.db.rollback()
            raise ConflictException(
                message="Profile already exists for this account.",
                error_code="PROFILE_ALREADY_EXISTS",
            )

        await self._mark_profile_completed_in_cache(
            user_id=user_id,
            session_id=session_id,
        )

        logger.info(f"Created user profile for verified user {user_id}.")
        return await self._to_response(created, user_code=user.user_code)

    async def update_my_profile(
        self,
        *,
        user_id: UUID,
        payload: UpdateUserProfileRequest,
    ) -> UserProfileResponse:
        user = await self._auth_repo.get_by_id(user_id)
        if not user:
            raise UnauthorizedException(message="Authenticated user no longer exists.")

        profile = await self._profile_repo.get_by_id(user_id)
        if not profile:
            raise NotFoundException(
                message="Profile not found. Complete profile setup first.",
                error_code="PROFILE_NOT_FOUND",
            )

        updates = payload.model_dump(exclude_unset=True)
        if "avatar_s3_key" in updates:
            verified_key = validate_owned_avatar_key(user_id, updates["avatar_s3_key"])
            if verified_key is not None:
                byte_size = await self._s3_service.get_file_byte_size(verified_key)
                if byte_size is None:
                    raise BadRequestException(
                        message="Uploaded profile photo could not be found.",
                        error_code="PROFILE_PHOTO_NOT_FOUND",
                    )
            updates["avatar_s3_key"] = verified_key

        for field_name, value in updates.items():
            setattr(profile, field_name, value)

        self._profile_repo.db.add(profile)
        await self._profile_repo.db.commit()
        await self._profile_repo.db.refresh(profile)

        return await self._to_response(profile, user_code=user.user_code)
