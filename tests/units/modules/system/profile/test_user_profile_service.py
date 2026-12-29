"""Unit tests for UserProfileService: onboarding creation, photo validation, IDOR & cache unlock."""

import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import UploadFile

from exceptions.app_exception import (
    BadRequestException,
    ConflictException,
    ForbiddenException,
)
from modules.system.authentication.auth_model import UserStatus
from modules.system.profile.user_profile_model import UserGender
from modules.system.profile.user_profile_schema import CreateUserProfileRequest
from modules.system.profile.user_profile_service import (
    MAX_PROFILE_PHOTO_BYTES,
    UserProfileService,
    detect_verified_image_format,
    validate_owned_avatar_key,
)


def _valid_png_bytes() -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _make_service():
    profile_repo = AsyncMock()
    profile_repo.db = AsyncMock()
    auth_repo = AsyncMock()
    cache_utils = MagicMock()
    cache_utils.profile_completion_cache = AsyncMock()
    cache_utils.create_cache_key.side_effect = lambda session_id, user_id: f"session:{user_id}:{session_id}"
    cache_utils.async_cache = AsyncMock()
    s3_service = AsyncMock()
    s3_service.upload_bytes.return_value = "s3://bucket/avatars/key.png"
    s3_service.generate_download_url.return_value = "https://s3.example.com/signed-avatar.png"
    s3_service.get_file_byte_size.return_value = 1024

    svc = UserProfileService(
        profile_repo=profile_repo,
        auth_repo=auth_repo,
        cache_utils=cache_utils,
        s3_service=s3_service,
    )
    return svc, profile_repo, auth_repo, cache_utils, s3_service


def test_detect_verified_image_format_allows_safe_rasters_and_rejects_svg():
    assert detect_verified_image_format(b"\xff\xd8\xff\xe0" + b"\x00" * 12) == ("image/jpeg", "jpg")
    assert detect_verified_image_format(_valid_png_bytes()) == ("image/png", "png")
    assert detect_verified_image_format(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 4) == ("image/webp", "webp")
    assert detect_verified_image_format(b"GIF89a" + b"\x00" * 10) == ("image/gif", "gif")

    # SVG / XSS / plain text must be rejected
    assert detect_verified_image_format(b"<svg onload=alert(1)></svg>") is None
    assert detect_verified_image_format(b"hello world plain text") is None
    assert detect_verified_image_format(b"tiny") is None


def test_validate_owned_avatar_key_prevents_idor_and_traversal():
    user_a = uuid4()
    user_b = uuid4()

    valid_key = f"avatars/{user_a}/abc123.png"
    assert validate_owned_avatar_key(user_a, valid_key) == valid_key
    assert validate_owned_avatar_key(user_a, None) is None

    # Another user's avatar key -> Forbidden
    with pytest.raises(ForbiddenException):
        validate_owned_avatar_key(user_a, f"avatars/{user_b}/abc123.png")

    # Path traversal -> Forbidden
    with pytest.raises(ForbiddenException):
        validate_owned_avatar_key(user_a, f"avatars/{user_a}/../{user_b}/abc123.png")


@pytest.mark.asyncio
async def test_upload_profile_photo_validates_bytes_and_size():
    svc, profile_repo, auth_repo, _, s3_service = _make_service()
    uid = uuid4()
    auth_repo.get_by_id.return_value = SimpleNamespace(
        id=uid, user_code="USR-1", status=UserStatus.ACTIVE
    )
    profile_repo.get_by_id.return_value = None

    # Valid PNG upload succeeds
    valid_file = UploadFile(filename="me.png", file=io.BytesIO(_valid_png_bytes()))
    res = await svc.upload_profile_photo(user_id=uid, file=valid_file)
    assert res.avatar_s3_key.startswith(f"avatars/{uid}/")
    assert res.avatar_s3_key.endswith(".png")
    assert res.content_type == "image/png"
    assert res.avatar_url == "https://s3.example.com/signed-avatar.png"
    s3_service.upload_bytes.assert_awaited_once()

    # Spoofed SVG upload fails
    svg_file = UploadFile(filename="avatar.png", file=io.BytesIO(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"))
    with pytest.raises(BadRequestException) as exc_svg:
        await svc.upload_profile_photo(user_id=uid, file=svg_file)
    assert exc_svg.value.error_code == "INVALID_PROFILE_PHOTO"

    # Oversized (>5 MB) fails
    big_file = UploadFile(filename="huge.png", file=io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * (MAX_PROFILE_PHOTO_BYTES + 1)))
    with pytest.raises(BadRequestException) as exc_big:
        await svc.upload_profile_photo(user_id=uid, file=big_file)
    assert exc_big.value.error_code == "PROFILE_PHOTO_TOO_LARGE"


@pytest.mark.asyncio
async def test_create_my_profile_blocks_inactive_and_duplicate_and_unlocks_redis():
    svc, profile_repo, auth_repo, cache_utils, _ = _make_service()
    uid = uuid4()
    sid = uuid4()
    payload = CreateUserProfileRequest(
        first_name="Jane",
        last_name="Doe",
        gender=UserGender.FEMALE,
        cellphone_number="+63 917 123 4567",
        avatar_s3_key=f"avatars/{uid}/photo.png",
    )

    # 1. Pending/inactive user cannot create profile
    auth_repo.get_by_id.return_value = SimpleNamespace(
        id=uid, user_code="USR-1", status=UserStatus.PENDING
    )
    with pytest.raises(ForbiddenException) as exc_inactive:
        await svc.create_my_profile(user_id=uid, payload=payload, session_id=sid)
    assert exc_inactive.value.error_code == "ACCOUNT_NOT_ACTIVE"

    # 2. Active user without profile succeeds and unlocks Redis profile flag + session payload
    auth_repo.get_by_id.return_value = SimpleNamespace(
        id=uid, user_code="USR-1", status=UserStatus.ACTIVE
    )
    profile_repo.get_by_id.return_value = None
    profile_repo.create.return_value = SimpleNamespace(
        user_id=uid,
        first_name="Jane",
        middle_name=None,
        last_name="Doe",
        suffix=None,
        nickname=None,
        date_of_birth=None,
        gender=UserGender.FEMALE,
        cellphone_number="+63 917 123 4567",
        avatar_s3_key=f"avatars/{uid}/photo.png",
        street=None,
        city=None,
        province_state=None,
        postal_code=None,
        country="Philippines",
    )
    cache_utils.async_cache.get.return_value = json.dumps({"is_profile_completed": False, "is_active": True})
    cache_utils.async_cache.ttl.return_value = 900

    created = await svc.create_my_profile(user_id=uid, payload=payload, session_id=sid)
    assert created.first_name == "Jane"
    assert created.avatar_url == "https://s3.example.com/signed-avatar.png"
    cache_utils.profile_completion_cache.assert_awaited_once_with(
        user_id=uid, is_profile_completed=True
    )
    # Session payload in Redis was patched to is_profile_completed=True
    cache_utils.async_cache.set.assert_awaited_once()
    written_value = json.loads(cache_utils.async_cache.set.call_args.kwargs["value"])
    assert written_value["is_profile_completed"] is True

    # 3. Duplicate creation returns 409 Conflict
    profile_repo.get_by_id.return_value = SimpleNamespace(user_id=uid)
    with pytest.raises(ConflictException) as exc_dup:
        await svc.create_my_profile(user_id=uid, payload=payload, session_id=sid)
    assert exc_dup.value.error_code == "PROFILE_ALREADY_EXISTS"
