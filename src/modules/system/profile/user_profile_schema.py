from datetime import date
import re
from uuid import UUID

from pydantic import Field, field_validator

from base.schema import BaseSchema
from modules.system.profile.user_profile_model import UserGender

PHONE_REGEX = re.compile(r"^[0-9+\-\s()]{7,20}$")


def _clean_optional_str(val: str | None) -> str | None:
    if val is None:
        return None
    cleaned = val.strip()
    return cleaned if cleaned else None


def _validate_dob(val: date | None) -> date | None:
    if val is None:
        return None
    today = date.today()
    if val > today:
        raise ValueError("Date of birth cannot be in the future.")
    if val.year < 1900:
        raise ValueError("Date of birth must be on or after 1900.")
    return val


class CreateUserProfileRequest(BaseSchema):
    """Payload to create the authenticated user's profile record during onboarding."""

    first_name: str = Field(..., min_length=1, max_length=50)
    middle_name: str | None = Field(default=None, max_length=50)
    last_name: str = Field(..., min_length=1, max_length=50)
    suffix: str | None = Field(default=None, max_length=10)
    nickname: str | None = Field(default=None, max_length=50)
    date_of_birth: date | None = Field(default=None)
    gender: UserGender = Field(...)
    cellphone_number: str = Field(..., min_length=7, max_length=20)
    avatar_s3_key: str | None = Field(default=None, max_length=500)

    street: str | None = Field(default=None, max_length=150)
    city: str | None = Field(default=None, max_length=100)
    province_state: str | None = Field(default=None, max_length=100)
    postal_code: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default="Philippines", max_length=100)

    @field_validator("first_name", "last_name")
    @classmethod
    def validate_required_name(cls, val: str) -> str:
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("Name cannot be blank.")
        return cleaned

    @field_validator(
        "middle_name",
        "suffix",
        "nickname",
        "avatar_s3_key",
        "street",
        "city",
        "province_state",
        "postal_code",
        "country",
    )
    @classmethod
    def normalize_optional_strings(cls, val: str | None) -> str | None:
        return _clean_optional_str(val)

    @field_validator("cellphone_number")
    @classmethod
    def validate_phone(cls, val: str) -> str:
        cleaned = val.strip()
        if not PHONE_REGEX.match(cleaned):
            raise ValueError(
                "Cellphone number must be 7-20 characters and contain only digits, +, -, spaces, or parentheses."
            )
        return cleaned

    @field_validator("date_of_birth")
    @classmethod
    def validate_date_of_birth(cls, val: date | None) -> date | None:
        return _validate_dob(val)


class UpdateUserProfileRequest(BaseSchema):
    """Partial update payload for an existing authenticated user profile."""

    first_name: str | None = Field(default=None, min_length=1, max_length=50)
    middle_name: str | None = Field(default=None, max_length=50)
    last_name: str | None = Field(default=None, min_length=1, max_length=50)
    suffix: str | None = Field(default=None, max_length=10)
    nickname: str | None = Field(default=None, max_length=50)
    date_of_birth: date | None = Field(default=None)
    gender: UserGender | None = Field(default=None)
    cellphone_number: str | None = Field(default=None, min_length=7, max_length=20)
    avatar_s3_key: str | None = Field(default=None, max_length=500)

    street: str | None = Field(default=None, max_length=150)
    city: str | None = Field(default=None, max_length=100)
    province_state: str | None = Field(default=None, max_length=100)
    postal_code: str | None = Field(default=None, max_length=20)
    country: str | None = Field(default=None, max_length=100)

    @field_validator("first_name", "last_name")
    @classmethod
    def validate_optional_name(cls, val: str | None) -> str | None:
        if val is None:
            return None
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("Name cannot be blank.")
        return cleaned

    @field_validator(
        "middle_name",
        "suffix",
        "nickname",
        "avatar_s3_key",
        "street",
        "city",
        "province_state",
        "postal_code",
        "country",
    )
    @classmethod
    def normalize_optional_strings(cls, val: str | None) -> str | None:
        return _clean_optional_str(val)

    @field_validator("cellphone_number")
    @classmethod
    def validate_optional_phone(cls, val: str | None) -> str | None:
        if val is None:
            return None
        cleaned = val.strip()
        if not PHONE_REGEX.match(cleaned):
            raise ValueError(
                "Cellphone number must be 7-20 characters and contain only digits, +, -, spaces, or parentheses."
            )
        return cleaned

    @field_validator("date_of_birth")
    @classmethod
    def validate_optional_dob(cls, val: date | None) -> date | None:
        return _validate_dob(val)


class ProfilePhotoUploadResponse(BaseSchema):
    """Returned after validating and storing an uploaded profile photo in S3."""

    avatar_s3_key: str
    avatar_url: str
    content_type: str
    size_bytes: int


class UserProfileResponse(BaseSchema):
    user_id: UUID
    user_code: str | None = None
    first_name: str | None = None
    middle_name: str | None = None
    last_name: str | None = None
    suffix: str | None = None
    nickname: str | None = None
    date_of_birth: date | None = None
    gender: str | None = None
    cellphone_number: str | None = None
    avatar_s3_key: str | None = None
    avatar_url: str | None = None
    street: str | None = None
    city: str | None = None
    province_state: str | None = None
    postal_code: str | None = None
    country: str | None = None
