from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field

from base.schema import BaseSchema
from utils.schema_response import SchemaResponseDetails


class Tier0LockedItemResponse(BaseSchema):
    """Read-only, secret-masked observability item for an Orchestrator-owned Tier 0 env var."""

    env_var: str
    group: str
    value: Any = None
    configured: bool
    is_secret: bool
    index_bound: bool
    bridged_to_tier1: bool
    restart_required: bool
    managed_by: str = "orchestrator_env"
    description: str


class ConfigSectionDetailResponse(BaseSchema):
    """Typed Tier 1 section view including effective values, raw DB overrides, provenance, and schema."""

    section: str
    risk_tier: str
    description: str
    effective_values: dict[str, Any]
    db_override: dict[str, Any] | None = None
    provenance: dict[str, str]
    tier0_bridged_fields: dict[str, str]
    json_schema: dict[str, Any]


class SystemConfigOverviewResponse(BaseSchema):
    """Complete Admin configuration control plane payload."""

    version: int
    etag: str
    hydrated: bool
    loaded_at: datetime
    local_autodetect_eligible: bool
    sections: list[ConfigSectionDetailResponse]
    tier0_locked: list[Tier0LockedItemResponse]


class SystemConfigSingleSectionResponse(BaseSchema):
    """Admin response for a single typed Tier 1 section."""

    version: int
    etag: str
    section: ConfigSectionDetailResponse


class ConfigPatchRequest(BaseSchema):
    """Partial deep-merge update payload for a Tier 1 section."""

    patch: dict[str, Any] = Field(
        ...,
        description="Partial or full section dictionary merged into effective config and validated atomically.",
    )
    reason: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Mandatory audit justification for this configuration change.",
    )
    admin_username: str | None = Field(
        default=None,
        description="Required for HIGH_IMPACT sections (step-up sudo verification).",
    )
    admin_password: str | None = Field(
        default=None,
        description="Required for HIGH_IMPACT sections (step-up sudo verification).",
    )


class ConfigResetRequest(BaseSchema):
    """Reset a Tier 1 section override back to Tier 0 (.env) or Tier -1 code defaults."""

    reason: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Mandatory audit justification for resetting this section.",
    )
    admin_username: str | None = None
    admin_password: str | None = None


class ConfigRollbackRequest(BaseSchema):
    """Step-up authenticated rollback payload to restore an immutable historical snapshot."""

    reason: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Mandatory audit justification for rolling back configuration.",
    )
    admin_username: str = Field(..., min_length=1)
    admin_password: str = Field(..., min_length=1)


class ConfigImportRequest(BaseSchema):
    """GitOps / CI-CD JSON configuration import payload with dry-run preview support."""

    sections: dict[str, dict[str, Any]] = Field(
        ...,
        description="Mapping of dotted section keys (e.g. 'rag.retrieval') to override payloads.",
    )
    mode: Literal["merge", "replace"] = Field(
        default="merge",
        description="'merge' updates only provided sections; 'replace' resets omitted sections to defaults.",
    )
    dry_run: bool = Field(
        default=False,
        description="When true, validates and returns planned section diffs without writing to DB.",
    )
    reason: str = Field(
        ...,
        min_length=3,
        max_length=255,
        description="Mandatory audit justification for importing configuration.",
    )
    admin_username: str = Field(..., min_length=1)
    admin_password: str = Field(..., min_length=1)


class ConfigMutationActionResponse(BaseSchema):
    """Standardized mutation response for PATCH / DELETE / ROLLBACK."""

    version: int
    etag: str
    section: str
    effective_values: dict[str, Any] | None = None
    provenance: dict[str, str] | None = None
    response_details: SchemaResponseDetails


class ConfigSnapshotItemResponse(BaseSchema):
    """Single immutable configuration history record."""

    id: UUID
    version: int
    scope_type: str
    scope_id: UUID | None = None
    section: str
    action: str
    previous_payload: dict[str, Any] | None = None
    new_payload: dict[str, Any] | None = None
    changed_by_id: UUID | None = None
    reason: str
    created_at: datetime


class ConfigHistoryListResponse(BaseSchema):
    """Paginated immutable configuration snapshot history."""

    total: int
    limit: int
    offset: int
    items: list[ConfigSnapshotItemResponse]


class ConfigExportResponse(BaseSchema):
    """Portable export of active Tier 1 overrides for GitOps / backup."""

    schema_version: str
    version: int
    exported_at: datetime
    sections: dict[str, dict[str, Any]]


class ConfigImportDiffItem(BaseSchema):
    section: str
    operation: Literal["UPDATE", "RESET", "UNCHANGED"]
    previous_override: dict[str, Any] | None = None
    next_override: dict[str, Any] | None = None


class ConfigImportResponse(BaseSchema):
    """Result of dry-run validation or committed GitOps import."""

    dry_run: bool
    mode: Literal["merge", "replace"]
    version: int
    etag: str
    changes: list[ConfigImportDiffItem]
    response_details: SchemaResponseDetails


class LocalModelsRefreshResponse(BaseSchema):
    """Result of manual local model discovery cache refresh."""

    eligible: bool
    detected_models: list[str]
    available_models: list[dict[str, str]]
    response_details: SchemaResponseDetails


class SelectableModelItem(BaseSchema):
    """Safe end-user chat model descriptor."""

    id: str
    source: str


class CapabilitiesFeaturesResponse(BaseSchema):
    web_search_enabled: bool
    reranker_enabled: bool
    crag_enabled: bool


class CapabilitiesLimitsResponse(BaseSchema):
    max_file_size_bytes: int
    attachment_inline_max_tokens: int
    attachment_small_doc_inline_max_tokens: int
    attachment_max_image_bytes: int


class CapabilitiesModelsResponse(BaseSchema):
    default_model: str
    available_models: list[SelectableModelItem]


class SystemCapabilitiesResponse(BaseSchema):
    """Strictly allowlisted end-user UI capabilities (never leaks internal weights or secrets)."""

    config_version: int
    etag: str
    features: CapabilitiesFeaturesResponse
    limits: CapabilitiesLimitsResponse
    models: CapabilitiesModelsResponse
