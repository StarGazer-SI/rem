from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger
from pydantic import ValidationError

from clients.openai_client import VisionCapabilityError, probe_model_vision_support
from clients.redis_client import redis_client
from core.runtime_config import (
    CONFIG_SOURCE_LABELS,
    MANIFEST_SCHEMA_VERSION,
    RISK_TIER_LABELS,
    SECTION_REGISTRY,
    RiskTier,
    RuntimeConfigStore,
    build_tier0_env_export,
    build_tier0_locked_status,
    deep_merge_dict,
    enrich_json_schema_labels,
    get_field_display_meta,
    get_section_display_meta,
    resolve_section_with_provenance,
    runtime_config_store,
)
from core.settings import Settings, settings as default_settings
from dependencies.credential_guard import verify_sudo_credential
from exceptions.app_exception import (
    BadRequestException,
    ForbiddenException,
    NotFoundException,
    UnprocessableEntityException,
)
from modules.system.audit_trail.audit_trail_service import AuditTrailService
from modules.system.authentication.auth_service import AuthenticationService
from modules.system.config.local_models import (
    detect_local_models,
    invalidate_local_models_cache,
    is_local_model_autodetect_eligible,
    resolve_available_chat_models,
)
from modules.system.config.model import ConfigScopeType, ConfigSnapshotAction
from modules.system.config.repository import SystemConfigRepository
from modules.system.config.schema import (
    CapabilitiesFeaturesResponse,
    CapabilitiesLimitsResponse,
    CapabilitiesModelsResponse,
    ConfigExportResponse,
    ConfigFieldMetaResponse,
    ConfigHistoryListResponse,
    ConfigImportDiffItem,
    ConfigImportRequest,
    ConfigImportResponse,
    ConfigMutationActionResponse,
    ConfigPatchRequest,
    ConfigResetRequest,
    ConfigRollbackRequest,
    ConfigSectionDetailResponse,
    ConfigSnapshotItemResponse,
    LocalModelsRefreshResponse,
    SelectableModelItem,
    SystemCapabilitiesResponse,
    SystemConfigOverviewResponse,
    SystemConfigSingleSectionResponse,
    Tier0LockedItemResponse,
)
from modules.system.rbac.rbac_service import RBACService
from shares.rbac_enums import (
    ActionName,
    AuditSeverity,
    ModuleName,
    ResourceName,
    RoleName,
)
from utils.schema_response import SchemaResponseDetails


class SystemConfigService:
    """Control plane service for Tier 1 runtime configuration, rollback, import/export, and capabilities."""

    def __init__(
        self,
        repo: SystemConfigRepository = Depends(),
        rbac_service: RBACService = Depends(),
        auth_service: AuthenticationService = Depends(),
        audit_service: AuditTrailService = Depends(),
        store: RuntimeConfigStore = Depends(lambda: runtime_config_store),
    ) -> None:
        self.repo = repo
        self.rbac_service = rbac_service
        self.auth_service = auth_service
        self.audit_service = audit_service
        self.store = store

    def _require_descriptor(self, section: str):
        descriptor = SECTION_REGISTRY.get(section)
        if descriptor is None:
            raise NotFoundException(
                message=f"Unknown configuration section '{section}'.",
                error_code="CONFIG_SECTION_NOT_FOUND",
            )
        return descriptor

    async def _enforce_high_impact_guard(
        self,
        *,
        actor_id: UUID,
        admin_username: str | None,
        admin_password: str | None,
        action_label: str,
    ) -> None:
        """Require SUPER_ADMIN role + sudo password re-authentication for HIGH_IMPACT actions (D8)."""
        user_perms = await self.rbac_service.get_or_cache_user_permissions(actor_id)
        if RoleName.SUPER_ADMIN.value not in user_perms.roles:
            raise ForbiddenException(
                message=f"SUPER_ADMIN role is required for {action_label}.",
                error_code="SUPER_ADMIN_REQUIRED",
            )
        if not (admin_username and admin_password):
            raise BadRequestException(
                message=f"Step-up admin credentials (adminUsername and adminPassword) are required for {action_label}.",
                error_code="SUDO_CREDENTIALS_REQUIRED",
            )
        await verify_sudo_credential(
            user_id=actor_id,
            username=admin_username,
            plain_password=admin_password,
            auth_service=self.auth_service,
        )

    @staticmethod
    def _section_label(section_key: str) -> str:
        if section_key == "*":
            return "All Configuration Sections"
        return get_section_display_meta(section_key).label

    @classmethod
    def _build_field_metadata(
        cls,
        *,
        model_cls: type[Any],
        effective_values: dict[str, Any],
        default_values: dict[str, Any],
        provenance: dict[str, str],
        tier0_bridged_fields: dict[str, str],
    ) -> list[ConfigFieldMetaResponse]:
        items: list[ConfigFieldMetaResponse] = []
        model_fields = getattr(model_cls, "model_fields", {})
        for field_key, field_info in model_fields.items():
            meta = get_field_display_meta(field_key)
            val = effective_values.get(field_key)
            default_val = default_values.get(field_key)
            source_code = provenance.get(field_key, "TIER_MINUS_1_DEFAULT")
            source_label = CONFIG_SOURCE_LABELS.get(source_code, source_code)
            desc = meta.description or (getattr(field_info, "description", None) or "")

            children: list[ConfigFieldMetaResponse] | None = None
            ann = getattr(field_info, "annotation", None)
            if (
                isinstance(val, dict)
                and isinstance(default_val, dict)
                and hasattr(ann, "model_fields")
            ):
                nested_prov = {k: source_code for k in getattr(ann, "model_fields", {})}
                children = cls._build_field_metadata(
                    model_cls=ann,
                    effective_values=val,
                    default_values=default_val,
                    provenance=nested_prov,
                    tier0_bridged_fields={},
                )

            items.append(
                ConfigFieldMetaResponse(
                    key=field_key,
                    label=meta.label,
                    description=desc,
                    tag=meta.tag,
                    unit=meta.unit,
                    value=val,
                    default_value=default_val,
                    source=source_code,
                    source_label=source_label,
                    bridged_env_var=tier0_bridged_fields.get(field_key),
                    children=children,
                )
            )
        return items

    def _build_section_detail(
        self,
        section_key: str,
        *,
        snapshot=None,
    ) -> ConfigSectionDetailResponse:
        descriptor = self._require_descriptor(section_key)
        snap = snapshot if snapshot is not None else self.store.get_global_snapshot()
        section_model = getattr(snap.bundle, descriptor.attr_name)
        sec_meta = get_section_display_meta(descriptor.key)
        prov_raw = snap.provenance.get(section_key, {})
        prov_map = {k: v.value for k, v in prov_raw.items()}
        prov_labels = {
            k: CONFIG_SOURCE_LABELS.get(v, v) for k, v in prov_map.items()
        }
        effective_values = section_model.model_dump(mode="json")
        default_values = descriptor.model_cls().model_dump(mode="json")
        enriched_schema = enrich_json_schema_labels(
            descriptor.model_cls.model_json_schema(),
            section_label=sec_meta.label,
            section_description=descriptor.description,
        )
        fields_meta = self._build_field_metadata(
            model_cls=descriptor.model_cls,
            effective_values=effective_values,
            default_values=default_values,
            provenance=prov_map,
            tier0_bridged_fields=dict(descriptor.tier0_bridged_fields),
        )
        return ConfigSectionDetailResponse(
            section=descriptor.key,
            label=sec_meta.label,
            category=sec_meta.category,
            tags=list(sec_meta.tags),
            risk_tier=descriptor.risk_tier.value,
            risk_tier_label=RISK_TIER_LABELS.get(
                descriptor.risk_tier.value, descriptor.risk_tier.value
            ),
            description=descriptor.description,
            effective_values=effective_values,
            db_override=snap.raw_overrides.get(section_key),
            provenance=prov_map,
            provenance_labels=prov_labels,
            tier0_bridged_fields=dict(descriptor.tier0_bridged_fields),
            fields=fields_meta,
            json_schema=enriched_schema,
        )

    async def get_overview(
        self,
        *,
        env_settings: Settings | None = None,
    ) -> SystemConfigOverviewResponse:
        snap = self.store.get_global_snapshot()
        sections = [
            self._build_section_detail(key, snapshot=snap) for key in SECTION_REGISTRY
        ]
        tier0_items = [
            Tier0LockedItemResponse.model_validate(item)
            for item in build_tier0_locked_status(env_settings=env_settings)
        ]
        return SystemConfigOverviewResponse(
            version=snap.version,
            etag=snap.etag,
            hydrated=snap.hydrated,
            loaded_at=snap.loaded_at,
            local_autodetect_eligible=is_local_model_autodetect_eligible(
                env_settings=env_settings
            ),
            sections=sections,
            tier0_locked=tier0_items,
        )

    async def get_section(self, section: str) -> SystemConfigSingleSectionResponse:
        snap = self.store.get_global_snapshot()
        detail = self._build_section_detail(section, snapshot=snap)
        return SystemConfigSingleSectionResponse(
            version=snap.version,
            etag=snap.etag,
            section=detail,
        )

    async def _refresh_store_and_broadcast(
        self,
        *,
        version: int,
        section: str,
    ):
        _, overrides = await self.repo.load_effective_entries_map()
        snapshot = self.store.apply_overrides(
            version=version,
            overrides=overrides,
            hydrated=True,
        )
        cache_client = redis_client() if default_settings.ENABLE_REDIS else None
        await self.store.sync_redis_cache(
            version=version,
            overrides=overrides,
            redis_client_obj=cache_client,
        )
        await self.store.publish_invalidation(
            version=version,
            section=section,
            redis_client_obj=cache_client,
        )
        return snapshot

    async def patch_section(
        self,
        *,
        section: str,
        request: ConfigPatchRequest,
        actor_id: UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        session_id: UUID | None = None,
    ) -> ConfigMutationActionResponse:
        descriptor = self._require_descriptor(section)
        if descriptor.risk_tier == RiskTier.HIGH_IMPACT:
            await self._enforce_high_impact_guard(
                actor_id=actor_id,
                admin_username=request.admin_username,
                admin_password=request.admin_password,
                action_label=f"updating HIGH_IMPACT section '{section}'",
            )

        if not request.patch:
            raise BadRequestException(
                message="Patch payload must contain at least one field.",
                error_code="EMPTY_CONFIG_PATCH",
            )

        existing_entry = await self.repo.get_entry(section)
        previous_override = dict(existing_entry.payload) if existing_entry else None
        candidate_override = deep_merge_dict(previous_override or {}, request.patch)

        # Validate atomically against full effective section (including cross-field invariants)
        try:
            validated_model, _ = resolve_section_with_provenance(
                descriptor,
                candidate_override,
            )
        except ValidationError as exc:
            raise UnprocessableEntityException(
                message=f"Invalid configuration for section '{section}': {exc.errors()}",
                error_code="CONFIG_VALIDATION_FAILED",
            ) from exc

        # D15: Automatically run 1x1 PNG vision probe whenever main_llm_model changes
        if section == "models.active" and "main_llm_model" in request.patch:
            current_main = self.store.get_global_snapshot().bundle.models_active.main_llm_model
            next_main = getattr(validated_model, "main_llm_model")
            if next_main != current_main:
                try:
                    await probe_model_vision_support(next_main)
                except VisionCapabilityError as exc:
                    raise UnprocessableEntityException(
                        message=str(exc),
                        error_code="MODEL_VISION_PROBE_FAILED",
                    ) from exc

        # Serialize candidate override canonically via validated model (ensures Decimal -> str JSON-safe)
        validated_json = validated_model.model_dump(mode="json")
        stored_override = {
            k: validated_json[k] for k in candidate_override if k in validated_json
        }

        new_version = await self.repo.next_version()
        await self.repo.upsert_entry(
            section=section,
            payload=stored_override,
            version=new_version,
            updated_by_id=actor_id,
            reason=request.reason,
        )
        await self.repo.create_snapshot(
            version=new_version,
            section=section,
            action=ConfigSnapshotAction.UPDATE,
            previous_payload=previous_override,
            new_payload=stored_override,
            changed_by_id=actor_id,
            reason=request.reason,
        )
        await self.audit_service.log(
            action=ActionName.UPDATE,
            resource=ResourceName.CONFIG,
            module=ModuleName.SYSTEM,
            user_id=actor_id,
            target_id=section,
            target_code=f"v{new_version}",
            target_table="system.config_entries",
            reason=request.reason,
            old_values=previous_override,
            new_values=stored_override,
            severity=(
                AuditSeverity.WARNING
                if descriptor.risk_tier == RiskTier.HIGH_IMPACT
                else AuditSeverity.INFO
            ),
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            session_id=session_id,
            commit=False,
        )

        await self.repo.db.commit()
        snapshot = await self._refresh_store_and_broadcast(
            version=new_version,
            section=section,
        )
        if section == "models.active":
            await invalidate_local_models_cache()

        detail = self._build_section_detail(section, snapshot=snapshot)
        return ConfigMutationActionResponse(
            version=snapshot.version,
            etag=snapshot.etag,
            section=section,
            effective_values=detail.effective_values,
            provenance=detail.provenance,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Section '{section}' updated to version {snapshot.version}.",
            ),
        )

    async def reset_section(
        self,
        *,
        section: str,
        request: ConfigResetRequest,
        actor_id: UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        session_id: UUID | None = None,
    ) -> ConfigMutationActionResponse:
        descriptor = self._require_descriptor(section)
        if descriptor.risk_tier == RiskTier.HIGH_IMPACT:
            await self._enforce_high_impact_guard(
                actor_id=actor_id,
                admin_username=request.admin_username,
                admin_password=request.admin_password,
                action_label=f"resetting HIGH_IMPACT section '{section}'",
            )

        existing = await self.repo.get_entry(section)
        previous_override = dict(existing.payload) if existing else None

        new_version = await self.repo.next_version()
        if existing is not None:
            await self.repo.delete_entry(section)

        await self.repo.create_snapshot(
            version=new_version,
            section=section,
            action=ConfigSnapshotAction.RESET,
            previous_payload=previous_override,
            new_payload=None,
            changed_by_id=actor_id,
            reason=request.reason,
        )
        await self.audit_service.log(
            action=ActionName.DELETE,
            resource=ResourceName.CONFIG,
            module=ModuleName.SYSTEM,
            user_id=actor_id,
            target_id=section,
            target_code=f"v{new_version}",
            target_table="system.config_entries",
            reason=request.reason,
            old_values=previous_override,
            new_values=None,
            severity=AuditSeverity.WARNING,
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            session_id=session_id,
            commit=False,
        )

        await self.repo.db.commit()
        snapshot = await self._refresh_store_and_broadcast(
            version=new_version,
            section=section,
        )
        if section == "models.active":
            await invalidate_local_models_cache()

        detail = self._build_section_detail(section, snapshot=snapshot)
        return ConfigMutationActionResponse(
            version=snapshot.version,
            etag=snapshot.etag,
            section=section,
            effective_values=detail.effective_values,
            provenance=detail.provenance,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Section '{section}' reset to Tier 0 / Tier -1 baseline (version {snapshot.version}).",
            ),
        )

    async def list_history(
        self,
        *,
        section: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> ConfigHistoryListResponse:
        if section and section != "*":
            self._require_descriptor(section)
        items, total = await self.repo.list_snapshots(
            section=section,
            limit=limit,
            offset=offset,
        )
        return ConfigHistoryListResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[
                ConfigSnapshotItemResponse(
                    id=item.id,
                    version=item.version,
                    scope_type=item.scope_type.value,
                    scope_id=item.scope_id,
                    section=item.section,
                    section_label=self._section_label(item.section),
                    action=item.action.value,
                    previous_payload=item.previous_payload,
                    new_payload=item.new_payload,
                    changed_by_id=item.changed_by_id,
                    reason=item.reason,
                    created_at=item.created_at,
                )
                for item in items
            ],
        )

    async def rollback_to_version(
        self,
        *,
        target_version: int,
        request: ConfigRollbackRequest,
        actor_id: UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        session_id: UUID | None = None,
    ) -> ConfigMutationActionResponse:
        await self._enforce_high_impact_guard(
            actor_id=actor_id,
            admin_username=request.admin_username,
            admin_password=request.admin_password,
            action_label=f"rolling back system config to version {target_version}",
        )

        target_snap = await self.repo.get_snapshot_by_version(target_version)
        if target_snap is None:
            raise NotFoundException(
                message=f"Configuration snapshot version {target_version} not found.",
                error_code="CONFIG_SNAPSHOT_NOT_FOUND",
            )

        new_version = await self.repo.next_version()

        if target_snap.section == "*":
            current_entries = await self.repo.list_entries()
            previous_all = {e.section: dict(e.payload or {}) for e in current_entries}
            restored_all = dict(target_snap.new_payload or {})

            # Validate all restored sections before mutating
            for sec_key, sec_payload in restored_all.items():
                desc = self._require_descriptor(sec_key)
                try:
                    resolve_section_with_provenance(desc, sec_payload)
                except ValidationError as exc:
                    raise UnprocessableEntityException(
                        message=f"Snapshot v{target_version} section '{sec_key}' failed validation: {exc.errors()}",
                        error_code="CONFIG_ROLLBACK_INVALID",
                    ) from exc

            for sec_key in list(previous_all.keys()):
                if sec_key not in restored_all:
                    await self.repo.delete_entry(sec_key)
            for sec_key, sec_payload in restored_all.items():
                await self.repo.upsert_entry(
                    section=sec_key,
                    payload=sec_payload,
                    version=new_version,
                    updated_by_id=actor_id,
                    reason=f"Rollback to v{target_version}: {request.reason}",
                )

            await self.repo.create_snapshot(
                version=new_version,
                section="*",
                action=ConfigSnapshotAction.ROLLBACK,
                previous_payload=previous_all,
                new_payload=restored_all,
                changed_by_id=actor_id,
                reason=f"Rollback to v{target_version}: {request.reason}",
            )
            old_audit = previous_all
            new_audit = restored_all
        else:
            sec_key = target_snap.section
            desc = self._require_descriptor(sec_key)
            existing = await self.repo.get_entry(sec_key)
            previous_override = dict(existing.payload) if existing else None
            restored_override = (
                dict(target_snap.new_payload) if target_snap.new_payload is not None else None
            )

            if restored_override is not None:
                try:
                    resolve_section_with_provenance(desc, restored_override)
                except ValidationError as exc:
                    raise UnprocessableEntityException(
                        message=f"Snapshot v{target_version} failed validation: {exc.errors()}",
                        error_code="CONFIG_ROLLBACK_INVALID",
                    ) from exc
                await self.repo.upsert_entry(
                    section=sec_key,
                    payload=restored_override,
                    version=new_version,
                    updated_by_id=actor_id,
                    reason=f"Rollback to v{target_version}: {request.reason}",
                )
            elif existing is not None:
                await self.repo.delete_entry(sec_key)

            await self.repo.create_snapshot(
                version=new_version,
                section=sec_key,
                action=ConfigSnapshotAction.ROLLBACK,
                previous_payload=previous_override,
                new_payload=restored_override,
                changed_by_id=actor_id,
                reason=f"Rollback to v{target_version}: {request.reason}",
            )
            old_audit = previous_override
            new_audit = restored_override

        await self.audit_service.log(
            action=ActionName.ROLLBACK,
            resource=ResourceName.CONFIG,
            module=ModuleName.SYSTEM,
            user_id=actor_id,
            target_id=target_snap.section,
            target_code=f"v{new_version}",
            target_table="system.config_snapshots",
            reason=f"Rollback to v{target_version}: {request.reason}",
            old_values=old_audit,
            new_values=new_audit,
            severity=AuditSeverity.WARNING,
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            session_id=session_id,
            commit=False,
        )

        await self.repo.db.commit()
        snapshot = await self._refresh_store_and_broadcast(
            version=new_version,
            section=target_snap.section,
        )
        await invalidate_local_models_cache()

        eff_vals = None
        prov = None
        if target_snap.section != "*":
            detail = self._build_section_detail(target_snap.section, snapshot=snapshot)
            eff_vals = detail.effective_values
            prov = detail.provenance

        return ConfigMutationActionResponse(
            version=snapshot.version,
            etag=snapshot.etag,
            section=target_snap.section,
            effective_values=eff_vals,
            provenance=prov,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Rolled back '{target_snap.section}' to v{target_version} (new version {snapshot.version}).",
            ),
        )

    async def export_config(
        self,
        *,
        scope: str = "effective",
        env_settings: Settings | None = None,
    ) -> ConfigExportResponse:
        snap = self.store.get_global_snapshot()
        overrides = {k: dict(v) for k, v in sorted(snap.raw_overrides.items())}
        if scope == "overrides":
            exported_sections = overrides
        else:
            exported_sections = {
                key: getattr(snap.bundle, desc.attr_name).model_dump(mode="json")
                for key, desc in sorted(SECTION_REGISTRY.items())
            }
        env_map, redacted_secrets = build_tier0_env_export(env_settings=env_settings)
        return ConfigExportResponse(
            schema_version=MANIFEST_SCHEMA_VERSION,
            scope="overrides" if scope == "overrides" else "effective",
            version=snap.version,
            exported_at=datetime.now(timezone.utc),
            sections=exported_sections,
            overrides=overrides,
            environment=env_map,
            redacted_secret_env_vars=redacted_secrets,
        )

    async def import_config(
        self,
        *,
        request: ConfigImportRequest,
        actor_id: UUID,
        ip_address: str | None = None,
        user_agent: str | None = None,
        request_id: str | None = None,
        session_id: UUID | None = None,
    ) -> ConfigImportResponse:
        await self._enforce_high_impact_guard(
            actor_id=actor_id,
            admin_username=request.admin_username,
            admin_password=request.admin_password,
            action_label="importing system configuration",
        )

        # Validate every incoming section key & payload first
        current_entries = await self.repo.list_entries()
        previous_all = {e.section: dict(e.payload or {}) for e in current_entries}
        planned_overrides: dict[str, dict[str, Any]] = {}
        changes: list[ConfigImportDiffItem] = []

        for sec_key, incoming_payload in request.sections.items():
            desc = self._require_descriptor(sec_key)
            base_override = previous_all.get(sec_key, {}) if request.mode == "merge" else {}
            candidate = deep_merge_dict(base_override, incoming_payload)
            try:
                validated_model, _ = resolve_section_with_provenance(desc, candidate)
            except ValidationError as exc:
                raise UnprocessableEntityException(
                    message=f"Import validation failed for section '{sec_key}': {exc.errors()}",
                    error_code="CONFIG_IMPORT_VALIDATION_FAILED",
                ) from exc

            validated_json = validated_model.model_dump(mode="json")
            canonical = {k: validated_json[k] for k in candidate if k in validated_json}
            planned_overrides[sec_key] = canonical

            prev = previous_all.get(sec_key)
            op = "UNCHANGED" if prev == canonical else "UPDATE"
            changes.append(
                ConfigImportDiffItem(
                    section=sec_key,
                    section_label=self._section_label(sec_key),
                    operation=op,
                    previous_override=prev,
                    next_override=canonical,
                )
            )

        if request.mode == "replace":
            for existing_sec, prev_val in previous_all.items():
                if existing_sec not in planned_overrides:
                    changes.append(
                        ConfigImportDiffItem(
                            section=existing_sec,
                            section_label=self._section_label(existing_sec),
                            operation="RESET",
                            previous_override=prev_val,
                            next_override=None,
                        )
                    )
        else:
            # merge preserves untouched existing overrides
            for existing_sec, prev_val in previous_all.items():
                if existing_sec not in planned_overrides:
                    planned_overrides[existing_sec] = prev_val

        if request.dry_run:
            snap = self.store.get_global_snapshot()
            return ConfigImportResponse(
                dry_run=True,
                mode=request.mode,
                version=snap.version,
                etag=snap.etag,
                changes=changes,
                response_details=SchemaResponseDetails(
                    status=True,
                    description="Dry-run validation succeeded. No database changes were committed.",
                ),
            )

        new_version = await self.repo.next_version()
        if request.mode == "replace":
            for existing_sec in list(previous_all.keys()):
                if existing_sec not in request.sections:
                    await self.repo.delete_entry(existing_sec)

        for sec_key in request.sections:
            await self.repo.upsert_entry(
                section=sec_key,
                payload=planned_overrides[sec_key],
                version=new_version,
                updated_by_id=actor_id,
                reason=request.reason,
            )

        await self.repo.create_snapshot(
            version=new_version,
            section="*",
            action=ConfigSnapshotAction.IMPORT,
            previous_payload=previous_all,
            new_payload=planned_overrides,
            changed_by_id=actor_id,
            reason=request.reason,
        )
        await self.audit_service.log(
            action=ActionName.IMPORT,
            resource=ResourceName.CONFIG,
            module=ModuleName.SYSTEM,
            user_id=actor_id,
            target_id="*",
            target_code=f"v{new_version}",
            target_table="system.config_entries",
            reason=request.reason,
            old_values=previous_all,
            new_values=planned_overrides,
            severity=AuditSeverity.WARNING,
            ip_address=ip_address,
            user_agent=user_agent,
            request_id=request_id,
            session_id=session_id,
            commit=False,
        )

        await self.repo.db.commit()
        snapshot = await self._refresh_store_and_broadcast(
            version=new_version,
            section="*",
        )
        await invalidate_local_models_cache()

        return ConfigImportResponse(
            dry_run=False,
            mode=request.mode,
            version=snapshot.version,
            etag=snapshot.etag,
            changes=changes,
            response_details=SchemaResponseDetails(
                status=True,
                description=f"Imported configuration ({request.mode}) at version {snapshot.version}.",
            ),
        )

    async def refresh_local_models(
        self,
        *,
        env_settings: Settings | None = None,
    ) -> LocalModelsRefreshResponse:
        await invalidate_local_models_cache(env_settings=env_settings)
        eligible = is_local_model_autodetect_eligible(env_settings=env_settings)
        detected = await detect_local_models(force_refresh=True, env_settings=env_settings)
        available = await resolve_available_chat_models(
            force_refresh=False,
            env_settings=env_settings,
        )
        return LocalModelsRefreshResponse(
            eligible=eligible,
            detected_models=detected,
            available_models=[{"id": m.id, "source": m.source} for m in available],
            response_details=SchemaResponseDetails(
                status=True,
                description=(
                    f"Refreshed local model catalog ({len(detected)} detected)."
                    if eligible
                    else "Local model auto-detection is disabled for API/cloud providers."
                ),
            ),
        )

    async def get_capabilities(
        self,
        *,
        env_settings: Settings | None = None,
    ) -> SystemCapabilitiesResponse:
        snap = self.store.get_global_snapshot()
        bundle = snap.bundle
        available = await resolve_available_chat_models(env_settings=env_settings)
        models_fingerprint = hashlib.sha256(
            ",".join(f"{m.id}:{m.source}" for m in available).encode("utf-8")
        ).hexdigest()[:12]
        etag = f'W/"cfg-{snap.version}-{models_fingerprint}"'

        return SystemCapabilitiesResponse(
            config_version=snap.version,
            etag=etag,
            features=CapabilitiesFeaturesResponse(
                web_search_enabled=bundle.features_toggles.web_search_enabled,
                reranker_enabled=bundle.features_toggles.reranker_enabled,
                crag_enabled=bundle.features_toggles.crag_enabled,
            ),
            limits=CapabilitiesLimitsResponse(
                max_file_size_bytes=bundle.features_toggles.max_file_size_bytes,
                attachment_inline_max_tokens=bundle.features_toggles.attachment_inline_max_tokens,
                attachment_small_doc_inline_max_tokens=bundle.features_toggles.attachment_small_doc_inline_max_tokens,
                attachment_max_image_bytes=bundle.features_toggles.attachment_max_image_bytes,
            ),
            models=CapabilitiesModelsResponse(
                default_model=bundle.models_active.main_llm_model,
                available_models=[
                    SelectableModelItem(id=m.id, source=m.source) for m in available
                ],
            ),
        )


async def seed_system_config_if_absent(
    *,
    repo: SystemConfigRepository,
    seed_path: str | Path,
) -> int:
    """Startup helper for ``SYSTEM_CONFIG_SEED_PATH`` (D13).

    Strictly seed-if-absent: skips any section that already has a live row in
    ``system.config_entries`` so container restarts never clobber admin overrides.
    Returns the number of newly seeded sections.
    """
    path = Path(seed_path)
    if not path.is_file():
        logger.warning("SYSTEM_CONFIG_SEED_PATH '{}' does not exist; skipping seed.", path)
        return 0

    raw_text = path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    sections_map = parsed.get("sections", parsed) if isinstance(parsed, dict) else None
    if not isinstance(sections_map, dict):
        raise ValueError(f"Seed file '{path}' must contain a JSON object of sections.")

    existing_entries = await repo.list_entries()
    existing_keys = {e.section for e in existing_entries}
    seeded_count = 0

    for sec_key, payload in sections_map.items():
        if sec_key in existing_keys:
            continue
        descriptor = SECTION_REGISTRY.get(sec_key)
        if descriptor is None:
            logger.warning("Skipping unknown section '{}' in seed file '{}'.", sec_key, path)
            continue
        if not isinstance(payload, dict):
            raise ValueError(f"Seed payload for section '{sec_key}' must be an object.")

        validated_model, _ = resolve_section_with_provenance(descriptor, payload)
        validated_json = validated_model.model_dump(mode="json")
        canonical = {k: validated_json[k] for k in payload if k in validated_json}

        version = await repo.next_version()
        await repo.upsert_entry(
            section=sec_key,
            payload=canonical,
            version=version,
            updated_by_id=None,
            reason=f"Initial startup seed from {path.name}",
            scope_type=ConfigScopeType.SYSTEM,
            scope_id=None,
        )
        await repo.create_snapshot(
            version=version,
            section=sec_key,
            action=ConfigSnapshotAction.SEED,
            previous_payload=None,
            new_payload=canonical,
            changed_by_id=None,
            reason=f"Initial startup seed from {path.name}",
            scope_type=ConfigScopeType.SYSTEM,
            scope_id=None,
        )
        seeded_count += 1

    if seeded_count > 0:
        await repo.db.commit()
    return seeded_count
