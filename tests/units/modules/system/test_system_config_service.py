from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from clients.openai_client import VisionCapabilityError
from core.runtime_config import RuntimeConfigStore
from core.settings import Settings
from exceptions.app_exception import (
    ForbiddenException,
    UnprocessableEntityException,
)
from modules.system.config.local_models import (
    clear_local_models_cache,
    detect_local_models,
    is_local_model_autodetect_eligible,
    resolve_available_chat_models,
)
from modules.system.config.model import ConfigScopeType, ConfigSnapshotAction
from modules.system.config.router import router as system_config_router
from modules.system.config.schema import (
    ConfigImportRequest,
    ConfigPatchRequest,
    ConfigResetRequest,
    ConfigRollbackRequest,
)
from modules.system.config.service import (
    SystemConfigService,
    seed_system_config_if_absent,
)


class _InMemoryConfigRepo:
    """Lightweight async in-memory substitute for SystemConfigRepository."""

    def __init__(self) -> None:
        self.db = SimpleNamespace(commit=AsyncMock(), rollback=AsyncMock())
        self._seq = 0
        self.entries: dict[str, SimpleNamespace] = {}
        self.snapshots: list[SimpleNamespace] = []

    async def next_version(self) -> int:
        self._seq += 1
        return self._seq

    async def get_max_version(self, **_kwargs) -> int:
        return self._seq

    async def list_entries(self, **_kwargs):
        return list(self.entries.values())

    async def get_entry(self, section: str, **_kwargs):
        return self.entries.get(section)

    async def upsert_entry(self, *, section: str, payload: dict, version: int, updated_by_id, reason: str, **_kwargs):
        row = SimpleNamespace(
            id=uuid4(),
            section=section,
            payload=dict(payload),
            version=version,
            updated_by_id=updated_by_id,
            updated_reason=reason,
        )
        self.entries[section] = row
        return row

    async def delete_entry(self, section: str, **_kwargs):
        return self.entries.pop(section, None)

    async def create_snapshot(
        self,
        *,
        version: int,
        section: str,
        action: ConfigSnapshotAction,
        previous_payload,
        new_payload,
        changed_by_id,
        reason: str,
        scope_type: ConfigScopeType = ConfigScopeType.SYSTEM,
        scope_id=None,
    ):
        snap = SimpleNamespace(
            id=uuid4(),
            version=version,
            scope_type=scope_type,
            scope_id=scope_id,
            section=section,
            action=action,
            previous_payload=previous_payload,
            new_payload=new_payload,
            changed_by_id=changed_by_id,
            reason=reason,
            created_at=datetime.now(timezone.utc),
        )
        self.snapshots.append(snap)
        return snap

    async def get_snapshot_by_version(self, version: int):
        for s in self.snapshots:
            if s.version == version:
                return s
        return None

    async def list_snapshots(self, *, section: str | None = None, limit: int = 50, offset: int = 0, **_kwargs):
        filtered = [s for s in reversed(self.snapshots) if section is None or s.section == section]
        return filtered[offset : offset + limit], len(filtered)

    async def load_effective_entries_map(self, **_kwargs):
        return self._seq, {k: dict(v.payload) for k, v in self.entries.items()}


def _make_service(
    *,
    roles: list[str],
    sudo_valid: bool = True,
    env_settings: Settings | None = None,
) -> tuple[SystemConfigService, _InMemoryConfigRepo, RuntimeConfigStore, AsyncMock]:
    repo = _InMemoryConfigRepo()
    store = RuntimeConfigStore(
        env_settings=env_settings
        or Settings(_env_file=None, MAIN_LLM_MODEL_NAME="gpt-4o-mini")
    )
    rbac = SimpleNamespace(
        get_or_cache_user_permissions=AsyncMock(
            return_value=SimpleNamespace(roles=roles, permissions=set())
        )
    )
    auth = SimpleNamespace(
        verify_admin_user_credential=AsyncMock(return_value=sudo_valid)
    )
    audit = SimpleNamespace(log=AsyncMock())
    svc = SystemConfigService(
        repo=repo,  # type: ignore[arg-type]
        rbac_service=rbac,  # type: ignore[arg-type]
        auth_service=auth,  # type: ignore[arg-type]
        audit_service=audit,  # type: ignore[arg-type]
        store=store,
    )
    return svc, repo, store, audit.log


class TestSystemConfigGovernanceAndLifecycle:
    @pytest.mark.asyncio
    async def test_admin_can_patch_standard_section_and_audit_commits(self, monkeypatch):
        svc, repo, store, audit_log = _make_service(roles=["ADMIN"])
        monkeypatch.setattr("modules.system.config.service.redis_client", lambda: None)

        res = await svc.patch_section(
            section="rag.retrieval",
            request=ConfigPatchRequest(
                patch={"doc_rrf_dense_weight": 1.5, "doc_rrf_sparse_weight": 0.5},
                reason="Eval batch tuning",
            ),
            actor_id=uuid4(),
        )
        assert res.version == 1
        assert store.get_config().rag_retrieval.doc_rrf_dense_weight == 1.5
        assert res.provenance["doc_rrf_dense_weight"] == "DB"
        assert res.provenance["doc_rrf_k"] == "TIER_MINUS_1_DEFAULT"
        repo.db.commit.assert_awaited_once()
        audit_log.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_admin_blocked_from_high_impact_section_and_superadmin_runs_vision_probe(
        self, monkeypatch
    ):
        admin_svc, _, _, _ = _make_service(roles=["ADMIN"])
        with pytest.raises(ForbiddenException):
            await admin_svc.patch_section(
                section="models.active",
                request=ConfigPatchRequest(
                    patch={"main_llm_model": "qwen2.5vl:7b"},
                    reason="Switch model",
                ),
                actor_id=uuid4(),
            )

        # SUPER_ADMIN with failing vision probe gets 422 and DB is NOT mutated
        sa_svc, repo, store, _ = _make_service(roles=["SUPER_ADMIN"], sudo_valid=True)
        monkeypatch.setattr(
            "modules.system.config.service.probe_model_vision_support",
            AsyncMock(side_effect=VisionCapabilityError("text-only model")),
        )
        with pytest.raises(UnprocessableEntityException):
            await sa_svc.patch_section(
                section="models.active",
                request=ConfigPatchRequest(
                    patch={"main_llm_model": "llama3.1:8b"},
                    reason="Attempt text-only model",
                    admin_username="superadmin1",
                    admin_password="secret",
                ),
                actor_id=uuid4(),
            )
        assert repo.db.commit.await_count == 0
        assert store.get_config().models_active.main_llm_model == "gpt-4o-mini"

        # SUPER_ADMIN with passing vision probe succeeds
        probe_ok = AsyncMock(return_value=None)
        monkeypatch.setattr("modules.system.config.service.probe_model_vision_support", probe_ok)
        monkeypatch.setattr("modules.system.config.service.redis_client", lambda: None)
        res = await sa_svc.patch_section(
            section="models.active",
            request=ConfigPatchRequest(
                patch={"main_llm_model": "qwen2.5vl:7b"},
                reason="Upgrade multimodal model",
                admin_username="superadmin1",
                admin_password="secret",
            ),
            actor_id=uuid4(),
        )
        probe_ok.assert_awaited_once_with("qwen2.5vl:7b")
        assert res.version == 1
        assert store.get_config().models_active.main_llm_model == "qwen2.5vl:7b"

    @pytest.mark.asyncio
    async def test_reset_rollback_and_import_dry_run_merge_replace(self, monkeypatch):
        svc, repo, store, _ = _make_service(roles=["SUPER_ADMIN"], sudo_valid=True)
        monkeypatch.setattr("modules.system.config.service.redis_client", lambda: None)
        actor = uuid4()

        # v1 update
        await svc.patch_section(
            section="rag.retrieval",
            request=ConfigPatchRequest(patch={"doc_rrf_k": 40}, reason="v1 tuning"),
            actor_id=actor,
        )
        # v2 reset -> back to Tier -1 default (60)
        await svc.reset_section(
            section="rag.retrieval",
            request=ConfigResetRequest(reason="Reset to baseline"),
            actor_id=actor,
        )
        assert store.get_config().rag_retrieval.doc_rrf_k == 60

        # v3 rollback to v1 -> restored to 40
        rb = await svc.rollback_to_version(
            target_version=1,
            request=ConfigRollbackRequest(
                reason="Restore v1",
                admin_username="superadmin1",
                admin_password="secret",
            ),
            actor_id=actor,
        )
        assert rb.version == 3
        assert store.get_config().rag_retrieval.doc_rrf_k == 40

        # Dry-run import preview does NOT mutate DB
        dry = await svc.import_config(
            request=ConfigImportRequest(
                mode="replace",
                dry_run=True,
                sections={"rag.reranker": {"min_score": 0.4}},
                reason="Dry run preview",
                admin_username="superadmin1",
                admin_password="secret",
            ),
            actor_id=actor,
        )
        assert dry.dry_run is True
        assert store.version == 3
        ops = {c.section: c.operation for c in dry.changes}
        assert ops["rag.reranker"] == "UPDATE"
        assert ops["rag.retrieval"] == "RESET"

        # Commit replace import
        applied = await svc.import_config(
            request=ConfigImportRequest(
                mode="replace",
                dry_run=False,
                sections={"rag.reranker": {"min_score": 0.4}},
                reason="Apply replace",
                admin_username="superadmin1",
                admin_password="secret",
            ),
            actor_id=actor,
        )
        assert applied.version == 4
        assert store.get_config().rag_reranker.min_score == 0.4
        assert store.get_config().rag_retrieval.doc_rrf_k == 60

    @pytest.mark.asyncio
    async def test_seed_from_file_is_strictly_seed_if_absent(self, tmp_path: Path):
        repo = _InMemoryConfigRepo()
        # Pre-existing live admin override on rag.retrieval
        await repo.upsert_entry(
            section="rag.retrieval",
            payload={"doc_rrf_k": 55},
            version=1,
            updated_by_id=uuid4(),
            reason="Live admin change",
        )
        seed_file = tmp_path / "seed.json"
        seed_file.write_text(
            json.dumps(
                {
                    "sections": {
                        "rag.retrieval": {"doc_rrf_k": 99},
                        "rag.reranker": {"min_score": 0.35},
                    }
                }
            ),
            encoding="utf-8",
        )

        seeded = await seed_system_config_if_absent(repo=repo, seed_path=seed_file)  # type: ignore[arg-type]
        assert seeded == 1
        assert repo.entries["rag.retrieval"].payload["doc_rrf_k"] == 55  # NOT overwritten
        assert repo.entries["rag.reranker"].payload["min_score"] == 0.35


class TestLocalModelAutoDetectionCutoffAndCapabilities:
    def test_d20_hard_cutoff_for_cloud_or_api_key_providers(self):
        # Cloud URL without key -> disabled
        assert (
            is_local_model_autodetect_eligible(
                env_settings=Settings(
                    _env_file=None,
                    LLM_PROVIDER_URL="https://api.openai.com/v1",
                    LLM_API_KEY=None,
                ),
                auto_detect_enabled=True,
            )
            is False
        )
        # OpenRouter -> disabled
        assert (
            is_local_model_autodetect_eligible(
                env_settings=Settings(
                    _env_file=None,
                    LLM_PROVIDER_URL="https://openrouter.ai/api/v1",
                    LLM_API_KEY="sk-or-123",
                ),
                auto_detect_enabled=True,
            )
            is False
        )
        # Private URL WITH LLM_API_KEY -> disabled (API-based provider!)
        assert (
            is_local_model_autodetect_eligible(
                env_settings=Settings(
                    _env_file=None,
                    LLM_PROVIDER_URL="http://127.0.0.1:11434/v1",
                    LLM_API_KEY="internal-token",
                ),
                auto_detect_enabled=True,
            )
            is False
        )
        # Keyless local Ollama URL -> eligible!
        assert (
            is_local_model_autodetect_eligible(
                env_settings=Settings(
                    _env_file=None,
                    LLM_PROVIDER_URL="http://127.0.0.1:11434/v1",
                    LLM_API_KEY=None,
                ),
                auto_detect_enabled=True,
            )
            is True
        )

    @pytest.mark.asyncio
    async def test_local_detection_filters_non_chat_and_non_vision_ollama_models(self, monkeypatch):
        clear_local_models_cache()
        local_env = Settings(
            _env_file=None,
            LLM_PROVIDER_URL="http://127.0.0.1:11434/v1",
            LLM_API_KEY=None,
            ENABLE_REDIS=False,
        )

        class _FakeResp:
            def __init__(self, status_code: int, body: dict):
                self.status_code = status_code
                self._body = body

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError("http error")

            def json(self):
                return self._body

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def get(self, url: str):
                assert url.endswith("/v1/models")
                return _FakeResp(
                    200,
                    {
                        "data": [
                            {"id": "nomic-embed-text:latest"},
                            {"id": "llama3.1:8b"},
                            {"id": "qwen2.5vl:7b"},
                            {"id": "bge-reranker-v2"},
                        ]
                    },
                )

            async def post(self, url: str, json: dict):
                assert url.endswith("/api/show")
                name = json["name"]
                if name == "qwen2.5vl:7b":
                    return _FakeResp(200, {"capabilities": ["completion", "vision"]})
                return _FakeResp(200, {"capabilities": ["completion"]})

        monkeypatch.setattr("modules.system.config.local_models.httpx.AsyncClient", _FakeAsyncClient)

        detected = await detect_local_models(
            force_refresh=True,
            env_settings=local_env,
            auto_detect_enabled=True,
        )
        assert detected == ["qwen2.5vl:7b"]

        available = await resolve_available_chat_models(env_settings=local_env)
        ids = [m.id for m in available]
        assert "qwen2.5vl:7b" in ids
        assert "llama3.1:8b" not in ids
        assert "nomic-embed-text:latest" not in ids

    def test_capabilities_endpoint_returns_etag_and_304_without_leaking_weights(
        self, mock_redis_client
    ):
        clear_local_models_cache()
        cloud_env = Settings(
            _env_file=None,
            LLM_PROVIDER_URL="https://api.openai.com/v1",
            LLM_API_KEY="sk-secret",
            ENABLE_REDIS=False,
        )
        svc, _, _, _ = _make_service(roles=["STAFF_USER"], env_settings=cloud_env)

        app = FastAPI()
        app.include_router(system_config_router)

        async def _fake_caps():
            return await svc.get_capabilities(env_settings=cloud_env)

        svc_mock = SimpleNamespace(get_capabilities=_fake_caps)
        app.dependency_overrides[SystemConfigService] = lambda: svc_mock

        client = TestClient(app)
        resp1 = client.get("/api/private/system/capabilities")
        assert resp1.status_code == 200
        etag = resp1.headers.get("etag")
        assert etag and etag.startswith('W/"cfg-')
        body = resp1.json()
        assert "features" in body and "limits" in body and "models" in body
        # Ensure internal weights & secrets never leak
        raw_str = json.dumps(body)
        assert "rrf" not in raw_str.lower()
        assert "sk-secret" not in raw_str

        resp2 = client.get(
            "/api/private/system/capabilities",
            headers={"If-None-Match": etag},
        )
        assert resp2.status_code == 304


class TestHumanLabelsAndExportFix:
    @pytest.mark.asyncio
    async def test_overview_exposes_human_english_labels_tags_and_enriched_schema(self):
        env = Settings(
            _env_file=None,
            APP_NAME="rem_ai",
            MAIN_LLM_MODEL_NAME="gpt-4o-mini",
            LLM_API_KEY="sk-top-secret-value",
        )
        svc, _, _, _ = _make_service(roles=["ADMIN"], env_settings=env)

        overview = await svc.get_overview(env_settings=env)
        assert len(overview.sections) == 12

        by_sec = {s.section: s for s in overview.sections}
        models_sec = by_sec["models.active"]
        assert models_sec.label == "AI Models & Vision"
        assert models_sec.category == "AI & Models"
        assert models_sec.risk_tier_label == "High Impact"
        assert "Models" in models_sec.tags

        # Structured field metadata carries plain-English labels (not raw snake_case)
        fields_by_key = {f.key: f for f in models_sec.fields}
        assert fields_by_key["main_llm_model"].label == "Primary AI Model (Vision-Capable)"
        assert fields_by_key["main_llm_model"].tag == "Primary Model"
        assert fields_by_key["main_llm_model"].source_label == "Environment (.env)"

        # Enriched JSON schema also carries clean English titles
        assert models_sec.json_schema["title"] == "AI Models & Vision"
        assert (
            models_sec.json_schema["properties"]["main_llm_model"]["title"]
            == "Primary AI Model (Vision-Capable)"
        )

        # Nested router execution fields carry child metadata with human labels
        router_sec = by_sec["router.execution"]
        router_fields = {f.key: f for f in router_sec.fields}
        assert router_fields["single_step"].label == "Single-Step Search & Answer"
        assert router_fields["single_step"].children
        child_by_key = {c.key: c for c in router_fields["single_step"].children}
        assert child_by_key["temperature"].label == "Response Creativity (Temperature)"

        # Tier 0 items expose human labels & group labels while masking secrets
        t0_by_var = {item.env_var: item for item in overview.tier0_locked}
        assert t0_by_var["LLM_PROVIDER_URL"].label == "AI Model Provider Endpoint URL"
        assert t0_by_var["LLM_PROVIDER_URL"].group_label == "AI Model Provider"
        assert t0_by_var["LLM_API_KEY"].value is None
        assert t0_by_var["LLM_API_KEY"].configured is True

    @pytest.mark.asyncio
    async def test_export_config_never_empty_and_redacts_secrets(self):
        env = Settings(
            _env_file=None,
            APP_NAME="rem_ai",
            ENVIRONMENT="prod",
            MAIN_LLM_MODEL_NAME="qwen2.5vl:7b",
            LLM_API_KEY="sk-live-secret-never-export",
            DATABASE_URL="postgresql://admin:supersecret@db.internal:5432/rem",
        )
        svc, _, _, _ = _make_service(roles=["ADMIN"], env_settings=env)

        # Even with ZERO DB overrides, default export ("effective") has all 12 sections + env snapshot
        exported = await svc.export_config(env_settings=env)
        assert exported.scope == "effective"
        assert len(exported.sections) == 12
        assert exported.sections["models.active"]["main_llm_model"] == "qwen2.5vl:7b"
        assert exported.sections["rag.retrieval"]["doc_rrf_dense_weight"] == 1.3
        assert exported.overrides == {}
        assert exported.environment["APP_NAME"] == "rem_ai"
        assert exported.environment["ENVIRONMENT"] == "prod"
        assert "LLM_API_KEY" not in exported.environment
        assert "DATABASE_URL" not in exported.environment
        assert "LLM_API_KEY" in exported.redacted_secret_env_vars
        assert "DATABASE_URL" in exported.redacted_secret_env_vars

        # Plaintext secrets NEVER appear anywhere in serialized JSON
        serialized = json.dumps(exported.model_dump(mode="json", by_alias=True))
        assert "sk-live-secret-never-export" not in serialized
        assert "supersecret" not in serialized

        # Explicit overrides-only scope still works when requested
        overrides_only = await svc.export_config(scope="overrides", env_settings=env)
        assert overrides_only.scope == "overrides"
        assert overrides_only.sections == {}
        assert overrides_only.environment["APP_NAME"] == "rem_ai"
