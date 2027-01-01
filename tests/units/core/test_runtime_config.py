from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from core.runtime_config import (
    CONFIG_CACHE_KEY,
    CONFIG_INVALIDATION_CHANNEL,
    SECTION_REGISTRY,
    TIER_MINUS_1_EXCLUDED_SETTINGS,
    AgentGuardrailsConfig,
    ConfigSource,
    MemoryConfig,
    ModelsActiveConfig,
    PricingModelsConfig,
    RagChunkingConfig,
    RagRetrievalConfig,
    RiskTier,
    RuntimeConfigStore,
    build_config_manifest,
    build_runtime_bundle,
    build_tier0_locked_status,
    pin_runtime_config,
    runtime_config_store,
)
from core.runtime_config.manifest import main as manifest_cli_main
from core.settings import Settings


class TestTierMinusOneDefaultsAndInvariants:
    def test_exact_tested_tier_minus_one_defaults(self):
        bundle, provenance = build_runtime_bundle(
            db_overrides=None,
            env_settings=Settings(_env_file=None),
        )
        # Hybrid RRF weights
        assert bundle.rag_retrieval.doc_rrf_k == 60
        assert bundle.rag_retrieval.doc_rrf_dense_weight == 1.3
        assert bundle.rag_retrieval.doc_rrf_sparse_weight == 0.7
        assert bundle.rag_retrieval.doc_default_top_k == 20
        assert bundle.rag_retrieval.doc_default_prefetch_limit == 60
        assert bundle.rag_retrieval.memory_rrf_dense_weight == 1.3
        assert bundle.rag_retrieval.mcp_tool_rrf_sparse_weight == 0.7

        # Reranker & CRAG
        assert bundle.rag_reranker.min_score == 0.30
        assert bundle.rag_reranker.relative_ratio == 0.50
        assert bundle.rag_reranker.default_max_k == 8
        assert bundle.rag_reranker.default_token_budget == 3000
        assert bundle.rag_reranker.crag_min_confidence == 0.45
        assert bundle.rag_reranker.crag_max_rewrites == 1

        # Strict Decimal pricing
        assert bundle.pricing_models.default_prompt_rate_per_1m == Decimal("0.150000")
        assert bundle.pricing_models.default_completion_rate_per_1m == Decimal("0.600000")

        # Stagnation guardrails
        assert bundle.agent_guardrails.stagnation_warn_threshold == 2
        assert bundle.agent_guardrails.stagnation_block_threshold == 3
        assert bundle.agent_guardrails.soft_cycle_checkpoint == 12
        assert bundle.agent_guardrails.graph_recursion_limit == 120

        # Tier -1 provenance
        assert provenance["rag.retrieval"]["doc_rrf_dense_weight"] == ConfigSource.TIER_MINUS_1_DEFAULT

    def test_cross_field_invariants_reject_poisoned_configs(self):
        with pytest.raises(ValidationError):
            RagRetrievalConfig(doc_rrf_dense_weight=0.0)

        with pytest.raises(ValidationError):
            RagRetrievalConfig(doc_default_top_k=50, doc_default_prefetch_limit=20)

        with pytest.raises(ValidationError):
            AgentGuardrailsConfig(stagnation_warn_threshold=4, stagnation_block_threshold=3)

        with pytest.raises(ValidationError):
            ModelsActiveConfig(main_llm_model="qwen2.5vl:7b", blocked_models=["qwen2.5vl:7b"])

    def test_pricing_decimal_lookup_and_json_serialization(self):
        cfg = PricingModelsConfig.model_validate(
            {
                "overrides": {
                    "gemini-2.5-flash": {
                        "prompt_per_1m": "0.300000",
                        "completion_per_1m": "2.500000",
                    }
                }
            }
        )
        prompt_rate, completion_rate = cfg.rate_for("GEMINI-2.5-FLASH")
        assert prompt_rate == Decimal("0.300000")
        assert completion_rate == Decimal("2.500000")
        assert isinstance(prompt_rate, Decimal)

        # Fallback for unknown model
        assert cfg.rate_for("unknown-model") == (Decimal("0.150000"), Decimal("0.600000"))

        # JSON mode serializes Decimals safely as strings
        dumped = cfg.model_dump(mode="json")
        assert dumped["overrides"]["gemini-2.5-flash"]["prompt_per_1m"] == "0.300000"


class TestPrecedenceAndPinning:
    def test_strict_d19_precedence_and_provenance(self):
        env = Settings(
            _env_file=None,
            MAIN_LLM_MODEL_NAME="gemini-2.5-flash",
            RERANKER_ENABLED=False,
        )
        # Without DB override, Tier 0 bridged env wins over Tier -1 default
        bundle_env, prov_env = build_runtime_bundle(db_overrides=None, env_settings=env)
        assert bundle_env.models_active.main_llm_model == "gemini-2.5-flash"
        assert prov_env["models.active"]["main_llm_model"] == ConfigSource.TIER_0_ENV
        assert bundle_env.features_toggles.reranker_enabled is False
        assert prov_env["features.toggles"]["reranker_enabled"] == ConfigSource.TIER_0_ENV

        # With DB override, Tier 1 DB wins over Tier 0 bridged env
        bundle_db, prov_db = build_runtime_bundle(
            db_overrides={
                "models.active": {"main_llm_model": "qwen2.5vl:7b"},
                "rag.retrieval": {"doc_rrf_dense_weight": 1.6, "doc_rrf_sparse_weight": 0.4},
            },
            env_settings=env,
        )
        assert bundle_db.models_active.main_llm_model == "qwen2.5vl:7b"
        assert prov_db["models.active"]["main_llm_model"] == ConfigSource.DB
        assert bundle_db.rag_retrieval.doc_rrf_dense_weight == 1.6
        assert prov_db["rag.retrieval"]["doc_rrf_dense_weight"] == ConfigSource.DB
        # Untouched field remains Tier -1 default
        assert prov_db["rag.retrieval"]["doc_rrf_k"] == ConfigSource.TIER_MINUS_1_DEFAULT

    def test_per_request_contextvar_pinning_prevents_mid_turn_tearing(self):
        store = RuntimeConfigStore(env_settings=Settings(_env_file=None))
        snap_v1 = store.apply_overrides(
            version=1,
            overrides={"rag.retrieval": {"doc_rrf_dense_weight": 1.1}},
            hydrated=True,
        )

        with pin_runtime_config(snap_v1):
            assert store.get_config().rag_retrieval.doc_rrf_dense_weight == 1.1
            # Admin mutates global store mid-request
            store.apply_overrides(
                version=2,
                overrides={"rag.retrieval": {"doc_rrf_dense_weight": 1.9}},
                hydrated=True,
            )
            # Pinned request still sees v1
            assert store.get_config().rag_retrieval.doc_rrf_dense_weight == 1.1
            assert store.get_global_snapshot().bundle.rag_retrieval.doc_rrf_dense_weight == 1.9

        # After request exits, reads pick up v2
        assert store.get_config().rag_retrieval.doc_rrf_dense_weight == 1.9

    @pytest.mark.asyncio
    async def test_single_flight_reload_and_pubsub_publish(self):
        store = RuntimeConfigStore(env_settings=Settings(_env_file=None))
        state = {"version": 1, "overrides": {"rag.retrieval": {"doc_rrf_k": 45}}}

        async def _load_entries():
            return state["version"], dict(state["overrides"])

        async def _load_version():
            return state["version"]

        store.configure_loaders(entries_loader=_load_entries, version_loader=_load_version)
        snap = await store.reload(force=True)
        assert snap.hydrated is True
        assert snap.version == 1
        assert snap.bundle.rag_retrieval.doc_rrf_k == 45

        # Version unchanged -> no-op reload
        snap_same = await store.reload(force=False)
        assert snap_same.version == 1

        # Version bumps -> reload converges (works even when ENABLE_REDIS=False)
        state["version"] = 2
        state["overrides"] = {"rag.retrieval": {"doc_rrf_k": 80}}
        snap_next = await store.reload(force=False)
        assert snap_next.version == 2
        assert snap_next.bundle.rag_retrieval.doc_rrf_k == 80

        # Redis Pub/Sub publish payload carries node_id and version
        fake_redis = AsyncMock()
        published = await store.publish_invalidation(
            version=2,
            section="rag.retrieval",
            redis_client_obj=fake_redis,
        )
        assert published is True
        fake_redis.publish.assert_awaited_once()
        channel, raw_payload = fake_redis.publish.call_args.args
        assert channel == CONFIG_INVALIDATION_CHANNEL
        event = json.loads(raw_payload)
        assert event["version"] == 2
        assert event["node_id"] == store.node_id

    @pytest.mark.asyncio
    async def test_redis_snapshot_cache_read_through_and_postgres_fallback(self):
        store = RuntimeConfigStore(env_settings=Settings(_env_file=None))
        redis_kv: dict[str, str] = {}

        class FakeRedis:
            async def set(self, key: str, value: str, ex: int | None = None):
                redis_kv[key] = value
                return True

            async def get(self, key: str):
                return redis_kv.get(key)

        fake_redis = FakeRedis()
        db_loads = 0
        state = {
            "version": 1,
            "overrides": {
                "memory.config": {
                    "compaction_token_threshold": 5500,
                    "global_memory_token_budget": 600,
                    "folder_memory_token_budget": 800,
                }
            },
        }

        async def _load_entries():
            nonlocal db_loads
            db_loads += 1
            return state["version"], dict(state["overrides"])

        async def _load_version():
            return state["version"]

        store.configure_loaders(
            entries_loader=_load_entries,
            version_loader=_load_version,
            redis_client_getter=lambda: fake_redis,
        )

        # Initial force reload loads from Postgres and writes through to Redis
        snap_v1 = await store.reload(force=True)
        assert db_loads == 1
        assert snap_v1.bundle.memory_config.compaction_token_threshold == 5500
        assert snap_v1.bundle.memory_config.global_memory_token_budget == 600
        assert snap_v1.bundle.memory_config.folder_memory_token_budget == 800
        assert CONFIG_CACHE_KEY in redis_kv

        # Another worker writes v2 to Redis + Postgres; reload(force=False) hydrates from Redis without DB scan
        state["version"] = 2
        v2_overrides = {"memory.config": {"compaction_token_threshold": 6400}}
        await store.sync_redis_cache(version=2, overrides=v2_overrides, redis_client_obj=fake_redis)
        snap_v2 = await store.reload(force=False)
        assert db_loads == 1
        assert snap_v2.version == 2
        assert snap_v2.bundle.memory_config.compaction_token_threshold == 6400

        # When Redis fails or misses, reload gracefully falls back to Postgres
        redis_kv.clear()
        state["version"] = 3
        state["overrides"] = {"memory.config": {"compaction_token_threshold": 7200}}
        snap_v3 = await store.reload(force=False)
        assert db_loads == 2
        assert snap_v3.version == 3
        assert snap_v3.bundle.memory_config.compaction_token_threshold == 7200
        assert CONFIG_CACHE_KEY in redis_kv


class TestManifestAndTierZeroContract:
    def test_manifest_excludes_tier_minus_one_and_marks_index_bound_fields(self, tmp_path: Path):
        manifest = build_config_manifest()
        tier0_names = {entry["env_var"] for entry in manifest["tier0_env_vars"]}

        # D18: Zero Tier -1 tuning knobs leak into Tier 0 Orchestrator manifest
        assert tier0_names.isdisjoint(TIER_MINUS_1_EXCLUDED_SETTINGS)

        # D6: Embedding & sparse keys are strictly index_bound
        by_name = {entry["env_var"]: entry for entry in manifest["tier0_env_vars"]}
        assert by_name["EMBEDDING_MODEL_NAME"]["index_bound"] is True
        assert by_name["EMBEDDING_DIMENSIONS"]["index_bound"] is True
        assert by_name["SPARSE_ENABLED"]["index_bound"] is True
        assert by_name["LLM_API_KEY"]["is_secret"] is True
        assert by_name["LLM_API_KEY"]["default"] is None

        # All 12 Tier 1 sections (Milestone 1 + Milestone 2) exported
        assert set(manifest["tier1_sections"].keys()) == set(SECTION_REGISTRY.keys())
        assert len(manifest["tier1_sections"]) == 12

        # CLI writes deterministic JSON file
        out_file = tmp_path / "config_manifest.json"
        exit_code = manifest_cli_main(["--format", "json", "--output", str(out_file)])
        assert exit_code == 0
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        assert loaded["tier0_managed_by"] == "orchestrator_env"

    def test_tier0_locked_status_masks_secrets_and_tags_orchestrator(self):
        env = Settings(
            _env_file=None,
            LLM_API_KEY="sk-super-secret-value",
            DATABASE_URL="postgresql://user:secretpass@localhost:5432/db",
        )
        items = {item["env_var"]: item for item in build_tier0_locked_status(env_settings=env)}
        assert items["LLM_API_KEY"]["configured"] is True
        assert items["LLM_API_KEY"]["value"] is None
        assert items["LLM_API_KEY"]["managed_by"] == "orchestrator_env"
        assert items["DATABASE_URL"]["configured"] is True
        assert items["DATABASE_URL"]["value"] is None


class TestMilestoneTwoSectionsAndWiring:
    def test_milestone_2_exact_current_defaults_and_invariants(self):
        bundle, prov = build_runtime_bundle(
            db_overrides=None,
            env_settings=Settings(_env_file=None),
        )
        # Memory defaults match Topic Bucket v2 constants
        m = bundle.memory_config
        assert m.active_sticky_threshold == 0.78
        assert m.return_topic_threshold == 0.72
        assert m.return_margin == 0.08
        assert m.dedup_threshold == 0.85
        assert m.default_max_brief_tokens == 1500
        assert m.topic_prune.max_k == 2 and m.topic_prune.min_score == 0.45
        assert m.topic_prune.token_budget == 3500
        assert m.turn_prune.max_k == 5 and m.turn_prune.min_score == 0.35
        assert m.recent_turns_limit == 3
        assert m.cold_archive_turn_gap == 50
        assert m.compaction_token_threshold == 4000
        assert m.global_memory_token_budget == 450
        assert m.folder_memory_token_budget == 600
        assert m.max_uncompacted_batch == 40
        assert m.drift_flush_threshold == 0.55
        assert bundle.agent_guardrails.mcp_tool_bypass_threshold == 12

        # Chunking & dedup defaults match current tested codebase constants
        c = bundle.rag_chunking
        assert c.pdf_max_tokens == 512 and c.pdf_merge_peers is True and c.pdf_image_scale == 2.0
        assert c.md_chunk_size == 450 and c.md_chunk_overlap == 50
        assert c.txt_chunk_size == 450 and c.txt_chunk_overlap == 50
        assert c.code_chunk_lines == 40 and c.code_chunk_lines_overlap == 15 and c.code_max_chars == 1500
        assert c.tabular_max_tokens == 512 and c.tabular_small_table_row_limit == 25
        assert c.dedup_similarity_threshold == 80.0 and c.dedup_sample_size == 8
        assert (c.dedup_vector_weight, c.dedup_filename_weight, c.dedup_uploader_weight) == (80.0, 15.0, 5.0)

        # MCP guardrails, cache TTLs, and rate limits match current tested defaults
        g = bundle.mcp_guardrails
        assert (g.duckdb_max_rows, g.duckdb_max_query_length) == (100, 4000)
        assert (g.retrieval_max_query_length, g.retrieval_max_top_k) == (500, 6)
        assert (g.memory_max_turns, g.memory_max_id_length) == (3, 128)
        t = bundle.cache_ttls
        assert (t.memory_hot_cache_ttl_sec, t.memory_write_lock_ttl_sec) == (86400, 30)
        assert (t.attachment_preview_cache_ttl_sec, t.doc_manifest_cache_ttl_sec) == (900, 3600)
        assert (t.failed_login_window_sec, t.failed_login_max_attempts) == (900, 5)
        r = bundle.rate_limits
        assert (r.default_ip_max_requests, r.default_ip_window_sec) == (10, 60)
        assert (r.default_user_max_requests, r.default_user_window_sec) == (30, 60)
        assert r.global_multiplier == 1.0
        assert SECTION_REGISTRY["rate.limits"].risk_tier == RiskTier.HIGH_IMPACT
        assert prov["memory.config"]["active_sticky_threshold"] == ConfigSource.TIER_MINUS_1_DEFAULT

        # Cross-field invariant checks
        with pytest.raises(ValidationError):
            MemoryConfig(active_sticky_threshold=0.70, return_topic_threshold=0.72)
        with pytest.raises(ValidationError):
            RagChunkingConfig(md_chunk_overlap=500, md_chunk_size=450)
        with pytest.raises(ValidationError):
            RagChunkingConfig(dedup_vector_weight=70.0, dedup_filename_weight=15.0, dedup_uploader_weight=5.0)

    def test_factory_chunker_singleton_resets_only_on_chunking_config_change_and_dedup_reads_live_weights(
        self,
    ):
        from modules.rag.embeddings.dedup import Deduplication
        from modules.rag.ingestion_pipeline import service as ingestion_svc_mod

        try:
            runtime_config_store.apply_overrides(version=1, overrides={}, hydrated=True)
            c1 = ingestion_svc_mod._get_factory_chunker()

            # Unrelated rag.retrieval update MUST NOT invalidate FactoryChunker singleton
            runtime_config_store.apply_overrides(
                version=2,
                overrides={"rag.retrieval": {"doc_rrf_k": 45}},
                hydrated=True,
            )
            c2 = ingestion_svc_mod._get_factory_chunker()
            assert c2 is c1

            # rag.chunking update MUST reset FactoryChunker cleanly for next ingestion
            runtime_config_store.apply_overrides(
                version=3,
                overrides={
                    "rag.chunking": {
                        "pdf_max_tokens": 768,
                        "dedup_similarity_threshold": 85.0,
                        "dedup_vector_weight": 70.0,
                        "dedup_filename_weight": 20.0,
                        "dedup_uploader_weight": 10.0,
                    }
                },
                hydrated=True,
            )
            c3 = ingestion_svc_mod._get_factory_chunker()
            assert c3 is not c1
            assert c3.max_tokens == 768

            dedup = Deduplication()
            assert dedup.similarity_threshold == 85.0
            assert dedup.check_filename_similarity("report.pdf", "report.pdf") == pytest.approx(20.0)
            assert dedup.check_uploader_match("alice", "ALICE") == pytest.approx(10.0)
        finally:
            runtime_config_store.reset_to_defaults()
            ingestion_svc_mod._chunker_singleton = None
            ingestion_svc_mod._chunker_config_fingerprint = None
