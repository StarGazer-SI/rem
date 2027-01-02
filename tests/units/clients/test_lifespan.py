from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import main as main_module


@pytest.mark.anyio
class TestAppLifespan:
    async def test_happy_lifespan_initializes_and_closes_all_clients_in_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        class FakeMCPRegistryService:
            def __init__(self, repo, rbac_service=None):
                self.repo = repo
                self.rbac_service = rbac_service

            async def seed_internal_mcp(self):
                events.append("seed_internal_mcp")
                return SimpleNamespace(slug="internal-mcp")

        class FakeSystemConfigRepository:
            def __init__(self, db):
                self.db = db

            async def load_effective_entries_map(self):
                events.append("hydrate_runtime_config")
                return 0, {}

            async def get_max_version(self) -> int:
                return 0

        monkeypatch.setattr(main_module.settings, "ENABLE_LANGGRAPH_CHECKPOINTER", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_QDRANT", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_S3", True)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            record("stop_runtime_config_sync"),
        )
        monkeypatch.setattr(main_module.settings, "ENABLE_REDIS", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_DUCKDB", True)
        monkeypatch.setattr(main_module.settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
        monkeypatch.setattr(main_module.settings, "SYSTEM_CONFIG_SEED_PATH", None)
        monkeypatch.setattr(main_module.settings, "LLM_VALIDATE_VISION_ON_STARTUP", False)
        monkeypatch.setattr(main_module, "SystemConfigRepository", FakeSystemConfigRepository)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "start_background_sync",
            AsyncMock(),
        )
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            record("stop_runtime_config_sync"),
        )
        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module,
            "init_langgraph_checkpointer",
            record("init_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "MCPRegistryService", FakeMCPRegistryService)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(
            main_module, "init_redis_client", record("init_redis")
        )
        monkeypatch.setattr(
            main_module, "init_duckdb_client", record("init_duckdb")
        )
        monkeypatch.setattr(
            main_module, "init_model_clients", record("init_models")
        )
        monkeypatch.setattr(
            main_module, "init_embedder_client", record("init_embedder")
        )
        async def _init_clf() -> bool:
            events.append("init_classifier")
            return True

        monkeypatch.setattr(main_module, "init_classifier_client", _init_clf)
        monkeypatch.setattr(
            main_module, "close_classifier_client", record("close_classifier")
        )
        monkeypatch.setattr(
            main_module.agent_run_manager, "shutdown", record("shutdown_agent_runs")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module,
            "close_langgraph_checkpointer",
            record("close_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                events.append("mcp_lifespan_enter")

            async def __aexit__(self, exc_type, exc, tb) -> None:
                events.append("mcp_lifespan_exit")

        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module, "mcp_http_app", type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})()
        )

        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", False)
        async with main_module.lifespan(main_module.app):
            assert events == [
                "init_postgres",
                "init_langgraph_checkpointer",
                "sync_rbac_enums",
                "init_qdrant",
                "init_s3",
                "init_redis",
                "init_duckdb",
                "init_models",
                "hydrate_runtime_config",
                "init_embedder",
                "init_classifier",
                "seed_internal_mcp",
                "mcp_lifespan_enter",
            ]

        assert events == [
            "init_postgres",
            "init_langgraph_checkpointer",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3",
            "init_redis",
            "init_duckdb",
            "init_models",
            "hydrate_runtime_config",
            "init_embedder",
            "init_classifier",
            "seed_internal_mcp",
            "mcp_lifespan_enter",
            "mcp_lifespan_exit",
            "stop_runtime_config_sync",
            "shutdown_agent_runs",
            "close_classifier",
            "close_s3",
            "close_qdrant",
            "close_langgraph_checkpointer",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]

    async def test_happy_lifespan_runs_reranker_calibration_when_opted_in(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                return {}

        class FakeMCPRegistryService:
            def __init__(self, repo, rbac_service=None):
                self.repo = repo
                self.rbac_service = rbac_service

            async def seed_internal_mcp(self):
                return SimpleNamespace(slug="internal-mcp")

        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                return None

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeSystemConfigRepository:
            def __init__(self, db):
                self.db = db

            async def load_effective_entries_map(self):
                return 0, {}

            async def get_max_version(self) -> int:
                return 0

        monkeypatch.setattr(main_module.settings, "ENABLE_LANGGRAPH_CHECKPOINTER", True)
        monkeypatch.setattr(main_module.settings, "RERANKER_ENABLED", True)
        monkeypatch.setattr(main_module.settings, "RERANKER_BACKEND", "litellm_rerank")
        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", True)
        monkeypatch.setattr(main_module.settings, "SYSTEM_CONFIG_SEED_PATH", None)
        monkeypatch.setattr(main_module.settings, "LLM_VALIDATE_VISION_ON_STARTUP", False)
        monkeypatch.setattr(main_module, "SystemConfigRepository", FakeSystemConfigRepository)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "start_background_sync",
            AsyncMock(),
        )
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            AsyncMock(),
        )
        monkeypatch.setattr(main_module, "init_postgres_client", record("init_postgres"))
        monkeypatch.setattr(
            main_module,
            "init_langgraph_checkpointer",
            record("init_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "MCPRegistryService", FakeMCPRegistryService)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(main_module, "init_redis_client", record("init_redis"))
        monkeypatch.setattr(main_module, "init_duckdb_client", record("init_duckdb"))
        monkeypatch.setattr(main_module, "init_model_clients", record("init_models"))
        monkeypatch.setattr(main_module, "init_embedder_client", record("init_embedder"))
        monkeypatch.setattr(main_module.settings, "WORKSPACE_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(
            main_module.agent_run_manager, "shutdown", record("shutdown_agent_runs")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module,
            "close_langgraph_checkpointer",
            record("close_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(main_module, "close_redis_connection", record("close_redis"))
        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module,
            "mcp_http_app",
            type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})(),
        )

        async with main_module.lifespan(main_module.app):
            assert "calibrate_reranker" in events

    async def test_sad_partial_startup_failure_closes_clients_and_reraises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        async def fail_s3() -> None:
            events.append("init_s3_fail")
            raise RuntimeError("MinIO offline")

        monkeypatch.setattr(main_module.settings, "ENABLE_LANGGRAPH_CHECKPOINTER", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_QDRANT", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_S3", True)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            record("stop_runtime_config_sync"),
        )
        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module,
            "init_langgraph_checkpointer",
            record("init_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", fail_s3)
        monkeypatch.setattr(
            main_module.agent_run_manager, "shutdown", record("shutdown_agent_runs")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", record("close_qdrant")
        )
        monkeypatch.setattr(
            main_module,
            "close_langgraph_checkpointer",
            record("close_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )

        with pytest.raises(RuntimeError, match="MinIO offline"):
            async with main_module.lifespan(main_module.app):
                pytest.fail("Lifespan should not yield after startup failure")

        assert events == [
            "init_postgres",
            "init_langgraph_checkpointer",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3_fail",
            "stop_runtime_config_sync",
            "shutdown_agent_runs",
            "close_s3",
            "close_qdrant",
            "close_langgraph_checkpointer",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]

    async def test_edge_shutdown_continues_closing_remaining_clients_on_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        async def fail_qdrant_close() -> None:
            events.append("close_qdrant_fail")
            raise RuntimeError("Qdrant close failed")

        class FakeMCPRegistryService:
            def __init__(self, repo, rbac_service=None):
                self.repo = repo
                self.rbac_service = rbac_service

            async def seed_internal_mcp(self):
                events.append("seed_internal_mcp")
                return SimpleNamespace(slug="internal-mcp")

        class FakeSystemConfigRepository:
            def __init__(self, db):
                self.db = db

            async def load_effective_entries_map(self):
                events.append("hydrate_runtime_config")
                return 0, {}

            async def get_max_version(self) -> int:
                return 0

        monkeypatch.setattr(main_module.settings, "ENABLE_LANGGRAPH_CHECKPOINTER", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_QDRANT", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_S3", True)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            record("stop_runtime_config_sync"),
        )
        monkeypatch.setattr(main_module.settings, "ENABLE_REDIS", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_DUCKDB", True)
        monkeypatch.setattr(main_module.settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
        monkeypatch.setattr(main_module.settings, "SYSTEM_CONFIG_SEED_PATH", None)
        monkeypatch.setattr(main_module.settings, "LLM_VALIDATE_VISION_ON_STARTUP", False)
        monkeypatch.setattr(main_module, "SystemConfigRepository", FakeSystemConfigRepository)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "start_background_sync",
            AsyncMock(),
        )
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            record("stop_runtime_config_sync"),
        )
        monkeypatch.setattr(
            main_module, "init_postgres_client", record("init_postgres")
        )
        monkeypatch.setattr(
            main_module,
            "init_langgraph_checkpointer",
            record("init_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "MCPRegistryService", FakeMCPRegistryService)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(
            main_module, "calibrate_reranker", record("calibrate_reranker")
        )
        monkeypatch.setattr(
            main_module, "init_redis_client", record("init_redis")
        )
        monkeypatch.setattr(
            main_module, "init_duckdb_client", record("init_duckdb")
        )
        monkeypatch.setattr(
            main_module, "init_model_clients", record("init_models")
        )
        monkeypatch.setattr(
            main_module, "init_embedder_client", record("init_embedder")
        )
        async def _init_clf() -> bool:
            events.append("init_classifier")
            return True

        monkeypatch.setattr(main_module, "init_classifier_client", _init_clf)
        monkeypatch.setattr(
            main_module, "close_classifier_client", record("close_classifier")
        )
        monkeypatch.setattr(
            main_module.agent_run_manager, "shutdown", record("shutdown_agent_runs")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(
            main_module, "close_qdrant_connection", fail_qdrant_close
        )
        monkeypatch.setattr(
            main_module,
            "close_langgraph_checkpointer",
            record("close_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "close_postgres_connection", record("close_postgres")
        )
        monkeypatch.setattr(
            main_module, "close_embedder_connection", record("close_embedder")
        )
        monkeypatch.setattr(
            main_module, "close_model_connection", record("close_openai")
        )
        monkeypatch.setattr(
            main_module, "close_redis_connection", record("close_redis")
        )
        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                events.append("mcp_lifespan_enter")

            async def __aexit__(self, exc_type, exc, tb) -> None:
                events.append("mcp_lifespan_exit")

        monkeypatch.setattr(
            main_module, "close_duckdb_connection", record("close_duckdb")
        )
        monkeypatch.setattr(
            main_module, "mcp_http_app", type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})()
        )

        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", False)
        async with main_module.lifespan(main_module.app):
            pass

        assert events == [
            "init_postgres",
            "init_langgraph_checkpointer",
            "sync_rbac_enums",
            "init_qdrant",
            "init_s3",
            "init_redis",
            "init_duckdb",
            "init_models",
            "hydrate_runtime_config",
            "init_embedder",
            "init_classifier",
            "seed_internal_mcp",
            "mcp_lifespan_enter",
            "mcp_lifespan_exit",
            "stop_runtime_config_sync",
            "shutdown_agent_runs",
            "close_classifier",
            "close_s3",
            "close_qdrant_fail",
            "close_langgraph_checkpointer",
            "close_postgres",
            "close_embedder",
            "close_openai",
            "close_redis",
            "close_duckdb",
        ]


def test_app_wires_lifespan_context() -> None:
    assert main_module.app.router.lifespan_context is not None


def test_app_mounts_mcp_server_route() -> None:
    assert any(getattr(route, "path", None) == "/mcp" for route in main_module.app.routes)


def test_resolve_docs_urls_disables_docs_in_prod_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_module.settings, "API_DOCS_URL", None)
    monkeypatch.setattr(main_module.settings, "API_REDOC_URL", None)
    monkeypatch.setattr(main_module.settings, "OPENAPI_URL", None)

    assert main_module.resolve_docs_urls("prod") == (None, None, None)
    assert main_module.resolve_docs_urls("dev") == ("/docs", "/redoc", "/openapi.json")

    monkeypatch.setattr(main_module.settings, "API_DOCS_URL", "/internal-docs")
    assert main_module.resolve_docs_urls("prod") == ("/internal-docs", None, None)


@pytest.mark.anyio
class TestCapabilityTogglesAndReadiness:
    async def test_lifespan_skips_disabled_optional_backends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        def record(name: str):
            async def _step() -> None:
                events.append(name)

            return _step

        class FakeSessionCtx:
            async def __aenter__(self):
                return object()

            async def __aexit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeRBACRepository:
            def __init__(self, db):
                self.db = db

            async def sync_enums_to_db(self) -> dict:
                events.append("sync_rbac_enums")
                return {}

        class FakeMCPLifespan:
            def __call__(self, app):
                return self

            async def __aenter__(self) -> None:
                events.append("mcp_enter")

            async def __aexit__(self, exc_type, exc, tb) -> None:
                events.append("mcp_exit")

        class FakeMCPRegistryService:
            def __init__(self, repo, rbac_service=None):
                self.repo = repo
                self.rbac_service = rbac_service

            async def seed_internal_mcp(self):
                events.append("seed_internal_mcp")
                return SimpleNamespace(slug="internal-mcp")

        class FakeSystemConfigRepository:
            def __init__(self, db):
                self.db = db

            async def load_effective_entries_map(self):
                events.append("hydrate_runtime_config")
                return 0, {}

            async def get_max_version(self) -> int:
                return 0

        monkeypatch.setattr(main_module.settings, "ENABLE_LANGGRAPH_CHECKPOINTER", False)
        monkeypatch.setattr(main_module.settings, "ENABLE_QDRANT", False)
        monkeypatch.setattr(main_module.settings, "ENABLE_S3", False)
        monkeypatch.setattr(main_module.settings, "ENABLE_REDIS", False)
        monkeypatch.setattr(main_module.settings, "ENABLE_DUCKDB", False)
        monkeypatch.setattr(main_module.settings, "RERANKER_CALIBRATE_ON_STARTUP", False)
        monkeypatch.setattr(main_module.settings, "SYSTEM_CONFIG_SEED_PATH", None)
        monkeypatch.setattr(main_module.settings, "LLM_VALIDATE_VISION_ON_STARTUP", False)
        monkeypatch.setattr(main_module, "SystemConfigRepository", FakeSystemConfigRepository)
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "start_background_sync",
            AsyncMock(),
        )
        monkeypatch.setattr(
            main_module.runtime_config_store,
            "stop_background_sync",
            AsyncMock(),
        )

        monkeypatch.setattr(main_module, "init_postgres_client", record("init_postgres"))
        monkeypatch.setattr(
            main_module,
            "init_langgraph_checkpointer",
            record("init_langgraph_checkpointer"),
        )
        monkeypatch.setattr(
            main_module, "postgres_session", lambda: (lambda: FakeSessionCtx())
        )
        monkeypatch.setattr(main_module, "RBACRepository", FakeRBACRepository)
        monkeypatch.setattr(main_module, "MCPRegistryService", FakeMCPRegistryService)
        monkeypatch.setattr(main_module, "init_qdrant_client", record("init_qdrant"))
        monkeypatch.setattr(main_module, "init_s3_client", record("init_s3"))
        monkeypatch.setattr(main_module, "init_redis_client", record("init_redis"))
        monkeypatch.setattr(main_module, "init_duckdb_client", record("init_duckdb"))
        monkeypatch.setattr(main_module, "init_model_clients", record("init_models"))
        monkeypatch.setattr(main_module, "init_embedder_client", record("init_embedder"))
        monkeypatch.setattr(main_module.settings, "WORKSPACE_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(
            main_module.agent_run_manager, "shutdown", record("shutdown_agent_runs")
        )
        monkeypatch.setattr(main_module, "close_s3_connection", record("close_s3"))
        monkeypatch.setattr(main_module, "close_qdrant_connection", record("close_qdrant"))
        monkeypatch.setattr(
            main_module,
            "close_langgraph_checkpointer",
            record("close_langgraph_checkpointer"),
        )
        monkeypatch.setattr(main_module, "close_postgres_connection", record("close_postgres"))
        monkeypatch.setattr(main_module, "close_embedder_connection", record("close_embedder"))
        monkeypatch.setattr(main_module, "close_model_connection", record("close_openai"))
        monkeypatch.setattr(main_module, "close_redis_connection", record("close_redis"))
        monkeypatch.setattr(main_module, "close_duckdb_connection", record("close_duckdb"))
        monkeypatch.setattr(
            main_module,
            "mcp_http_app",
            type("FakeMCPApp", (), {"lifespan": FakeMCPLifespan()})(),
        )

        async with main_module.lifespan(main_module.app):
            assert events == [
                "init_postgres",
                "sync_rbac_enums",
                "init_models",
                "hydrate_runtime_config",
                "init_embedder",
                "seed_internal_mcp",
                "mcp_enter",
            ]

    async def test_ready_endpoint_returns_200_when_healthy_and_503_when_backend_fails(
        self,
        mock_postgres_client,
        mock_redis_client,
        mock_qdrant_client,
        mock_s3_client,
        mock_duckdb_client,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from httpx import ASGITransport, AsyncClient

        monkeypatch.setattr(main_module.settings, "ENABLE_REDIS", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_QDRANT", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_S3", True)
        monkeypatch.setattr(main_module.settings, "ENABLE_DUCKDB", True)
        main_module.runtime_config_store.apply_overrides(
            version=1,
            overrides={},
            hydrated=True,
        )

        transport = ASGITransport(app=main_module.app)
        try:
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                res_ok = await client.get("/ready")
                assert res_ok.status_code == 200
                body_ok = res_ok.json()
                assert body_ok["status"] == "ready"
                assert body_ok["checks"]["runtime_config"] == {"status": "ok", "version": 1}
                assert all(v["status"] == "ok" for v in body_ok["checks"].values())

                # Disabled optional backend reports "disabled" and keeps 200 ready
                monkeypatch.setattr(main_module.settings, "ENABLE_DUCKDB", False)
                res_partial = await client.get("/ready")
                assert res_partial.status_code == 200
                assert res_partial.json()["checks"]["duckdb"]["status"] == "disabled"

                # Unhydrated runtime_config store produces 503 not_ready (D17 Orchestrator gate)
                main_module.runtime_config_store.reset_to_defaults()
                res_unhydrated = await client.get("/ready")
                assert res_unhydrated.status_code == 503
                assert res_unhydrated.json()["checks"]["runtime_config"]["status"] == "error"

                # Restore hydration and verify backend failure produces 503 not_ready
                main_module.runtime_config_store.apply_overrides(
                    version=1,
                    overrides={},
                    hydrated=True,
                )
                mock_qdrant_client.get_collections.side_effect = RuntimeError("Qdrant down")
                res_fail = await client.get("/ready")
                assert res_fail.status_code == 503
                body_fail = res_fail.json()
                assert body_fail["status"] == "not_ready"
                assert body_fail["checks"]["qdrant"]["status"] == "error"
        finally:
            main_module.runtime_config_store.reset_to_defaults()
