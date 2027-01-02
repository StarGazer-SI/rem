from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from core.runtime_config.labels import (
    enrich_json_schema_labels,
    get_section_display_meta,
    get_tier0_env_label,
    get_tier0_group_label,
)
from core.runtime_config.sections import SECTION_REGISTRY
from core.settings import Settings, settings as default_settings

MANIFEST_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class Tier0FieldSpec:
    """Canonical Orchestrator metadata for a Tier 0 environment variable."""

    env_var: str
    group: str
    description: str
    is_secret: bool = False
    required_in_prod: bool = False
    index_bound: bool = False
    bridged_to_tier1: bool = False
    restart_required: bool = True


# Explicit Tier -1 tuning variables that still exist on Settings for legacy compatibility.
# Per D18, Tier 0 / Orchestrator MUST NOT govern or expose these variables in deployment forms.
TIER_MINUS_1_EXCLUDED_SETTINGS: frozenset[str] = frozenset(
    {
        "LLM_STRUCTURED_MAX_TOKENS_CAP",
        "ATTACHMENT_INLINE_MAX_TOKENS",
        "ATTACHMENT_SMALL_DOC_INLINE_MAX_TOKENS",
        "RERANKER_MIN_SCORE",
        "RERANKER_RELATIVE_RATIO",
        "CRAG_ENABLED",
        "CRAG_MIN_CONFIDENCE",
        "CRAG_MAX_REWRITES",
        "MCP_TOOL_BYPASS_THRESHOLD",
        "MCP_TOOL_RETRIEVAL_MAX_K",
        "MCP_TOOL_RETRIEVAL_MIN_SCORE",
        "AGENT_STAGNATION_WARN_THRESHOLD",
        "AGENT_STAGNATION_BLOCK_THRESHOLD",
        "AGENT_SOFT_CYCLE_CHECKPOINT",
        "AGENT_GRAPH_RECURSION_LIMIT",
        "HIL_APPROVAL_TTL_SEC",
        "COWORK_AUTOSAVE_COALESCE_SEC",
        "WEB_SEARCH_REGION",
        "WEB_SEARCH_SAFESEARCH",
        "WEB_REQUEST_TIMEOUT_SEC",
        "WEB_OFFLINE_COOLDOWN_SEC",
        "WEB_SCRAPE_MAX_CHARS",
        "WEB_SCRAPE_MAX_BYTES",
    }
)

# Canonical Tier 0 (Orchestrator-owned) environment variable specifications.
TIER_0_SPECS: tuple[Tier0FieldSpec, ...] = (
    # Core & Server
    Tier0FieldSpec("APP_NAME", "core", "Application display name."),
    Tier0FieldSpec("ENVIRONMENT", "core", "Runtime profile: dev | prod | test."),
    Tier0FieldSpec("DEBUG", "core", "FastAPI debug flag (set false in prod)."),
    Tier0FieldSpec("LOG_LEVEL", "core", "Loguru logging verbosity."),
    Tier0FieldSpec("CORS_DEV_ORIGIN", "core", "Comma-separated allowed dev origins."),
    Tier0FieldSpec("CORS_PROD_ORIGIN", "core", "Comma-separated allowed prod origins."),
    Tier0FieldSpec("API_DOCS_URL", "core", "Swagger UI path override (blank disables in prod)."),
    Tier0FieldSpec("API_REDOC_URL", "core", "ReDoc path override (blank disables in prod)."),
    Tier0FieldSpec("OPENAPI_URL", "core", "OpenAPI JSON path override (blank disables in prod)."),
    Tier0FieldSpec("GREETINGS_FILE_PATH", "core", "Optional custom greetings wordlist path."),
    Tier0FieldSpec(
        "SYSTEM_CONFIG_SEED_PATH",
        "core",
        "Optional JSON/YAML file to seed Tier 1 config on fresh installs (seed-if-absent).",
    ),
    Tier0FieldSpec(
        "SYSTEM_CONFIG_POLL_INTERVAL_SEC",
        "core",
        "Safety-net DB version polling interval in seconds for runtime config sync.",
    ),
    # Capability toggles
    Tier0FieldSpec("ENABLE_QDRANT", "capabilities", "Enable Qdrant vector database client."),
    Tier0FieldSpec("ENABLE_S3", "capabilities", "Enable S3-compatible object storage client."),
    Tier0FieldSpec("ENABLE_DUCKDB", "capabilities", "Enable DuckDB tabular analytical store."),
    Tier0FieldSpec("ENABLE_REDIS", "capabilities", "Enable Redis session/cache/PubSub client."),
    Tier0FieldSpec(
        "ENABLE_LANGGRAPH_CHECKPOINTER",
        "capabilities",
        "Enable durable Postgres LangGraph checkpointer.",
    ),
    Tier0FieldSpec(
        "ENABLE_AUTH_MIDDLEWARE",
        "capabilities",
        "Enable JWTValidator middleware enforcement.",
    ),
    Tier0FieldSpec(
        "ENABLE_WEB_SEARCH",
        "capabilities",
        "Initial web search capability toggle (bridged to Tier 1 features.toggles).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    # Security & Auth
    Tier0FieldSpec("SECRET_HEADER_NAME", "security", "Optional shared-secret header name."),
    Tier0FieldSpec(
        "SECRET_HEADER_VALUE",
        "security",
        "Optional shared-secret header value.",
        is_secret=True,
    ),
    Tier0FieldSpec(
        "ACCESS_JWT_SECRET_KEY",
        "security",
        "Signing secret for access JWTs.",
        is_secret=True,
        required_in_prod=True,
    ),
    Tier0FieldSpec(
        "REFRESH_JWT_SECRET_KEY",
        "security",
        "Signing secret for refresh JWTs.",
        is_secret=True,
        required_in_prod=True,
    ),
    Tier0FieldSpec("ACCESS_JWT_EXPIRY_SEC", "security", "Access token TTL in seconds."),
    Tier0FieldSpec("REFRESH_JWT_EXPIRY_SEC", "security", "Refresh token TTL in seconds."),
    Tier0FieldSpec("JWT_ALGORITHM", "security", "JWT signing algorithm (e.g., HS256)."),
    Tier0FieldSpec("COOKIE_SECURE", "security", "Send Secure cookie attribute over HTTPS."),
    Tier0FieldSpec("COOKIE_SAMESITE", "security", "Cookie SameSite attribute: lax | strict | none."),
    Tier0FieldSpec("SEED_SUPERADMIN_USERNAME", "security", "Initial bootstrap superadmin username."),
    Tier0FieldSpec("SEED_SUPERADMIN_EMAIL", "security", "Initial bootstrap superadmin email."),
    Tier0FieldSpec(
        "SEED_SUPERADMIN_PASSWORD",
        "security",
        "Initial bootstrap superadmin password.",
        is_secret=True,
    ),
    Tier0FieldSpec(
        "MCP_CREDENTIAL_ENCRYPTION_KEY",
        "security",
        "Master Fernet/envelope key encrypting user MCP credentials.",
        is_secret=True,
        required_in_prod=True,
    ),
    Tier0FieldSpec("MCP_CREDENTIAL_KEY_VERSION", "security", "Active credential encryption key version."),
    Tier0FieldSpec("MCP_SSRF_ALLOWED_HOSTS", "security", "Comma-separated SSRF allowlist for MCP servers."),
    Tier0FieldSpec("MCP_TOOLS_COLLECTION_NAME", "mcp", "Shared Qdrant collection name for MCP tool catalog.", index_bound=True),
    # Unified Multimodal LLM Provider
    Tier0FieldSpec(
        "LLM_PROVIDER_URL",
        "llm",
        "OpenAI-compatible base URL for unified multimodal LLM (and optional router model).",
        required_in_prod=True,
    ),
    Tier0FieldSpec(
        "LLM_API_KEY",
        "llm",
        "Provider API key (leave blank for keyless local Ollama/vLLM/llama.cpp; setting disables local auto-detection).",
        is_secret=True,
    ),
    Tier0FieldSpec("LLM_AUTH_REQUIRED", "llm", "Optional auth enforcement override (blank auto-detects cloud hosts)."),
    Tier0FieldSpec(
        "MAIN_LLM_MODEL_NAME",
        "llm",
        "Initial unified multimodal (vision-capable) primary model ID (bridged to Tier 1 models.active).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec(
        "ROUTER_LLM_MODEL_NAME",
        "llm",
        "Optional fast text model for routing (bridged to Tier 1 models.active).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec(
        "LLM_REASONING_EFFORT",
        "llm",
        "Optional reasoning_effort default (bridged to Tier 1 models.active).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec(
        "LLM_IMAGE_DELIVERY",
        "llm",
        "Image delivery mode: auto | base64 | presigned_url (bridged to Tier 1 models.active).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec(
        "LLM_VALIDATE_VISION_ON_STARTUP",
        "llm",
        "When true, runs a 1x1 PNG multimodal probe during startup to assert vision support.",
    ),
    # Embeddings & Index-Bound Pipelines (STRICTLY TIER 0 LOCKED — D6)
    Tier0FieldSpec(
        "EMBEDDING_MODEL_PROVIDER_URL",
        "embeddings",
        "OpenAI-compatible embedding provider base URL.",
        index_bound=True,
    ),
    Tier0FieldSpec(
        "EMBEDDING_MODEL_API_KEY",
        "embeddings",
        "Embedding provider API key.",
        is_secret=True,
        index_bound=True,
    ),
    Tier0FieldSpec("EMBEDDING_AUTH_REQUIRED", "embeddings", "Embedding auth override.", index_bound=True),
    Tier0FieldSpec(
        "EMBEDDING_MODEL_NAME",
        "embeddings",
        "Dense embedding model ID (locked in Tier 0; changing requires vector re-indexing).",
        index_bound=True,
    ),
    Tier0FieldSpec(
        "EMBEDDING_DIMENSIONS",
        "embeddings",
        "Expected embedding vector dimensions (locked in Tier 0; changing requires vector re-indexing).",
        index_bound=True,
    ),
    Tier0FieldSpec(
        "EMBEDDING_SEND_DIMENSIONS",
        "embeddings",
        "Send Matryoshka dimensions parameter in embedding requests (locked in Tier 0).",
        index_bound=True,
    ),
    Tier0FieldSpec("SEMANTIC_CHUNKING_BACKEND", "rag_infra", "Semantic chunking backend: openai_compatible | huggingface | disabled."),
    Tier0FieldSpec("SEMANTIC_CHUNKING_MODEL", "rag_infra", "HuggingFace semantic chunking model ID."),
    Tier0FieldSpec("SEMANTIC_CHUNKING_DEVICE", "rag_infra", "Device for local semantic chunking (cpu | cuda | mps)."),
    Tier0FieldSpec("WORKSPACE_CLASSIFIER_ENABLED", "rag_infra", "Enable local zero-shot NLI classifier for Workspace Chat Auto-Assist."),
    Tier0FieldSpec("WORKSPACE_CLASSIFIER_MODEL_NAME", "rag_infra", "HuggingFace model ID for the Workspace zero-shot NLI classifier."),
    Tier0FieldSpec("WORKSPACE_CLASSIFIER_DEVICE", "rag_infra", "Inference device for Workspace classifier (auto | cuda | cpu)."),
    Tier0FieldSpec("WORKSPACE_CLASSIFIER_MAX_CONCURRENCY", "rag_infra", "Maximum concurrent Workspace classifier inference threads."),
    Tier0FieldSpec("WORKSPACE_CLASSIFIER_LOCAL_FILES_ONLY", "rag_infra", "Require Workspace classifier weights from local cache without network lookups."),
    Tier0FieldSpec("TOKENIZER_ENCODING", "rag_infra", "tiktoken encoding name."),
    Tier0FieldSpec("TIKTOKEN_CACHE_DIR", "rag_infra", "Offline cache directory for tiktoken."),
    Tier0FieldSpec(
        "SPARSE_ENABLED",
        "embeddings",
        "Enable FastEmbed BM25 sparse vectors (locked in Tier 0; changing affects collection schema).",
        index_bound=True,
    ),
    Tier0FieldSpec(
        "SPARSE_MODEL_NAME",
        "embeddings",
        "FastEmbed sparse model ID (locked in Tier 0).",
        index_bound=True,
    ),
    Tier0FieldSpec("FASTEMBED_CACHE_PATH", "rag_infra", "Offline cache directory for FastEmbed."),
    Tier0FieldSpec("DOCLING_ARTIFACTS_PATH", "rag_infra", "Offline Docling model artifacts path."),
    Tier0FieldSpec("DOCLING_OCR_ENABLED", "rag_infra", "Enable Docling OCR for PDF parsing."),
    # Reranker Provider
    Tier0FieldSpec(
        "RERANKER_ENABLED",
        "reranker",
        "Initial reranker toggle (bridged to Tier 1 features.toggles).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec("RERANKER_BACKEND", "reranker", "Reranker adapter: litellm_rerank | tei_http | local_cross_encoder | none."),
    Tier0FieldSpec("RERANKER_MODEL_PROVIDER_URL", "reranker", "Reranker HTTP endpoint URL."),
    Tier0FieldSpec("RERANKER_PROVIDER", "reranker", "LiteLLM reranker provider adapter name."),
    Tier0FieldSpec("RERANKER_MODEL_API_KEY", "reranker", "Reranker API key / Bearer token.", is_secret=True),
    Tier0FieldSpec(
        "RERANKER_MODEL_MODEL_NAME",
        "reranker",
        "Initial reranker model ID (bridged to Tier 1 models.active).",
        bridged_to_tier1=True,
        restart_required=False,
    ),
    Tier0FieldSpec("RERANKER_CALIBRATE_ON_STARTUP", "reranker", "Run two-anchor reranker calibration on boot."),
    # PostgreSQL & Checkpointer
    Tier0FieldSpec("DATABASE_URL", "postgres", "Primary PostgreSQL connection URL.", is_secret=True, required_in_prod=True),
    Tier0FieldSpec("TEST_DATABASE_URL", "postgres", "Isolated PostgreSQL URL when ENVIRONMENT=test.", is_secret=True),
    Tier0FieldSpec("DB_DISABLE_PREPARED_STATEMENTS", "postgres", "Disable asyncpg statement cache (PgBouncer)."),
    Tier0FieldSpec("DB_IO_SESSION_THROTTLING_TIME_S", "postgres", "Session I/O throttling window in seconds."),
    Tier0FieldSpec("LANGGRAPH_CHECKPOINTER_MIN_POOL_SIZE", "postgres", "LangGraph Postgres pool min size."),
    Tier0FieldSpec("LANGGRAPH_CHECKPOINTER_MAX_POOL_SIZE", "postgres", "LangGraph Postgres pool max size."),
    # Qdrant
    Tier0FieldSpec("QDRANT_API_KEY", "qdrant", "Qdrant API key.", is_secret=True),
    Tier0FieldSpec("QDRANT_CLUSTER_ENDPOINT", "qdrant", "Remote Qdrant HTTP/HTTPS endpoint URL."),
    Tier0FieldSpec("QDRANT_LOCAL_PATH", "qdrant", "Embedded Qdrant path or :memory:."),
    Tier0FieldSpec("QDRANT_PREFER_GRPC", "qdrant", "Prefer gRPC transport for Qdrant."),
    Tier0FieldSpec(
        "QDRANT_COLLECTION_PREFIX",
        "qdrant",
        "Prefix for per-user physical Qdrant collections (locked in Tier 0).",
        index_bound=True,
    ),
    # S3 Object Storage
    Tier0FieldSpec("S3_SERVICE_PROTOCOL", "s3", "Boto3 service protocol name."),
    Tier0FieldSpec("S3_ENDPOINT_URL", "s3", "Internal S3 endpoint URL (blank for native AWS S3)."),
    Tier0FieldSpec("S3_PUBLIC_ENDPOINT_URL", "s3", "Split-horizon public S3 URL for browser presigned URLs."),
    Tier0FieldSpec("S3_ADDRESSING_STYLE", "s3", "S3 addressing style: auto | path | virtual."),
    Tier0FieldSpec("S3_ACCESS_KEY", "s3", "S3 access key ID (blank for IAM/IRSA).", is_secret=True),
    Tier0FieldSpec("S3_SECRET_KEY", "s3", "S3 secret access key (blank for IAM/IRSA).", is_secret=True),
    Tier0FieldSpec("S3_BUCKET_NAME", "s3", "Target S3 bucket name."),
    Tier0FieldSpec("S3_REGION", "s3", "S3 bucket region."),
    Tier0FieldSpec("S3_VERIFY_SSL", "s3", "TLS verification: true | false | CA bundle path."),
    Tier0FieldSpec("S3_AUTO_CREATE_BUCKET", "s3", "Auto-create missing S3 bucket on startup."),
    Tier0FieldSpec("EXPIRES_IN", "s3", "Presigned URL expiry in seconds."),
    # DuckDB
    Tier0FieldSpec("DUCKDB_BACKEND", "duckdb", "Tabular store backend: local | s3_parquet | motherduck."),
    Tier0FieldSpec("DUCKDB_NAME", "duckdb", "Local .duckdb file path or MotherDuck database name."),
    Tier0FieldSpec("DUCKDB_MOTHERDUCK_TOKEN", "duckdb", "MotherDuck authentication token.", is_secret=True),
    Tier0FieldSpec("DUCKDB_S3_PARQUET_PREFIX", "duckdb", "S3 prefix for Parquet tabular exports."),
    # Redis
    Tier0FieldSpec("REDIS_URL", "redis", "Primary Redis URL (redis:// or rediss://).", is_secret=True),
    Tier0FieldSpec("TEST_REDIS_URL", "redis", "Isolated Redis URL when ENVIRONMENT=test.", is_secret=True),
    Tier0FieldSpec("REDIS_KEY", "redis", "Optional Redis password.", is_secret=True),
    Tier0FieldSpec("REDIS_SSL_CERT_REQS", "redis", "TLS cert verification for rediss://: required | optional | none."),
)


def _serialize_default(value: Any, *, is_secret: bool) -> Any:
    if is_secret:
        return None
    if isinstance(value, SecretStr):
        return None
    return value


def build_config_manifest() -> dict[str, Any]:
    """Generate the canonical machine-readable JSON Schema manifest for external Orchestrator repos.

    Strictly enforces D18: Tier -1 tuning variables are excluded from ``tier0_env_vars``.
    """
    settings_fields = Settings.model_fields
    tier0_entries: list[dict[str, Any]] = []

    for spec in TIER_0_SPECS:
        if spec.env_var in TIER_MINUS_1_EXCLUDED_SETTINGS:
            continue
        field_info = settings_fields.get(spec.env_var)
        annotation = str(field_info.annotation) if field_info is not None else "str"
        raw_default = field_info.default if field_info is not None else None
        tier0_entries.append(
            {
                "env_var": spec.env_var,
                "label": get_tier0_env_label(spec.env_var),
                "group": spec.group,
                "group_label": get_tier0_group_label(spec.group),
                "type": annotation,
                "default": _serialize_default(raw_default, is_secret=spec.is_secret),
                "is_secret": spec.is_secret,
                "required_in_prod": spec.required_in_prod,
                "index_bound": spec.index_bound,
                "bridged_to_tier1": spec.bridged_to_tier1,
                "restart_required": spec.restart_required,
                "description": spec.description,
            }
        )

    tier1_sections: dict[str, Any] = {}
    for key, descriptor in SECTION_REGISTRY.items():
        sec_meta = get_section_display_meta(key)
        tier1_sections[key] = {
            "section": key,
            "label": sec_meta.label,
            "category": sec_meta.category,
            "tags": list(sec_meta.tags),
            "risk_tier": descriptor.risk_tier.value,
            "description": descriptor.description,
            "tier0_bridged_fields": dict(descriptor.tier0_bridged_fields),
            "tier_minus_1_defaults": descriptor.model_cls().model_dump(mode="json"),
            "json_schema": enrich_json_schema_labels(
                descriptor.model_cls.model_json_schema(),
                section_label=sec_meta.label,
                section_description=descriptor.description,
            ),
        }

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "tier0_managed_by": "orchestrator_env",
        "tier0_env_vars": tier0_entries,
        "tier_minus_1_excluded_env_vars": sorted(TIER_MINUS_1_EXCLUDED_SETTINGS),
        "tier1_sections": tier1_sections,
    }


def build_tier0_locked_status(
    *,
    env_settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Build secret-masked, read-only Tier 0 observability metadata for Admin GET /config (D17)."""
    active = env_settings if env_settings is not None else default_settings
    items: list[dict[str, Any]] = []

    for spec in TIER_0_SPECS:
        raw_val = getattr(active, spec.env_var, None)
        if spec.is_secret:
            if isinstance(raw_val, SecretStr):
                configured = Settings.get_secret(raw_val) is not None
            else:
                configured = bool(str(raw_val).strip()) if raw_val is not None else False
            display_value: Any = None
        else:
            configured = raw_val is not None and str(raw_val).strip() != ""
            display_value = raw_val

        items.append(
            {
                "env_var": spec.env_var,
                "label": get_tier0_env_label(spec.env_var),
                "group": spec.group,
                "group_label": get_tier0_group_label(spec.group),
                "value": display_value,
                "configured": configured,
                "is_secret": spec.is_secret,
                "index_bound": spec.index_bound,
                "bridged_to_tier1": spec.bridged_to_tier1,
                "restart_required": spec.restart_required,
                "managed_by": "orchestrator_env",
                "description": spec.description,
            }
        )
    return items


def build_tier0_env_export(
    *,
    env_settings: Settings | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build a portable, secret-safe snapshot of Tier 0 environment configuration.

    Returns ``(environment_map, redacted_secret_env_vars)`` where non-secret env vars
    contain their active values and configured secrets are never leaked in plaintext.
    """
    active = env_settings if env_settings is not None else default_settings
    env_map: dict[str, Any] = {}
    redacted_secrets: list[str] = []

    for spec in TIER_0_SPECS:
        if spec.env_var in TIER_MINUS_1_EXCLUDED_SETTINGS:
            continue
        raw_val = getattr(active, spec.env_var, None)
        if spec.is_secret:
            if isinstance(raw_val, SecretStr):
                is_set = Settings.get_secret(raw_val) is not None
            else:
                is_set = bool(str(raw_val).strip()) if raw_val is not None else False
            if is_set:
                redacted_secrets.append(spec.env_var)
            continue
        env_map[spec.env_var] = raw_val

    return env_map, redacted_secrets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Rem Tier 0 + Tier 1 configuration manifest (JSON Schema)."
    )
    parser.add_argument(
        "--format",
        choices=("json",),
        default="json",
        help="Output format (currently json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (prints to stdout when omitted).",
    )
    args = parser.parse_args(argv)

    manifest = build_config_manifest()
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
