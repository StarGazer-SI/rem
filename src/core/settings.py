from typing import Annotated, Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID

from pydantic import BeforeValidator, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _empty_str_to_none(value: Any) -> Any:
    """Normalize empty or whitespace-only strings (and SecretStr) to None."""
    if value is None:
        return None
    if isinstance(value, SecretStr):
        return value if value.get_secret_value().strip() else None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


def _parse_verify_ssl(value: Any) -> bool | str:
    """Normalize SSL verification setting to bool or a custom CA bundle path."""
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return True
        lowered = stripped.lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
        return stripped
    return value


OptionalStr = Annotated[str | None, BeforeValidator(_empty_str_to_none)]
OptionalInt = Annotated[int | None, BeforeValidator(_empty_str_to_none)]
OptionalSecretStr = Annotated[SecretStr | None, BeforeValidator(_empty_str_to_none)]
OptionalRedisCertReqs = Annotated[
    Literal["required", "optional", "none"] | None,
    BeforeValidator(_empty_str_to_none),
]
OptionalReasoningEffort = Annotated[
    Literal["none", "minimal", "low", "medium", "high"] | None,
    BeforeValidator(_empty_str_to_none),
]
VerifySSL = Annotated[bool | str, BeforeValidator(_parse_verify_ssl)]

_VALID_ASYNCPG_SSL_MODES: frozenset[str] = frozenset(
    {"allow", "prefer", "require", "verify-ca", "verify-full"}
)


def parse_async_database_config(
    raw_url: str,
    *,
    disable_prepared_statements: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Normalize a PostgreSQL URL for ``asyncpg`` and extract ``connect_args``.

    - Converts ``postgres://``, ``postgresql://``, and ``postgresql+psycopg://``
      schemes to ``postgresql+asyncpg://``.
    - Removes driver-incompatible query parameters (``schema``, ``pgbouncer``,
      ``sslmode``) without dropping unrelated query parameters.
    - Translates ``sslmode`` into ``asyncpg``-compatible ``connect_args["ssl"]``.
    - Disables ``asyncpg`` prepared statements (``statement_cache_size=0``) when
      requested explicitly, when ``pgbouncer=true`` is present, or when targeting
      the standard Supabase/PgBouncer transaction pooler port ``6543``.
    """
    url = raw_url.strip()
    if url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)

    parsed = urlsplit(url)
    remaining_params: list[tuple[str, str]] = []
    connect_args: dict[str, Any] = {}
    pgbouncer_detected = False

    for key, val in parse_qsl(parsed.query, keep_blank_values=True):
        lowered = key.lower()
        if lowered == "schema":
            continue
        if lowered == "pgbouncer":
            if val.strip().lower() in {"true", "1", "yes", "on"}:
                pgbouncer_detected = True
            continue
        if lowered == "sslmode":
            mode = val.strip().lower()
            if mode == "disable":
                connect_args["ssl"] = False
            elif mode in _VALID_ASYNCPG_SSL_MODES:
                connect_args["ssl"] = mode
            continue
        remaining_params.append((key, val))

    if disable_prepared_statements or pgbouncer_detected or parsed.port == 6543:
        connect_args["statement_cache_size"] = 0

    cleaned_url = urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(remaining_params),
            parsed.fragment,
        )
    )
    return cleaned_url, connect_args


def parse_sync_database_url(raw_url: str) -> str:
    """Normalize a PostgreSQL URL for sync ``psycopg`` (Alembic), preserving ``sslmode``."""
    url = raw_url.strip()
    if not url:
        return ""
    if url.startswith("postgresql+asyncpg://"):
        url = url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)

    parsed = urlsplit(url)
    remaining_params = [
        (key, val)
        for key, val in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in {"schema", "pgbouncer"}
    ]
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(remaining_params),
            parsed.fragment,
        )
    )


def parse_psycopg_dsn(raw_url: str) -> str:
    """Normalize a PostgreSQL URL to a libpq/``psycopg`` DSN (``postgresql://...``)."""
    url = raw_url.strip()
    if not url:
        return ""
    if url.startswith("postgresql+asyncpg://"):
        url = url.replace("postgresql+asyncpg://", "postgresql://", 1)
    elif url.startswith("postgresql+psycopg://"):
        url = url.replace("postgresql+psycopg://", "postgresql://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)

    parsed = urlsplit(url)
    remaining_params = [
        (key, val)
        for key, val in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in {"schema", "pgbouncer"}
    ]
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(remaining_params),
            parsed.fragment,
        )
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "rem_ai"
    DEBUG: bool = True
    ENVIRONMENT: Literal["dev", "prod", "test"] = "dev"
    LOG_LEVEL: str = "INFO"
    
    # CORS SETTINGS (comma-separated explicit origins; wildcard '*' ignored with credentials)
    CORS_DEV_ORIGIN: OptionalStr = None
    CORS_PROD_ORIGIN: OptionalStr = None
    
    API_DOCS_URL: OptionalStr = None
    API_REDOC_URL: OptionalStr = None
    OPENAPI_URL: OptionalStr = None

    # CAPABILITY / OPTIONAL BACKEND TOGGLES
    ENABLE_QDRANT: bool = True
    ENABLE_S3: bool = True
    ENABLE_DUCKDB: bool = True
    ENABLE_REDIS: bool = True
    ENABLE_LANGGRAPH_CHECKPOINTER: bool = True
    ENABLE_AUTH_MIDDLEWARE: bool = True
    ENABLE_WEB_SEARCH: bool = True
    GREETINGS_FILE_PATH: OptionalStr = None

    # NATIVE WEB SEARCH (DuckDuckGo ddgs) & WEBPAGE SCRAPING
    WEB_SEARCH_REGION: str = "wt-wt"
    WEB_SEARCH_SAFESEARCH: Literal["on", "moderate", "off"] = "moderate"
    WEB_REQUEST_TIMEOUT_SEC: float = 12.0
    WEB_OFFLINE_COOLDOWN_SEC: int = 300
    WEB_SCRAPE_MAX_CHARS: int = 12_000
    WEB_SCRAPE_MAX_BYTES: int = 2_000_000
    
    # SYSTEM
    # SECURITY
    SECRET_HEADER_NAME: OptionalStr = None
    SECRET_HEADER_VALUE: OptionalStr = None

    # JWT Settings
    ACCESS_JWT_SECRET_KEY: OptionalStr = None
    REFRESH_JWT_SECRET_KEY: OptionalStr = None
    ACCESS_JWT_EXPIRY_SEC: int | None = None
    REFRESH_JWT_EXPIRY_SEC: int | None = None
    JWT_ALGORITHM: OptionalStr = None
    
    # Cookie Settings
    COOKIE_SECURE: bool = False # not set in .env
    COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "lax" # not set in .env

    # Initial Super Admin Seed Settings
    SEED_SUPERADMIN_USERNAME: str = "superadmin1"
    SEED_SUPERADMIN_EMAIL: str = "admin@system.local"
    SEED_SUPERADMIN_PASSWORD: str = "Admin@123456"

    # MCP Governance Security (Credential Encryption & SSRF Allowlist)
    MCP_CREDENTIAL_ENCRYPTION_KEY: OptionalSecretStr = None
    MCP_CREDENTIAL_KEY_VERSION: str = "v1"
    MCP_SSRF_ALLOWED_HOSTS: str = ""

    # Adaptive MCP Tool Retrieval (Shared Catalog Collection & Pruning)
    MCP_TOOLS_COLLECTION_NAME: str = "mcp_tools_catalog"
    MCP_TOOL_BYPASS_THRESHOLD: int = 3
    MCP_TOOL_RETRIEVAL_MAX_K: int = 3
    MCP_TOOL_RETRIEVAL_MIN_SCORE: float = 0.25

    # Durable LangGraph Checkpointer & ReAct Stagnation Guardrails
    LANGGRAPH_CHECKPOINTER_MIN_POOL_SIZE: int = 1
    LANGGRAPH_CHECKPOINTER_MAX_POOL_SIZE: int = 5
    AGENT_STAGNATION_WARN_THRESHOLD: int = 2
    AGENT_STAGNATION_BLOCK_THRESHOLD: int = 3
    AGENT_SOFT_CYCLE_CHECKPOINT: int = 12
    AGENT_GRAPH_RECURSION_LIMIT: int = 120
    HIL_APPROVAL_TTL_SEC: int = 3600
    COWORK_AUTOSAVE_COALESCE_SEC: int = 600
    
    # SYSTEM RUNTIME CONFIGURATION (Tier 0 -> Tier 1 Bridge)
    SYSTEM_CONFIG_SEED_PATH: OptionalStr = None
    SYSTEM_CONFIG_POLL_INTERVAL_SEC: int = 30

    # MODELS - UNIFIED MULTIMODAL LLM (Main LLM must support vision; optional fast router model)
    LLM_PROVIDER_URL: str = "https://api.openai.com/v1"
    LLM_API_KEY: OptionalSecretStr = None
    LLM_AUTH_REQUIRED: bool | None = None
    MAIN_LLM_MODEL_NAME: str = "gpt-4o-mini"
    ROUTER_LLM_MODEL_NAME: OptionalStr = None
    LLM_REASONING_EFFORT: OptionalReasoningEffort = None
    LLM_STRUCTURED_MAX_TOKENS_CAP: int = 4096
    LLM_IMAGE_DELIVERY: Literal["auto", "base64", "presigned_url"] = "auto"
    LLM_VALIDATE_VISION_ON_STARTUP: bool = False
    ATTACHMENT_INLINE_MAX_TOKENS: int = 6000
    ATTACHMENT_SMALL_DOC_INLINE_MAX_TOKENS: int = 4000

    # EMBEDDINGS, CHUNKING & TOKENIZATION
    EMBEDDING_MODEL_PROVIDER_URL: str = "https://api.openai.com/v1"
    EMBEDDING_MODEL_API_KEY: OptionalSecretStr = None
    EMBEDDING_AUTH_REQUIRED: bool | None = None
    EMBEDDING_MODEL_NAME: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: OptionalInt = None
    EMBEDDING_SEND_DIMENSIONS: bool = False

    SEMANTIC_CHUNKING_BACKEND: Literal["huggingface", "openai_compatible", "disabled"] = (
        "openai_compatible"
    )
    SEMANTIC_CHUNKING_MODEL: str = "BAAI/bge-small-en-v1.5"
    SEMANTIC_CHUNKING_DEVICE: str = "cpu"

    # ZERO-SHOT MESSAGE CLASSIFIER (Workspace Chat Auto-Assist)
    WORKSPACE_CLASSIFIER_ENABLED: bool = True
    WORKSPACE_CLASSIFIER_MODEL_NAME: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    WORKSPACE_CLASSIFIER_DEVICE: Literal["auto", "cuda", "cpu"] = "auto"
    WORKSPACE_CLASSIFIER_MAX_CONCURRENCY: int = 2
    WORKSPACE_CLASSIFIER_LOCAL_FILES_ONLY: bool = False

    TOKENIZER_ENCODING: str = "cl100k_base"
    TIKTOKEN_CACHE_DIR: OptionalStr = None

    SPARSE_ENABLED: bool = True
    SPARSE_MODEL_NAME: str = "Qdrant/bm25"
    FASTEMBED_CACHE_PATH: OptionalStr = None

    DOCLING_ARTIFACTS_PATH: OptionalStr = None
    DOCLING_OCR_ENABLED: bool = True

    # RERANKER
    RERANKER_ENABLED: bool = True
    RERANKER_BACKEND: Literal[
        "litellm_rerank", "tei_http", "local_cross_encoder", "none"
    ] = "litellm_rerank"
    RERANKER_MODEL_PROVIDER_URL: str = "https://api.cohere.com/v1/rerank"
    RERANKER_PROVIDER: str = "cohere"
    RERANKER_MODEL_API_KEY: OptionalSecretStr = None
    RERANKER_MODEL_MODEL_NAME: str = "rerank-v3.5"
    RERANKER_CALIBRATE_ON_STARTUP: bool = False
    RERANKER_MIN_SCORE: float = 0.30
    RERANKER_RELATIVE_RATIO: float = 0.50
    CRAG_ENABLED: bool = True
    CRAG_MIN_CONFIDENCE: float = 0.45
    CRAG_MAX_REWRITES: int = 1
    
    # ANALYTICAL TABULAR STORAGE (DuckDB)
    DUCKDB_BACKEND: Literal["local", "s3_parquet", "motherduck"] = "local"
    DUCKDB_NAME: str = "tabular_store.duckdb"
    DUCKDB_MOTHERDUCK_TOKEN: OptionalSecretStr = None
    DUCKDB_S3_PARQUET_PREFIX: str = "rag/tabular"
    
    # QDrant db
    QDRANT_API_KEY: OptionalSecretStr = None
    QDRANT_CLUSTER_ENDPOINT: OptionalStr = None
    QDRANT_LOCAL_PATH: OptionalStr = None
    QDRANT_PREFER_GRPC: bool = False
    QDRANT_COLLECTION_PREFIX: str = "rem_ai"

    def _normalize_qdrant_user_id(self, user_id: UUID | str) -> tuple[str, str]:
        """Validate user_id and QDRANT_COLLECTION_PREFIX for per-user collection derivation."""
        if user_id is None:
            raise ValueError("user_id is required to derive a Qdrant collection name.")

        if isinstance(user_id, UUID):
            normalized_id = str(user_id)
        else:
            raw = str(user_id).strip()
            if not raw:
                raise ValueError("user_id must not be empty.")
            try:
                normalized_id = str(UUID(raw))
            except ValueError as exc:
                raise ValueError(f"Invalid user_id UUID: '{user_id}'.") from exc

        prefix = self.QDRANT_COLLECTION_PREFIX.strip()
        if not prefix:
            raise ValueError("QDRANT_COLLECTION_PREFIX must not be empty.")

        return prefix, normalized_id

    def user_collection_name(self, user_id: UUID | str) -> str:
        """Derive a per-user Qdrant collection name from the owning user ID.

        Each user gets their own physically isolated Qdrant collection:
        ``{prefix}_user_{user_id}``. Chunks from one user can never reach
        another user's collection.
        """
        prefix, normalized_id = self._normalize_qdrant_user_id(user_id)
        return f"{prefix}_user_{normalized_id}"

    def user_memory_collection_name(self, user_id: UUID | str) -> str:
        """Derive a per-user Qdrant collection name for Personal Conversational Memory.

        Physically isolated from both other users and document RAG collections:
        ``{prefix}_memory_{user_id}``.
        """
        prefix, normalized_id = self._normalize_qdrant_user_id(user_id)
        return f"{prefix}_memory_{normalized_id}"

    def _normalize_qdrant_workspace_id(self, workspace_id: UUID | str) -> tuple[str, str]:
        """Validate workspace_id and QDRANT_COLLECTION_PREFIX for per-workspace collection derivation."""
        if workspace_id is None:
            raise ValueError("workspace_id is required to derive a Qdrant collection name.")

        if isinstance(workspace_id, UUID):
            normalized_id = str(workspace_id)
        else:
            raw = str(workspace_id).strip()
            if not raw:
                raise ValueError("workspace_id must not be empty.")
            try:
                normalized_id = str(UUID(raw))
            except ValueError as exc:
                raise ValueError(f"Invalid workspace_id UUID: '{workspace_id}'.") from exc

        prefix = self.QDRANT_COLLECTION_PREFIX.strip()
        if not prefix:
            raise ValueError("QDRANT_COLLECTION_PREFIX must not be empty.")

        return prefix, normalized_id

    def workspace_collection_name(self, workspace_id: UUID | str) -> str:
        """Derive a per-workspace Qdrant collection name for Workspace Document RAG.

        Physically isolated from personal user collections and other workspaces:
        ``{prefix}_ws_{workspace_id}``.
        """
        prefix, normalized_id = self._normalize_qdrant_workspace_id(workspace_id)
        return f"{prefix}_ws_{normalized_id}"

    def workspace_memory_collection_name(self, workspace_id: UUID | str) -> str:
        """Derive a per-workspace Qdrant collection name for Workspace Conversational Memory.

        Physically isolated from personal memory and workspace document collections:
        ``{prefix}_ws_memory_{workspace_id}``.
        """
        prefix, normalized_id = self._normalize_qdrant_workspace_id(workspace_id)
        return f"{prefix}_ws_memory_{normalized_id}"
    
    # Postgres - Supabase or cloud-based compatible
    DATABASE_URL: OptionalStr = None
    TEST_DATABASE_URL: OptionalStr = None
    DB_DISABLE_PREPARED_STATEMENTS: bool = False
    DB_IO_SESSION_THROTTLING_TIME_S: int = 300  # 5mins
    
    # STORAGE - compatible to local s3 (via MinIo) and Supabase cloud or self hosted
    S3_SERVICE_PROTOCOL: str = "s3"
    S3_ENDPOINT_URL: OptionalStr = "http://127.0.0.1:9000"
    S3_PUBLIC_ENDPOINT_URL: OptionalStr = None
    S3_ADDRESSING_STYLE: Literal["auto", "path", "virtual"] = "auto"
    S3_ACCESS_KEY: OptionalSecretStr = None
    S3_SECRET_KEY: OptionalSecretStr = None
    S3_BUCKET_NAME: str = "project-storage"
    S3_REGION: str = "local"
    S3_VERIFY_SSL: VerifySSL = True
    S3_AUTO_CREATE_BUCKET: bool = False
    
    # CACHE - REDIS compatible to local or remote (upstash)
    REDIS_URL: OptionalStr = None
    TEST_REDIS_URL: OptionalStr = None
    REDIS_KEY: OptionalSecretStr = None
    REDIS_SSL_CERT_REQS: OptionalRedisCertReqs = None
    
    EXPIRES_IN: int = 3600

    @staticmethod
    def get_secret(field: SecretStr | None) -> str | None:
        """Return the trimmed secret string, or None when unset or blank."""
        if field is None:
            return None
        value = field.get_secret_value().strip()
        return value if value else None

    @property
    def resolved_router_model_name(self) -> str:
        """Return dedicated ROUTER_LLM_MODEL_NAME when configured, else MAIN_LLM_MODEL_NAME."""
        return (self.ROUTER_LLM_MODEL_NAME or "").strip() or self.MAIN_LLM_MODEL_NAME

    @property
    def resolved_s3_endpoint_url(self) -> str | None:
        """Return trimmed internal S3 endpoint URL, or None for native AWS S3."""
        return (self.S3_ENDPOINT_URL or "").strip() or None

    @property
    def resolved_s3_public_endpoint_url(self) -> str | None:
        """Return public S3 endpoint URL for presigned URLs, falling back to S3_ENDPOINT_URL."""
        return (self.S3_PUBLIC_ENDPOINT_URL or "").strip() or self.resolved_s3_endpoint_url

    @property
    def active_redis_url(self) -> str | None:
        """Return TEST_REDIS_URL when ENVIRONMENT == 'test' and set, else REDIS_URL."""
        if self.ENVIRONMENT == "test" and self.TEST_REDIS_URL:
            return self.TEST_REDIS_URL
        return self.REDIS_URL

    def _raw_database_url(self) -> str:
        url = (
            self.TEST_DATABASE_URL
            if self.ENVIRONMENT == "test" and self.TEST_DATABASE_URL
            else self.DATABASE_URL
        )
        if not url:
            raise ValueError("DATABASE_URL is not configured.")
        return url

    @property
    def async_database_url(self) -> str:
        cleaned_url, _ = parse_async_database_config(
            self._raw_database_url(),
            disable_prepared_statements=self.DB_DISABLE_PREPARED_STATEMENTS,
        )
        return cleaned_url

    @property
    def async_database_connect_args(self) -> dict[str, Any]:
        _, connect_args = parse_async_database_config(
            self._raw_database_url(),
            disable_prepared_statements=self.DB_DISABLE_PREPARED_STATEMENTS,
        )
        return connect_args

    @property
    def langgraph_checkpointer_dsn(self) -> str:
        """Normalized libpq DSN (``postgresql://...``) for LangGraph Postgres checkpointer."""
        return parse_psycopg_dsn(self._raw_database_url())


settings = Settings()
