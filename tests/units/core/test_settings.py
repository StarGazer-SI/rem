import os
import sys
from uuid import uuid4

import pytest
from pydantic import SecretStr

# Ensure src is in sys.path for IDEs and test runners
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from core.settings import (
    Settings,
    parse_async_database_config,
    parse_sync_database_url,
)


def test_settings_default_values(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None)
    assert settings.APP_NAME == "rem_ai"
    assert settings.ENVIRONMENT in ["dev", "prod", "test"]


def test_database_url_conversion(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="dev",
        DATABASE_URL="postgresql://user:pass@localhost:5432/testdb",
        TEST_DATABASE_URL=None,
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_database_url_schema_stripping(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="dev",
        DATABASE_URL="postgresql://user:pass@localhost:5432/testdb?schema=public",
        TEST_DATABASE_URL=None,
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_database_url_prefers_test_database_url_in_test_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    settings = Settings(
        _env_file=None,
        ENVIRONMENT="test",
        DATABASE_URL="postgresql://user:pass@localhost:5432/devdb",
        TEST_DATABASE_URL="postgresql://user:pass@localhost:5432/testdb?schema=public",
    )
    assert settings.async_database_url == "postgresql+asyncpg://user:pass@localhost:5432/testdb"


def test_qdrant_collection_prefix_and_user_collection_name(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION_PREFIX", raising=False)
    settings = Settings(_env_file=None)
    user_id = uuid4()

    assert settings.QDRANT_COLLECTION_PREFIX == "rem_ai"
    assert settings.user_collection_name(user_id) == f"rem_ai_user_{user_id}"
    assert settings.user_collection_name(str(user_id).upper()) == f"rem_ai_user_{user_id}"


def test_user_collection_name_respects_custom_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None, QDRANT_COLLECTION_PREFIX="custom-tenant")
    user_id = uuid4()
    assert settings.user_collection_name(user_id) == f"custom-tenant_user_{user_id}"


@pytest.mark.parametrize("bad_user_id", [None, "", "   ", "not-a-uuid", "None"])
def test_user_collection_name_rejects_invalid_user_id(
    monkeypatch: pytest.MonkeyPatch, bad_user_id
):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError):
        settings.user_collection_name(bad_user_id)


def test_user_collection_name_rejects_blank_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None, QDRANT_COLLECTION_PREFIX="   ")
    with pytest.raises(ValueError, match="QDRANT_COLLECTION_PREFIX"):
        settings.user_collection_name(uuid4())


def test_secret_fields_default_to_none_not_placeholder(monkeypatch: pytest.MonkeyPatch):
    for var in (
        "LLM_API_KEY",
        "EMBEDDING_MODEL_API_KEY",
        "RERANKER_MODEL_API_KEY",
        "QDRANT_API_KEY",
        "S3_ACCESS_KEY",
        "S3_SECRET_KEY",
        "REDIS_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings(_env_file=None)
    assert s.LLM_API_KEY is None
    assert not hasattr(s, "VLM_API_KEY")
    assert not hasattr(s, "VLM_MODEL_NAME")
    assert not hasattr(s, "MAIN_LLM_SUPPORTS_VISION")
    assert s.EMBEDDING_MODEL_API_KEY is None
    assert s.RERANKER_MODEL_API_KEY is None
    assert s.QDRANT_API_KEY is None
    assert s.S3_ACCESS_KEY is None
    assert s.S3_SECRET_KEY is None
    assert s.REDIS_KEY is None


def test_empty_and_whitespace_secrets_and_optional_urls_normalize_to_none(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_MODEL_API_KEY", "")
    monkeypatch.setenv("QDRANT_API_KEY", "")
    monkeypatch.setenv("S3_ACCESS_KEY", "  ")
    monkeypatch.setenv("S3_SECRET_KEY", "")
    monkeypatch.setenv("S3_ENDPOINT_URL", "")
    monkeypatch.setenv("REDIS_KEY", "")

    s = Settings(_env_file=None)
    assert s.LLM_API_KEY is None
    assert s.EMBEDDING_MODEL_API_KEY is None
    assert s.QDRANT_API_KEY is None
    assert s.S3_ACCESS_KEY is None
    assert s.S3_SECRET_KEY is None
    assert s.S3_ENDPOINT_URL is None
    assert s.REDIS_KEY is None

    # Programmatic blank SecretStr also normalizes to None
    s2 = Settings(_env_file=None, QDRANT_API_KEY=SecretStr(""), LLM_API_KEY=SecretStr("   "))
    assert s2.QDRANT_API_KEY is None
    assert s2.LLM_API_KEY is None
    assert Settings.get_secret(SecretStr("  my-key  ")) == "my-key"
    assert Settings.get_secret(SecretStr("   ")) is None
    assert Settings.get_secret(None) is None


def test_s3_and_llm_image_delivery_settings_defaults_and_parsing(
    monkeypatch: pytest.MonkeyPatch,
):
    for var in (
        "S3_ENDPOINT_URL",
        "S3_PUBLIC_ENDPOINT_URL",
        "S3_ADDRESSING_STYLE",
        "S3_VERIFY_SSL",
        "S3_AUTO_CREATE_BUCKET",
        "LLM_IMAGE_DELIVERY",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = Settings(_env_file=None)
    assert not hasattr(defaults, "RUNNING_LOCALLY")
    assert not hasattr(defaults, "VLM_IMAGE_DELIVERY")
    assert defaults.LLM_IMAGE_DELIVERY == "auto"
    assert defaults.S3_ADDRESSING_STYLE == "auto"
    assert defaults.S3_PUBLIC_ENDPOINT_URL is None
    assert defaults.S3_VERIFY_SSL is True
    assert defaults.S3_AUTO_CREATE_BUCKET is False
    assert defaults.resolved_s3_endpoint_url == "http://127.0.0.1:9000"
    assert defaults.resolved_s3_public_endpoint_url == "http://127.0.0.1:9000"

    # Split-horizon S3 endpoint resolution & blank normalization
    split = Settings(
        _env_file=None,
        S3_ENDPOINT_URL="http://minio:9000",
        S3_PUBLIC_ENDPOINT_URL="https://storage.example.com",
        S3_ADDRESSING_STYLE="virtual",
        S3_AUTO_CREATE_BUCKET=True,
        LLM_IMAGE_DELIVERY="presigned_url",
    )
    assert split.resolved_s3_endpoint_url == "http://minio:9000"
    assert split.resolved_s3_public_endpoint_url == "https://storage.example.com"
    assert split.S3_ADDRESSING_STYLE == "virtual"
    assert split.S3_AUTO_CREATE_BUCKET is True
    assert split.LLM_IMAGE_DELIVERY == "presigned_url"

    # Native AWS S3 (blank endpoints normalize to None)
    aws = Settings(_env_file=None, S3_ENDPOINT_URL="", S3_PUBLIC_ENDPOINT_URL="   ")
    assert aws.resolved_s3_endpoint_url is None
    assert aws.resolved_s3_public_endpoint_url is None

    # S3_VERIFY_SSL parses bool-like strings AND preserves CA bundle paths
    assert Settings(_env_file=None, S3_VERIFY_SSL="false").S3_VERIFY_SSL is False
    assert Settings(_env_file=None, S3_VERIFY_SSL="0").S3_VERIFY_SSL is False
    assert Settings(_env_file=None, S3_VERIFY_SSL="no").S3_VERIFY_SSL is False
    assert Settings(_env_file=None, S3_VERIFY_SSL="true").S3_VERIFY_SSL is True
    assert Settings(_env_file=None, S3_VERIFY_SSL="").S3_VERIFY_SSL is True
    assert (
        Settings(_env_file=None, S3_VERIFY_SSL="/etc/ssl/certs/minio-ca.pem").S3_VERIFY_SSL
        == "/etc/ssl/certs/minio-ca.pem"
    )

    # Legacy RUNNING_LOCALLY env var is silently ignored (extra="ignore")
    monkeypatch.setenv("RUNNING_LOCALLY", "true")
    ignored = Settings(_env_file=None)
    assert not hasattr(ignored, "RUNNING_LOCALLY")


def test_section_c_model_reranker_tokenizer_and_docling_settings(
    monkeypatch: pytest.MonkeyPatch,
):
    for var in (
        "LLM_PROVIDER_URL",
        "MAIN_LLM_MODEL_NAME",
        "EMBEDDING_MODEL_PROVIDER_URL",
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_DIMENSIONS",
        "EMBEDDING_SEND_DIMENSIONS",
        "SEMANTIC_CHUNKING_BACKEND",
        "SEMANTIC_CHUNKING_MODEL",
        "SEMANTIC_CHUNKING_DEVICE",
        "TOKENIZER_ENCODING",
        "TIKTOKEN_CACHE_DIR",
        "SPARSE_ENABLED",
        "SPARSE_MODEL_NAME",
        "FASTEMBED_CACHE_PATH",
        "DOCLING_ARTIFACTS_PATH",
        "DOCLING_OCR_ENABLED",
        "RERANKER_ENABLED",
        "RERANKER_BACKEND",
        "RERANKER_MODEL_PROVIDER_URL",
        "RERANKER_MODEL_MODEL_NAME",
        "RERANKER_CALIBRATE_ON_STARTUP",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings(_env_file=None)
    assert ":free" not in s.MAIN_LLM_MODEL_NAME
    assert ":free" not in s.RERANKER_MODEL_MODEL_NAME
    assert s.EMBEDDING_DIMENSIONS is None
    assert s.EMBEDDING_SEND_DIMENSIONS is False
    assert s.SEMANTIC_CHUNKING_BACKEND == "openai_compatible"
    assert s.SEMANTIC_CHUNKING_MODEL == "BAAI/bge-small-en-v1.5"
    assert s.SEMANTIC_CHUNKING_DEVICE == "cpu"
    assert s.TOKENIZER_ENCODING == "cl100k_base"
    assert s.TIKTOKEN_CACHE_DIR is None
    assert s.SPARSE_ENABLED is True
    assert s.SPARSE_MODEL_NAME == "Qdrant/bm25"
    assert s.FASTEMBED_CACHE_PATH is None
    assert s.DOCLING_ARTIFACTS_PATH is None
    assert s.DOCLING_OCR_ENABLED is True
    assert s.RERANKER_ENABLED is True
    assert s.RERANKER_BACKEND == "litellm_rerank"
    assert s.RERANKER_CALIBRATE_ON_STARTUP is False

    # Blank optional fields normalize to None; numeric string parses to int
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "  ")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "")
    monkeypatch.setenv("DOCLING_ARTIFACTS_PATH", "  ")
    blank = Settings(_env_file=None)
    assert blank.EMBEDDING_DIMENSIONS is None
    assert blank.TIKTOKEN_CACHE_DIR is None
    assert blank.FASTEMBED_CACHE_PATH is None
    assert blank.DOCLING_ARTIFACTS_PATH is None

    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
    monkeypatch.setenv("EMBEDDING_SEND_DIMENSIONS", "true")
    monkeypatch.setenv("RERANKER_BACKEND", "tei_http")
    monkeypatch.setenv("SEMANTIC_CHUNKING_BACKEND", "disabled")
    configured = Settings(_env_file=None)
    assert configured.EMBEDDING_DIMENSIONS == 768
    assert configured.EMBEDDING_SEND_DIMENSIONS is True
    assert configured.RERANKER_BACKEND == "tei_http"
    assert configured.SEMANTIC_CHUNKING_BACKEND == "disabled"


def test_section_d_and_e_settings_defaults_and_url_parsers(
    monkeypatch: pytest.MonkeyPatch,
):
    for var in (
        "API_DOCS_URL",
        "API_REDOC_URL",
        "OPENAPI_URL",
        "ENABLE_QDRANT",
        "ENABLE_S3",
        "ENABLE_DUCKDB",
        "ENABLE_REDIS",
        "ENABLE_AUTH_MIDDLEWARE",
        "DUCKDB_BACKEND",
        "QDRANT_LOCAL_PATH",
        "QDRANT_PREFER_GRPC",
        "DB_DISABLE_PREPARED_STATEMENTS",
        "REDIS_URL",
        "TEST_REDIS_URL",
        "REDIS_SSL_CERT_REQS",
    ):
        monkeypatch.delenv(var, raising=False)

    s = Settings(_env_file=None)
    assert s.API_DOCS_URL is None
    assert s.API_REDOC_URL is None
    assert s.OPENAPI_URL is None
    assert s.ENABLE_QDRANT is True
    assert s.ENABLE_S3 is True
    assert s.ENABLE_DUCKDB is True
    assert s.ENABLE_REDIS is True
    assert s.ENABLE_AUTH_MIDDLEWARE is True
    assert s.DUCKDB_BACKEND == "local"
    assert s.QDRANT_LOCAL_PATH is None
    assert s.QDRANT_PREFER_GRPC is False
    assert s.DB_DISABLE_PREPARED_STATEMENTS is False
    assert s.REDIS_SSL_CERT_REQS is None

    # active_redis_url prefers TEST_REDIS_URL in test environment
    test_s = Settings(
        _env_file=None,
        ENVIRONMENT="test",
        REDIS_URL="redis://dev:6379/0",
        TEST_REDIS_URL="redis://test:6379/1",
        REDIS_SSL_CERT_REQS="",
    )
    assert test_s.active_redis_url == "redis://test:6379/1"
    assert test_s.REDIS_SSL_CERT_REQS is None

    dev_s = Settings(
        _env_file=None,
        ENVIRONMENT="dev",
        REDIS_URL="redis://dev:6379/0",
        TEST_REDIS_URL="redis://test:6379/1",
    )
    assert dev_s.active_redis_url == "redis://dev:6379/0"

    # parse_async_database_config strips schema/pgbouncer/sslmode without losing other params
    url, args = parse_async_database_config(
        "postgresql://u:p@pooler.supabase.com:6543/postgres?schema=public&sslmode=require&application_name=rag"
    )
    assert url == "postgresql+asyncpg://u:p@pooler.supabase.com:6543/postgres?application_name=rag"
    assert args == {"ssl": "require", "statement_cache_size": 0}

    url2, args2 = parse_async_database_config(
        "postgres://u:p@db.example.com:5432/app?sslmode=disable&pgbouncer=true"
    )
    assert url2 == "postgresql+asyncpg://u:p@db.example.com:5432/app"
    assert args2 == {"ssl": False, "statement_cache_size": 0}

    url3, args3 = parse_async_database_config(
        "postgresql://u:p@localhost:5432/app?sslmode=verify-full",
        disable_prepared_statements=True,
    )
    assert url3 == "postgresql+asyncpg://u:p@localhost:5432/app"
    assert args3 == {"ssl": "verify-full", "statement_cache_size": 0}

    # parse_sync_database_url preserves sslmode while stripping schema/pgbouncer
    sync_url = parse_sync_database_url(
        "postgresql+asyncpg://u:p@db.neon.tech:5432/neondb?schema=public&sslmode=require&pgbouncer=true"
    )
    assert sync_url == "postgresql+psycopg://u:p@db.neon.tech:5432/neondb?sslmode=require"
