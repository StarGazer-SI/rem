# Client & Environment Configuration

All clients read runtime configuration from `src/core/settings.py` (loaded from `.env` or OS environment variables via `pydantic-settings`). A complete starter template is available in [`.env.example`](../../.env.example).

*(For architectural rationale, failure modes, and client lifecycle patterns, see [architecture-and-clients.md](./architecture-and-clients.md).)*

## Configuration Conventions

- **Blank values normalize to `None`:** Leaving optional strings, integers, or secrets blank (for example `QDRANT_API_KEY=`, `S3_ENDPOINT_URL=`, `EMBEDDING_DIMENSIONS=`) evaluates cleanly to `None` via `OptionalStr` / `OptionalInt` / `OptionalSecretStr`.
- **No dummy credentials needed:** Leave API keys blank for unauthenticated local/VPC endpoints (Ollama, vLLM, local Qdrant, local Redis) or IAM/IRSA AWS S3 chains. Known cloud OpenAI-compatible hosts fail fast if a key is missing.
- **No code changes across environments:** Promote the same build across `dev`, `test`, and `prod`—or mix local and cloud backends—purely through `.env` / container environment variables.

---

## 1. Unified Multimodal LLM (`src/clients/openai_client.py`)

Project Rem requires a **vision-capable multimodal model** as `MAIN_LLM_MODEL_NAME`, handling chat, attachments, MCP image inspection, and PDF/tabular image ingestion without a separate VLM provider stack. An optional `ROUTER_LLM_MODEL_NAME` may be configured for fast text routing (falls back to `MAIN_LLM_MODEL_NAME`).

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL for unified multimodal LLM completions and routing |
| `LLM_API_KEY` | `None` | Provider API key (leave blank for keyless local Ollama/vLLM/llama.cpp; setting a key or cloud URL hard-disables local model auto-detection) |
| `LLM_AUTH_REQUIRED` | `None` (`true` \| `false`) | Optional override for key enforcement (`None` auto-detects known cloud hosts) |
| `MAIN_LLM_MODEL_NAME` | `gpt-4o-mini` | Primary unified multimodal (vision-capable) LLM model ID (bridged to Tier 1 `models.active`) |
| `ROUTER_LLM_MODEL_NAME` | `None` | Optional fast text model for routing/summarization (falls back to `MAIN_LLM_MODEL_NAME`) |
| `LLM_IMAGE_DELIVERY` | `auto` (`auto` \| `base64` \| `presigned_url`) | How image attachments and MCP vision tools deliver S3 images (`auto` inlines base64 when S3 is private/local or the provider requires data URIs) |
| `LLM_VALIDATE_VISION_ON_STARTUP` | `false` | When `true`, runs a lightweight 1×1 PNG multimodal vision probe during FastAPI startup |
| `SYSTEM_CONFIG_SEED_PATH` | `None` | Optional JSON file applied strictly seed-if-absent on startup for Tier 1 runtime configuration |
| `SYSTEM_CONFIG_POLL_INTERVAL_SEC` | `30` | Safety-net DB `MAX(version)` polling interval for multi-worker runtime config sync |

**Setup examples:**

```env
# OpenAI (unified multimodal LLM)
LLM_PROVIDER_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
MAIN_LLM_MODEL_NAME=gpt-4o-mini

# OpenRouter (unified multimodal LLM + optional fast router model)
LLM_PROVIDER_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
MAIN_LLM_MODEL_NAME=google/gemini-2.5-flash
ROUTER_LLM_MODEL_NAME=openai/gpt-4o-mini

# Local Ollama (keyless — enables automatic local vision model discovery via /v1/models + /api/show)
LLM_PROVIDER_URL=http://localhost:11434/v1
LLM_API_KEY=
MAIN_LLM_MODEL_NAME=qwen2.5vl:7b
LLM_IMAGE_DELIVERY=base64
```

---

## 2. Dense Embeddings (`src/clients/embedder_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDDING_MODEL_PROVIDER_URL` | `https://api.openai.com/v1` | OpenAI-compatible embedding provider base URL |
| `EMBEDDING_MODEL_API_KEY` | `None` | Embedding provider API key (leave blank for unauthenticated local servers) |
| `EMBEDDING_AUTH_REQUIRED` | `None` (`true` \| `false`) | Optional key enforcement override (`None` auto-detects known cloud hosts) |
| `EMBEDDING_MODEL_NAME` | `text-embedding-3-small` | Dense embedding model ID |
| `EMBEDDING_DIMENSIONS` | `None` | Optional expected vector size; validates returned vector dimensions when set |
| `EMBEDDING_SEND_DIMENSIONS` | `false` | Send `dimensions` in the API request (enable only for models/providers supporting Matryoshka truncation) |

**Setup examples:**

```env
# OpenAI (explicit truncated dimensions)
EMBEDDING_MODEL_PROVIDER_URL=https://api.openai.com/v1
EMBEDDING_MODEL_API_KEY=sk-...
EMBEDDING_MODEL_NAME=text-embedding-3-large
EMBEDDING_DIMENSIONS=1536
EMBEDDING_SEND_DIMENSIONS=true

# OpenRouter (Qwen3 Embedding)
EMBEDDING_MODEL_PROVIDER_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL_API_KEY=sk-or-...
EMBEDDING_MODEL_NAME=qwen/qwen3-embedding-8b
EMBEDDING_DIMENSIONS=4096
EMBEDDING_SEND_DIMENSIONS=false

# Local Ollama / vLLM (do not pass `dimensions` in payload)
EMBEDDING_MODEL_PROVIDER_URL=http://localhost:11434/v1
EMBEDDING_MODEL_API_KEY=
EMBEDDING_MODEL_NAME=nomic-embed-text
EMBEDDING_DIMENSIONS=768
EMBEDDING_SEND_DIMENSIONS=false
```

---

## 3. Reranker (`src/clients/reranker_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `RERANKER_ENABLED` | `true` | Toggle cross-encoder reranking (`false` bypasses reranking cleanly) |
| `RERANKER_BACKEND` | `litellm_rerank` | Backend adapter: `litellm_rerank` \| `tei_http` \| `local_cross_encoder` \| `none` |
| `RERANKER_PROVIDER` | `cohere` | LiteLLM provider protocol adapter (used when `RERANKER_BACKEND=litellm_rerank`) |
| `RERANKER_MODEL_PROVIDER_URL` | `https://api.cohere.com/v1/rerank` | Rerank API endpoint (used by `litellm_rerank` and `tei_http`) |
| `RERANKER_MODEL_API_KEY` | `None` | Optional API key / Bearer token (omitted when blank) |
| `RERANKER_MODEL_MODEL_NAME` | `rerank-v3.5` | Reranker model ID (or HuggingFace/local CrossEncoder model name) |
| `RERANKER_CALIBRATE_ON_STARTUP` | `false` | Run anchor score calibration during FastAPI startup (`false` avoids unexpected boot API calls) |
| `RERANKER_MIN_SCORE` | `0.30` | Minimum score cutoff after reranking |
| `RERANKER_RELATIVE_RATIO` | `0.50` | Relative score floor vs. top candidate |

**Setup examples:**

```env
# Cohere Direct (LiteLLM adapter)
RERANKER_ENABLED=true
RERANKER_BACKEND=litellm_rerank
RERANKER_PROVIDER=cohere
RERANKER_MODEL_PROVIDER_URL=https://api.cohere.com/v1/rerank
RERANKER_MODEL_API_KEY=your-cohere-key
RERANKER_MODEL_MODEL_NAME=rerank-v3.5

# OpenRouter Cohere Rerank
RERANKER_ENABLED=true
RERANKER_BACKEND=litellm_rerank
RERANKER_PROVIDER=cohere
RERANKER_MODEL_PROVIDER_URL=https://openrouter.ai/api/v1/rerank
RERANKER_MODEL_API_KEY=sk-or-...
RERANKER_MODEL_MODEL_NAME=cohere/rerank-v3.5

# Self-Hosted HuggingFace TEI / vLLM Reranker HTTP endpoint
RERANKER_ENABLED=true
RERANKER_BACKEND=tei_http
RERANKER_MODEL_PROVIDER_URL=http://tei-reranker:8080/rerank
RERANKER_MODEL_API_KEY=

# Local In-Process sentence-transformers CrossEncoder (requires sentence-transformers installed)
RERANKER_ENABLED=true
RERANKER_BACKEND=local_cross_encoder
RERANKER_MODEL_MODEL_NAME=BAAI/bge-reranker-base

# Disabled (skip reranking entirely; return hybrid RRF results directly)
RERANKER_ENABLED=false
```

---

## 4. Chunking, Tokenization, Sparse BM25 & Docling

These settings configure in-process RAG processors (`FactoryChunker`, `PDFChunker`, `DocumentVectorStore`, `DocumentRetriever`, `QueryRouter`, and `src/utils/tokenizer.py`):

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `SEMANTIC_CHUNKING_BACKEND` | `openai_compatible` | TXT semantic splitter backend: `openai_compatible` \| `huggingface` \| `disabled` |
| `SEMANTIC_CHUNKING_MODEL` | `BAAI/bge-small-en-v1.5` | Local HuggingFace model ID (used only when `SEMANTIC_CHUNKING_BACKEND=huggingface`) |
| `SEMANTIC_CHUNKING_DEVICE` | `cpu` | Device for local HuggingFace semantic chunker (`cpu`, `cuda`, `mps`) |
| `TOKENIZER_ENCODING` | `cl100k_base` | `tiktoken` encoding name (falls back to offline estimator if unavailable) |
| `TIKTOKEN_CACHE_DIR` | `None` | Local directory for pre-cached `tiktoken` BPE files (`/app/.cache/tiktoken` in Docker) |
| `SPARSE_ENABLED` | `true` | Enable FastEmbed BM25 sparse vectors (`false` runs dense-only indexing & search) |
| `SPARSE_MODEL_NAME` | `Qdrant/bm25` | FastEmbed sparse model ID |
| `FASTEMBED_CACHE_PATH` | `None` | Local cache directory for FastEmbed models (`/app/.cache/fastembed` in Docker) |
| `DOCLING_ARTIFACTS_PATH` | `None` | Local directory for pre-baked Docling PDF artifacts (`/app/.cache/docling` in Docker) |
| `DOCLING_OCR_ENABLED` | `true` | Global toggle for Docling OCR during PDF parsing |
| `GREETINGS_FILE_PATH` | `None` | Optional override for greetings wordlist (defaults to `<repo>/public/greetings.txt`) |

**Setup examples:**

```env
# Lightweight / Dense-Only (no local HF/FastEmbed downloads)
SEMANTIC_CHUNKING_BACKEND=disabled
SPARSE_ENABLED=false
DOCLING_OCR_ENABLED=false

# Air-Gapped / Pre-Baked Local Caches
TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken
FASTEMBED_CACHE_PATH=/app/.cache/fastembed
DOCLING_ARTIFACTS_PATH=/app/.cache/docling
GREETINGS_FILE_PATH=/app/public/greetings.txt
```

---

## 5. Qdrant Vector Database (`src/clients/qdrant_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_QDRANT` | `true` | Enable/disable Qdrant client startup and `/ready` check |
| `QDRANT_CLUSTER_ENDPOINT` | `None` | Remote Qdrant HTTP/HTTPS URL (takes precedence over `QDRANT_LOCAL_PATH`) |
| `QDRANT_LOCAL_PATH` | `None` | Embedded local path (e.g. `./data/qdrant` or `:memory:`) used when `QDRANT_CLUSTER_ENDPOINT` is blank |
| `QDRANT_PREFER_GRPC` | `false` | Prefer gRPC transport (`6334`) over HTTP for remote Qdrant |
| `QDRANT_API_KEY` | `None` | Qdrant API key (leave blank for unauthenticated local Docker) |
| `QDRANT_COLLECTION_PREFIX` | `rem_ai` | Prefix for per-user physical collections (`{prefix}_user_{user_id}`) |

**Setup examples:**

```env
# Local Docker (HTTP)
QDRANT_CLUSTER_ENDPOINT=http://localhost:6333
QDRANT_API_KEY=
QDRANT_PREFER_GRPC=false

# Qdrant Cloud (gRPC enabled)
QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.cloud.qdrant.io:6333
QDRANT_API_KEY=your-qdrant-cloud-key
QDRANT_PREFER_GRPC=true

# Embedded Local Storage (no Qdrant server container required)
QDRANT_CLUSTER_ENDPOINT=
QDRANT_LOCAL_PATH=./data/qdrant

# Ephemeral In-Memory (ideal for isolated tests/CI)
QDRANT_CLUSTER_ENDPOINT=
QDRANT_LOCAL_PATH=:memory:
```

---

## 6. PostgreSQL (`src/clients/postgres_client.py` & `alembic/env.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `None` | Primary PostgreSQL connection URL (`dev` / `prod`) |
| `TEST_DATABASE_URL` | `None` | Isolated PostgreSQL URL used automatically when `ENVIRONMENT=test` |
| `DB_DISABLE_PREPARED_STATEMENTS` | `false` | Force `asyncpg` `statement_cache_size=0` (auto-enabled for `?pgbouncer=true` or port `6543`) |
| `DB_IO_SESSION_THROTTLING_TIME_S` | `300` | Session I/O throttling window in seconds |

**URL normalization behavior:**
- **Application runtime (`asyncpg`):** `postgres://`, `postgresql://`, and `postgresql+psycopg://` are normalized to `postgresql+asyncpg://`; `?schema=` and `?pgbouncer=` are stripped cleanly; `?sslmode=` (`disable`, `allow`, `prefer`, `require`, `verify-ca`, `verify-full`) is translated to `connect_args["ssl"]`; and `statement_cache_size=0` is set for PgBouncer or port `6543`.
- **Alembic migrations (`psycopg`):** Normalized to `postgresql+psycopg://`, stripping `schema`/`pgbouncer` while preserving `sslmode` for TLS migrations.

**Setup examples:**

```env
# Local Docker Postgres
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/app_dev
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/app_test

# Supabase Transaction Pooler (PgBouncer on port 6543 + SSL)
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres?sslmode=require&pgbouncer=true
DB_DISABLE_PREPARED_STATEMENTS=true

# Neon / AWS RDS / Cloud SQL (direct TLS)
DATABASE_URL=postgresql://<user>:<password>@<host>:5432/<db>?sslmode=require
```

---

## 7. S3-Compatible Object Storage (`src/clients/s3_client.py` & `src/database/s3_service.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_S3` | `true` | Enable/disable S3 client startup and `/ready` check |
| `S3_SERVICE_PROTOCOL` | `s3` | Boto3 service name |
| `S3_ENDPOINT_URL` | `http://127.0.0.1:9000` | Internal SDK endpoint (leave blank for native AWS S3) |
| `S3_PUBLIC_ENDPOINT_URL` | `None` | Optional split-horizon public endpoint used solely for signing browser/client presigned URLs |
| `S3_ADDRESSING_STYLE` | `auto` | `auto` (`path` for custom endpoints, `virtual` for AWS S3) \| `path` \| `virtual` |
| `S3_ACCESS_KEY` | `None` | S3 access key ID (leave blank for AWS IAM/IRSA/default credential chain) |
| `S3_SECRET_KEY` | `None` | S3 secret access key (leave blank for AWS IAM/IRSA/default credential chain) |
| `S3_BUCKET_NAME` | `project-storage` | Target bucket name |
| `S3_REGION` | `local` | Bucket region (`us-east-1`, `ap-southeast-1`, `auto` for R2, `local` for MinIO) |
| `S3_VERIFY_SSL` | `true` | TLS verification: `true`, `false`, or path to a custom CA PEM bundle |
| `S3_AUTO_CREATE_BUCKET` | `false` | Auto-create `S3_BUCKET_NAME` on `404`/`NoSuchBucket` during startup (useful in dev) |
| `EXPIRES_IN` | `3600` | Presigned upload/download URL TTL in seconds |

**Setup examples:**

```env
# Local MinIO (running API on host)
S3_ENDPOINT_URL=http://127.0.0.1:9000
S3_PUBLIC_ENDPOINT_URL=
S3_ADDRESSING_STYLE=auto
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET_NAME=project-storage
S3_REGION=local
S3_AUTO_CREATE_BUCKET=true

# Local MinIO (API inside Docker Compose — split-horizon for browser presigned URLs)
S3_ENDPOINT_URL=http://minio:9000
S3_PUBLIC_ENDPOINT_URL=http://localhost:9000
S3_ADDRESSING_STYLE=path
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET_NAME=project-storage
S3_REGION=local

# Supabase Storage (Cloud or Self-Hosted)
S3_ENDPOINT_URL=https://<project-ref>.supabase.co/storage/v1/s3
S3_ADDRESSING_STYLE=path
S3_ACCESS_KEY=<supabase-s3-access-key>
S3_SECRET_KEY=<supabase-s3-secret-key>
S3_BUCKET_NAME=project-storage
S3_REGION=ap-southeast-1

# Native AWS S3 with IAM Role / EKS IRSA (no static keys)
S3_ENDPOINT_URL=
S3_PUBLIC_ENDPOINT_URL=
S3_ADDRESSING_STYLE=auto
S3_ACCESS_KEY=
S3_SECRET_KEY=
S3_BUCKET_NAME=my-prod-rag-bucket
S3_REGION=us-east-1

# Self-Signed Internal MinIO / Ceph with Custom CA Bundle
S3_ENDPOINT_URL=https://s3.corp.internal:9000
S3_VERIFY_SSL=/etc/ssl/certs/corp-ca.pem
```

---

## 8. DuckDB Tabular Analytics (`src/clients/duckdb_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_DUCKDB` | `true` | Enable/disable DuckDB startup, `/ready` check, and tabular persistence |
| `DUCKDB_BACKEND` | `local` | Storage backend: `local` \| `s3_parquet` \| `motherduck` |
| `DUCKDB_NAME` | `tabular_store.duckdb` | Local file path (or `:memory:`) in `local` mode, or database name / `md:<db>` in `motherduck` mode |
| `DUCKDB_MOTHERDUCK_TOKEN` | `None` | MotherDuck access token (used when `DUCKDB_BACKEND=motherduck`) |
| `DUCKDB_S3_PARQUET_PREFIX` | `rag/tabular` | S3 key prefix for exported Parquet tables when `DUCKDB_BACKEND=s3_parquet` |

**Setup examples:**

```env
# Single-node Local File (default)
DUCKDB_BACKEND=local
DUCKDB_NAME=/app/data/tabular_store.duckdb

# Multi-Replica Stateless API via S3 Parquet (reuses S3_* credentials & endpoint)
DUCKDB_BACKEND=s3_parquet
DUCKDB_S3_PARQUET_PREFIX=rag/tabular

# Managed MotherDuck
DUCKDB_BACKEND=motherduck
DUCKDB_NAME=md:hybrid_rag_prod
DUCKDB_MOTHERDUCK_TOKEN=your-motherduck-token
```

---

## 9. Redis Cache & Session Store (`src/clients/redis_client.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `ENABLE_REDIS` | `true` | Enable/disable Redis startup and `/ready` check (required when `ENABLE_AUTH_MIDDLEWARE=true`) |
| `REDIS_URL` | `None` | Primary Redis connection URL (`redis://` or `rediss://`) |
| `TEST_REDIS_URL` | `None` | Isolated Redis URL used automatically when `ENVIRONMENT=test` |
| `REDIS_KEY` | `None` | Optional Redis password (if not embedded in the URL) |
| `REDIS_SSL_CERT_REQS` | `None` | TLS verification for `rediss://`: `required` \| `optional` \| `none` |

**Setup examples:**

```env
# Local Docker Redis
REDIS_URL=redis://localhost:6379/0
TEST_REDIS_URL=redis://localhost:6379/1
REDIS_KEY=

# Managed Cloud Redis over TLS (Upstash / AWS ElastiCache / Redis Cloud)
REDIS_URL=rediss://default:<password>@<endpoint>.upstash.io:6379
REDIS_KEY=
REDIS_SSL_CERT_REQS=required
```

---

## 10. Application, Security, Runtime & Container Configuration

### Core Application, Docs & Capability Toggles (`src/core/settings.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `rem_ai` | FastAPI application title |
| `ENVIRONMENT` | `dev` (`dev` \| `prod` \| `test`) | Active runtime profile (controls test DB/Redis selection & prod docs lock-down) |
| `DEBUG` | `true` | FastAPI debug flag (set `false` in `prod`) |
| `LOG_LEVEL` | `INFO` | Loguru logging verbosity |
| `API_DOCS_URL` | `None` | Swagger UI path (defaults to `/docs` in `dev`/`test`; disabled in `prod` unless set) |
| `API_REDOC_URL` | `None` | ReDoc path (defaults to `/redoc` in `dev`/`test`; disabled in `prod` unless set) |
| `OPENAPI_URL` | `None` | OpenAPI schema path (defaults to `/openapi.json` in `dev`/`test`; disabled in `prod` unless set) |
| `ENABLE_QDRANT` | `true` | Toggle Qdrant initialization |
| `ENABLE_S3` | `true` | Toggle S3 initialization |
| `ENABLE_DUCKDB` | `true` | Toggle DuckDB initialization & tabular persistence |
| `ENABLE_REDIS` | `true` | Toggle Redis initialization |
| `ENABLE_AUTH_MIDDLEWARE` | `true` | Toggle `JWTValidator` middleware registration/enforcement |

### System Security & Initial Seed (`src/core/settings.py`)

| Env Variable | Default | Purpose |
| --- | --- | --- |
| `SECRET_HEADER_NAME` | `None` | Optional shared-secret header name |
| `SECRET_HEADER_VALUE` | `None` | Optional shared-secret header value |
| `ACCESS_JWT_SECRET_KEY` | `None` | Signing secret for access JWTs |
| `REFRESH_JWT_SECRET_KEY` | `None` | Signing secret for refresh JWTs |
| `ACCESS_JWT_EXPIRY_SEC` | `None` | Access JWT lifetime in seconds (e.g. `900`) |
| `REFRESH_JWT_EXPIRY_SEC` | `None` | Refresh JWT lifetime in seconds (e.g. `604800`) |
| `JWT_ALGORITHM` | `None` | JWT signing algorithm (e.g. `HS256`) |
| `COOKIE_SECURE` | `false` | Set `true` behind HTTPS in `prod` |
| `COOKIE_SAMESITE` | `lax` (`lax` \| `strict` \| `none`) | Cookie `SameSite` attribute |
| `SEED_SUPERADMIN_USERNAME` | `superadmin1` | Initial superadmin username for `alembic/seeds/run_seeds.py` |
| `SEED_SUPERADMIN_EMAIL` | `admin@system.local` | Initial superadmin email |
| `SEED_SUPERADMIN_PASSWORD` | `Admin@123456` | Initial superadmin password (override in non-local environments) |

### Container Runtime & Build Flags (`Dockerfile` & `entrypoint.sh`)

| Variable / Build Arg | Default | Purpose |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Uvicorn bind address |
| `PORT` | `8000` | Uvicorn listen port (also used by container `HEALTHCHECK`) |
| `WORKERS` | `1` | Uvicorn worker count (keep `1` when using `DUCKDB_BACKEND=local`) |
| `RUN_MIGRATIONS_ON_START` | `true` | Run `alembic upgrade head` in `entrypoint.sh` (`false` on secondary replicas or dedicated migration jobs) |
| `PRELOAD_MODELS` *(Docker build `ARG`)* | `false` | When `true`, pre-bakes `tiktoken` (`cl100k_base`) and FastEmbed (`Qdrant/bm25`) into `/app/.cache/*` for air-gapped images |

---

## 11. End-to-End Deployment Presets & Docker Compose Profiles

`docker-compose.yml` respects `.env` overrides (`${VAR:-default}`) and groups local dependencies behind optional Compose profiles (`required: false` on `api.depends_on`):

| Command | What Starts | Best For |
| --- | --- | --- |
| `docker compose --profile local-infra up -d` | `api` + Postgres + Redis + Qdrant + MinIO + `minio-init` | Local development with cloud or host LLM/Ollama |
| `docker compose --profile local-infra --profile local-models up -d` | Full local infra + containerized `ollama` | 100% local offline-friendly stack |
| `docker compose --profile seed run --rm seed` | Runs `alembic/seeds/run_seeds.py --type system` | Bootstrapping initial RBAC / superadmin account |
| `docker compose up -d api` | `api` container only (uses cloud URLs from `.env`) | Cloud-backed or staging/production-like testing |
| `docker build --build-arg PRELOAD_MODELS=true -t rem_ai:airgap .` | Self-contained runtime image with pre-baked caches | Air-gapped or strict egress environments |

### Preset A: Mixed Setup (Local Ollama + Local MinIO + Cloud Supabase & Qdrant)

```env
ENVIRONMENT=dev
DATABASE_URL=postgresql://postgres.<ref>:<pass>@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres?sslmode=require&pgbouncer=true
DB_DISABLE_PREPARED_STATEMENTS=true

QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.cloud.qdrant.io:6333
QDRANT_API_KEY=your-qdrant-cloud-key

S3_ENDPOINT_URL=http://minio:9000
S3_PUBLIC_ENDPOINT_URL=http://localhost:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET_NAME=project-storage
S3_REGION=local

LLM_PROVIDER_URL=http://host.docker.internal:11434/v1
LLM_API_KEY=
MAIN_LLM_MODEL_NAME=qwen2.5vl:7b
LLM_IMAGE_DELIVERY=base64

EMBEDDING_MODEL_PROVIDER_URL=http://host.docker.internal:11434/v1
EMBEDDING_MODEL_API_KEY=
EMBEDDING_MODEL_NAME=nomic-embed-text
EMBEDDING_DIMENSIONS=768
EMBEDDING_SEND_DIMENSIONS=false

RERANKER_ENABLED=false
```

### Preset B: Production Multi-Replica Cloud Stack

```env
ENVIRONMENT=prod
DEBUG=false
RUN_MIGRATIONS_ON_START=false       # Run Alembic once in a release/init job
WORKERS=2
COOKIE_SECURE=true

# Docs stay disabled in prod when left blank
API_DOCS_URL=
API_REDOC_URL=
OPENAPI_URL=

DATABASE_URL=postgresql://<user>:<pass>@<rds-or-supabase-pooler>:6543/<db>?sslmode=require
REDIS_URL=rediss://default:<pass>@<redis-host>:6379
REDIS_SSL_CERT_REQS=required
QDRANT_CLUSTER_ENDPOINT=https://<cluster-id>.cloud.qdrant.io:6333
QDRANT_API_KEY=<qdrant-key>
QDRANT_PREFER_GRPC=true

# Native AWS S3 via IAM/IRSA + Stateless DuckDB over S3 Parquet
S3_ENDPOINT_URL=
S3_ACCESS_KEY=
S3_SECRET_KEY=
S3_BUCKET_NAME=prod-rag-storage
S3_REGION=us-east-1
DUCKDB_BACKEND=s3_parquet
DUCKDB_S3_PARQUET_PREFIX=rag/tabular
```

### Readiness Verification

After starting the service, verify liveness and live backend readiness:
- **Liveness:** `GET /health` → `200 OK` (`{"status": "healthy", ...}`)
- **Readiness:** `GET /ready` → `200 OK` (`{"status": "ready", "checks": {"postgres": ..., "redis": ..., "qdrant": ..., "s3": ..., "duckdb": ...}}`) or `503 Service Unavailable` if any enabled backend fails connectivity (disabled backends report `{"status": "disabled"}`).
