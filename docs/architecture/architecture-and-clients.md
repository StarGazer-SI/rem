# Architecture & Client Design Decisions

*(For environment variables, provider swap recipes, and Docker Compose profiles, see [client-configuration.md](./client-configuration.md).)*

## 1. Core Architectural Principle: Model-, Infra-, Environment-, and Mixed-Setup Agnosticism

This system separates domain workflows—RAG ingestion, hybrid retrieval, multimodal/tabular hydration, FastMCP tool execution (`src/modules/rag/`, `src/modules/mcp_server/`), and enterprise auth/RBAC/audit (`src/modules/system/`)—from specific model vendors, cloud providers, and deployment topologies. Every external dependency sits behind a thin boundary in `src/clients/` and resolves runtime configuration exclusively from `src/core/settings.py`.

The architecture targets four concrete portability guarantees:

- **Model-agnostic:** Swap cloud APIs (OpenAI, OpenRouter, Cohere) and self-hosted runtimes (Ollama, vLLM, HuggingFace TEI, local CrossEncoder) independently across LLM, VLM, dense embeddings, semantic chunking, sparse BM25, and reranking without modifying pipeline logic.
- **Infra-agnostic:** Move cleanly between local Docker services (Postgres, Redis, Qdrant, MinIO, Ollama), embedded local stores (embedded Qdrant, local DuckDB), self-hosted platforms (Supabase self-hosted, Ceph/MinIO), and managed cloud services (AWS S3 with IAM/IRSA, Qdrant Cloud, Supabase Cloud, Neon, Upstash, MotherDuck).
- **Environment-agnostic:** Run the same container image across `dev`, `test`, and `prod` via configuration alone, including isolated test databases/caches, production OpenAPI lock-down, and air-gapped cache directories.
- **Mixed-setup compatible:** Combine local and cloud components simultaneously (for example, local Ollama + local MinIO paired with cloud Supabase PgBouncer and Qdrant Cloud) without cross-provider credential leakage or unreachable internal presigned URLs.

---

## 2. Decisions Behind the Implementation

Each subsystem below documents the concrete failure mode encountered in real-world mixed or cloud deployments and the design chosen to solve it.

### 2.1 Secret Normalization, Credential Safety & Runtime Binding
- **Problem:** In `pydantic-settings`, setting an empty env var in Docker/Compose (`QDRANT_API_KEY=`) produces `SecretStr("")`, which is truthy in Python (`bool(SecretStr("")) is True`). Legacy fallbacks like `"provide-access-key"` or `"no-api-key"` also broke AWS IAM/IRSA credential chains and triggered HTTP `401`/`403` errors against unauthenticated local servers. Furthermore, evaluating `settings.*` in function signatures or Pydantic field defaults froze values at import time, breaking test overrides.
- **Decision:**
  1. All optional strings, integers, and secrets use `BeforeValidator(_empty_str_to_none)` (`OptionalStr`, `OptionalInt`, `OptionalSecretStr`), and all secret reads go through `Settings.get_secret()`.
  2. Every client follows its underlying protocol's native auth semantics:
     - **S3:** Passes `None` for unset keys so `botocore` automatically falls through to EC2 IMDS, ECS task roles, EKS IRSA, or shared `~/.aws` profiles.
     - **Qdrant & Reranker:** Omits `api_key` / `Authorization` headers when unset so unauthenticated local/VPC servers accept requests cleanly.
     - **OpenAI-compatible clients (`resolve_openai_api_key`):** Because the OpenAI Python SDK rejects `api_key=None`, the resolver checks explicit `*_AUTH_REQUIRED` or auto-detects known cloud hosts (`openrouter.ai`, `api.openai.com`, `*.openai.azure.com`, etc.) to **fail fast** with a clear `ValueError`, while injecting `LOCAL_NO_AUTH_API_KEY = "local-no-auth"` for unauthenticated local/VPC endpoints (Ollama, vLLM, LM Studio).
  2. All RAG and MCP modules resolve `settings.*` at runtime (or via `default_factory`), removing import-time coupling and vendor-specific `:free` model defaults.

### 2.2 Centralized Unified Multimodal LLM / Embedder Lifecycle & Cross-Loop Safety
- **Problem:** Previously, `AsyncOpenAI` clients were instantiated at import time in `src/clients/`, while duplicate ad-hoc clients and a separate `VLM_*` stack split text and vision inference. Meanwhile, synchronous chunking steps run inside worker threads with `asyncio.run(...)`; reusing the FastAPI main-loop `AsyncOpenAI` singleton across a different event loop causes `httpx` loop-mismatch errors.
- **Decision:**
  1. **Unified Multimodal Lifespan + Lazy Access:** `init_model_clients()` and `init_embedder_client()` initialize shared clients during FastAPI lifespan (`get_llm_client()` / `get_embedder_client()`) and close them cleanly on shutdown. `MAIN_LLM_MODEL_NAME` is required to be vision-capable (verified via a 1×1 PNG `probe_model_vision_support()` check on admin updates and opt-in startup).
  2. **Per-Loop Factory Pattern:** Thread-bound sync callers (`BaseChunker` image transcription and `OpenAICompatibleEmbedding` semantic chunking) call `create_llm_client()` / `create_embedder_client()` inside their dedicated loop and close the client in a `finally` block.
  3. **Three-Tier Runtime Configuration (`Tier -1` / `Tier 0` / `Tier 1`):** Tested AI tuning defaults live in `src/core/runtime_config/` (`Tier -1`, excluded from Orchestrator Tier 0 `.env` manifests), infrastructure & index-bound embedding/sparse settings live in Orchestrator-managed `.env` (`Tier 0`), and hot-reloadable overrides live in Postgres (`system.config_entries`) cached in RAM and synced across workers via Redis Pub/Sub + 30s version polling (`Tier 1`).

### 2.3 Dynamic Embeddings, Pluggable Reranking & Offline-Safe RAG Processing
- **Problem:** Hardcoding `dimensions=4096` broke fixed-dimension models (e.g., Ollama `nomic-embed-text` at 768 dims) and servers that reject the `dimensions` request parameter. Eagerly instantiating Docling's 4 `PDFChunker` variants, `HuggingFaceEmbedding`, `tiktoken`, FastEmbed BM25, and reranker startup calibration caused slow boots, unwanted HuggingFace/OpenAI network traffic, and startup failures in air-gapped or rate-limited environments.
- **Decision:**
  1. **Embedding Dimension Decoupling:** `EMBEDDING_DIMENSIONS` defaults to `None` (no forced vector size) and `EMBEDDING_SEND_DIMENSIONS` defaults to `False`. `DocumentEmbedder` only sends `"dimensions"` when both are set, records `detected_dimensions` dynamically from responses, and validates vector length whenever `EMBEDDING_DIMENSIONS` is explicitly configured.
  2. **Pluggable Reranker & Opt-In Calibration:** `reranker_client()` dispatches across `litellm_rerank`, `tei_http` (HuggingFace TEI / vLLM JSON contract), `local_cross_encoder` (lazy `sentence-transformers` cached in `_cross_encoder_cache` and offloaded via `asyncio.to_thread`), and `none`. Provider/network errors normalize to `RerankerTransientError`, and `RERANKER_CALIBRATE_ON_STARTUP` defaults to `False` so replica boot never triggers unexpected billable API calls.
  2. **Lazy Heavy Processors & Air-Gapped Fallbacks:**
     - `FactoryChunker` exposes `docling_image_table`, `docling_image_only`, `docling_table_only`, `docling_layout_only`, `txt_chunker`, and `tabular_chunker` as lazy cached `@property` getters.
     - `src/modules/rag/chunkings/semantic_embedding.py` defaults to `OpenAICompatibleEmbedding` (reusing the configured embedding server) rather than pulling a local HuggingFace model.
     - `src/utils/tokenizer.py` caches `tiktoken` encodings per `(encoding_name, cache_dir)` and falls back to `FallbackTokenizer` (and `_FallbackDoclingTokenizer` inside `PDFChunker`) if `tiktoken` assets cannot be fetched offline.
     - `PDFChunker` wires `DOCLING_ARTIFACTS_PATH` and `DOCLING_OCR_ENABLED` directly into `PdfPipelineOptions`.
     - `DocumentVectorStore` and `DocumentRetriever` check `SPARSE_ENABLED` and `FASTEMBED_CACHE_PATH`, cleanly switching to dense-only indexing/retrieval when `SPARSE_ENABLED=False`.

### 2.4 Split-Horizon S3, Direct Ingestion Streaming & Automatic VLM Image Delivery
- **Problem:** Object storage breaks in three common mixed-infra scenarios:
  1. Hardcoded `addressing_style="path"` fails on AWS S3 buckets requiring virtual-hosted style, whereas virtual-hosted style fails on IP/hostname MinIO endpoints.
  2. Inside Docker Compose or Kubernetes, the API reaches MinIO via an internal hostname (`http://minio:9000`), which browsers and external clients cannot resolve if embedded in presigned URLs.
  2. Downloading documents back through a presigned HTTP URL during ingestion unnecessarily routes bytes over external/NAT paths, and boolean flags like `RUNNING_LOCALLY` cannot represent mixed topologies (e.g., private LAN MinIO + cloud VLM vs. cloud S3 + local Ollama VLM).
- **Decision:**
  1. **Adaptive Addressing & Guarded Access:** `resolve_s3_addressing_style()` maps `"auto"` → `"path"` for custom endpoints and `"virtual"` for native AWS S3 (`endpoint_url is None`), with explicit `"path"`/`"virtual"` overrides. `S3_VERIFY_SSL` accepts booleans or custom CA bundle paths, `S3_AUTO_CREATE_BUCKET` performs region-aware idempotent bucket bootstrapping on 404, and `require_s3_client()` / `require_s3_presigner_client()` fail cleanly with `RuntimeError` when S3 is uninitialized or disabled.
  2. **Split-Horizon Dual-Client Pattern:** `init_s3_client()` verifies bucket connectivity on the internal client (`S3_ENDPOINT_URL`) and, whenever `S3_PUBLIC_ENDPOINT_URL` differs, opens a second `s3_presigner_client` bound to the public endpoint. Because SigV4 presigning is purely local cryptographic signing, no outbound call is made from the container to the public endpoint.
  3. **Direct Worker Streaming:** `IngestionPipelineService` streams `doc.storage_key` directly via `S3StorageService.download_to_file()` (`StreamingBody.iter_chunks` + incremental SHA-256 hashing), bypassing presigned URL round-trips.
  4. **Topology-Aware Image Delivery:** `should_inline_image()` (`src/modules/mcp_server/resources/image_vision/repository.py`, using shared `is_private_or_local_url()` from `src/utils/network.py`) uses `LLM_IMAGE_DELIVERY` (`auto` | `base64` | `presigned_url`) to inline base64 whenever S3 is private/local or the LLM provider requires data URIs.

### 3.5 Per-User Qdrant Isolation & Flexible Deployment Modes
- **Problem:** A single shared Qdrant collection initialized at startup mixes tenant vectors behind payload filters alone, and requiring a remote Qdrant server adds friction in lightweight local dev or CI runs.
- **Decision:**
  1. **Physical Per-User Tenant Isolation:** `Settings.user_collection_name(user_id)` deterministically derives `{QDRANT_COLLECTION_PREFIX}_user_{normalized_uuid}` (validated as a UUID). Collections are provisioned on demand per user rather than as one global collection at boot, ensuring vectors from one user physically cannot be queried by another (and establishing a clean base for future chat-scoped and shared group-chat models).
  2. **Remote HTTP, gRPC, or Embedded Modes:** `init_qdrant_client()` supports remote URLs (with optional `QDRANT_PREFER_GRPC=True` for high-throughput gRPC) and falls back to embedded `AsyncQdrantClient(path=QDRANT_LOCAL_PATH)` (supporting on-disk folders or `":memory:"`) when `QDRANT_CLUSTER_ENDPOINT` is unset.

### 3.6 PostgreSQL Async/Sync Driver Impedance & Connection Poolers
- **Problem:** Managed Postgres providers (Supabase, Neon, RDS, Cloud SQL) supply connection strings with `?sslmode=require`, `?pgbouncer=true`, or `?schema=public`. Naive substring stripping loses unrelated parameters; `asyncpg` rejects `sslmode` and `pgbouncer` query keys outright and raises prepared-statement collisions against PgBouncer transaction poolers (port `6543`); meanwhile, Alembic runs synchronously via `psycopg`, which *needs* `sslmode` preserved in the URL.
- **Decision:** `src/core/settings.py` provides two dedicated `urllib.parse` helpers:
  - `parse_async_database_config()` normalizes `postgres://`, `postgresql://`, and `postgresql+psycopg://` → `postgresql+asyncpg://`, strips `schema`/`pgbouncer`/`sslmode` while keeping other params intact, translates `sslmode` into `connect_args["ssl"]`, and sets `connect_args["statement_cache_size"] = 0` whenever `DB_DISABLE_PREPARED_STATEMENTS=True`, `?pgbouncer=true` is present, or `parsed.port == 6543`.
  - `parse_sync_database_url()` (consumed by `alembic/env.py`) normalizes to `postgresql+psycopg://` and strips only `schema` and `pgbouncer`, preserving `sslmode` for TLS migrations.

### 3.7 DuckDB Write Coordination, Remote Backends & Portable Asset Keys
- **Problem:** DuckDB permits only a single read-write process lock per `.duckdb` file; opening an ad-hoc `duckdb.connect(db_path)` during tabular ingestion conflicted with the lifespan singleton. Furthermore, storing host-local file paths in chunk `asset_key` (`C:\...\tabular_store.duckdb#tbl`) broke portability across containers and horizontal replicas.
- **Decision:**
  1. **Serialized Cursor Reuse:** `duckdb_write_cursor()` in `src/clients/duckdb_client.py` acquires a module-level `threading.RLock()` and yields `_duckdb_conn.cursor()` whenever writing to the active singleton target, eliminating file-lock collisions while keeping isolated temporary connections available for explicit standalone paths/tests.
  2. **Three Deployment Backends:** `DUCKDB_BACKEND` supports `local` (single-node `.duckdb` file), `s3_parquet` (stateless `:memory:` DuckDB coordinator with best-effort `httpfs` S3 config; `TabularChunker` exports Parquet bytes and uploads them to S3 under `DUCKDB_S3_PARQUET_PREFIX`), and `motherduck` (`md:<db>` with `DUCKDB_MOTHERDUCK_TOKEN`).
  3. **Logical Asset Keys:** `TabularChunker` emits host-independent keys—`duckdb://default#<sql_table>` or `s3://<bucket>/<prefix>/<sql_table>.parquet#<sql_table>`—and `AssetHydrator._extract_duckdb_table_name()` resolves both formats deterministically.

### 3.8 Capability Toggles, Runtime Probes, Packaging & Containerization
- **Problem:** Hard-requiring all 5 infrastructure backends on startup prevented running auth-only or RAG-only subsets; `/health` only checked process liveness without verifying backend readiness; production deployments exposed `/docs` and `/openapi.json` by default; `QueryRouter` miscomputed the repo root (`parents[3]` instead of `parents[4]`); `Dockerfile` omitted `public/` and writable model caches; and running `alembic upgrade head` unconditionally on every container caused migration races across multi-replica deployments.
- **Decision:**
  1. **Modular Startup & Auth Gating:** `ENABLE_QDRANT`, `ENABLE_S3`, `ENABLE_DUCKDB`, `ENABLE_REDIS`, and `ENABLE_AUTH_MIDDLEWARE` gate lifespan initialization, `FactoryChunker.tabular_chunker` persistence, and `JWTValidator` registration/dispatch.
  2. **Liveness vs. Readiness & Prod Docs Lock-Down:** `GET /health` remains a zero-I/O liveness probe, while `GET /ready` concurrently probes Postgres, Redis, Qdrant, S3, and DuckDB (`200 ready` vs. `503 not_ready`, reporting `"disabled"` for turned-off backends). `resolve_docs_urls()` disables Swagger/ReDoc/OpenAPI (`None`) in `ENVIRONMENT=prod` unless explicitly overridden, and `JWTValidator` whitelists `/ready` while filtering `None` doc paths.
  3. **Container, Packaging & Path Portability:** `QueryRouter` resolves `_PROJECT_ROOT = Path(__file__).resolve().parents[4]` with an explicit `GREETINGS_FILE_PATH` override; `Dockerfile` copies `public/`, pre-creates writable `/app/.cache/{huggingface,fastembed,tiktoken,docling}` dirs, provides an optional `ARG PRELOAD_MODELS=false` air-gapped hook, and defines a `/health` `HEALTHCHECK`; `entrypoint.sh` parameterizes `RUN_MIGRATIONS_ON_START`, `HOST`, `PORT`, and `WORKERS`; and `pyproject.toml` force-includes `src/main.py` in the built Hatch wheel while keeping `pytest-asyncio` strictly in `[dependency-groups].dev`.

---

## 3. Client Inventory & Lifecycle Patterns

Every client in `src/clients/` adopts the lifecycle pattern dictated by its underlying connection pool and event-loop semantics:

| Client | Source File | Role | SDK / Protocol | Lifecycle Pattern | Lifecycle & Rationale |
| --- | --- | --- | --- | --- | --- |
| **LLM & VLM** | `src/clients/openai_client.py` | Chat/routing LLM & VLM image analysis | `openai.AsyncOpenAI` | **Lifespan singleton(s) + lazy fallback + per-loop factory** | `init_model_clients()` creates shared `model_client` (and separate `vlm_client` only when VLM config differs); `create_vlm_client()` serves thread-bound loops; closed in `lifespan`. |
| **Dense Embedder** | `src/clients/embedder_client.py` | Dense chunk & query embeddings | `openai.AsyncOpenAI` | **Lifespan singleton + lazy fallback + per-loop factory** | `init_embedder_client()` isolates embedding provider/quotas from LLM; `create_embedder_client()` serves sync/thread semantic chunkers; closed in `lifespan`. |
| **Reranker** | `src/clients/reranker_client.py` | Cross-encoder scoring of hybrid candidates | `litellm.arerank` / `httpx` (TEI) / `CrossEncoder` | **Stateless dispatcher + lazy model cache** | Dispatches per `RERANKER_BACKEND`; caches local `CrossEncoder` instances in `_cross_encoder_cache`; normalizes retryable errors to `RerankerTransientError`. |
| **Qdrant** | `src/clients/qdrant_client.py` | Per-user hybrid search, RRF, vector dedup | `qdrant_client.AsyncQdrantClient` | **Optional lifespan singleton** (`ENABLE_QDRANT`) | Connects via HTTP/gRPC or embedded `QDRANT_LOCAL_PATH`; idempotently closes previous client on re-init; closed in `lifespan`. |
| **PostgreSQL** | `src/clients/postgres_client.py` | Auth/RBAC, ingestion state, dedup, asset & tabular catalogs | `SQLAlchemy` async + `asyncpg` | **Lifespan singleton pool** | Verified with `SELECT 1` at startup (`pool_size=5`, `max_overflow=10`, `pool_pre_ping=True`, `pool_recycle=3600`, plus SSL/PgBouncer `connect_args`); per-request sessions via `src/database/db_session.py`. |
| **S3 Storage** | `src/clients/s3_client.py` | Presigned URLs, direct streaming, image & Parquet storage | `aioboto3` (SigV4, `auto`/`path`/`virtual`) | **Optional dual lifespan singleton** (`ENABLE_S3`) | Enters `aioboto3` async context once, checks/auto-creates bucket, optionally opens a dedicated split-horizon presigner client, and closes both cleanly in `lifespan`. |
| **Redis** | `src/clients/redis_client.py` | Zero-DB JWT session state & caching | `redis.asyncio` (`ConnectionPool`) | **Optional lifespan singleton** (`ENABLE_REDIS`) | Uses `active_redis_url` (`TEST_REDIS_URL` in `test`), `max_connections=20`, TLS `REDIS_SSL_CERT_REQS` for `rediss://`, verified via `PING`; exposed via `src/database/cache_session.py`. |
| **DuckDB** | `src/clients/duckdb_client.py` | Analytical SQL queries & tabular persistence | `duckdb` (`local` / `s3_parquet` / `motherduck`) | **Optional lifespan singleton + `RLock` write cursor** (`ENABLE_DUCKDB`) | Verified with `SELECT 1` via `asyncio.to_thread`; `duckdb_write_cursor()` serializes writes through cursors off the active singleton to avoid file-lock conflicts. |

### In-Process Lazy Caches & Singletons (Outside `src/clients/`)

| Component | Source File | Pattern | Why |
| --- | --- | --- | --- |
| **BM25 Sparse Model Cache** | `src/modules/rag/embeddings/document_vector_store.py` | **Lazy module dict (`_sparse_model_cache`)** | Keyed by `(model_name, cache_dir)` so FastEmbed loads `Qdrant/bm25` once per process and shares it across `embed()` and `query_embed()`. |
| **Tokenizer Cache** | `src/utils/tokenizer.py` | **Lazy module dict (`_tokenizer_cache`)** | Keyed by `(encoding_name, cache_dir)` so `tiktoken` loads once on first use and degrades to `FallbackTokenizer` when offline. |
| **Factory Chunker** | `src/modules/rag/ingestion_pipeline/service.py` & `src/modules/rag/chunkings/factory_chunker.py` | **Lazy singleton with lazy `@property` sub-chunkers** | Instantiates `FactoryChunker` once per process and defers Docling PDF variants, semantic `TXTChunker`, and `TabularChunker` until a matching file type is ingested. |
| **Greetings Wordlist** | `src/modules/rag/router/query_router.py` | **Process-level `set[str]` (`GREETINGS_SET`)** | Loaded once from `GREETINGS_FILE_PATH` (or `public/greetings.txt`) for zero-latency greeting fast-path routing without LLM calls. |

---

## 4. Lifespan Startup & Shutdown Flow

`src/main.py` orchestrates deterministic startup and isolated cleanup (each closer runs inside its own `try/except` in `finally` so a failure in one client never leaks connections in the others):

```mermaid
flowchart TD
    Start["FastAPI Lifespan Startup"] --> PG["1. init_postgres_client() + SELECT 1"]
    PG --> RBAC["2. RBACRepository.sync_enums_to_db()"]
    RBAC --> Qdrant{"ENABLE_QDRANT?"}
    Qdrant -- "true" --> InitQ["3. init_qdrant_client()"]
    Qdrant -- "false" --> S3Check
    InitQ --> S3Check{"ENABLE_S3?"}
    S3Check -- "true" --> InitS3["4. init_s3_client() + head/create bucket + optional presigner"]
    S3Check -- "false" --> CalCheck
    InitS3 --> CalCheck{"is_reranker_active() and RERANKER_CALIBRATE_ON_STARTUP?"}
    CalCheck -- "true" --> Cal["5. calibrate_reranker()"]
    CalCheck -- "false" --> RedisCheck
    Cal --> RedisCheck{"ENABLE_REDIS?"}
    RedisCheck -- "true" --> InitR["6. init_redis_client() + PING"]
    RedisCheck -- "false" --> DuckCheck
    InitR --> DuckCheck{"ENABLE_DUCKDB?"}
    DuckCheck -- "true" --> InitD["7. init_duckdb_client() + SELECT 1"]
    DuckCheck -- "false" --> Models
    InitD --> Models["8. init_model_clients() & init_embedder_client()"]
    Models --> MCP["9. mcp_http_app.lifespan(app)"]
    MCP --> Ready["Serving HTTP + /mcp + /health + /ready"]
    Ready --> Shutdown["Shutdown (finally): isolated close of S3, Qdrant, Postgres, Embedder, OpenAI, Redis, DuckDB"]
```
