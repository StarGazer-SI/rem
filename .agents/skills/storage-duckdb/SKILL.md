---
name: s3-storage-and-duckdb
description: >-
  Environment-agnostic aioboto3 S3 storage (addressing style, split-horizon presigning, streaming) and DuckDB multi-backend analytical engine (local, s3_parquet, motherduck, write locking) in Rem.
---

# S3 Object Storage & DuckDB Standards

---

## 1. Async S3 Client (`src/clients/s3_client.py` + `src/database/s3_service.py`)

- Gated by `settings.ENABLE_S3` and managed in `src/main.py` lifespan: `init_s3_client()`, `close_s3_connection()`, `require_s3_client()`, `require_s3_presigner_client()`.
- **Credentials & IAM:** Pass `settings.get_secret(settings.S3_ACCESS_KEY)` / `S3_SECRET_KEY`; when `None`, botocore automatically falls back to IAM/IRSA/default credentials (never use dummy fallback strings).
- **Addressing Style:** `resolve_s3_addressing_style()` uses `S3_ADDRESSING_STYLE` (`"auto"` → `"path"` for custom endpoints like MinIO/Supabase/LocalStack, `"virtual"` for native AWS S3). Respect `S3_VERIFY_SSL` and `S3_AUTO_CREATE_BUCKET`.
- **Split-Horizon Presigning:** Use `require_s3_presigner_client()` for client-facing presigned URLs (`S3_PUBLIC_ENDPOINT_URL`) and `require_s3_client()` for internal SDK uploads/downloads (`S3_ENDPOINT_URL`).
- **No Temp-Disk Leaks:** Prefer direct streaming and `S3StorageService.upload_bytes(object_key, data, content_type)` returning `s3://{bucket}/{object_key}`.

---

## 2. DuckDB Analytical Engine (`src/clients/duckdb_client.py`)

- Gated by `settings.ENABLE_DUCKDB` and managed in `src/main.py` lifespan: `init_duckdb_client()`, `close_duckdb_connection()`, `duckdb_client()`.
- **Backends (`settings.DUCKDB_BACKEND`):**
  - `local`: file-backed or `":memory:"` via `DUCKDB_NAME`.
  - `s3_parquet`: in-memory coordinator configured with `httpfs` S3 settings.
  - `motherduck`: remote `md:<db>` using `DUCKDB_MOTHERDUCK_TOKEN`.
- **Coordinated Writes:** Always acquire `with duckdb_write_cursor(...) as cur:` (serialized via `_duckdb_write_lock` `RLock`) so concurrent ingestions never collide on local file locks.
- **Async Safety & Naming:** Run blocking DuckDB connect/query/close calls via `asyncio.to_thread(...)`. Cap table names to `<=255` chars, persist logical `asset_key` (`duckdb://...#<table_name>`), and record schema/FK metadata in `ingestion.tabular_tables`.
