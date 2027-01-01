---
name: async-concurrency-and-resilience
description: >-
  Asyncio concurrency primitives (Semaphore, gather, to_thread, create_task) and tenacity @retry standards for non-blocking I/O, bounded fan-out, isolated background DB sessions, and transient error recovery in Rem.
---

# Async Concurrency & Resilience (`asyncio` + `tenacity`)

---

## 1. Bounded Fan-Out (`asyncio.Semaphore` + `asyncio.gather`)

- **Always bound external fan-out** (VLM image descriptions, S3 asset uploads/signing, embedding batches) with `asyncio.Semaphore(limit)` to prevent rate-limit storms and memory spikes.
- Use `asyncio.gather(*tasks, return_exceptions=True)` when partial failure is acceptable (e.g., `AssetHydrator` signing multiple S3 URLs) so one bad asset degrades gracefully without failing the whole batch.

```python
sem = asyncio.Semaphore(5)

async def bounded_call(item):
    async with sem:
        return await process_item(item)

results = await asyncio.gather(*(bounded_call(x) for x in items), return_exceptions=True)
```

---

## 2. CPU-Bound & Sync Offloading (`asyncio.to_thread`)

Offload synchronous or CPU-heavy work so FastAPI's event loop stays responsive:
- DuckDB queries/connect/close (`duckdb_client.py`), FastEmbed BM25 encoding, Docling/PDF parsing, Argon2id password hashing (`pwdlib`), and pandas/openpyxl work.
- Never call `time.sleep`, sync `requests`, or sync DB drivers directly inside `async def`.

---

## 3. Background Tasks (`asyncio.create_task`)

- **Session Isolation Rule:** Never pass a request-scoped `AsyncSession` into `asyncio.create_task(...)` or FastAPI `BackgroundTasks` — open a dedicated session from `postgres_session()` inside the background coroutine and wrap in `try/except` with logging.
- If a background worker runs in a separate event loop (e.g., worker thread), create and close a loop-local AI client (`create_vlm_client()` inside `try/finally: await client.close()`).

---

## 4. Transient Retries (`tenacity` `@retry`)

- Retry **only transient failures** (`APIConnectionError`, `APITimeoutError`, `RateLimitError`, `InternalServerError`, or `RerankerTransientError`). Never retry permanent `400`/`401`/`403`/`404` errors.
- Always set `reraise=True`, explicit `stop_after_attempt(3 | 4)`, and `wait_exponential(...)` / `wait_random_exponential(...)`.
- **Place fallback `try/except` OUTSIDE the `@retry`-decorated helper** — putting `try/except` inside swallows exceptions and disables retries.
- In unit tests, zero out retry delays via `monkeypatch.setattr(Cls._helper.retry, "wait", wait_none())`.
