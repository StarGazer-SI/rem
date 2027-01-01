---
name: qdrant-llamaindex-hybrid-rag
description: >-
  Qdrant async client lifecycle, per-user collection isolation, LlamaIndex QdrantVectorStore metadata rules, FastEmbed BM25 sparse vectors, and weighted RRF hybrid retrieval conventions in Rem.
---

# Qdrant, LlamaIndex & Hybrid Retrieval Standards

---

## 1. Qdrant Client Lifecycle (`src/clients/qdrant_client.py`)

- Gated by `settings.ENABLE_QDRANT` and managed in `src/main.py` lifespan: `init_qdrant_client()`, `close_qdrant_connection()`, `qdrant_client() -> AsyncQdrantClient | None`.
- Environment-agnostic modes:
  - **Remote Cloud / Docker:** `QDRANT_CLUSTER_ENDPOINT` + optional `QDRANT_API_KEY` (`None` omits auth header) + optional `QDRANT_PREFER_GRPC=True`.
  - **Embedded Local / Tests:** `QDRANT_CLUSTER_ENDPOINT=None` with `QDRANT_LOCAL_PATH` (disk path or `":memory:"`).

---

## 2. Per-User Collection Isolation & Named Vectors

- Never use a single global prototype collection for user data — scope collections per owning `user_id` (`{prefix}_{user_id}`) and attach `user_id` metadata on every ingested payload.
- Hybrid collections use two named vectors:
  - **`dense`**: semantic vector matching `EMBEDDING_DIMENSIONS` (when configured).
  - **`bm25`**: sparse vector configured with `Modifier.IDF` (via FastEmbed `Qdrant/bm25`).

---

## 3. LlamaIndex Payload & Metadata Hygiene

- Strip noisy IDs, URLs, hashes, bounding boxes, and duplicate `embed_text` via `_EXCLUDED_EMBED_METADATA_KEYS` and `_EXCLUDED_LLM_METADATA_KEYS` while keeping structural `path` + text.
- **Payload Text Trap:** LlamaIndex `QdrantVectorStore` stores raw chunk text inside `json.loads(payload["_node_content"])["text"]`, not always under top-level `payload["content"]`. Always check `payload.get("content")` → `_node_content["text"]` → `embed_text`.

---

## 4. FastEmbed BM25 & Weighted RRF Retrieval

- Cache the `Qdrant/bm25` `SparseTextEmbedding` model as a lazy singleton (`FASTEMBED_CACHE_PATH` in Docker for offline cold starts).
- Use `model.embed(...)` for indexing documents and `model.query_embed(...)` for user queries.
- Execute hybrid search in a single Qdrant call with dual `Prefetch` (`using="dense"` and `using="bm25"`) merged via `RrfQuery(rrf=Rrf(k=60, weights=[1.3, 0.7]))` and `MatchAny` payload filters (`document_id`, `chunk_type`).
- **Stopword-Only Fallback:** If `query_embed` returns empty sparse indices, fall back cleanly to dense-only search instead of failing.
