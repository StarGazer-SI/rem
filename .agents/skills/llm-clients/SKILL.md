---
name: llm-vlm-and-reranker-clients
description: >-
  Provider-agnostic OpenAI/VLM/Embedder client factories, VLM image delivery modes, LiteLLM reranker error translation, Two-Anchor score calibration, and dynamic Top-K pruning in Rem.
---

# LLM, VLM, Embedder & Reranker Client Standards

---

## 1. Centralized AI Client Factories (No Ad-Hoc `AsyncOpenAI`)

Never instantiate `AsyncOpenAI(...)` directly inside services, chunkers, or routers. Use the shared factories in `src/clients/`:
- **LLM & VLM (`src/clients/openai_client.py`):** `init_model_clients()`, `close_model_connection()`, `get_llm_client()`, `get_vlm_client()`, `create_llm_client()`, `create_vlm_client()`.
  - Supports separate `VLM_PROVIDER_URL` / `VLM_API_KEY` / `VLM_AUTH_REQUIRED` (falling back to LLM config when identical).
- **Embeddings (`src/clients/embedder_client.py`):** `init_embedder_client()`, `close_embedder_connection()`, `get_embedder_client()`, `create_embedder_client()`.
- **Auth Resolution:** `resolve_openai_api_key(...)` fails fast on known cloud hosts without keys and uses `LOCAL_NO_AUTH_API_KEY` for unauthenticated local/VPC endpoints (Ollama, vLLM, llama.cpp).

---

## 2. VLM Image Delivery (`VLM_IMAGE_DELIVERY`)

- Never hardcode `RUNNING_LOCALLY` flags. Use `settings.VLM_IMAGE_DELIVERY` (`"auto" | "base64" | "presigned_url"`) via `should_inline_vlm_image()` in `src/modules/mcp_server/image_vision/repository.py`.
- In `"auto"` mode, private/loopback/Docker hostnames automatically inline base64 bytes so cloud VLMs never try to fetch unreachable local S3 URLs.

---

## 3. Provider-Agnostic Reranking (`src/clients/reranker_client.py`)

- Call `litellm.arerank(..., return_documents=False, timeout=30.0)` and omit `api_key` when unset.
- **SDK Boundary Rule:** Translate provider/SDK transient errors (timeouts, network errors, HTTP `408`/`429`/`5xx`) into `RerankerTransientError` inside `src/clients/reranker_client.py` — never import provider SDK exceptions (e.g., `CohereError`) inside `DocumentReranker`.

---

## 4. Two-Anchor Score Normalization & Dynamic Pruning

- Different rerankers emit incompatible score scales (`0.00NN`, `0.0NN`, `0–1`, raw logits). Measure `(neg_anchor, pos_anchor)` via `calibrate_reranker()` (gated by `is_reranker_active() and RERANKER_CALIBRATE_ON_STARTUP`, cached per model) and project raw scores onto `[0.0, 1.0]` with `normalize_score()`.
- Prune descending candidates using `RERANKER_MIN_SCORE` (`0.30`), `RERANKER_RELATIVE_RATIO` (`0.50`), `max_k`, and `token_budget` (preserving `#1` if it passes score).
- On RRF fallback after reranker failure, pass `apply_score_threshold=False` so small RRF scores (`~0.015–0.032`) are not wiped out.
