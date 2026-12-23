# Hardware Acceleration & Local Compute Tuning

**Status:** `Future Improvement` (Not Implemented)  
**Target Architecture Alignment:** 3-Tier Configuration System (`Tier -1` / `Tier 0` / `Tier 1`)

---

## 1. Problem Statement

On CPU-only machines (no GPU / VRAM), Docling-based PDF chunking currently takes ~1 minute per PDF. This is primarily driven by Docling running with unoptimized defaults inside `src/modules/rag/chunkings/pdf_chunker.py`:

- `AcceleratorOptions.num_threads` defaults to `4` (underutilizes higher core-count CPUs).
- `TableStructureOptions.mode` defaults to `TableFormerMode.ACCURATE` (heavy CPU cost vs. `TableFormerMode.FAST`).
- `images_scale` defaults to `2.0` (4× the pixel area of `1.0` for rasterization/OCR).
- `do_ocr` runs whenever `DOCLING_OCR_ENABLED=True` and a page contains images or sparse text, even on digital PDFs. *(Note: `FactoryChunker.pdf_triage()` already bypasses Docling for single-column, text-only PDFs.)*
- Threaded pipeline batch sizes (`ocr_batch_size`, `layout_batch_size`, `table_batch_size`) are fixed at `4`.

In addition, other local compute-bound components either hardcode default device/thread behavior or expose separate, uncoordinated settings.

### CPU-Only vs. GPU Reality Check
- **CPU-only hosts (no VRAM):** Enabling GPU flags (`cuda`/`mps`) has no effect. The meaningful speedups (typically ~3×–6× faster PDF ingestion) come from raising CPU thread count, switching TableFormer to `FAST`, lowering `pdf_image_scale` (e.g., `1.0`–`1.5`), disabling OCR for digital-only workloads, and tuning pipeline batch sizes.
- **GPU hosts (CUDA / MPS / XPU):** Wiring `AcceleratorOptions(device=...)` and `cuda_use_flash_attention2` unlocks ~5×–15× faster Docling layout, table, and OCR inference.

---

## 2. Scope Across Services

### In-Scope Local Compute Paths

| # | Component | Target File | Current Gap | Available Knobs | Impact |
| --- | --- | --- | --- | --- | --- |
| 1 | **PDF Chunking (Docling)** | `src/modules/rag/chunkings/pdf_chunker.py` | Instantiates `PdfPipelineOptions` without `AcceleratorOptions`, `TableStructureOptions`, or batch-size tuning | `AcceleratorOptions(device, num_threads, cuda_use_flash_attention2)`, `TableStructureOptions(mode=FAST\|ACCURATE)`, `images_scale` *(already in Tier 1)*, `do_ocr`, `ocr_batch_size`, `layout_batch_size`, `table_batch_size` | **Highest** (primary bottleneck) |
| 2 | **Local Cross-Encoder Reranker** | `src/clients/reranker_client.py` | `CrossEncoder(model_name)` omits `device=` | `device` (applies only when `RERANKER_BACKEND=local_cross_encoder`) | Medium *(when local)* |
| 3 | **Local Semantic Chunker** | `src/modules/rag/chunkings/semantic_embedding.py` | Exposes standalone `SEMANTIC_CHUNKING_DEVICE` (default `cpu`) | Inherit unified compute device default when `SEMANTIC_CHUNKING_BACKEND=huggingface` and not explicitly overridden | Medium *(when local)* |
| 4 | **DuckDB Analytical Engine** | `src/clients/duckdb_client.py` | Opens connection with default threads & memory limit | `SET threads TO N`, `SET memory_limit = '...'` during `init_duckdb_client()` (CPU/RAM only) | Low–Medium *(tabular SQL analytics)* |
| 5 | **FastEmbed BM25 Sparse Encoder** | `src/modules/rag/embeddings/document_vector_store.py` | `SparseTextEmbedding` does not pass `threads=` | `threads` kwarg (CPU lexical hashing; never GPU-bound) | Low |

### Out of Scope (Network / Remote-Bound)
The following services are bounded by remote hardware or network latency rather than this server's local CPU/GPU:
- Unified Multimodal LLM / VLM inference (`LLM_PROVIDER_URL`) — *note: VLM image captioning parallelism is already tunable via Tier 1 `rag.chunking.image_caption_max_concurrency`.*
- Remote dense embeddings (`openai_compatible`)
- Remote rerankers (`litellm_rerank`, `tei_http`)
- PostgreSQL, Qdrant, Redis, and S3 object storage

---

## 3. Proposed 3-Tier Configuration Mapping

When implemented, hardware and speed knobs should follow the established separation of concerns:

### Tier 0 — Orchestrator-Owned `.env` (Hardware & Container Binding)
Requires container-level resource allocation (e.g., Docker `--gpus all`, CPU core quotas, memory limits) and rolling redeploys managed by the external Orchestrator:
- `COMPUTE_DEVICE`: `auto | cpu | cuda | mps | xpu` (or `cuda:N`)
- `COMPUTE_NUM_THREADS`: `int | None` (recommended: physical CPU core count; feeds Docling `AcceleratorOptions.num_threads` and FastEmbed `threads`)
- `DOCLING_CUDA_FLASH_ATTENTION2`: `bool` (default `False`; Ampere+ NVIDIA GPUs with `flash-attn`)
- `DUCKDB_THREADS`: `int | None`
- `DUCKDB_MEMORY_LIMIT`: `str | None` (e.g., `"2GB"`)

### Tier 1 — Runtime Hot-Reloadable (`rag.chunking` Section)
Speed-vs.-accuracy trade-offs that operators can tune live via the Admin Config API without restarting containers (`IngestionPipelineService` already rebuilds `FactoryChunker` automatically when `rag.chunking` changes):
- `pdf_table_mode`: `"accurate"` *(Tier -1 tested baseline)* | `"fast"` (`TableFormerMode.FAST`)
- `pdf_ocr_enabled`: `bool` *(runtime toggle for digital-only vs. scanned PDF workloads)*
- `pdf_image_scale`: `float` *(already implemented in `rag.chunking`; default `2.0`, lowering to `1.0`–`1.5` significantly speeds up CPU parsing)*
- `docling_ocr_batch_size`, `docling_layout_batch_size`, `docling_table_batch_size`: `int` (default `4`)

### Tier -1 — Preserved Tested Defaults
Keep current production behavior as the default baseline (`accurate` table mode, `images_scale=2.0`, `num_threads=4` / `auto`, `flash_attention2=False`) so existing deployments do not change silently unless opted in.

---

## 4. Optional Future Expansion: Remote GPU Offload (`docling-serve`)

If GPU-speed PDF parsing is desired without attaching a GPU to the main API server container, introduce a pluggable PDF parser backend (mirroring how LLM, embeddings, and reranking are offloaded):
- `DOCLING_BACKEND`: `local` *(default)* | `remote_http`
- `DOCLING_SERVE_URL`: Endpoint of a dedicated `docling-serve` container running on a GPU host
- `DOCLING_SERVE_API_KEY`: Optional auth secret (`OptionalSecretStr`)

This keeps the main API server lightweight and CPU-only while allowing heavy PDF conversion to scale independently on GPU workers.

---

## 5. Verification Ideas (When Prioritized)

- Benchmark representative PDFs (text-only, table-heavy, scanned/image-heavy) on CPU-only vs. GPU hosts comparing:
  - Baseline (`ACCURATE`, `images_scale=2.0`, `num_threads=4`, `do_ocr=True`)
  - CPU-tuned (`FAST`, `images_scale=1.0`, `num_threads=<physical_cores>`, `do_ocr=False` for digital PDFs)
  - GPU-accelerated (`device=cuda`)
- Unit tests verifying `PDFChunker` passes `AcceleratorOptions`, `TableStructureOptions`, and batch sizes to `PdfPipelineOptions`, and that `IngestionPipelineService` rebuilds `FactoryChunker` when Tier 1 `rag.chunking` speed knobs change.
- Verify manifest export (`uv run python -m core.runtime_config --format json`) classifies hardware bindings under Tier 0 and speed/quality knobs under Tier 1.
