# =======================================================
# Stage 1: Builder (installs production dependencies with uv)
# =======================================================
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

WORKDIR /app

# Compile bytecode, copy files instead of hardlinking, and use the container's Python 3.13
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=python3.13

# 1. Install ONLY third-party dependencies into .venv so src/ edits never invalidate the .venv layer.
#    Runtime stage sets PYTHONPATH="/app/src" and copies src/ directly at the end of the image.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# =======================================================
# Stage 2: Runtime (minimal, non-root image)
# =======================================================
FROM python:3.13-slim AS runtime

ARG PRELOAD_MODELS=false
ARG PRELOAD_CLASSIFIER_MODEL=true
ARG WORKSPACE_CLASSIFIER_MODEL_NAME="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
ARG PRELOAD_DUCKDB_HTTPFS=true

WORKDIR /app

# Install headless LibreOffice Calc for Excel formula recalculation during ingestion
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-calc-nogui \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user, data/cache directories, and a mount point for read-only workspaces
RUN groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && mkdir -p \
        /workspace \
        /app/data \
        /app/.cache/huggingface \
        /app/.cache/fastembed \
        /app/.cache/tiktoken \
        /app/.cache/docling \
        /app/.cache/xdg \
        /app/.cache/torch \
        /app/preloaded_models/fastembed \
        /app/preloaded_models/huggingface \
        /app/preloaded_models/tiktoken \
        /app/preloaded_models/docling \
    && chown -R appuser:appgroup /app /workspace

# Copy built virtualenv first (changes ONLY when pyproject.toml / uv.lock change)
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST="0.0.0.0" \
    PORT="8000" \
    WORKERS="1" \
    RUN_MIGRATIONS_ON_START="true" \
    HF_HOME="/app/.cache/huggingface" \
    FASTEMBED_CACHE_PATH="/app/.cache/fastembed" \
    TIKTOKEN_CACHE_DIR="/app/.cache/tiktoken" \
    XDG_CACHE_HOME="/app/.cache/xdg" \
    TORCH_HOME="/app/.cache/torch" \
    WORKSPACE_CLASSIFIER_MODEL_NAME="${WORKSPACE_CLASSIFIER_MODEL_NAME}"

USER appuser

# Preload DuckDB httpfs extension BEFORE copying app source so src/ edits keep this layer cached
RUN if [ "$PRELOAD_DUCKDB_HTTPFS" = "true" ]; then \
        python -c "import duckdb; c = duckdb.connect(':memory:'); c.execute('INSTALL httpfs'); c.close()"; \
    fi

# Bake the local Workspace zero-shot NLI classifier model (DeBERTa-v3) into /app/preloaded_models/huggingface
# so the container runs locally with zero runtime download latency (entrypoint.sh seeds it into /app/.cache/huggingface).
RUN if [ "$PRELOAD_CLASSIFIER_MODEL" = "true" ] || [ "$PRELOAD_MODELS" = "true" ]; then \
        HF_HOME="/app/preloaded_models/huggingface" \
        python -c "import os; from transformers import AutoModelForSequenceClassification, AutoTokenizer; m = os.environ['WORKSPACE_CLASSIFIER_MODEL_NAME']; AutoTokenizer.from_pretrained(m); AutoModelForSequenceClassification.from_pretrained(m)"; \
    fi

# Optional air-gapped build hook: bake tiktoken + FastEmbed BM25 + Docling artifacts into /app/preloaded_models
# so mounting a persistent volume on /app/.cache never shadows baked offline artifacts (entrypoint.sh seeds missing files).
RUN if [ "$PRELOAD_MODELS" = "true" ]; then \
        TIKTOKEN_CACHE_DIR="/app/preloaded_models/tiktoken" \
        python -c "from pathlib import Path; import tiktoken; tiktoken.get_encoding('cl100k_base'); from fastembed.sparse.sparse_text_embedding import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25', cache_dir='/app/preloaded_models/fastembed'); from docling.utils.model_downloader import download_models; download_models(output_dir=Path('/app/preloaded_models/docling'))"; \
    fi

# Copy frequently-changing application files LAST so edits only invalidate tiny layers
COPY --chown=appuser:appgroup public/ ./public/
COPY --chown=appuser:appgroup alembic/ ./alembic/
COPY --chown=appuser:appgroup alembic.ini entrypoint.sh ./
COPY --chown=appuser:appgroup src/ ./src/

# Normalize line endings and ensure entrypoint script is executable
USER root
RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh
USER appuser

EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

ENTRYPOINT ["/app/entrypoint.sh"]
