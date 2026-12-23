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

# 1. Install third-party dependencies first for layer caching
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# 2. Copy application source and install the project non-editably into .venv
COPY README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# =======================================================
# Stage 2: Runtime (minimal, non-root image)
# =======================================================
FROM python:3.13-slim AS runtime

ARG PRELOAD_MODELS=false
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
    && chown -R appuser:appgroup /app /workspace

# Copy built virtualenv, application source, static public assets, migrations, and entrypoint
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/src /app/src
COPY --chown=appuser:appgroup public/ ./public/
COPY --chown=appuser:appgroup alembic/ ./alembic/
COPY --chown=appuser:appgroup alembic.ini entrypoint.sh ./

# Normalize line endings and ensure entrypoint script is executable
RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh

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
    DOCLING_ARTIFACTS_PATH="/app/.cache/docling"

USER appuser

# Preload DuckDB httpfs extension so DUCKDB_BACKEND=s3_parquet works without runtime downloads
RUN if [ "$PRELOAD_DUCKDB_HTTPFS" = "true" ]; then \
        python -c "import duckdb; c = duckdb.connect(':memory:'); c.execute('INSTALL httpfs'); c.close()"; \
    fi

# Optional air-gapped build hook: bake tiktoken + FastEmbed BM25 + Docling artifacts into the image
RUN if [ "$PRELOAD_MODELS" = "true" ]; then \
        python -c "from pathlib import Path; import tiktoken; tiktoken.get_encoding('cl100k_base'); from fastembed.sparse.sparse_text_embedding import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25', cache_dir='/app/.cache/fastembed'); from docling.utils.model_downloader import download_models; download_models(output_dir=Path('/app/.cache/docling'))"; \
    fi

EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

ENTRYPOINT ["/app/entrypoint.sh"]
