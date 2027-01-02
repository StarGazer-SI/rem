#!/bin/sh
set -e

RUN_MIGRATIONS_ON_START="${RUN_MIGRATIONS_ON_START:-true}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"

# Ensure persistent runtime cache subdirectories exist and seed any baked models without overwriting cached downloads
# Use -a (archive/no-dereference) so Hugging Face Hub snapshot->blob symlinks are preserved instead of duplicated
mkdir -p /app/.cache/huggingface /app/.cache/fastembed /app/.cache/tiktoken /app/.cache/docling /app/.cache/xdg /app/.cache/torch
if [ -d /app/preloaded_models ]; then
    for sub in docling fastembed huggingface tiktoken; do
        if [ -d "/app/preloaded_models/$sub" ] && [ -n "$(ls -A "/app/preloaded_models/$sub" 2>/dev/null)" ]; then
            cp -an "/app/preloaded_models/$sub/." "/app/.cache/$sub/" 2>/dev/null || true
        fi
    done
fi

if [ "$RUN_MIGRATIONS_ON_START" = "true" ] || [ "$RUN_MIGRATIONS_ON_START" = "1" ]; then
    echo "Running Alembic database migrations..."
    alembic upgrade head
else
    echo "Skipping Alembic migrations (RUN_MIGRATIONS_ON_START=$RUN_MIGRATIONS_ON_START)."
fi

echo "Starting FastAPI server with Uvicorn on ${HOST}:${PORT} (workers=${WORKERS})..."
exec uvicorn main:app --host "$HOST" --port "$PORT" --workers "$WORKERS"
