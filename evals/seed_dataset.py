"""Batch dataset seeder for ingesting a local folder of documents into the RAG pipeline.

Runs every supported file through the production ``IngestionPipelineService``
(S3 storage, PostgreSQL metadata + ``tabular_tables`` + ``chunk_assets``, DuckDB,
``FactoryChunker``, embeddings, deduplication, and per-user Qdrant indexing) with:

- Deterministic recursive discovery & MIME type resolution for all supported formats
  (``.pdf``, ``.md``, ``.txt``, ``.xlsx``, ``.csv``, ``.py``, ``.tsx``, etc.).
- Per-user isolated Qdrant collection naming via ``settings.user_collection_name(user_id)``
  (``{QDRANT_COLLECTION_PREFIX}_user_{user_id}``).
- Pre-upload SHA-256 deduplication against ``ingestion.ingested_documents`` so interrupted
  runs can be re-executed safely with zero duplicate S3 uploads or wasted VLM/embedding calls.
- Thread-safe automatic VLM failover: if the primary VLM hits daily quota exhaustion or
  persistent HTTP 429 ``RateLimitError``, transparently switches the failing image and all
  subsequent images to the eval model (``EVAL_JUDGE_BASE_URL``, ``EVAL_JUDGE_API_KEY``,
  ``EVAL_JUDGE_MODEL``).
- Per-file isolated PostgreSQL sessions and atomic JSON progress checkpoints saved under
  ``evals/results/seeder/``.

Usage:
    uv run python -m evals.seed_dataset --dry-run
    uv run python -m evals.seed_dataset --limit 3
    uv run python -m evals.seed_dataset
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Iterator, Sequence
from uuid import UUID, uuid4

# Ensure repository root and `src/` are importable whether executed via `-m` or directly.
_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from PIL import Image
from sqlalchemy import text

from clients.duckdb_client import close_duckdb_connection, init_duckdb_client
from clients.embedder_client import close_embedder_connection, init_embedder_client
from clients.openai_client import create_llm_client, resolve_openai_api_key
from clients.postgres_client import (
    close_postgres_connection,
    init_postgres_client,
    postgres_session,
)
from clients.qdrant_client import close_qdrant_connection, init_qdrant_client
from clients.s3_client import close_s3_connection, init_s3_client
from core.settings import settings
from database.s3_service import S3StorageService
from evals.framework.llm_judge import load_dotenv_file
from evals.framework.storage import (
    atomic_write_json,
    capture_git_metadata,
    generate_run_id,
    utc_now_iso,
)
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.factory_chunker import SUPPORTED_EXTENSIONS
from modules.rag.chunkings.schema import DocumentChunk
# Register all ORM models so SQLAlchemy string relationships (e.g. Document.owner -> User) resolve cleanly.
from modules.system.authentication import auth_model as _auth_model  # noqa: F401
from modules.system.rbac import rbac_model as _rbac_model  # noqa: F401
from modules.system.profile import user_profile_model as _profile_model  # noqa: F401
from modules.system.session import session_model as _session_model  # noqa: F401
from modules.system.audit_trail import audit_trail_model as _audit_model  # noqa: F401
from modules.personal_chat.chat import model as _chat_model  # noqa: F401
from modules.coworkspace import model as _workspace_docs_model  # noqa: F401
from modules.personal_chat.agent import model as _agent_model  # noqa: F401
from modules.mcp_server import model as _mcp_model  # noqa: F401
from modules.model_memory.personal_chat import model as _memory_model  # noqa: F401
from modules.rag.ingestion_pipeline.repository import IngestionRepository
from modules.rag.ingestion_pipeline.schema import (
    ALLOWED_MIME_TYPES,
    DocumentResponse,
)
from modules.rag.ingestion_pipeline.service import (
    MAX_FILE_SIZE_BYTES,
    IngestionPipelineService,
)


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_DATASET_DIR = Path(r"C:\Users\imper\Documents\projects\workspace\dataset")
DEFAULT_USER_ID = "01a25b31-b6ec-7739-9eb5-1fb9c882f66c"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evals" / "results" / "seeder"

EXT_TO_MIME: dict[str, str] = {
    "pdf": "application/pdf",
    "md": "text/markdown",
    "markdown": "text/markdown",
    "txt": "text/plain",
    "text": "text/plain",
    "log": "text/plain",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xlsm": "application/vnd.ms-excel.sheet.macroenabled.12",
    "csv": "text/csv",
    "tsv": "text/tab-separated-values",
    "py": "text/x-python",
    "js": "application/javascript",
    "mjs": "application/javascript",
    "cjs": "application/javascript",
    "jsx": "application/javascript",
    "ts": "application/typescript",
    "tsx": "application/typescript",
    "java": "text/x-java-source",
    "go": "text/x-go",
    "rs": "text/x-rust",
    "sql": "application/sql",
    "sh": "application/x-sh",
    "bash": "application/x-sh",
    "zsh": "application/x-sh",
    "json": "application/json",
    "yaml": "application/yaml",
    "yml": "application/yaml",
}

_DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "per day",
    "per_day",
    "daily",
    "rpd",
    "requestsperday",
    "generaterequestsperday",
    "daily limit",
    "quota exceeded",
    "resource_exhausted",
    "exceeded your current quota",
    "free_tier_requests",
)

_RETRYABLE_VLM_ERRORS = (
    RateLimitError,
    InternalServerError,
    APITimeoutError,
    APIConnectionError,
)


# ---------------------------------------------------------------------------
# File Discovery, Hashing & MIME Helpers
# ---------------------------------------------------------------------------


def compute_sha256(file_path: Path) -> str:
    """Stream-hash a local file with SHA-256 (matching ``FileLoader`` and ``S3StorageService``)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_mime_type(file_path: Path) -> str:
    """Resolve a validated MIME type accepted by ``IngestionPipelineService``."""
    ext = file_path.suffix.lower().lstrip(".")
    mime = EXT_TO_MIME.get(ext)
    if mime and mime in ALLOWED_MIME_TYPES:
        return mime
    return "text/plain"


def discover_dataset_files(
    dataset_dir: Path,
    *,
    extensions: set[str] | None = None,
) -> tuple[list[Path], list[dict[str, str]]]:
    """Recursively discover supported files in ``dataset_dir``, returning ``(valid, skipped)``."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    allowed_exts = (
        {ext.lower().lstrip(".") for ext in extensions}
        if extensions
        else set(SUPPORTED_EXTENSIONS)
    )

    valid: list[Path] = []
    skipped: list[dict[str, str]] = []

    for candidate in sorted(
        (p for p in dataset_dir.rglob("*") if p.is_file()),
        key=lambda p: str(p.relative_to(dataset_dir)).lower(),
    ):
        name = candidate.name
        if name.startswith(".") or name.startswith("~$") or "__pycache__" in candidate.parts:
            skipped.append({"path": str(candidate), "reason": "hidden_or_temp"})
            continue

        ext = candidate.suffix.lower().lstrip(".")
        if not ext or ext not in allowed_exts:
            skipped.append(
                {
                    "path": str(candidate),
                    "reason": f"unsupported_or_filtered_extension (.{ext or 'none'})",
                }
            )
            continue

        size_bytes = candidate.stat().st_size
        if size_bytes <= 0:
            skipped.append({"path": str(candidate), "reason": "empty_file"})
            continue
        if size_bytes > MAX_FILE_SIZE_BYTES:
            skipped.append(
                {
                    "path": str(candidate),
                    "reason": f"exceeds_max_size ({size_bytes} > {MAX_FILE_SIZE_BYTES})",
                }
            )
            continue

        valid.append(candidate)

    return valid, skipped


# ---------------------------------------------------------------------------
# Eval-Model Fallback Resolution & Resilient VLM Failover Dispatcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FallbackVLMConfig:
    """Resolved fallback VLM configuration backed by ``EVAL_JUDGE_*`` settings."""

    model_name: str
    base_url: str
    api_key: str


def resolve_fallback_vlm_config(
    *,
    model_override: str | None = None,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
) -> FallbackVLMConfig | None:
    """Resolve fallback VLM settings from CLI overrides, environment, or ``.env``."""
    dotenv_vals = load_dotenv_file(PROJECT_ROOT / ".env")

    def _pick(override: str | None, *env_keys: str) -> str | None:
        if override and override.strip():
            return override.strip()
        for key in env_keys:
            val = os.getenv(key) or dotenv_vals.get(key)
            if val and val.strip():
                return val.strip()
        return None

    model_name = _pick(model_override, "EVAL_JUDGE_MODEL")
    base_url = _pick(base_url_override, "EVAL_JUDGE_BASE_URL")
    raw_api_key = _pick(api_key_override, "EVAL_JUDGE_API_KEY")

    if not model_name or not base_url:
        return None

    api_key = resolve_openai_api_key(
        base_url=base_url,
        api_key=raw_api_key,
        auth_required=None,
        env_var_name="EVAL_JUDGE_API_KEY",
    )
    return FallbackVLMConfig(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
    )


def is_daily_rate_limit_error(exc: Exception) -> bool:
    """Return True when ``exc`` indicates daily quota / RPD exhaustion rather than a brief RPM blip."""
    if not isinstance(exc, RateLimitError):
        return False
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            parts.append(response.text)
        except Exception:
            pass
    haystack = " ".join(parts).lower()
    return any(marker in haystack for marker in _DAILY_QUOTA_MARKERS)


@dataclass
class VLMFailoverTelemetry:
    """Thread-safe telemetry tracking primary vs. eval-model VLM image calls."""

    primary_model: str
    fallback_model: str | None
    using_eval_fallback: bool = False
    primary_calls: int = 0
    fallback_calls: int = 0
    primary_retries: int = 0
    fallback_retries: int = 0
    failover_triggered_at_utc: str | None = None
    failover_triggered_file: str | None = None
    failover_reason: str | None = None
    active_file: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_active_file(self, filename: str | None) -> None:
        with self._lock:
            self.active_file = filename

    def is_fallback_active(self) -> bool:
        with self._lock:
            return self.using_eval_fallback

    def activate_fallback(self, reason: str) -> bool:
        """Flip sticky failover flag once; return True if this call performed the switch."""
        with self._lock:
            if self.using_eval_fallback:
                return False
            self.using_eval_fallback = True
            self.failover_triggered_at_utc = utc_now_iso()
            self.failover_triggered_file = self.active_file
            self.failover_reason = reason[:500]
            return True

    def record_primary_call(self) -> None:
        with self._lock:
            self.primary_calls += 1

    def record_fallback_call(self) -> None:
        with self._lock:
            self.fallback_calls += 1

    def record_primary_retry(self) -> None:
        with self._lock:
            self.primary_retries += 1

    def record_fallback_retry(self) -> None:
        with self._lock:
            self.fallback_retries += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "primary_model": self.primary_model,
                "fallback_model": self.fallback_model,
                "using_eval_fallback": self.using_eval_fallback,
                "primary_calls": self.primary_calls,
                "fallback_calls": self.fallback_calls,
                "primary_retries": self.primary_retries,
                "fallback_retries": self.fallback_retries,
                "failover_triggered_at_utc": self.failover_triggered_at_utc,
                "failover_triggered_file": self.failover_triggered_file,
                "failover_reason": self.failover_reason,
            }


def _build_image_prompt(
    chunk: DocumentChunk,
    caption: str | None,
    context_hint: str | None,
    *,
    image_from_pdf: bool,
) -> str:
    resolved_hint = (
        context_hint.strip()
        if context_hint and context_hint.strip()
        else f"Section: {chunk.metadata.path or 'No section belong.'}"
    )
    if caption:
        resolved_hint += f"\nCaption: {caption}"

    if image_from_pdf:
        return (
            f"{resolved_hint}\n\n"
            "Write a retrieval description of this figure; it will be embedded for semantic search. "
            "Transcribe the visible title, axis/column labels, legend entries, entities, and key values with units exactly as shown, and end with the main takeaway. "
            "Use 3-5 sentences of plain text, dense with specific keywords. "
            "Describe only what is visible: never guess or invent text, numbers or content, and skip anything unreadable. "
            "Output only the description: no preamble, no closing remarks, no markdown, no bullets, and never begin with 'This figure/image/chart shows'. "
            "Bad: 'This figure is a system architecture flowchart describing a ...'"
            "Good: 'Schema-Aware Chunking pipeline for processing unstructured...'"
        )
    return (
        f"{resolved_hint}\n\n"
        "Write a retrieval description of this figure; it will be embedded for semantic search. "
        "Transcribe the visible title, axis/column labels, legend entries, entities, and key values with units exactly as shown, and end with the main takeaway. "
        "Use 3-5 sentences of plain text, dense with specific keywords. "
        "Describe only what is visible: never guess or invent text or numbers, and skip anything unreadable. "
        "Output only the description: no preamble, no closing remarks, no markdown, no bullets, and never begin with 'This figure/image/chart shows'. "
        "Bad: 'This figure is a chart that statistically the distribution...' "
        "Good: 'The statistical distribution of funds...'"
    )


class ResilientVLMDispatcher:
    """Patches ``BaseChunker.describe_image_chunks`` for the seeder run with sticky eval failover."""

    def __init__(
        self,
        *,
        fallback_config: FallbackVLMConfig | None,
        max_concurrency: int = 2,
        primary_max_retries: int = 3,
        fallback_max_retries: int = 4,
        base_backoff_sec: float = 2.0,
        primary_client_factory=create_llm_client,
        fallback_client_factory=None,
    ):
        self.fallback_config = fallback_config
        self.max_concurrency = max(1, max_concurrency)
        self.primary_max_retries = max(1, primary_max_retries)
        self.fallback_max_retries = max(1, fallback_max_retries)
        self.base_backoff_sec = max(0.0, base_backoff_sec)
        self._primary_client_factory = primary_client_factory
        self._fallback_client_factory = fallback_client_factory or self._default_fallback_client
        self.telemetry = VLMFailoverTelemetry(
            primary_model=settings.MAIN_LLM_MODEL_NAME,
            fallback_model=fallback_config.model_name if fallback_config else None,
        )

    def _default_fallback_client(self) -> AsyncOpenAI:
        assert self.fallback_config is not None
        return AsyncOpenAI(
            base_url=self.fallback_config.base_url,
            api_key=self.fallback_config.api_key,
        )

    async def describe_image_chunks(
        self,
        chunker: BaseChunker,
        image_tasks: list[ImageTask],
        vlm_client: AsyncOpenAI | None = None,
        vlm_name: str | None = None,
        image_from_pdf: bool = False,
        max_concurrency: int = 5,
    ) -> list[tuple[DocumentChunk, Image.Image]]:
        if not image_tasks:
            return []

        primary_model = vlm_name if vlm_name is not None else settings.MAIN_LLM_MODEL_NAME
        effective_concurrency = min(max_concurrency, self.max_concurrency)
        sem = asyncio.Semaphore(effective_concurrency)

        owns_primary = vlm_client is None
        primary_client: AsyncOpenAI | None = vlm_client
        fallback_client: AsyncOpenAI | None = None
        client_init_lock = asyncio.Lock()

        async def _get_primary() -> AsyncOpenAI:
            nonlocal primary_client
            if primary_client is None:
                async with client_init_lock:
                    if primary_client is None:
                        primary_client = self._primary_client_factory()
            return primary_client

        async def _get_fallback() -> AsyncOpenAI:
            nonlocal fallback_client
            if fallback_client is None:
                async with client_init_lock:
                    if fallback_client is None:
                        fallback_client = self._fallback_client_factory()
            return fallback_client

        async def _call_single(
            client: AsyncOpenAI,
            model_name: str,
            messages: list[dict[str, Any]],
            *,
            is_fallback: bool,
        ) -> str:
            max_attempts = self.fallback_max_retries if is_fallback else self.primary_max_retries
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = await client.chat.completions.create(
                        model=model_name,
                        temperature=0.0,
                        messages=messages,
                    )
                    if is_fallback:
                        self.telemetry.record_fallback_call()
                    else:
                        self.telemetry.record_primary_call()
                    return (resp.choices[0].message.content or "").strip()
                except _RETRYABLE_VLM_ERRORS as exc:
                    # Immediate failover on explicit daily quota / RPD exhaustion on primary VLM.
                    if not is_fallback and self.fallback_config is not None and is_daily_rate_limit_error(exc):
                        raise

                    if attempt >= max_attempts:
                        raise

                    if is_fallback:
                        self.telemetry.record_fallback_retry()
                    else:
                        self.telemetry.record_primary_retry()

                    sleep_sec = self.base_backoff_sec * (2 ** (attempt - 1))
                    logger.warning(
                        "VLM (%s) hit %s on attempt %d/%d; retrying in %.1fs...",
                        "eval-fallback" if is_fallback else "primary",
                        type(exc).__name__,
                        attempt,
                        max_attempts,
                        sleep_sec,
                    )
                    if sleep_sec > 0:
                        await asyncio.sleep(sleep_sec)
            raise RuntimeError("Unreachable VLM retry loop exit.")

        async def _enrich(task: ImageTask) -> tuple[DocumentChunk, Image.Image] | None:
            chunk = task.chunk
            img = task.image
            if not chunker.is_meaningful_image(img):
                return None

            b64 = chunker.encode_png_b64(img)
            caption = (
                task.caption.strip()
                if task.caption and task.caption.strip()
                else (chunk.content.strip() if chunk.content and chunk.content.strip() else None)
            )
            prompt = _build_image_prompt(
                chunk,
                caption,
                task.context_hint,
                image_from_pdf=image_from_pdf,
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ]

            async with sem:
                raw_content = ""
                if not self.telemetry.is_fallback_active():
                    try:
                        p_client = await _get_primary()
                        raw_content = await _call_single(
                            p_client,
                            primary_model,
                            messages,
                            is_fallback=False,
                        )
                    except RateLimitError as exc:
                        if self.fallback_config is None:
                            logger.error(
                                "Primary VLM hit RateLimitError and no EVAL_JUDGE_* fallback is configured: %s",
                                exc,
                            )
                            raise
                        switched = self.telemetry.activate_fallback(f"{type(exc).__name__}: {exc}")
                        if switched:
                            logger.warning(
                                "Primary VLM exceeded rate limit (%s). Permanently switching VLM to eval model '%s' (%s) for remaining images.",
                                exc,
                                self.fallback_config.model_name,
                                self.fallback_config.base_url,
                            )
                        f_client = await _get_fallback()
                        raw_content = await _call_single(
                            f_client,
                            self.fallback_config.model_name,
                            messages,
                            is_fallback=True,
                        )
                else:
                    assert self.fallback_config is not None
                    f_client = await _get_fallback()
                    raw_content = await _call_single(
                        f_client,
                        self.fallback_config.model_name,
                        messages,
                        is_fallback=True,
                    )

            description = raw_content or caption
            if description:
                chunk.content = description
                parts = [
                    p
                    for p in (
                        chunk.metadata.path,
                        caption if caption and caption != description else None,
                        description,
                    )
                    if p
                ]
                chunk.embed_text = "\n".join(parts)
            return chunk, img

        try:
            results = await asyncio.gather(*(_enrich(t) for t in image_tasks))
        finally:
            if owns_primary and primary_client is not None:
                await primary_client.close()
            if fallback_client is not None:
                await fallback_client.close()

        return [r for r in results if r is not None]

    @contextmanager
    def patch_base_chunker(self) -> Iterator[None]:
        """Temporarily bind resilient VLM failover onto ``BaseChunker.describe_image_chunks``."""
        original = BaseChunker.describe_image_chunks
        dispatcher = self

        async def _patched(
            chunker_self: BaseChunker,
            image_tasks: list[ImageTask],
            vlm_client: AsyncOpenAI | None = None,
            vlm_name: str | None = None,
            image_from_pdf: bool = False,
            max_concurrency: int = 5,
        ) -> list[tuple[DocumentChunk, Image.Image]]:
            return await dispatcher.describe_image_chunks(
                chunker=chunker_self,
                image_tasks=image_tasks,
                vlm_client=vlm_client,
                vlm_name=vlm_name,
                image_from_pdf=image_from_pdf,
                max_concurrency=max_concurrency,
            )

        BaseChunker.describe_image_chunks = _patched  # type: ignore[assignment]
        try:
            yield
        finally:
            BaseChunker.describe_image_chunks = original  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Seeder Execution Core
# ---------------------------------------------------------------------------


async def verify_user_exists(user_id: UUID) -> bool:
    """Confirm ``user_id`` exists in ``auth.users`` before seeding."""
    factory = postgres_session()
    assert factory is not None, "PostgreSQL session factory not initialized."
    async with factory() as session:
        res = await session.execute(
            text("SELECT 1 FROM auth.users WHERE id = :uid LIMIT 1"),
            {"uid": str(user_id)},
        )
        return res.scalar_one_or_none() is not None


async def seed_single_file(
    *,
    file_path: Path,
    dataset_root: Path,
    user_id: UUID,
    collection_name: str,
    upload_source_to_s3: bool,
    dry_run: bool,
    dispatcher: ResilientVLMDispatcher,
) -> dict[str, Any]:
    """Ingest a single file with pre-upload SHA-256 deduplication and isolated DB session."""
    rel_path = str(file_path.relative_to(dataset_root)).replace("\\", "/")
    file_size = file_path.stat().st_size
    file_type = file_path.suffix.lower().lstrip(".") or "unknown"
    mime_type = resolve_mime_type(file_path)
    content_hash = await asyncio.to_thread(compute_sha256, file_path)

    t0 = time.perf_counter()
    dispatcher.telemetry.set_active_file(rel_path)

    factory = postgres_session()
    assert factory is not None, "PostgreSQL session factory not initialized."

    async with factory() as session:
        repo = IngestionRepository(db=session)
        existing_doc_id = await repo.compare_hash_content(
            content_hash=content_hash,
            collection_name=collection_name,
        )
        if existing_doc_id is not None:
            return {
                "file": rel_path,
                "filename": file_path.name,
                "file_type": file_type,
                "mime_type": mime_type,
                "size_bytes": file_size,
                "content_hash": content_hash,
                "status": "skipped_duplicate",
                "existing_document_id": str(existing_doc_id),
                "document_id": None,
                "chunks": None,
                "duration_sec": round(time.perf_counter() - t0, 2),
                "vlm_mode": "eval_fallback" if dispatcher.telemetry.is_fallback_active() else "primary",
                "error": None,
            }

        if dry_run:
            return {
                "file": rel_path,
                "filename": file_path.name,
                "file_type": file_type,
                "mime_type": mime_type,
                "size_bytes": file_size,
                "content_hash": content_hash,
                "status": "pending_dry_run",
                "existing_document_id": None,
                "document_id": None,
                "chunks": None,
                "duration_sec": round(time.perf_counter() - t0, 2),
                "vlm_mode": "dry_run",
                "error": None,
            }

        s3 = S3StorageService()
        storage_key: str | None = None
        source_uri = str(file_path)

        if upload_source_to_s3:
            time_series = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
            storage_key = f"rag/document/{time_series}/{file_path.name}"
            file_bytes = await asyncio.to_thread(file_path.read_bytes)
            source_uri = await s3.upload_bytes(
                object_key=storage_key,
                data=file_bytes,
                content_type=mime_type,
            )

        created_docs = await repo.create_documents(
            [
                {
                    "source": source_uri,
                    "filename": file_path.name,
                    "file_type": file_type,
                    "mime_type": mime_type,
                    "file_size_bytes": file_size,
                    "storage_key": storage_key,
                }
            ],
            user_id=user_id,
        )
        await session.commit()
        doc_resp = DocumentResponse.model_validate(created_docs[0])

        service = IngestionPipelineService(ingestion_repo=repo)
        response = await service.run_ingestion_pipeline(
            documents=[doc_resp],
            user_id=user_id,
        )
        doc_result = response.results[0] if response.results else None

        if response.succeeded == 1 and doc_result is not None:
            status = "succeeded"
            error_msg = None
        elif response.skipped_duplicates == 1 and doc_result is not None:
            status = "skipped_duplicate"
            error_msg = doc_result.ingested_document.error_message if doc_result.ingested_document else None
        else:
            status = "failed"
            error_msg = (
                doc_result.ingested_document.error_message
                if (doc_result and doc_result.ingested_document)
                else "Ingestion failed (see logs)"
            )

        return {
            "file": rel_path,
            "filename": file_path.name,
            "file_type": file_type,
            "mime_type": mime_type,
            "size_bytes": file_size,
            "content_hash": content_hash,
            "status": status,
            "existing_document_id": (
                doc_result.dedup.existing_document_id
                if (doc_result and doc_result.dedup.is_duplicate)
                else None
            ),
            "document_id": str(doc_resp.id),
            "chunks": doc_result.chunks.model_dump() if doc_result else None,
            "duration_sec": round(time.perf_counter() - t0, 2),
            "vlm_mode": "eval_fallback" if dispatcher.telemetry.is_fallback_active() else "primary",
            "error": error_msg,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.seed_dataset",
        description="Batch-ingest a local dataset directory into a per-user Qdrant collection with automatic VLM->Eval failover.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Local dataset folder to recursively ingest (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default=DEFAULT_USER_ID,
        help=f"Owning user UUID used to derive {{QDRANT_COLLECTION_PREFIX}}_user_{{user_id}} (default: {DEFAULT_USER_ID}).",
    )
    parser.add_argument(
        "--collection-prefix",
        type=str,
        default=None,
        help="Optional override for QDRANT_COLLECTION_PREFIX (default: read from .env).",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=None,
        help="Optional comma-separated extension filter, e.g. 'pdf,md,xlsx'.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N discovered files (default: 0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N files after offset (useful for smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan files and check existing Postgres hashes without uploading, chunking, or indexing.",
    )
    parser.add_argument(
        "--local-source-only",
        action="store_true",
        help="Load files directly from disk via FileLoader instead of uploading raw source files to S3 (extracted PNG assets still upload to S3).",
    )
    parser.add_argument(
        "--vlm-concurrency",
        type=int,
        default=2,
        help="Max concurrent VLM image captioning calls per document (default: 2).",
    )
    parser.add_argument(
        "--vlm-primary-retries",
        type=int,
        default=3,
        help="Transient retry attempts on primary VLM before failing over on RateLimitError (default: 3).",
    )
    parser.add_argument(
        "--vlm-fallback-retries",
        type=int,
        default=4,
        help="Transient retry attempts on fallback eval VLM (default: 4).",
    )
    parser.add_argument(
        "--delay-between-files",
        type=float,
        default=1.0,
        help="Seconds to pause between newly ingested files to smooth provider rate limits (default: 1.0).",
    )
    parser.add_argument(
        "--fallback-vlm-model",
        type=str,
        default=None,
        help="Optional fallback VLM model override (default: EVAL_JUDGE_MODEL from .env).",
    )
    parser.add_argument(
        "--fallback-vlm-base-url",
        type=str,
        default=None,
        help="Optional fallback VLM base URL override (default: EVAL_JUDGE_BASE_URL from .env).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for atomic JSON progress reports (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


async def run_seeder(args: argparse.Namespace) -> int:
    user_id = UUID(args.user_id)
    if args.collection_prefix:
        settings.QDRANT_COLLECTION_PREFIX = args.collection_prefix.strip()

    collection_name = settings.user_collection_name(user_id)
    ext_filter = (
        {part.strip().lower().lstrip(".") for part in args.extensions.split(",") if part.strip()}
        if args.extensions
        else None
    )

    all_files, skipped_discovery = discover_dataset_files(
        args.dataset_dir,
        extensions=ext_filter,
    )
    selected_files = all_files[args.offset :]
    if args.limit is not None:
        selected_files = selected_files[: args.limit]

    fallback_cfg = resolve_fallback_vlm_config(
        model_override=args.fallback_vlm_model,
        base_url_override=args.fallback_vlm_base_url,
    )
    dispatcher = ResilientVLMDispatcher(
        fallback_config=fallback_cfg,
        max_concurrency=args.vlm_concurrency,
        primary_max_retries=args.vlm_primary_retries,
        fallback_max_retries=args.vlm_fallback_retries,
    )

    run_id = generate_run_id("dataset_seed")
    started_at = utc_now_iso()
    report_path = args.output_dir / f"{run_id}.json"

    print(f"=== Dataset Seeder ({run_id}) ===")
    print(f"Dataset Dir     : {args.dataset_dir}")
    print(f"User ID         : {user_id}")
    print(f"Collection Name : {collection_name}")
    print(f"Discovered Files: {len(all_files)} supported ({len(skipped_discovery)} skipped), selected={len(selected_files)}")
    print(f"Primary LLM/VLM : {settings.MAIN_LLM_MODEL_NAME} ({settings.LLM_PROVIDER_URL})")
    print(
        f"Eval Fallback   : {fallback_cfg.model_name} ({fallback_cfg.base_url})"
        if fallback_cfg
        else "Eval Fallback   : DISABLED (EVAL_JUDGE_MODEL / EVAL_JUDGE_BASE_URL not configured)"
    )
    print(f"Mode            : {'DRY RUN' if args.dry_run else ('LIVE (local source)' if args.local_source_only else 'LIVE (full S3 + Postgres + Qdrant + DuckDB)')}")
    print(f"Report Path     : {report_path}")

    await init_postgres_client()
    if not args.dry_run:
        await init_qdrant_client()
        await init_embedder_client()
        await init_s3_client()
        if settings.ENABLE_DUCKDB:
            await init_duckdb_client()

    results: list[dict[str, Any]] = []
    counts = {"succeeded": 0, "skipped_duplicate": 0, "failed": 0, "pending_dry_run": 0}
    total_chunks_indexed = 0

    def _checkpoint(run_status: str) -> None:
        payload = {
            "run_id": run_id,
            "status": run_status,
            "started_at_utc": started_at,
            "updated_at_utc": utc_now_iso(),
            "git": capture_git_metadata(PROJECT_ROOT).model_dump(mode="json"),
            "dataset_dir": str(args.dataset_dir),
            "user_id": str(user_id),
            "collection_name": collection_name,
            "dry_run": bool(args.dry_run),
            "upload_source_to_s3": not bool(args.local_source_only),
            "counts": {
                **counts,
                "discovered_total": len(all_files),
                "selected_total": len(selected_files),
                "skipped_discovery": len(skipped_discovery),
                "total_chunks_indexed": total_chunks_indexed,
            },
            "vlm_telemetry": dispatcher.telemetry.snapshot(),
            "skipped_discovery_files": skipped_discovery,
            "results": results,
        }
        atomic_write_json(report_path, payload)

    try:
        user_ok = await verify_user_exists(user_id)
        if not user_ok:
            print(
                f"ERROR: user_id '{user_id}' was not found in PostgreSQL `auth.users`. "
                "Create/seed that user first (required by foreign key on `ingestion.documents.user_id`).",
                file=sys.stderr,
            )
            _checkpoint("failed_missing_user")
            return 2

        with dispatcher.patch_base_chunker():
            for idx, file_path in enumerate(selected_files, start=1):
                try:
                    item = await seed_single_file(
                        file_path=file_path,
                        dataset_root=args.dataset_dir,
                        user_id=user_id,
                        collection_name=collection_name,
                        upload_source_to_s3=not args.local_source_only,
                        dry_run=args.dry_run,
                        dispatcher=dispatcher,
                    )
                except Exception as exc:
                    rel = str(file_path.relative_to(args.dataset_dir)).replace("\\", "/")
                    logger.exception("Unhandled error seeding %s", rel)
                    item = {
                        "file": rel,
                        "filename": file_path.name,
                        "file_type": file_path.suffix.lower().lstrip(".") or "unknown",
                        "mime_type": resolve_mime_type(file_path),
                        "size_bytes": file_path.stat().st_size,
                        "content_hash": None,
                        "status": "failed",
                        "existing_document_id": None,
                        "document_id": None,
                        "chunks": None,
                        "duration_sec": 0.0,
                        "vlm_mode": "eval_fallback" if dispatcher.telemetry.is_fallback_active() else "primary",
                        "error": f"{type(exc).__name__}: {exc}",
                    }

                results.append(item)
                st = item["status"]
                counts[st] = counts.get(st, 0) + 1
                chunk_info = ""
                if item.get("chunks"):
                    c = item["chunks"]
                    total_chunks_indexed += int(c.get("embedded", 0))
                    chunk_info = f" | chunks={c.get('total', 0)} (img={c.get('image', 0)}, tbl={c.get('table', 0)})"

                err_tail = f" | err={item['error']}" if item.get("error") else ""
                print(
                    f"[{idx:02d}/{len(selected_files):02d}] {st.upper():17s} | {item['file']} "
                    f"({item['size_bytes'] / 1024:.1f} KB){chunk_info} | vlm={item['vlm_mode']} | {item['duration_sec']:.1f}s{err_tail}",
                    flush=True,
                )
                _checkpoint("in_progress")

                if (
                    not args.dry_run
                    and st == "succeeded"
                    and args.delay_between_files > 0
                    and idx < len(selected_files)
                ):
                    await asyncio.sleep(args.delay_between_files)

        final_status = "completed_with_failures" if counts["failed"] > 0 else "completed"
        _checkpoint(final_status)

        vlm_snap = dispatcher.telemetry.snapshot()
        print("\n=== Dataset Seeder Summary ===")
        print(f"Collection      : {collection_name}")
        print(f"Succeeded       : {counts['succeeded']}")
        print(f"Skipped Dupes   : {counts['skipped_duplicate']}")
        print(f"Pending Dry-Run : {counts['pending_dry_run']}")
        print(f"Failed          : {counts['failed']}")
        print(f"Total Embedded  : {total_chunks_indexed} chunks")
        print(
            f"VLM Calls       : primary={vlm_snap['primary_calls']}, "
            f"eval_fallback={vlm_snap['fallback_calls']} "
            f"(failover_active={vlm_snap['using_eval_fallback']})"
        )
        print(f"Report Saved    : {report_path}")
        return 1 if counts["failed"] > 0 else 0
    finally:
        await close_postgres_connection()
        if not args.dry_run:
            await close_embedder_connection()
            await close_qdrant_connection()
            await close_s3_connection()
            if settings.ENABLE_DUCKDB:
                await close_duckdb_connection()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(run_seeder(args))


if __name__ == "__main__":
    raise SystemExit(main())
