"""In-process Zero-Shot NLI classifier client for Workspace Chat Auto-Assist.

Uses ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`` via HuggingFace ``transformers``:
- Pre-initialized during FastAPI ``lifespan`` startup via ``init_classifier_client()``
  (with safe cache-miss fallback if called standalone in tests/scripts).
- Auto-selects CUDA GPU when available, otherwise runs on CPU.
- Executes inference in a worker thread (`asyncio.to_thread`) behind a bounded semaphore
  so FastAPI's async event loop stays responsive.
- Fails closed (returns ``None``) if disabled or if model loading/inference fails so the
  Workspace engagement gate degrades gracefully to Mention-Only mode.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import threading
import time
from typing import Any, Sequence

from loguru import logger

from core.settings import settings

DEFAULT_ENGAGEMENT_HYPOTHESIS_TEMPLATE = "This message is {}."


@dataclass(frozen=True, slots=True)
class ZeroShotClassificationResult:
    """Normalized probability distribution returned by the NLI zero-shot classifier."""

    labels: tuple[str, ...]
    scores: tuple[float, ...]
    scores_by_label: dict[str, float]
    model_name: str
    device: str
    latency_ms: float

    def score_for(self, label: str) -> float:
        return float(self.scores_by_label.get(label, 0.0))


_pipeline_lock = threading.Lock()
_pipeline_cache: dict[tuple[str, str], Any] = {}
_load_failed_models: set[tuple[str, str]] = set()
_inference_semaphores: dict[int, asyncio.Semaphore] = {}


def resolve_classifier_device(requested: str | None = None) -> tuple[str, int]:
    """Resolve ``("cuda" | "cpu", pipeline_device_index)`` safely."""
    pref = (requested or settings.WORKSPACE_CLASSIFIER_DEVICE or "auto").strip().lower()
    if pref == "cpu":
        return "cpu", -1
    try:
        import torch

        if pref == "cuda":
            if torch.cuda.is_available():
                return "cuda", 0
            logger.warning(
                "WORKSPACE_CLASSIFIER_DEVICE='cuda' requested but CUDA is unavailable; falling back to CPU."
            )
            return "cpu", -1
        if torch.cuda.is_available():
            return "cuda", 0
    except Exception:
        pass
    return "cpu", -1


def _get_semaphore() -> asyncio.Semaphore:
    max_conc = max(1, int(settings.WORKSPACE_CLASSIFIER_MAX_CONCURRENCY))
    loop = asyncio.get_running_loop()
    loop_key = id(loop)
    sem = _inference_semaphores.get(loop_key)
    if sem is None:
        sem = asyncio.Semaphore(max_conc)
        _inference_semaphores[loop_key] = sem
    return sem


def clear_classifier_cache() -> None:
    """Clear cached pipeline instances and failure flags (primarily for unit tests)."""
    with _pipeline_lock:
        _pipeline_cache.clear()
        _load_failed_models.clear()
    _inference_semaphores.clear()


async def close_classifier_client() -> None:
    """Release cached classifier pipeline references during application shutdown."""
    clear_classifier_cache()


def is_classifier_enabled() -> bool:
    return bool(settings.WORKSPACE_CLASSIFIER_ENABLED)


async def init_classifier_client(
    *,
    model_name: str | None = None,
    device: str | None = None,
) -> bool:
    """Pre-load the zero-shot NLI classifier pipeline during application startup.

    Runs model loading in a worker thread so FastAPI's event loop stays responsive.
    Returns ``True`` when the pipeline is warm and ready, or ``False`` when disabled
    or unavailable (fail-closed: never crashes app startup).
    """
    if not is_classifier_enabled():
        return False

    resolved_model = (model_name or settings.WORKSPACE_CLASSIFIER_MODEL_NAME).strip()
    if not resolved_model:
        return False

    clf, _device_label = await asyncio.to_thread(
        _load_zero_shot_pipeline,
        resolved_model,
        device,
    )
    return clf is not None


def _load_zero_shot_pipeline(
    model_name: str,
    requested_device: str | None = None,
) -> tuple[Any | None, str]:
    device_label, device_idx = resolve_classifier_device(requested_device)
    cache_key = (model_name, device_label)

    with _pipeline_lock:
        cached = _pipeline_cache.get(cache_key)
        if cached is not None:
            return cached, device_label
        if cache_key in _load_failed_models:
            return None, device_label

        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                pipeline,
            )

            local_only = bool(settings.WORKSPACE_CLASSIFIER_LOCAL_FILES_ONLY)
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=local_only
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, local_files_only=local_only
            )
            clf = pipeline(
                task="zero-shot-classification",
                model=model,
                tokenizer=tokenizer,
                device=device_idx,
            )
            _pipeline_cache[cache_key] = clf
            logger.info(
                "Loaded zero-shot classifier model='{}' on device='{}'.",
                model_name,
                device_label,
            )
            return clf, device_label
        except Exception as exc:
            _load_failed_models.add(cache_key)
            logger.warning(
                "Failed to load zero-shot classifier model='{}' on device='{}' ({}: {}); "
                "Workspace Auto-Assist will fail closed to Mention-Only.",
                model_name,
                device_label,
                type(exc).__name__,
                exc,
            )
            return None, device_label


def _run_sync_classification(
    *,
    text: str,
    candidate_labels: list[str],
    hypothesis_template: str,
    multi_label: bool,
    model_name: str,
    requested_device: str | None,
) -> ZeroShotClassificationResult | None:
    start = time.perf_counter()
    clf, device_label = _load_zero_shot_pipeline(model_name, requested_device)
    if clf is None:
        return None

    raw = clf(
        text,
        candidate_labels=candidate_labels,
        hypothesis_template=hypothesis_template,
        multi_label=multi_label,
    )
    if not isinstance(raw, dict):
        return None

    raw_labels = [str(lbl) for lbl in (raw.get("labels") or ())]
    raw_scores = [max(0.0, min(1.0, float(s))) for s in (raw.get("scores") or ())]
    if not raw_labels or len(raw_labels) != len(raw_scores):
        return None

    scores_by_label = dict(zip(raw_labels, raw_scores))
    return ZeroShotClassificationResult(
        labels=tuple(raw_labels),
        scores=tuple(raw_scores),
        scores_by_label=scores_by_label,
        model_name=model_name,
        device=device_label,
        latency_ms=(time.perf_counter() - start) * 1000.0,
    )


async def classify_zero_shot(
    text: str,
    candidate_labels: Sequence[str],
    *,
    hypothesis_template: str = DEFAULT_ENGAGEMENT_HYPOTHESIS_TEMPLATE,
    multi_label: bool = False,
    model_name: str | None = None,
    device: str | None = None,
) -> ZeroShotClassificationResult | None:
    """Run zero-shot NLI classification off the event loop with fail-closed error handling."""
    cleaned_text = (text or "").strip()
    labels = [str(lbl).strip() for lbl in candidate_labels if str(lbl).strip()]
    if not cleaned_text or not labels or not is_classifier_enabled():
        return None

    resolved_model = (model_name or settings.WORKSPACE_CLASSIFIER_MODEL_NAME).strip()
    if not resolved_model:
        return None

    sem = _get_semaphore()
    async with sem:
        try:
            return await asyncio.to_thread(
                _run_sync_classification,
                text=cleaned_text,
                candidate_labels=labels,
                hypothesis_template=hypothesis_template,
                multi_label=multi_label,
                model_name=resolved_model,
                requested_device=device,
            )
        except Exception as exc:
            logger.warning(
                "Zero-shot classification failed for model='{}' ({}: {}); failing closed.",
                resolved_model,
                type(exc).__name__,
                exc,
            )
            return None


__all__ = [
    "DEFAULT_ENGAGEMENT_HYPOTHESIS_TEMPLATE",
    "ZeroShotClassificationResult",
    "classify_zero_shot",
    "clear_classifier_cache",
    "close_classifier_client",
    "init_classifier_client",
    "is_classifier_enabled",
    "resolve_classifier_device",
]
