from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from loguru import logger

from clients.openai_client import is_known_cloud_endpoint
from clients.redis_client import redis_client
from core.runtime_config import get_runtime_config
from core.settings import Settings, settings as default_settings
from utils.network import is_private_or_local_url

LOCAL_MODELS_REDIS_KEY = "system:local_models:cache"
LOCAL_MODELS_TTL_SEC = 60.0
LOCAL_MODELS_PROBE_TIMEOUT_SEC = 2.5

_NON_CHAT_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "rerank",
    "bge-",
    "nomic-embed",
    "mxbai-embed",
    "snowflake-arctic-embed",
    "whisper",
    "tts",
    "dall-e",
    "moderation",
)


@dataclass(frozen=True)
class DetectedModelInfo:
    """Selectable multimodal chat model descriptor returned by capabilities/validation."""

    id: str
    source: str  # "configured" | "local_detected" | "admin_allowed"


@dataclass
class _LocalModelCacheEntry:
    models: list[str]
    fetched_at: float
    provider_url: str


_local_cache: _LocalModelCacheEntry | None = None
_probe_lock = asyncio.Lock()


def clear_local_models_cache() -> None:
    """Clear in-process local model detection cache."""
    global _local_cache
    _local_cache = None


def is_local_model_autodetect_eligible(
    *,
    env_settings: Settings | None = None,
    auto_detect_enabled: bool | None = None,
) -> bool:
    """Strict D20 API-based cutoff guard.

    Returns True ONLY when ALL hold:
    1. ``LLM_PROVIDER_URL`` is a private/local endpoint (and not a known cloud host),
    2. ``LLM_API_KEY`` is NOT configured (keyless local runtime like Ollama/vLLM/llama.cpp), AND
    3. Tier 1 ``models.active.auto_detect_local_models`` is True.
    """
    active_env = env_settings if env_settings is not None else default_settings
    enabled = (
        auto_detect_enabled
        if auto_detect_enabled is not None
        else get_runtime_config().models_active.auto_detect_local_models
    )
    if not enabled:
        return False

    provider_url = (active_env.LLM_PROVIDER_URL or "").strip()
    if not provider_url:
        return False
    if is_known_cloud_endpoint(provider_url):
        return False
    if not is_private_or_local_url(provider_url):
        return False
    if Settings.get_secret(active_env.LLM_API_KEY) is not None:
        return False
    return True


def is_likely_chat_model(model_id: str) -> bool:
    """Heuristic filter excluding embedding, reranking, audio, and moderation models."""
    lowered = (model_id or "").strip().lower()
    if not lowered:
        return False
    return not any(token in lowered for token in _NON_CHAT_MODEL_SUBSTRINGS)


def _derive_ollama_base_url(provider_url: str) -> str:
    """Strip trailing ``/v1`` (if present) to derive Ollama's native ``/api/show`` base URL."""
    parsed = urlsplit(provider_url.strip())
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/"), "", ""))


async def _filter_ollama_vision_models(
    client: httpx.AsyncClient,
    ollama_base: str,
    candidate_ids: list[str],
) -> list[str]:
    """Check Ollama ``POST /api/show`` capabilities when available; keep only vision models.

    If the server is not Ollama (404 / non-Ollama payload / missing ``capabilities``), returns
    ``candidate_ids`` unchanged so vLLM, LM Studio, and llama.cpp work seamlessly.
    """
    if not candidate_ids:
        return []

    show_url = f"{ollama_base}/api/show"
    try:
        first_resp = await client.post(show_url, json={"name": candidate_ids[0]})
    except Exception:
        return candidate_ids

    if first_resp.status_code != 200:
        return candidate_ids

    try:
        first_data = first_resp.json()
    except Exception:
        return candidate_ids

    if not isinstance(first_data, dict) or not isinstance(first_data.get("capabilities"), list):
        return candidate_ids

    def _has_vision(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        caps = data.get("capabilities")
        if not isinstance(caps, list):
            return False
        return any(str(c).strip().lower() == "vision" for c in caps)

    vision_models: list[str] = []
    if _has_vision(first_data):
        vision_models.append(candidate_ids[0])

    async def _check_one(model_id: str) -> str | None:
        try:
            resp = await client.post(show_url, json={"name": model_id})
            if resp.status_code == 200 and _has_vision(resp.json()):
                return model_id
        except Exception:
            return None
        return None

    if len(candidate_ids) > 1:
        others = await asyncio.gather(*(_check_one(mid) for mid in candidate_ids[1:]))
        vision_models.extend(mid for mid in others if mid is not None)

    return vision_models


async def _probe_local_provider_models(provider_url: str) -> list[str]:
    """Probe OpenAI-compatible ``GET {provider_url}/models`` + optional Ollama vision filter."""
    models_url = f"{provider_url.rstrip('/')}/models"
    async with httpx.AsyncClient(timeout=LOCAL_MODELS_PROBE_TIMEOUT_SEC) as client:
        resp = await client.get(models_url)
        resp.raise_for_status()
        payload = resp.json()

        raw_items: list[Any] = []
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload, list):
            raw_items = payload

        candidates: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            model_id = (
                str(item.get("id") or item.get("name") or "").strip()
                if isinstance(item, dict)
                else str(item).strip()
            )
            if model_id and model_id not in seen and is_likely_chat_model(model_id):
                seen.add(model_id)
                candidates.append(model_id)

        if not candidates:
            return []

        ollama_base = _derive_ollama_base_url(provider_url)
        return await _filter_ollama_vision_models(client, ollama_base, candidates)


async def detect_local_models(
    *,
    force_refresh: bool = False,
    env_settings: Settings | None = None,
    auto_detect_enabled: bool | None = None,
) -> list[str]:
    """Return cached auto-detected local multimodal models, or ``[]`` if ineligible/unreachable."""
    global _local_cache

    if not is_local_model_autodetect_eligible(
        env_settings=env_settings,
        auto_detect_enabled=auto_detect_enabled,
    ):
        return []

    active_env = env_settings if env_settings is not None else default_settings
    provider_url = active_env.LLM_PROVIDER_URL.strip()
    now = time.monotonic()

    if (
        not force_refresh
        and _local_cache is not None
        and _local_cache.provider_url == provider_url
        and (now - _local_cache.fetched_at) < LOCAL_MODELS_TTL_SEC
    ):
        return list(_local_cache.models)

    async with _probe_lock:
        now = time.monotonic()
        if (
            not force_refresh
            and _local_cache is not None
            and _local_cache.provider_url == provider_url
            and (now - _local_cache.fetched_at) < LOCAL_MODELS_TTL_SEC
        ):
            return list(_local_cache.models)

        cache_client = redis_client() if active_env.ENABLE_REDIS else None
        if not force_refresh and cache_client is not None:
            try:
                cached_raw = await cache_client.get(LOCAL_MODELS_REDIS_KEY)
                if cached_raw:
                    cached_obj = json.loads(cached_raw)
                    if (
                        isinstance(cached_obj, dict)
                        and cached_obj.get("provider_url") == provider_url
                        and isinstance(cached_obj.get("models"), list)
                    ):
                        models = [str(m) for m in cached_obj["models"]]
                        _local_cache = _LocalModelCacheEntry(
                            models=models,
                            fetched_at=now,
                            provider_url=provider_url,
                        )
                        return list(models)
            except Exception as exc:
                logger.debug("Redis read for local models cache failed ({}: {}).", type(exc).__name__, exc)

        try:
            detected = await _probe_local_provider_models(provider_url)
        except Exception as exc:
            logger.warning(
                "Local model auto-detection probe failed for '{}' ({}: {}); "
                "falling back to configured models.",
                provider_url,
                type(exc).__name__,
                exc,
            )
            detected = []

        _local_cache = _LocalModelCacheEntry(
            models=list(detected),
            fetched_at=time.monotonic(),
            provider_url=provider_url,
        )

        if cache_client is not None:
            try:
                await cache_client.set(
                    LOCAL_MODELS_REDIS_KEY,
                    json.dumps({"provider_url": provider_url, "models": detected}),
                    ex=int(LOCAL_MODELS_TTL_SEC),
                )
            except Exception as exc:
                logger.debug("Redis write for local models cache failed ({}: {}).", type(exc).__name__, exc)

        return list(detected)


async def invalidate_local_models_cache(*, env_settings: Settings | None = None) -> None:
    """Clear both RAM and Redis local model caches."""
    clear_local_models_cache()
    active_env = env_settings if env_settings is not None else default_settings
    cache_client = redis_client() if active_env.ENABLE_REDIS else None
    if cache_client is not None:
        try:
            await cache_client.delete(LOCAL_MODELS_REDIS_KEY)
        except Exception as exc:
            logger.debug("Failed to clear Redis local models cache ({}: {}).", type(exc).__name__, exc)


async def resolve_available_chat_models(
    *,
    force_refresh: bool = False,
    env_settings: Settings | None = None,
) -> list[DetectedModelInfo]:
    """Compute the final selectable chat model catalog for ``/capabilities`` and ``model_override``."""
    cfg = get_runtime_config().models_active
    blocked = set(cfg.blocked_models)
    allowlist = list(cfg.allowed_models)

    detected = await detect_local_models(
        force_refresh=force_refresh,
        env_settings=env_settings,
        auto_detect_enabled=cfg.auto_detect_local_models,
    )

    catalog: list[DetectedModelInfo] = []
    seen: set[str] = set()

    def _add(model_id: str, source: str) -> None:
        cleaned = (model_id or "").strip()
        if not cleaned or cleaned in seen or cleaned in blocked:
            return
        seen.add(cleaned)
        catalog.append(DetectedModelInfo(id=cleaned, source=source))

    # Always include the active primary unified multimodal model first
    _add(cfg.main_llm_model, "configured")

    if allowlist:
        for mid in allowlist:
            src = "local_detected" if mid in detected else "admin_allowed"
            _add(mid, src)
    else:
        for mid in detected:
            _add(mid, "local_detected")

    return catalog
