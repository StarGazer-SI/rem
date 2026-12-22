import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
from litellm import RerankResponse, arerank

from core.runtime_config import get_runtime_config
from core.settings import settings

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    ConnectionError,
    TimeoutError,
)

_cross_encoder_cache: dict[str, Any] = {}


class RerankerTransientError(Exception):
    """Provider-agnostic retryable reranker failure (timeout, network error, 429, or 5xx)."""


def is_reranker_active() -> bool:
    """Return True when reranking is enabled and a concrete backend is selected."""
    enabled = get_runtime_config().features_toggles.reranker_enabled
    return bool(enabled) and settings.RERANKER_BACKEND != "none"


def clear_cross_encoder_cache() -> None:
    """Clear cached local CrossEncoder instances (useful for tests)."""
    _cross_encoder_cache.clear()


def _is_transient_reranker_error(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    return "timed out" in str(exc).lower()


def _get_cross_encoder(model_name: str) -> Any:
    """Lazily load and cache a local sentence-transformers CrossEncoder."""
    model = _cross_encoder_cache.get(model_name)
    if model is not None:
        return model

    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "RERANKER_BACKEND='local_cross_encoder' requires the 'sentence-transformers' "
            "package. Install it or switch RERANKER_BACKEND to 'litellm_rerank', "
            "'tei_http', or 'none'."
        ) from exc

    model = CrossEncoder(model_name)
    _cross_encoder_cache[model_name] = model
    return model


def _normalize_rerank_items(
    raw_items: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        score = item.get("relevance_score", item.get("score"))
        if "index" not in item or score is None:
            continue
        normalized.append(
            {
                "index": int(item["index"]),
                "relevance_score": float(score),
            }
        )
    normalized.sort(key=lambda entry: entry["relevance_score"], reverse=True)
    return normalized[:top_k] if top_k >= 0 else normalized


async def _rerank_litellm(
    query: str,
    documents: list[str],
    top_k: int,
    timeout: float,
    api_key: str | None,
) -> RerankResponse:
    kwargs: dict[str, Any] = {
        "model": get_runtime_config().models_active.reranker_model,
        "custom_llm_provider": settings.RERANKER_PROVIDER,
        "api_base": settings.RERANKER_MODEL_PROVIDER_URL,
        "query": query,
        "documents": documents,
        "top_n": top_k,
        "return_documents": False,
        "timeout": timeout,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key
    return await arerank(**kwargs)


async def _rerank_tei_http(
    query: str,
    documents: list[str],
    top_k: int,
    timeout: float,
    api_key: str | None,
) -> SimpleNamespace:
    headers: dict[str, str] = {}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "query": query,
        "texts": documents,
        "truncate": True,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            settings.RERANKER_MODEL_PROVIDER_URL,
            json=payload,
            headers=headers or None,
        )
        response.raise_for_status()
        data = response.json()

    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict) and isinstance(data.get("results"), list):
        raw_items = data["results"]
    else:
        raise ValueError(
            f"Unexpected TEI reranker response payload type: {type(data).__name__}"
        )

    return SimpleNamespace(results=_normalize_rerank_items(raw_items, top_k=top_k))


async def _rerank_local_cross_encoder(
    query: str,
    documents: list[str],
    top_k: int,
) -> SimpleNamespace:
    if not documents:
        return SimpleNamespace(results=[])

    model = _get_cross_encoder(get_runtime_config().models_active.reranker_model)
    pairs = [(query, doc) for doc in documents]
    scores = await asyncio.to_thread(model.predict, pairs)
    raw_items = [
        {"index": idx, "relevance_score": float(score)}
        for idx, score in enumerate(scores)
    ]
    return SimpleNamespace(results=_normalize_rerank_items(raw_items, top_k=top_k))


async def reranker_client(
    query: str,
    documents: list[str],
    top_k: int = 5,
    timeout: float | None = None,
) -> RerankResponse | SimpleNamespace:
    if not is_reranker_active():
        return SimpleNamespace(results=[])

    effective_timeout = (
        timeout if timeout is not None else get_runtime_config().rag_reranker.timeout_sec
    )
    backend = settings.RERANKER_BACKEND
    api_key = settings.get_secret(settings.RERANKER_MODEL_API_KEY)

    try:
        if backend == "litellm_rerank":
            return await _rerank_litellm(
                query=query,
                documents=documents,
                top_k=top_k,
                timeout=effective_timeout,
                api_key=api_key,
            )
        if backend == "tei_http":
            return await _rerank_tei_http(
                query=query,
                documents=documents,
                top_k=top_k,
                timeout=effective_timeout,
                api_key=api_key,
            )
        if backend == "local_cross_encoder":
            return await _rerank_local_cross_encoder(
                query=query,
                documents=documents,
                top_k=top_k,
            )
        raise ValueError(f"Unsupported RERANKER_BACKEND: '{backend}'.")
    except Exception as exc:
        if _is_transient_reranker_error(exc):
            raise RerankerTransientError(str(exc)) from exc
        raise
