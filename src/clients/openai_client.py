import hashlib
from typing import Any
from urllib.parse import urlparse

from loguru import logger
from openai import AsyncOpenAI, BadRequestError, LengthFinishReasonError
from pydantic import BaseModel

from core.runtime_config import get_runtime_config
from core.settings import settings

LOCAL_NO_AUTH_API_KEY = "local-no-auth"

# 1x1 transparent PNG used for lightweight multimodal vision capability verification.
_VISION_PROBE_PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

_VISION_UNSUPPORTED_MARKERS: tuple[str, ...] = (
    "does not support image",
    "doesn't support image",
    "image input",
    "image_url",
    "vision",
    "multimodal",
    "not a multimodal",
    "unsupported content type",
    "invalid content type",
)


class VisionCapabilityError(ValueError):
    """Raised when a configured primary model rejects multimodal image_url inputs."""


def is_vision_unsupported_error(exc: BaseException) -> bool:
    """Return True when a provider BadRequestError indicates lack of vision/image support."""
    if not isinstance(exc, BadRequestError):
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in _VISION_UNSUPPORTED_MARKERS)

_KNOWN_CLOUD_OPENAI_HOSTS: frozenset[str] = frozenset(
    {
        "openrouter.ai",
        "api.openai.com",
        "api.anthropic.com",
        "api.groq.com",
        "api.together.xyz",
        "api.fireworks.ai",
        "api.mistral.ai",
        "api.deepseek.com",
        "api.cohere.com",
        "api.cohere.ai",
        "api.perplexity.ai",
        "generativelanguage.googleapis.com",
    }
)
_KNOWN_CLOUD_HOST_SUFFIXES: tuple[str, ...] = (".openai.azure.com",)


def is_known_cloud_endpoint(base_url: str) -> bool:
    """Return True if ``base_url`` targets a known cloud API that requires an API key."""
    host = (urlparse(base_url).hostname or "").lower()
    if not host:
        return False
    return host in _KNOWN_CLOUD_OPENAI_HOSTS or host.endswith(_KNOWN_CLOUD_HOST_SUFFIXES)


def resolve_openai_api_key(
    base_url: str,
    api_key: str | None,
    *,
    auth_required: bool | None = None,
    env_var_name: str = "LLM_API_KEY",
) -> str:
    """Resolve an API key for ``AsyncOpenAI``.

    - Returns the trimmed API key when configured.
    - When unset, raises ``ValueError`` if auth is required (explicitly via
      ``auth_required=True`` or auto-detected for known cloud hosts).
    - Otherwise returns ``LOCAL_NO_AUTH_API_KEY`` to satisfy the OpenAI SDK's
      non-empty constructor requirement for unauthenticated local/VPC servers.
    """
    cleaned = (api_key or "").strip()
    if cleaned:
        return cleaned

    require_auth = (
        auth_required if auth_required is not None else is_known_cloud_endpoint(base_url)
    )
    if require_auth:
        raise ValueError(
            f"{env_var_name} is required for endpoint '{base_url}'. "
            f"Set {env_var_name} or configure a local/unauthenticated provider URL."
        )
    return LOCAL_NO_AUTH_API_KEY


def create_llm_client() -> AsyncOpenAI:
    """Construct a fresh AsyncOpenAI client from current LLM settings."""
    base_url = settings.LLM_PROVIDER_URL
    api_key = resolve_openai_api_key(
        base_url=base_url,
        api_key=settings.get_secret(settings.LLM_API_KEY),
        auth_required=settings.LLM_AUTH_REQUIRED,
        env_var_name="LLM_API_KEY",
    )
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


model_client: AsyncOpenAI | None = None


async def init_model_clients() -> None:
    """Initialize and validate the shared unified multimodal LLM AsyncOpenAI singleton."""
    global model_client

    await close_model_connection()
    model_client = create_llm_client()


def get_llm_client() -> AsyncOpenAI:
    """Return the shared unified multimodal LLM AsyncOpenAI client, initializing lazily if needed."""
    global model_client
    if model_client is None:
        model_client = create_llm_client()
    return model_client


async def close_model_connection() -> None:
    """Close shared LLM client and clear its singleton reference."""
    global model_client
    llm = model_client
    model_client = None

    if llm is not None:
        await llm.close()


async def probe_model_vision_support(
    model_name: str,
    *,
    client: AsyncOpenAI | None = None,
    timeout: float = 10.0,
) -> None:
    """Verify that ``model_name`` accepts multimodal ``image_url`` blocks using a 1x1 PNG probe.

    Raises ``VisionCapabilityError`` if the provider rejects the image input or fails validation.
    """
    cleaned_model = (model_name or "").strip()
    if not cleaned_model:
        raise VisionCapabilityError("Model name must not be empty for vision verification.")

    active_client = client if client is not None else get_llm_client()
    try:
        await active_client.chat.completions.create(
            model=cleaned_model,
            temperature=0.0,
            max_tokens=1,
            timeout=timeout,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "ok"},
                        {
                            "type": "image_url",
                            "image_url": {"url": _VISION_PROBE_PNG_DATA_URI},
                        },
                    ],
                }
            ],
        )
    except BadRequestError as exc:
        raise VisionCapabilityError(
            f"Model '{cleaned_model}' does not support vision/image inputs ({exc}). "
            "Project Rem requires a vision-capable multimodal model as the primary LLM."
        ) from exc
    except Exception as exc:
        raise VisionCapabilityError(
            f"Vision verification failed for model '{cleaned_model}' "
            f"({type(exc).__name__}: {exc})."
        ) from exc


def optional_reasoning_kwargs(reasoning_effort: str | None = None) -> dict[str, Any]:
    """Return ``{"reasoning_effort": ...}`` only when explicitly configured, else ``{}``.

    Omitting the parameter when unset keeps calls 100% compatible with non-reasoning
    models and strict OpenAI-compatible servers (Ollama, llama.cpp, vLLM).
    """
    effort = (
        reasoning_effort
        if reasoning_effort is not None
        else get_runtime_config().models_active.llm_reasoning_effort
    )
    if not effort:
        return {}
    cleaned = str(effort).strip().lower()
    return {"reasoning_effort": cleaned} if cleaned else {}


# Cache of (base_url, model_name) pairs known to reject thinking/reasoning stream kwargs
# so subsequent turns skip the extra BadRequestError round-trip.
_UNSUPPORTED_THINKING_STREAM_MODELS: set[tuple[str, str]] = set()

# Cache of (base_url, model_name) pairs known to reject explicit prompt-cache hints
# (e.g. prompt_cache_key or Anthropic cache_control breakpoints).
_UNSUPPORTED_PROMPT_CACHE_MODELS: set[tuple[str, str]] = set()

_OPENAI_PROMPT_CACHE_KEY_HOSTS: frozenset[str] = frozenset({"api.openai.com"})
_OPENAI_PROMPT_CACHE_KEY_SUFFIXES: tuple[str, ...] = (".openai.azure.com",)
_ANTHROPIC_CACHE_CONTROL_HOSTS: frozenset[str] = frozenset({"api.anthropic.com"})


def _client_base_url_key(client: AsyncOpenAI) -> str:
    try:
        raw = getattr(client, "base_url", "")
        if not isinstance(raw, (str, bytes)) and not hasattr(raw, "host"):
            # Guard against unittest MagicMock objects whose str() is "<MagicMock ...>"
            return ""
        text = str(raw or "").strip().rstrip("/").lower()
        if not (text.startswith("http://") or text.startswith("https://")):
            return ""
        return text
    except Exception:
        return ""


def build_prompt_cache_key(*parts: object) -> str | None:
    """Build a deterministic, PII-free prompt cache routing key from scope identifiers."""
    tokens = [str(p).strip() for p in parts if p is not None and str(p).strip()]
    if not tokens:
        return None
    digest = hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()[:24]
    return f"rem-kv-{digest}"


def _supports_openai_prompt_cache_key(host: str) -> bool:
    return host in _OPENAI_PROMPT_CACHE_KEY_HOSTS or host.endswith(
        _OPENAI_PROMPT_CACHE_KEY_SUFFIXES
    )


def _supports_anthropic_cache_control(host: str, model: str) -> bool:
    if host in _ANTHROPIC_CACHE_CONTROL_HOSTS:
        return True
    if host == "openrouter.ai" and "claude" in model.strip().lower():
        return True
    return False


def _attach_ephemeral_cache_control(message: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``message`` with Anthropic ``cache_control`` on its last text block."""
    content = message.get("content")
    if isinstance(content, str):
        if not content.strip():
            return dict(message)
        return {
            **message,
            "content": [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    if isinstance(content, list) and content:
        copied_blocks = [
            dict(blk) if isinstance(blk, dict) else blk for blk in content
        ]
        for idx in range(len(copied_blocks) - 1, -1, -1):
            blk = copied_blocks[idx]
            if isinstance(blk, dict) and blk.get("type") == "text":
                copied_blocks[idx] = {**blk, "cache_control": {"type": "ephemeral"}}
                return {**message, "content": copied_blocks}
    return dict(message)


def apply_provider_prompt_cache_hints(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    prompt_cache_key: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Apply provider-specific KV / prompt-cache hints without breaking local runtimes.

    - **OpenAI / Azure OpenAI**: attaches ``extra_body={"prompt_cache_key": ...}`` for
      higher multi-user cache-shard affinity alongside automatic prefix caching.
    - **Anthropic / OpenRouter Claude**: attaches ``cache_control: {"type": "ephemeral"}``
      breakpoints to Zone 1 (``messages[0]``) and the end of Zone 2 (``messages[-2]`` when
      multi-turn history exists) without mutating the caller's ``messages``.
    - **Local runtimes (Ollama, vLLM, SGLang, llama.cpp) & Gemini/DeepSeek/Groq**: leaves
      messages and kwargs untouched so native automatic prefix caching runs with zero
      risk of rejecting proprietary parameters.

    Returns ``(effective_messages, extra_kwargs, hints_applied)``.
    """
    base_key = _client_base_url_key(client)
    if not base_key:
        return messages, {}, False

    cache_tuple = (base_key, model.strip().lower())
    if cache_tuple in _UNSUPPORTED_PROMPT_CACHE_MODELS:
        return messages, {}, False

    host = (urlparse(base_key).hostname or "").lower()

    if _supports_anthropic_cache_control(host, model):
        if not messages:
            return messages, {}, False
        copied = list(messages)
        applied = False
        # Zone 1: Frozen system prefix (messages[0])
        if copied[0].get("role") == "system":
            copied[0] = _attach_ephemeral_cache_control(copied[0])
            applied = True
        # Zone 2: End of append-only conversation history immediately before Zone 3 current turn
        if len(copied) >= 3 and copied[-2].get("role") in ("assistant", "user", "tool"):
            copied[-2] = _attach_ephemeral_cache_control(copied[-2])
            applied = True
        return copied, {}, applied

    if prompt_cache_key and _supports_openai_prompt_cache_key(host):
        return messages, {"extra_body": {"prompt_cache_key": prompt_cache_key}}, True

    return messages, {}, False


def _merge_request_kwargs(
    first: dict[str, Any],
    second: dict[str, Any],
) -> dict[str, Any]:
    """Merge two OpenAI request kwarg dicts, deep-merging top-level ``extra_body`` dicts."""
    if not first:
        return dict(second)
    if not second:
        return dict(first)
    merged = dict(first)
    for k, v in second.items():
        if (
            k == "extra_body"
            and isinstance(merged.get("extra_body"), dict)
            and isinstance(v, dict)
        ):
            merged["extra_body"] = {**merged["extra_body"], **v}
        else:
            merged[k] = v
    return merged


def extract_cached_prompt_tokens(usage: Any) -> int | None:
    """Safely extract cached prompt token count from OpenAI, Gemini, DeepSeek, or Anthropic usage."""
    if usage is None:
        return None
    try:
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = (
                details.get("cached_tokens")
                if isinstance(details, dict)
                else getattr(details, "cached_tokens", None)
            )
            if isinstance(cached, int) and cached >= 0:
                return cached

        for attr in ("cache_read_input_tokens", "cached_tokens"):
            val = getattr(usage, attr, None)
            if isinstance(val, int) and val >= 0:
                return val

        extra = getattr(usage, "model_extra", None)
        if isinstance(extra, dict):
            for key in ("cache_read_input_tokens", "cached_tokens"):
                val = extra.get(key)
                if isinstance(val, int) and val >= 0:
                    return val
    except Exception:
        return None
    return None


def log_prompt_cache_usage(*, route: str, model: str, usage: Any) -> None:
    """Emit a debug telemetry log when a provider reports KV prompt-cache hits."""
    cached = extract_cached_prompt_tokens(usage)
    if cached is None or cached <= 0:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    if isinstance(prompt_tokens, int) and prompt_tokens > 0:
        ratio = (cached / prompt_tokens) * 100.0
        logger.debug(
            "KV prompt cache hit (route={}, model={}, cached_tokens={}/{}, hit_rate={:.1f}%).",
            route,
            model,
            cached,
            prompt_tokens,
            ratio,
        )
    else:
        logger.debug(
            "KV prompt cache hit (route={}, model={}, cached_tokens={}).",
            route,
            model,
            cached,
        )


def _build_thinking_stream_kwargs(
    client: AsyncOpenAI,
    *,
    model: str,
    enable_thinking: bool,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build optional reasoning/thought-summary kwargs for streaming chat completions.

    - Always respects ``optional_reasoning_kwargs()``.
    - For Google Gemini OpenAI-compatible endpoints, requests ``include_thoughts=True``
      so thought summaries arrive on ``delta.reasoning_content`` unless the model is
      known to reject it or ``reasoning_effort`` is explicitly ``none``.
    """
    if not enable_thinking:
        return {}

    base_key = _client_base_url_key(client)
    cache_key = (base_key, model.strip().lower())
    if cache_key in _UNSUPPORTED_THINKING_STREAM_MODELS:
        return {}

    kwargs = optional_reasoning_kwargs(reasoning_effort)
    effort_val = str(kwargs.get("reasoning_effort") or "").lower()
    if effort_val == "none":
        return kwargs

    host = (urlparse(base_key).hostname or "").lower()
    if host == "generativelanguage.googleapis.com":
        kwargs["extra_body"] = {
            "google": {
                "thinking_config": {
                    "include_thoughts": True,
                }
            }
        }
    return kwargs


async def create_chat_stream_with_fallback(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
) -> Any:
    """Create a streaming chat completion with automatic zero-error cache & thinking fallback.

    1. Applies provider-appropriate KV prompt-cache hints (OpenAI ``prompt_cache_key``,
       Anthropic/OpenRouter Claude ``cache_control`` breakpoints; untouched for local
       Ollama/vLLM/llama.cpp so native prefix caching runs without errors).
    2. Applies optional reasoning/thought-summary kwargs when enabled.
    3. If a provider rejects cache hints or thinking kwargs with ``BadRequestError``,
       caches the unsupported capability for ``(base_url, model)`` and immediately retries
       cleanly without the rejected parameter.
    """
    base_kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "stream": True,
        "messages": messages,
    }
    if tools:
        base_kwargs["tools"] = tools
        base_kwargs["tool_choice"] = "auto"

    cached_messages, cache_kwargs, cache_applied = apply_provider_prompt_cache_hints(
        client,
        model=model,
        messages=messages,
        prompt_cache_key=prompt_cache_key,
    )
    thinking_kwargs = _build_thinking_stream_kwargs(
        client,
        model=model,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )

    if not thinking_kwargs and not cache_applied:
        return await client.chat.completions.create(**base_kwargs)

    base_key = _client_base_url_key(client)
    model_key = (base_key, model.strip().lower())
    first_kwargs = _merge_request_kwargs(
        {**base_kwargs, "messages": cached_messages},
        _merge_request_kwargs(thinking_kwargs, cache_kwargs),
    )

    try:
        return await client.chat.completions.create(**first_kwargs)
    except BadRequestError as exc:
        # Step 1: If explicit prompt-cache hints were applied, retry without them first
        # (preserves thinking stream when only cache hints were rejected).
        if cache_applied:
            logger.info(
                "Model '%s' rejected prompt-cache parameters (%s); falling back without explicit cache hints.",
                model,
                exc,
            )
            if thinking_kwargs:
                try:
                    stream = await client.chat.completions.create(
                        **base_kwargs, **thinking_kwargs
                    )
                    if base_key:
                        _UNSUPPORTED_PROMPT_CACHE_MODELS.add(model_key)
                    return stream
                except BadRequestError as exc2:
                    if base_key:
                        _UNSUPPORTED_THINKING_STREAM_MODELS.add(model_key)
                    logger.info(
                        "Model '%s' also rejected thinking stream parameters (%s); falling back to standard stream.",
                        model,
                        exc2,
                    )
                    return await client.chat.completions.create(**base_kwargs)

            if base_key:
                _UNSUPPORTED_PROMPT_CACHE_MODELS.add(model_key)
            return await client.chat.completions.create(**base_kwargs)

        # Step 2: Only thinking kwargs were applied -> cache & retry cleanly.
        if base_key:
            _UNSUPPORTED_THINKING_STREAM_MODELS.add(model_key)
        logger.info(
            "Model '%s' rejected thinking stream parameters (%s); falling back to standard stream.",
            model,
            exc,
        )
        return await client.chat.completions.create(**base_kwargs)


def extract_reasoning_delta(delta: Any) -> str | None:
    """Safely extract provider-agnostic reasoning/thought delta text from a stream chunk.

    Supports ``reasoning_content`` (DeepSeek, Gemini OpenAI-compat, vLLM, Ollama, Qwen),
    ``reasoning`` (OpenRouter/proxies), Pydantic ``model_extra``, and structured
    ``reasoning_details`` lists. Never raises on unexpected provider chunk shapes.
    """
    if delta is None:
        return None
    try:
        for attr in ("reasoning_content", "reasoning"):
            val = getattr(delta, attr, None)
            if isinstance(val, str) and val:
                return val

        extra = getattr(delta, "model_extra", None)
        if isinstance(extra, dict):
            for key in ("reasoning_content", "reasoning", "thought"):
                val = extra.get(key)
                if isinstance(val, str) and val:
                    return val

            details = extra.get("reasoning_details")
            if isinstance(details, list):
                pieces: list[str] = []
                for item in details:
                    if isinstance(item, dict):
                        txt = item.get("text") or item.get("summary")
                        if isinstance(txt, str) and txt:
                            pieces.append(txt)
                if pieces:
                    return "".join(pieces)
    except Exception:
        return None
    return None


def _expanded_token_ceiling(current_max_tokens: int) -> int:
    cap = max(1024, int(get_runtime_config().models_active.llm_structured_max_tokens_cap))
    return min(max(current_max_tokens * 3, 2048), cap)


async def parse_structured_completion(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel],
    fallback_system_instruction: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: float = 30.0,
    reasoning_effort: str | None = None,
) -> tuple[BaseModel | None, str]:
    """Model-agnostic structured output call with automatic ``LengthFinishReasonError`` recovery.

    Works identically across non-reasoning models (which stop at EOS immediately) and
    reasoning/thinking models (which consume thinking tokens inside ``max_tokens``):
    1. Calls ``client.chat.completions.parse(..., response_format=response_format)``.
    2. If ``LengthFinishReasonError`` occurs (thinking budget exhausted before JSON finished),
       automatically retries once with an expanded ``max_tokens`` ceiling.
    3. If ``BadRequestError`` occurs (provider rejects ``reasoning_effort`` or strict
       ``json_schema``), retries cleanly via ``json_object`` fallback (also expanding tokens
       once if ``finish_reason == "length"`` with empty/truncated content).
    """
    extra_kwargs = optional_reasoning_kwargs(reasoning_effort)

    async def _attempt_parse(token_limit: int, kwargs: dict[str, Any]) -> tuple[BaseModel | None, str]:
        comp = await client.chat.completions.parse(
            model=model,
            temperature=temperature,
            max_tokens=token_limit,
            timeout=timeout,
            messages=messages,  # type: ignore[arg-type]
            response_format=response_format,
            **kwargs,
        )
        msg = comp.choices[0].message if comp.choices else None
        if msg is None:
            return None, ""
        return getattr(msg, "parsed", None), (getattr(msg, "content", None) or "")

    async def _attempt_json_fallback(token_limit: int) -> tuple[BaseModel | None, str]:
        fallback_messages = [
            {"role": "system", "content": fallback_system_instruction},
            *messages[1:],
        ]
        comp = await client.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=token_limit,
            timeout=timeout,
            messages=fallback_messages,  # type: ignore[arg-type]
            response_format={"type": "json_object"},
        )
        choice = comp.choices[0] if comp.choices else None
        content = (choice.message.content or "") if choice and choice.message else ""
        finish_reason = getattr(choice, "finish_reason", None) if choice else None
        if finish_reason == "length" and token_limit < _expanded_token_ceiling(token_limit):
            expanded = _expanded_token_ceiling(token_limit)
            logger.info(
                "Structured json_object output hit finish_reason='length' at max_tokens=%d; "
                "retrying once with max_tokens=%d.",
                token_limit,
                expanded,
            )
            comp2 = await client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=expanded,
                timeout=timeout,
                messages=fallback_messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
            )
            content = (
                (comp2.choices[0].message.content or "")
                if comp2.choices and comp2.choices[0].message
                else ""
            )
        return None, content

    try:
        return await _attempt_parse(max_tokens, extra_kwargs)
    except LengthFinishReasonError:
        expanded = _expanded_token_ceiling(max_tokens)
        if expanded <= max_tokens:
            raise
        logger.info(
            "Model '%s' hit LengthFinishReasonError at max_tokens=%d; "
            "retrying structured parse with max_tokens=%d.",
            model,
            max_tokens,
            expanded,
        )
        return await _attempt_parse(expanded, extra_kwargs)
    except BadRequestError as exc:
        if extra_kwargs:
            logger.info(
                "Provider rejected reasoning_effort (%s); retrying structured parse without it.",
                exc,
            )
            try:
                return await _attempt_parse(max_tokens, {})
            except LengthFinishReasonError:
                expanded = _expanded_token_ceiling(max_tokens)
                if expanded <= max_tokens:
                    raise
                return await _attempt_parse(expanded, {})
            except BadRequestError:
                pass
        logger.info(
            "Provider rejected strict json_schema (%s); falling back to json_object.",
            exc,
        )
        return await _attempt_json_fallback(max_tokens)
