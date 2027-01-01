from collections.abc import AsyncIterator
import re
import time
from typing import Any

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import (
    build_prompt_cache_key,
    create_chat_stream_with_fallback,
    extract_reasoning_delta,
    get_llm_client,
    log_prompt_cache_usage,
    optional_reasoning_kwargs,
)
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.shared.schema import MemoryTurnSummary
from modules.router.guardrails.thought_sanitizer import StreamingThoughtSanitizer
from modules.router.guardrails import (
    AUTONOMOUS_TOPIC_CONTINUITY_RULE,
    INTERNAL_NON_DISCLOSURE_RULE,
)
from modules.router.shared.multimodal import (
    DEFAULT_ATTACHMENT_PROMPT,
    build_multimodal_user_content,
    format_inline_documents_section,
)
from modules.router.shared.schema import (
    RouterStreamEvent,
    SnapshotRequest,
    SnapshotResponse,
)
from shares.route_enums import PipelineRoute

_TURN_PREFIX_RE = re.compile(r"\bTurn\s*#\d+\s*:\s*", re.IGNORECASE)

_BASE_INSTRUCTION = (
    "Respond concisely to simple queries (general knowledge, "
    "rephrasing, basic math, advice, etc.). Reply politely to greetings. "
    "When conversation history or summaries exist, use them to "
    "personalize follow-ups; otherwise, respond naturally without "
    "assuming prior context.\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    f"{INTERNAL_NON_DISCLOSURE_RULE}"
)
_FALLBACK_REPLY = "Hello! How can I help you today?"


class SnapshotRouter:
    """Fast direct-reply route capped to 2-3 recent turns of memory (no RAG, no tools)."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        client: AsyncOpenAI | None = None,
        base_instruction: str | None = None,
    ):
        cfg = get_runtime_config()
        snap_cfg = cfg.router_execution.snapshot
        self.client = client if client is not None else get_llm_client()
        self.model_name = (
            model_name if model_name is not None else cfg.models_active.main_llm_model
        )
        self.temperature = temperature if temperature is not None else snap_cfg.temperature
        self.max_tokens = max_tokens if max_tokens is not None else snap_cfg.max_tokens
        self.timeout = timeout if timeout is not None else snap_cfg.timeout_sec
        self.base_instruction = base_instruction or _BASE_INSTRUCTION

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _chat(
        self,
        user_content: str | list[dict[str, Any]],
        instruction: str,
        temperature: float = 0.3,
        has_images: bool = False,
        model_name: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
    ) -> ChatCompletion:
        messages: list[dict[str, Any]] = [{"role": "system", "content": instruction}]
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": user_content})
        return await self.client.chat.completions.create(
            model=model_name or self.model_name,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=messages,
            **optional_reasoning_kwargs(),
        )

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                InternalServerError,
            )
        ),
        wait=wait_random_exponential(min=0.5, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _chat_stream(
        self,
        user_content: str | list[dict[str, Any]],
        instruction: str,
        temperature: float = 0.3,
        has_images: bool = False,
        model_name: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        prompt_cache_key: str | None = None,
    ) -> Any:
        messages: list[dict[str, Any]] = [{"role": "system", "content": instruction}]
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": user_content})
        return await create_chat_stream_with_fallback(
            self.client,
            model=model_name or self.model_name,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=messages,
            enable_thinking=False,
            prompt_cache_key=prompt_cache_key,
        )

    @staticmethod
    def _build_zone2_history_messages(
        recent_turns: list[MemoryTurnSummary] | None = None,
    ) -> list[dict[str, Any]]:
        """Zone 2: Append-only chronological raw user/assistant turns for KV-cache reuse."""
        messages: list[dict[str, Any]] = []
        for turn in (recent_turns or [])[-3:]:
            speaker_type = getattr(turn, "speaker_type", "paired")
            sender_name = (getattr(turn, "sender_name", None) or "").strip()
            q = (turn.user_query or "").strip()
            a = (turn.assistant_answer or "").strip()
            if speaker_type == "human" and q:
                content = f"[{sender_name}]: {q}" if sender_name else q
                messages.append({"role": "user", "content": content})
            elif speaker_type == "assistant" and a:
                messages.append({"role": "assistant", "content": a})
            else:
                if q:
                    messages.append({"role": "user", "content": q})
                if a:
                    messages.append({"role": "assistant", "content": a})
        return messages

    def _build_instruction(self, request: SnapshotRequest) -> str:
        """Zone 1 (Frozen System Prefix): Base directive + custom instructions + frozen topic summary."""
        sections: list[str] = [self.base_instruction]

        custom = (request.custom_instructions or "").strip()
        if custom:
            sections.append(f"Custom Instructions:\n{custom}")

        # Only include frozen conversation_summary (and legacy string summaries when raw recent_turns are absent)
        has_raw_recent = any(
            (t.user_query or t.assistant_answer) for t in (request.recent_turns or [])
        )
        history = self._build_history(
            prev_turn_summaries=None if has_raw_recent else request.prev_turn_summaries,
            conversation_summary=request.conversation_summary,
            recent_turns=None if has_raw_recent else request.recent_turns,
        )
        if history:
            sections.append(f"Earlier Topic Context:\n{history}")

        return "\n\n".join(sections)

    @staticmethod
    def _build_zone3_user_content(request: SnapshotRequest) -> str | list[dict[str, Any]]:
        """Zone 3 (Dynamic Suffix): Optional inline documents + current query & images."""
        inline_docs_block = format_inline_documents_section(request.inline_documents)
        base_query = request.query or DEFAULT_ATTACHMENT_PROMPT
        if request.sender_name and request.sender_name.strip():
            base_query = f"[{request.sender_name.strip()}]: {base_query}"
        combined_text = (
            f"{inline_docs_block}\n\n{base_query}" if inline_docs_block else base_query
        )
        return build_multimodal_user_content(combined_text, request.inline_images)

    async def snapshot(self, request: SnapshotRequest) -> SnapshotResponse:
        """Answer short conversational or direct-image queries quickly."""
        start = time.perf_counter()
        has_images = bool(request.inline_images)
        has_docs = bool(request.inline_documents)

        if not request.query and not has_images and not has_docs:
            return SnapshotResponse(
                model_name=self.model_name,
                model_answer=_FALLBACK_REPLY,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        logger.info("Routed in snapshot. Answering real quick.")
        instruction = self._build_instruction(request)
        history_messages = self._build_zone2_history_messages(request.recent_turns)
        user_content = self._build_zone3_user_content(request)
        active_model = request.model_name or self.model_name

        try:
            chat_kwargs: dict[str, Any] = {
                "user_content": user_content,
                "instruction": instruction,
                "temperature": self.temperature,
                "has_images": has_images,
                "model_name": active_model,
            }
            if history_messages:
                chat_kwargs["history_messages"] = history_messages
            response = await self._chat(**chat_kwargs)
            answer = (
                (response.choices[0].message.content or "").strip()
                if response.choices
                else ""
            ) or _FALLBACK_REPLY
        except Exception as exc:
            logger.error(
                "Snapshot response failed (%s: %s). Returning fallback reply.",
                type(exc).__name__,
                exc,
            )
            answer = _FALLBACK_REPLY

        return SnapshotResponse(
            model_name=active_model,
            model_answer=answer,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def stream_snapshot(
        self,
        request: SnapshotRequest,
    ) -> AsyncIterator[RouterStreamEvent]:
        """Stream snapshot tokens as typed `RouterStreamEvent` events (`token`..., `done`)."""
        start = time.perf_counter()
        has_images = bool(request.inline_images)
        has_docs = bool(request.inline_documents)

        if not request.query and not has_images and not has_docs:
            yield RouterStreamEvent(
                event="token",
                route=PipelineRoute.SNAPSHOT,
                data={"delta": _FALLBACK_REPLY},
            )
            payload = SnapshotResponse(
                model_name=self.model_name,
                model_answer=_FALLBACK_REPLY,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            yield RouterStreamEvent(
                event="done",
                route=PipelineRoute.SNAPSHOT,
                data=payload.model_dump(mode="json"),
            )
            return

        logger.info("Streaming snapshot response.")
        instruction = self._build_instruction(request)
        history_messages = self._build_zone2_history_messages(request.recent_turns)
        user_content = self._build_zone3_user_content(request)
        active_model = request.model_name or self.model_name
        parts: list[str] = []

        try:
            thought_sanitizer = StreamingThoughtSanitizer()
            stream_kwargs: dict[str, Any] = {
                "user_content": user_content,
                "instruction": instruction,
                "temperature": self.temperature,
                "has_images": has_images,
                "model_name": active_model,
            }
            if history_messages:
                stream_kwargs["history_messages"] = history_messages
            cache_key = build_prompt_cache_key(
                "snapshot",
                getattr(request, "user_id", None),
                getattr(request, "conversation_id", None),
            )
            if cache_key:
                stream_kwargs["prompt_cache_key"] = cache_key
            stream = await self._chat_stream(**stream_kwargs)
            async for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    log_prompt_cache_usage(
                        route="snapshot",
                        model=active_model,
                        usage=chunk_usage,
                    )
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                reasoning_raw = extract_reasoning_delta(delta_obj)
                if reasoning_raw:
                    safe_thought = thought_sanitizer.feed(reasoning_raw)
                    if safe_thought:
                        yield RouterStreamEvent(
                            event="thought_delta",
                            route=PipelineRoute.SNAPSHOT,
                            data={"delta": safe_thought},
                        )
                delta = getattr(delta_obj, "content", None) if delta_obj else None
                if delta:
                    tail_thought = thought_sanitizer.flush()
                    if tail_thought:
                        yield RouterStreamEvent(
                            event="thought_delta",
                            route=PipelineRoute.SNAPSHOT,
                            data={"delta": tail_thought},
                        )
                    parts.append(delta)
                    yield RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.SNAPSHOT,
                        data={"delta": delta},
                    )
            tail_thought = thought_sanitizer.flush()
            if tail_thought:
                yield RouterStreamEvent(
                    event="thought_delta",
                    route=PipelineRoute.SNAPSHOT,
                    data={"delta": tail_thought},
                )
        except Exception as exc:
            logger.error(
                "Snapshot stream failed (%s: %s). Falling back safely.",
                type(exc).__name__,
                exc,
            )
            yield RouterStreamEvent(
                event="error",
                route=PipelineRoute.SNAPSHOT,
                data={"message": f"Snapshot stream error: {type(exc).__name__}"},
            )

        answer = "".join(parts).strip()
        if not answer:
            answer = _FALLBACK_REPLY
            yield RouterStreamEvent(
                event="token",
                route=PipelineRoute.SNAPSHOT,
                data={"delta": answer},
            )

        payload = SnapshotResponse(
            model_name=active_model,
            model_answer=answer,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        yield RouterStreamEvent(
            event="done",
            route=PipelineRoute.SNAPSHOT,
            data=payload.model_dump(mode="json"),
        )

    @staticmethod
    def _build_history(
        prev_turn_summaries: list[str] | None,
        conversation_summary: str | None,
        recent_turns: list[MemoryTurnSummary] | None = None,
    ) -> str | None:
        """Build compact history block from optional summary and up to 3 recent turns."""
        parts: list[str] = []

        convo = (
            _TURN_PREFIX_RE.sub("", conversation_summary).strip()
            if conversation_summary
            else ""
        )
        if convo:
            parts.append(f"Earlier context summary: {convo}")

        if recent_turns:
            for turn in recent_turns[-3:]:
                if turn.user_query or turn.assistant_answer:
                    q = (turn.user_query or "").strip()
                    a = (turn.assistant_answer or "").strip()
                    parts.append(f"User: {q} | Assistant: {a}")
                elif turn.summary:
                    parts.append(
                        f"- {_TURN_PREFIX_RE.sub('', turn.summary).strip()}"
                    )
            return "\n".join(parts) if parts else None

        cleaned_turns = [
            _TURN_PREFIX_RE.sub("", t).strip()
            for t in (prev_turn_summaries or [])
            if t and t.strip()
        ][-3:]
        for item in cleaned_turns:
            if item:
                parts.append(f"- {item}")

        return "\n".join(parts) if parts else None
