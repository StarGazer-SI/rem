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
    create_chat_stream_with_fallback,
    extract_reasoning_delta,
    get_llm_client,
    optional_reasoning_kwargs,
)
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.personal_chat.schema import MemoryTurnSummary
from modules.personal_chat.agent.thought_sanitizer import StreamingThoughtSanitizer
from modules.router.guardrails import INTERNAL_NON_DISCLOSURE_RULE
from modules.router.personal_chat.multimodal import (
    DEFAULT_ATTACHMENT_PROMPT,
    build_multimodal_user_content,
    format_inline_documents_section,
)
from modules.router.personal_chat.schema import (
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
    ) -> ChatCompletion:
        return await self.client.chat.completions.create(
            model=model_name or self.model_name,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_content},
            ],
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
    ) -> Any:
        return await create_chat_stream_with_fallback(
            self.client,
            model=model_name or self.model_name,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_content},
            ],
            enable_thinking=False,
        )

    def _build_instruction(self, request: SnapshotRequest) -> str:
        sections: list[str] = [_BASE_INSTRUCTION]

        custom = (request.custom_instructions or "").strip()
        if custom:
            sections.append(f"Custom Instructions:\n{custom}")

        history = self._build_history(
            prev_turn_summaries=request.prev_turn_summaries,
            conversation_summary=request.conversation_summary,
            recent_turns=request.recent_turns,
        )
        if history:
            sections.append(f"History:\n{history}")

        inline_docs_block = format_inline_documents_section(request.inline_documents)
        if inline_docs_block:
            sections.append(inline_docs_block)

        return "\n\n".join(sections)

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
        user_content = build_multimodal_user_content(
            request.query or DEFAULT_ATTACHMENT_PROMPT,
            request.inline_images,
        )
        active_model = request.model_name or self.model_name

        try:
            response = await self._chat(
                user_content=user_content,
                instruction=instruction,
                temperature=self.temperature,
                has_images=has_images,
                model_name=active_model,
            )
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
        user_content = build_multimodal_user_content(
            request.query or DEFAULT_ATTACHMENT_PROMPT,
            request.inline_images,
        )
        active_model = request.model_name or self.model_name
        parts: list[str] = []

        try:
            thought_sanitizer = StreamingThoughtSanitizer()
            stream = await self._chat_stream(
                user_content=user_content,
                instruction=instruction,
                temperature=self.temperature,
                has_images=has_images,
                model_name=active_model,
            )
            async for chunk in stream:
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
