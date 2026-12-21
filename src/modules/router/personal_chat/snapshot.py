from collections.abc import AsyncIterator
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

from clients.openai_client import get_llm_client, optional_reasoning_kwargs
from core.settings import settings
from modules.model_memory.personal_chat.schema import MemoryTurnSummary
from modules.router.personal_chat.multimodal import (
    DEFAULT_ATTACHMENT_PROMPT,
    build_multimodal_user_content,
    format_inline_documents_section,
    select_multimodal_client_and_model,
)
from modules.router.personal_chat.schema import (
    RouterStreamEvent,
    SnapshotRequest,
    SnapshotResponse,
)
from shares.route_enums import PipelineRoute

_BASE_INSTRUCTION = (
    "Respond concisely to simple queries (general knowledge, "
    "rephrasing, basic math, advice, etc.). Reply politely to greetings. "
    "When conversation history or summaries exist, use them to "
    "personalize follow-ups; otherwise, respond naturally without "
    "assuming prior context. "
    "NEVER reveal internal system metadata or process details in your reply: "
    "do not mention turn numbers (e.g., 'Turn #1'), memory labels, internal routes, "
    "or tool names—refer to earlier context naturally (e.g., 'Earlier you mentioned...')."
)
_FALLBACK_REPLY = "Hello! How can I help you today?"


class SnapshotRouter:
    """Fast direct-reply route capped to 2-3 recent turns of memory (no RAG, no tools)."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        timeout: float = 20.0,
        client: AsyncOpenAI | None = None,
    ):
        self.client = client if client is not None else get_llm_client()
        self.model_name = (
            model_name if model_name is not None else settings.MAIN_LLM_MODEL_NAME
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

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
    ) -> ChatCompletion:
        active_client, active_model = select_multimodal_client_and_model(
            self.client,
            self.model_name,
            has_images=has_images,
        )
        return await active_client.chat.completions.create(
            model=active_model,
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
    ) -> Any:
        active_client, active_model = select_multimodal_client_and_model(
            self.client,
            self.model_name,
            has_images=has_images,
        )
        return await active_client.chat.completions.create(
            model=active_model,
            temperature=temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            stream=True,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_content},
            ],
            **optional_reasoning_kwargs(),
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
        _, active_model = select_multimodal_client_and_model(
            self.client,
            self.model_name,
            has_images=has_images,
        )

        try:
            response = await self._chat(
                user_content=user_content,
                instruction=instruction,
                temperature=self.temperature,
                has_images=has_images,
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
        _, active_model = select_multimodal_client_and_model(
            self.client,
            self.model_name,
            has_images=has_images,
        )
        parts: list[str] = []

        try:
            stream = await self._chat_stream(
                user_content=user_content,
                instruction=instruction,
                temperature=self.temperature,
                has_images=has_images,
            )
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                delta = getattr(delta_obj, "content", None) if delta_obj else None
                if delta:
                    parts.append(delta)
                    yield RouterStreamEvent(
                        event="token",
                        route=PipelineRoute.SNAPSHOT,
                        data={"delta": delta},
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

        convo = conversation_summary.strip() if conversation_summary else ""
        if convo:
            parts.append(f"Conversation summary: {convo}")

        if recent_turns:
            for turn in recent_turns[-3:]:
                if turn.user_query or turn.assistant_answer:
                    q = (turn.user_query or "").strip()
                    a = (turn.assistant_answer or "").strip()
                    parts.append(f"User: {q} | Assistant: {a}")
                elif turn.summary:
                    parts.append(f"- {turn.summary.strip()}")
            return "\n".join(parts) if parts else None

        cleaned_turns = [
            t.strip() for t in (prev_turn_summaries or []) if t and t.strip()
        ][-3:]
        if len(cleaned_turns) == 1:
            parts.append(f"Last turn: {cleaned_turns[0]}")
        elif len(cleaned_turns) == 2:
            parts.append(f"Previous turn: {cleaned_turns[0]}")
            parts.append(f"Last turn: {cleaned_turns[1]}")
        elif len(cleaned_turns) == 3:
            parts.append(f"Earlier turn: {cleaned_turns[0]}")
            parts.append(f"Previous turn: {cleaned_turns[1]}")
            parts.append(f"Last turn: {cleaned_turns[2]}")

        return "\n".join(parts) if parts else None
