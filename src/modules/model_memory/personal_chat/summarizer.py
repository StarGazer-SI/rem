import json
import re
from typing import Any
from uuid import UUID

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client, optional_reasoning_kwargs
from core.runtime_config import get_runtime_config
from core.settings import settings
from modules.model_memory.personal_chat.schema import (
    SummarizerInput,
    SummarizerOutput,
    TopicAction,
    TopicCandidate,
    TopicStructuredFacts,
    TurnSummaryItem,
    TurnToSummarize,
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_SYSTEM_INSTRUCTION = (
    "Compress the batch of uncompacted office chat turns into memory and route them to the right Topic Bucket.\n"
    "Rules:\n"
    "- Emit one 1-2 sentence summary in turn_summaries for EVERY turn_index in turns, preserving exact numbers, dates, filenames, SQL tables, and IDs.\n"
    "- Merge all turns in the batch into updated_summary_brief within max_brief_tokens, prioritizing: key facts, topic-scoped preferences/rules, "
    "decisions/approvals, open items, exact identifiers, superseded corrections (replace stale facts), and active artifacts. "
    "Cite key points with `Turn #N:` (e.g. `Turn #4: Redis lock uses NX EX 30`). Drop filler.\n"
    "- Follow drift_hint unless clearly contradicted; use create_new for a genuinely new subject.\n"
    "- Copy target_topic_id and secondary_topic_id verbatim from candidate_topics or return null; never invent UUIDs. "
    "Set secondary_topic_id only when the batch explicitly bridges two topics."
)


class _StructuredFactsWire(BaseModel):
    """Strict OpenAI json_schema wire model for TopicStructuredFacts (all keys required)."""

    model_config = ConfigDict(extra="forbid")

    key_facts: list[str]
    preferences_rules: list[str]
    decisions_approvals: list[str]
    open_items: list[str]
    exact_identifiers: list[str]
    superseded_facts: list[str]
    active_artifacts: list[str]


class _TurnSummaryWire(BaseModel):
    """Strict OpenAI json_schema wire model for one turn summary in the compacted batch."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(description="Exact turn_index from input turns.")
    summary: str = Field(
        description="1-2 factual sentences preserving exact numbers, dates, filenames, SQL tables, and IDs."
    )


class _SummarizerLLMResponse(BaseModel):
    """Strict OpenAI json_schema wire model passed to `chat.completions.parse(response_format=...)`."""

    model_config = ConfigDict(extra="forbid")

    turn_summaries: list[_TurnSummaryWire] = Field(
        description="One concise summary item for each turn_index in input turns."
    )
    topic_action: TopicAction = Field(
        description="upsert_active, upsert_existing, or create_new."
    )
    target_topic_id: str | None = Field(
        description="Exact UUID copied from candidate_topics, or null when create_new."
    )
    topic_title: str = Field(description="Short clear topic title (<= 160 chars).")
    updated_summary_brief: str = Field(
        description="Compacted Living Topic Brief within max_brief_tokens citing turns as `Turn #N:`."
    )
    updated_structured_facts: _StructuredFactsWire
    secondary_topic_id: str | None = Field(
        description="Optional exact UUID from candidate_topics if bridging two topics, else null."
    )
    secondary_bridge_note: str | None = Field(
        description="Optional 1-sentence note for secondary_topic_id, else null."
    )


class MemorySummarizerEngine:
    """Pure async LLM sub-engine compacting a batch of 1..N uncompacted turns via OpenAI Structured Outputs."""

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        cfg = get_runtime_config()
        m_cfg = cfg.memory_config
        self.client = client if client is not None else get_llm_client()
        self.model_name = (
            model_name if model_name is not None else cfg.models_active.resolved_router_model
        )
        self.temperature = (
            temperature if temperature is not None else m_cfg.summarizer_temperature
        )
        self.max_tokens = (
            max_tokens if max_tokens is not None else m_cfg.summarizer_max_tokens
        )
        self.timeout = (
            timeout if timeout is not None else m_cfg.summarizer_timeout_sec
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
        wait=wait_random_exponential(min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _parse_structured(
        self,
        user_prompt: str,
        *,
        max_tokens_override: int | None = None,
    ) -> Any:
        return await self.client.chat.completions.parse(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=max_tokens_override or self.max_tokens,
            timeout=self.timeout,
            response_format=_SummarizerLLMResponse,
            messages=[
                {"role": "system", "content": _SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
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
        wait=wait_random_exponential(min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _chat_json_fallback(self, user_prompt: str) -> Any:
        schema_keys = ", ".join(_SummarizerLLMResponse.model_fields.keys())
        return await self.client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": f"{_SYSTEM_INSTRUCTION}\nReturn valid JSON with keys: {schema_keys}.",
                },
                {"role": "user", "content": user_prompt},
            ],
        )

    async def summarize(self, input_data: SummarizerInput) -> SummarizerOutput:
        """Compact a batch of 1..N uncompacted turns + candidate topics into a validated SummarizerOutput."""
        user_prompt = self._build_user_prompt(input_data)
        turn_range = f"{input_data.turns[0].turn_index}..{input_data.turns[-1].turn_index}"

        try:
            raw_dict = await self._invoke_llm_for_dict(user_prompt)
            return self._sanitize_and_validate(raw_dict, input_data)
        except Exception as exc:
            logger.warning(
                "MemorySummarizerEngine failed on turns %s (%s: %s). Using deterministic fallback.",
                turn_range,
                type(exc).__name__,
                exc,
            )
            return self._build_fallback_output(input_data)

    async def _invoke_llm_for_dict(self, user_prompt: str) -> dict[str, Any]:
        """Use native Structured Outputs (`parse`), recovering from length truncation or schema rejection."""
        try:
            try:
                completion = await self._parse_structured(user_prompt)
            except LengthFinishReasonError:
                expanded = min(
                    max(self.max_tokens * 2, 3000),
                    max(1024, int(settings.LLM_STRUCTURED_MAX_TOKENS_CAP)),
                )
                if expanded <= self.max_tokens:
                    raise
                logger.info(
                    "Summarizer hit LengthFinishReasonError at max_tokens=%d; retrying with max_tokens=%d.",
                    self.max_tokens,
                    expanded,
                )
                completion = await self._parse_structured(
                    user_prompt,
                    max_tokens_override=expanded,
                )
            message = completion.choices[0].message if completion.choices else None
            if message is None:
                raise ValueError("LLM returned empty choices.")

            parsed_obj = getattr(message, "parsed", None)
            if parsed_obj is not None:
                return (
                    parsed_obj.model_dump()
                    if isinstance(parsed_obj, BaseModel)
                    else dict(parsed_obj)
                )

            raw_content = getattr(message, "content", None)
            if raw_content and raw_content.strip():
                return self._parse_json_payload(raw_content)

            raise ValueError("LLM returned neither parsed object nor JSON content.")
        except BadRequestError as exc:
            logger.warning(
                "Provider rejected json_schema structured output (%s); falling back to json_object.",
                exc,
            )
            completion = await self._chat_json_fallback(user_prompt)
            raw_content = (
                completion.choices[0].message.content
                if completion.choices and completion.choices[0].message
                else None
            )
            if not raw_content or not raw_content.strip():
                raise ValueError("LLM json_object fallback returned empty content.") from exc
            return self._parse_json_payload(raw_content)

    @staticmethod
    def _build_user_prompt(input_data: SummarizerInput) -> str:
        candidates_payload = [
            {
                "topic_id": str(c.topic_id),
                "title": c.title,
                "is_current_focus": c.is_current_focus,
                "similarity_score": round(c.similarity_score, 4),
                "turn_count": c.turn_count,
                "summary_brief": c.summary_brief,
                "structured_facts": c.structured_facts.model_dump(),
            }
            for c in input_data.candidate_topics
        ]
        turns_payload = [
            {
                "turn_index": t.turn_index,
                "user_query": t.user_query,
                "assistant_answer": t.assistant_answer,
                "tool_summary": t.tool_summary,
            }
            for t in input_data.turns
        ]
        payload: dict[str, Any] = {
            "max_brief_tokens": input_data.max_brief_tokens,
            "drift_hint": {
                "decision": input_data.drift_hint.decision.value,
                "recommended_topic_id": (
                    str(input_data.drift_hint.recommended_topic_id)
                    if input_data.drift_hint.recommended_topic_id is not None
                    else None
                ),
                "top_similarity": round(input_data.drift_hint.top_similarity, 4),
                "reason": input_data.drift_hint.reason,
            },
            "candidate_topics": candidates_payload,
            "turns": turns_payload,
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _parse_json_payload(raw_content: str) -> dict[str, Any]:
        cleaned = _JSON_FENCE_RE.sub("", raw_content.strip()).strip()
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Summarizer JSON output must be an object.")
        return data

    @staticmethod
    def _parse_valid_candidate_uuid(
        raw_id: Any,
        valid_by_id: dict[UUID, TopicCandidate],
    ) -> UUID | None:
        if raw_id is None or raw_id == "":
            return None
        try:
            parsed = UUID(str(raw_id).strip())
        except (ValueError, AttributeError, TypeError):
            return None
        return parsed if parsed in valid_by_id else None

    def _sanitize_turn_summaries(
        self,
        raw_items: Any,
        input_turns: list[TurnToSummarize],
    ) -> list[dict[str, Any]]:
        """Keep only valid input turn_indices and backfill any turn omitted by the LLM."""
        expected_by_index = {t.turn_index: t for t in input_turns}
        parsed_by_index: dict[int, str] = {}

        if isinstance(raw_items, list):
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                idx = item.get("turn_index")
                summary = str(item.get("summary") or "").strip()
                if isinstance(idx, int) and idx in expected_by_index and summary:
                    parsed_by_index.setdefault(idx, summary)

        sanitized: list[dict[str, Any]] = []
        for turn in input_turns:
            summary = parsed_by_index.get(turn.turn_index) or self._extractive_turn_summary(turn)
            sanitized.append({"turn_index": turn.turn_index, "summary": summary})
        return sanitized

    def _sanitize_and_validate(
        self,
        raw_data: dict[str, Any],
        input_data: SummarizerInput,
    ) -> SummarizerOutput:
        data = dict(raw_data)
        valid_by_id: dict[UUID, TopicCandidate] = {
            c.topic_id: c for c in input_data.candidate_topics
        }
        focus_candidate = next(
            (c for c in input_data.candidate_topics if c.is_current_focus),
            None,
        )

        # Guarantee 1-to-1 coverage of every turn_index in the batch
        data["turn_summaries"] = self._sanitize_turn_summaries(
            data.get("turn_summaries"),
            input_data.turns,
        )

        raw_action = (
            data["topic_action"].value
            if isinstance(data.get("topic_action"), TopicAction)
            else str(data.get("topic_action", "")).strip().lower()
        )
        try:
            action = TopicAction(raw_action)
        except ValueError:
            action = (
                TopicAction.UPSERT_ACTIVE
                if focus_candidate is not None
                else TopicAction.CREATE_NEW
            )
        data["topic_action"] = action

        # Sanitize target_topic_id against real candidate UUIDs
        valid_target = self._parse_valid_candidate_uuid(
            data.get("target_topic_id"), valid_by_id
        )
        if action in (TopicAction.UPSERT_ACTIVE, TopicAction.UPSERT_EXISTING):
            if valid_target is None:
                hint_id = input_data.drift_hint.recommended_topic_id
                if hint_id is not None and hint_id in valid_by_id:
                    valid_target = hint_id
                elif action == TopicAction.UPSERT_ACTIVE and focus_candidate is not None:
                    valid_target = focus_candidate.topic_id
                else:
                    action = TopicAction.CREATE_NEW
                    data["topic_action"] = action
            data["target_topic_id"] = valid_target
        else:
            data["target_topic_id"] = None

        # Sanitize secondary_topic_id against real candidate UUIDs
        valid_secondary = self._parse_valid_candidate_uuid(
            data.get("secondary_topic_id"), valid_by_id
        )
        if valid_secondary is None or valid_secondary == data["target_topic_id"]:
            data["secondary_topic_id"] = None
            data["secondary_bridge_note"] = None
        else:
            data["secondary_topic_id"] = valid_secondary

        raw_title = str(data.get("topic_title") or "").strip()
        if not raw_title:
            if valid_target is not None and valid_target in valid_by_id:
                raw_title = valid_by_id[valid_target].title
            else:
                raw_title = self._derive_title_from_query(input_data.turns[0].user_query)
        data["topic_title"] = raw_title[:160]

        if data.get("updated_structured_facts") is None:
            data["updated_structured_facts"] = TopicStructuredFacts().model_dump()

        return SummarizerOutput.model_validate(data)

    def _build_fallback_output(self, input_data: SummarizerInput) -> SummarizerOutput:
        """Deterministic extractive fallback covering every turn in the batch."""
        fallback_items = [
            TurnSummaryItem(
                turn_index=t.turn_index,
                summary=self._extractive_turn_summary(t),
            )
            for t in input_data.turns
        ]
        bullets = "\n".join(
            f"- Turn #{item.turn_index}: {item.summary}" for item in fallback_items
        )

        valid_by_id = {c.topic_id: c for c in input_data.candidate_topics}
        focus = next((c for c in input_data.candidate_topics if c.is_current_focus), None)
        hint_id = input_data.drift_hint.recommended_topic_id

        target: TopicCandidate | None = None
        if hint_id is not None and hint_id in valid_by_id:
            target = valid_by_id[hint_id]
        elif focus is not None:
            target = focus

        if target is not None:
            action = (
                TopicAction.UPSERT_ACTIVE
                if target.is_current_focus
                else TopicAction.UPSERT_EXISTING
            )
            prefix = target.summary_brief.strip()
            updated_brief = f"{prefix}\n{bullets}" if prefix else bullets
            return SummarizerOutput(
                turn_summaries=fallback_items,
                topic_action=action,
                target_topic_id=target.topic_id,
                topic_title=target.title,
                updated_summary_brief=updated_brief,
                updated_structured_facts=target.structured_facts,
            )

        return SummarizerOutput(
            turn_summaries=fallback_items,
            topic_action=TopicAction.CREATE_NEW,
            target_topic_id=None,
            topic_title=self._derive_title_from_query(input_data.turns[0].user_query),
            updated_summary_brief=bullets,
            updated_structured_facts=TopicStructuredFacts(),
        )

    @classmethod
    def _extractive_turn_summary(cls, turn: TurnToSummarize) -> str:
        q_clip = cls._clip_sentence(turn.user_query, max_chars=120)
        a_clip = cls._clip_sentence(turn.assistant_answer, max_chars=160)
        return f"User asked: {q_clip} Assistant replied: {a_clip}"

    @staticmethod
    def _clip_sentence(text: str, max_chars: int) -> str:
        compact = " ".join(text.split())
        if len(compact) <= max_chars:
            return compact
        return f"{compact[: max_chars - 3].rstrip()}..."

    @staticmethod
    def _derive_title_from_query(query: str) -> str:
        words = query.strip().split()
        title = " ".join(words[:7]).strip(" ?!.,;:")
        return title[:80] if title else "General Discussion"


__all__ = ["MemorySummarizerEngine"]
