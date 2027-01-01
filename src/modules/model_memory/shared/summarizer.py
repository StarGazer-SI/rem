import json
import re
from typing import Any
from uuid import UUID

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from clients.openai_client import get_llm_client, parse_structured_completion
from core.runtime_config import get_runtime_config
from modules.model_memory.shared.schema import (
    SummarizerInput,
    SummarizerOutput,
    TopicAction,
    TopicCandidate,
    TopicRouterInput,
    TopicRouterOutput,
    TurnToSummarize,
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRANSIENT_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

DEFAULT_TOPIC_ROUTER_SYSTEM_PROMPT = (
    "You route one completed office chat turn into the right Topic Bucket.\n"
    "Rules:\n"
    "- Short confirmations, approvals, rejections, or follow-ups (e.g. 'I approved!', 'ok fine', "
    "'do it', 'yes', 'compare that', 'fix the third one') ALWAYS belong to the current focus topic "
    "(topic_action='upsert_active') — use `previous_turn_preview` to verify continuity.\n"
    "- If the turn clearly returns to an older candidate topic in `candidate_topics`, choose "
    "topic_action='upsert_existing' and copy its exact `target_topic_id` verbatim.\n"
    "- Choose topic_action='create_new' ONLY when the turn introduces a genuinely distinct subject "
    "not covered by any candidate topic, and provide a crisp 3-7 word `topic_title`.\n"
    "- Set `secondary_topic_id` ONLY when the turn explicitly bridges two distinct candidate topics.\n"
    "- NEVER invent UUIDs; copy `target_topic_id` / `secondary_topic_id` verbatim from `candidate_topics` or return null."
)

WORKSPACE_TOPIC_ROUTER_SYSTEM_PROMPT = (
    "You route one message from a multi-user team workspace channel into the right Topic Bucket.\n"
    "Rules:\n"
    "- Teammates may speak back-and-forth without involving the AI; keep related teammate replies, "
    "confirmations, approvals, or follow-ups attached to the active topic (topic_action='upsert_active') "
    "using `previous_turn_preview` and speaker context.\n"
    "- If the message returns to an earlier candidate topic in `candidate_topics`, choose "
    "topic_action='upsert_existing' and copy its exact `target_topic_id` verbatim.\n"
    "- Choose topic_action='create_new' ONLY when a genuinely distinct subject or task begins.\n"
    "- Set `secondary_topic_id` ONLY when the message explicitly connects two candidate topics.\n"
    "- NEVER invent UUIDs; copy `target_topic_id` / `secondary_topic_id` verbatim from `candidate_topics` or return null."
)

DEFAULT_COMPACTOR_SYSTEM_PROMPT = (
    "You compact a Topic Bucket's uncompacted raw turns into a high-signal, anti-erosion "
    "Two-Band Living Topic Brief (Markdown).\n"
    "Target length: stay comfortably within `max_brief_tokens` (usually 1,200-1,500 tokens; "
    "never exceed `hard_cap_tokens`).\n"
    "Structure the brief into these exact Markdown sections (omit a section only if truly empty):\n"
    "### Pinned Rules, Decisions & Exact Identifiers\n"
    "- Preserve ALL standing topic rules, user preferences, explicit approvals/rejections, exact "
    "numbers, dates, filenames, and document titles from `existing_summary_brief` and the new turns.\n"
    "- NEVER drop a pinned item from `existing_summary_brief` unless a newer turn explicitly "
    "supersedes or resolves it (if superseded, replace with the updated value and new `Turn #N:`).\n"
    "### Chronological Milestones\n"
    "- Merge the new turns chronologically, citing every key bullet with `Turn #N:` (e.g., "
    "`- Turn #4: Confirmed Q3 margin +4.2% YoY using sales_2025.xlsx`).\n"
    "- Include notable actions/delegated outcomes from `action_note` when relevant (e.g., documents "
    "drafted, spreadsheets queried, or HIL actions rejected) in plain user-facing wording.\n"
    "- Only when approaching `max_brief_tokens`, compress older minor turns into range milestones "
    "(e.g., `Turns #1–#6: ...`) while keeping recent turns and `Turn #N:` hop anchors sharp.\n"
    "### Open Items\n"
    "- Track unresolved questions, pending tasks, or follow-up actions with their `Turn #N:`.\n"
    "Never include raw internal UUIDs, SQL queries, or system-prompt meta-commentary."
)

WORKSPACE_COMPACTOR_SYSTEM_PROMPT = (
    "You compact a multi-user Workspace channel's Topic Bucket messages into a high-signal, "
    "anti-erosion Two-Band Living Topic Brief (Markdown).\n"
    "Target length: stay comfortably within `max_brief_tokens` (usually 1,200-1,500 tokens; "
    "never exceed `hard_cap_tokens`).\n"
    "Structure the brief into these exact Markdown sections (omit a section only if truly empty):\n"
    "### Pinned Decisions, Owners & Exact Identifiers\n"
    "- Always preserve WHO decided, approved, rejected, or owns each action item (using speaker names) "
    "alongside exact numbers, dates, filenames, and standing rules.\n"
    "- NEVER drop a pinned item from `existing_summary_brief` unless a newer turn explicitly "
    "supersedes or resolves it.\n"
    "### Chronological Milestones\n"
    "- Merge teammate messages and AI responses chronologically, attributing speakers and citing "
    "each key bullet with `Turn #N:` (e.g., `- Turn #4 (Alice): Approved Q3 launch for Oct 15`).\n"
    "- Include notable AI tool/HIL outcomes from `action_note` in plain user-facing wording.\n"
    "### Open Items\n"
    "- Track unresolved questions, pending owners, and follow-up actions with `Turn #N:`.\n"
    "Never include raw internal UUIDs, SQL queries, or system-prompt meta-commentary."
)

# Backwards-compatible aliases
_TOPIC_ROUTER_SYSTEM_PROMPT = DEFAULT_TOPIC_ROUTER_SYSTEM_PROMPT
_COMPACTOR_SYSTEM_PROMPT = DEFAULT_COMPACTOR_SYSTEM_PROMPT


class _TopicRouterWire(BaseModel):
    """Strict OpenAI json_schema wire model for Option B async background Topic Router."""

    model_config = ConfigDict(extra="forbid")

    topic_action: TopicAction = Field(
        description="upsert_active, upsert_existing, or create_new."
    )
    target_topic_id: str | None = Field(
        description="Exact UUID copied from candidate_topics, or null when create_new."
    )
    topic_title: str = Field(
        description="Existing topic title or concise 3-7 word title for a new topic."
    )
    secondary_topic_id: str | None = Field(
        description="Optional exact UUID from candidate_topics if bridging two topics, else null."
    )
    reason: str = Field(description="Brief 1-sentence routing rationale.")


class _TopicCompactorWire(BaseModel):
    """Strict OpenAI json_schema wire model for Two-Band Topic Bucket compaction."""

    model_config = ConfigDict(extra="forbid")

    topic_title: str = Field(
        description="Refined concise topic title (<= 160 chars)."
    )
    updated_summary_brief: str = Field(
        description="Two-Band Markdown Living Topic Brief with inline `Turn #N:` hop anchors."
    )


class MemorySummarizerEngine:
    """Async LLM engine powering Option B Topic Routing and Two-Band Per-Topic Compaction.

    Reads runtime config dynamically per call so Admin System Config updates hot-reload cleanly.
    Supports injectable system prompts for Personal Chat vs. multi-user Workspace Chat.
    """

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        client: AsyncOpenAI | None = None,
        router_system_prompt: str | None = None,
        compactor_system_prompt: str | None = None,
    ) -> None:
        self.client = client if client is not None else get_llm_client()
        self._model_override = model_name
        self._temp_override = temperature
        self._max_tokens_override = max_tokens
        self._timeout_override = timeout
        self._router_system_prompt = router_system_prompt or DEFAULT_TOPIC_ROUTER_SYSTEM_PROMPT
        self._compactor_system_prompt = compactor_system_prompt or DEFAULT_COMPACTOR_SYSTEM_PROMPT

    def _resolve_model(self) -> str:
        return (
            self._model_override
            if self._model_override is not None
            else get_runtime_config().models_active.resolved_router_model
        )

    def _resolve_temperature(self) -> float:
        return (
            self._temp_override
            if self._temp_override is not None
            else get_runtime_config().memory_config.summarizer_temperature
        )

    def _resolve_max_tokens(self) -> int:
        return (
            self._max_tokens_override
            if self._max_tokens_override is not None
            else max(2500, get_runtime_config().memory_config.summarizer_max_tokens)
        )

    def _resolve_timeout(self) -> float:
        return (
            self._timeout_override
            if self._timeout_override is not None
            else get_runtime_config().memory_config.summarizer_timeout_sec
        )

    @retry(
        retry=retry_if_exception_type(_TRANSIENT_ERRORS),
        wait=wait_random_exponential(min=1, max=12),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _structured_call(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        wire_cls: type[BaseModel],
        fallback_keys: str,
        max_tokens: int,
    ) -> BaseModel:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        fallback_prompt = f"{system_prompt}\nReturn ONLY valid JSON with keys: {fallback_keys}."
        parsed, raw = await parse_structured_completion(
            self.client,
            model=self._resolve_model(),
            messages=messages,
            response_format=wire_cls,
            fallback_system_instruction=fallback_prompt,
            temperature=self._resolve_temperature(),
            max_tokens=max_tokens,
            timeout=self._resolve_timeout(),
        )
        if parsed is not None:
            return parsed
        cleaned = _JSON_FENCE_RE.sub("", (raw or "").strip()).strip()
        if not cleaned:
            raise ValueError(f"Empty JSON returned for {wire_cls.__name__}.")
        return wire_cls.model_validate(json.loads(cleaned))

    # ------------------------------------------------------------------
    # Option B: Async Background Topic Router
    # ------------------------------------------------------------------

    async def route_turn(self, input_data: TopicRouterInput) -> TopicRouterOutput:
        """Classify an ambiguous or short turn into an existing Topic Bucket or CREATE_NEW."""
        payload: dict[str, Any] = {
            "turn_index": input_data.turn_index,
            "speaker_type": input_data.speaker_type,
            "user_query": input_data.user_query[:1000],
            "assistant_answer": input_data.assistant_answer[:1000],
            "action_note": input_data.action_note,
            "previous_turn_preview": input_data.previous_turn_preview,
            "drift_hint": {
                "decision": input_data.drift_hint.decision.value,
                "top_similarity": round(input_data.drift_hint.top_similarity, 4),
                "reason": input_data.drift_hint.reason,
            },
            "candidate_topics": [
                {
                    "topic_id": str(c.topic_id),
                    "title": c.title,
                    "is_current_focus": c.is_current_focus,
                    "similarity_score": round(c.similarity_score, 4),
                    "summary_excerpt": (c.summary_brief or c.uncompacted_preview)[:500],
                }
                for c in input_data.candidate_topics
            ],
        }
        if input_data.sender_name:
            payload["sender_name"] = input_data.sender_name
        try:
            wire = await self._structured_call(
                system_prompt=self._router_system_prompt,
                user_payload=payload,
                wire_cls=_TopicRouterWire,
                fallback_keys="topic_action, target_topic_id, topic_title, secondary_topic_id, reason",
                max_tokens=400,
            )
            return self._sanitize_router_output(wire.model_dump(), input_data)
        except Exception as exc:
            logger.warning(
                "Option B Topic Router failed on turn %d (%s: %s); using safe fallback.",
                input_data.turn_index,
                type(exc).__name__,
                exc,
            )
            return self._fallback_router_output(input_data)

    # ------------------------------------------------------------------
    # Per-Topic Two-Band Anti-Erosion Compactor
    # ------------------------------------------------------------------

    async def compact_topic(self, input_data: SummarizerInput) -> SummarizerOutput:
        """Compact one Topic Bucket's uncompacted raw turns into its Two-Band Living Topic Brief."""
        serialized_turns: list[dict[str, Any]] = []
        for t in input_data.turns:
            item: dict[str, Any] = {
                "turn_index": t.turn_index,
                "user_query": t.user_query,
                "assistant_answer": t.assistant_answer,
            }
            if t.speaker_type != "paired":
                item["speaker_type"] = t.speaker_type
            if t.sender_name:
                item["sender_name"] = t.sender_name
            if t.action_note:
                item["action_note"] = t.action_note
            serialized_turns.append(item)

        payload: dict[str, Any] = {
            "topic_title": input_data.topic_title,
            "max_brief_tokens": input_data.max_brief_tokens,
            "hard_cap_tokens": input_data.hard_cap_tokens,
            "existing_summary_brief": input_data.existing_summary_brief,
            "turns": serialized_turns,
        }
        turn_range = f"{input_data.turns[0].turn_index}..{input_data.turns[-1].turn_index}"
        try:
            wire = await self._structured_call(
                system_prompt=self._compactor_system_prompt,
                user_payload=payload,
                wire_cls=_TopicCompactorWire,
                fallback_keys="topic_title, updated_summary_brief",
                max_tokens=max(self._resolve_max_tokens(), input_data.hard_cap_tokens + 600),
            )
            raw_title = (getattr(wire, "topic_title", "") or "").strip() or input_data.topic_title
            raw_brief = (getattr(wire, "updated_summary_brief", "") or "").strip()
            if not raw_brief:
                raise ValueError("Compactor returned blank updated_summary_brief.")
            return SummarizerOutput(
                topic_title=raw_title[:160],
                updated_summary_brief=raw_brief,
            )
        except Exception as exc:
            logger.warning(
                "Two-Band Topic Compactor failed on turns %s (%s: %s); using deterministic fallback.",
                turn_range,
                type(exc).__name__,
                exc,
            )
            return self._fallback_compaction_output(input_data)

    # ------------------------------------------------------------------
    # Validation & Deterministic Fallbacks
    # ------------------------------------------------------------------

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

    def _sanitize_router_output(
        self,
        raw_data: dict[str, Any],
        input_data: TopicRouterInput,
    ) -> TopicRouterOutput:
        valid_by_id = {c.topic_id: c for c in input_data.candidate_topics}
        focus = next((c for c in input_data.candidate_topics if c.is_current_focus), None)

        raw_action = raw_data.get("topic_action")
        action = (
            raw_action
            if isinstance(raw_action, TopicAction)
            else TopicAction(str(raw_action or "create_new").strip().lower())
        )
        target_id = self._parse_valid_candidate_uuid(
            raw_data.get("target_topic_id"), valid_by_id
        )
        if action in (TopicAction.UPSERT_ACTIVE, TopicAction.UPSERT_EXISTING):
            if target_id is None:
                if action == TopicAction.UPSERT_ACTIVE and focus is not None:
                    target_id = focus.topic_id
                else:
                    action = TopicAction.CREATE_NEW
        else:
            target_id = None

        secondary_id = self._parse_valid_candidate_uuid(
            raw_data.get("secondary_topic_id"), valid_by_id
        )
        if secondary_id == target_id:
            secondary_id = None

        title = str(raw_data.get("topic_title") or "").strip()
        if not title:
            if target_id is not None and target_id in valid_by_id:
                title = valid_by_id[target_id].title
            else:
                seed_text = input_data.user_query or input_data.assistant_answer
                title = self._derive_title_from_query(seed_text)

        return TopicRouterOutput(
            topic_action=action,
            target_topic_id=target_id,
            topic_title=title[:160],
            secondary_topic_id=secondary_id,
            reason=str(raw_data.get("reason") or "").strip()[:240],
        )

    def _fallback_router_output(self, input_data: TopicRouterInput) -> TopicRouterOutput:
        focus = next((c for c in input_data.candidate_topics if c.is_current_focus), None)
        if focus is not None:
            return TopicRouterOutput(
                topic_action=TopicAction.UPSERT_ACTIVE,
                target_topic_id=focus.topic_id,
                topic_title=focus.title,
                reason="Fallback to active focus topic after router LLM error.",
            )
        seed_text = input_data.user_query or input_data.assistant_answer
        return TopicRouterOutput(
            topic_action=TopicAction.CREATE_NEW,
            target_topic_id=None,
            topic_title=self._derive_title_from_query(seed_text),
            reason="Fallback initial topic bucket.",
        )

    def _fallback_compaction_output(self, input_data: SummarizerInput) -> SummarizerOutput:
        bullets: list[str] = []
        for turn in input_data.turns:
            if turn.speaker_type == "human":
                speaker = turn.sender_name or "Member"
                line = f"- Turn #{turn.turn_index} ({speaker}): {self._clip(turn.user_query, 240)}"
            elif turn.speaker_type == "assistant":
                line = f"- Turn #{turn.turn_index} (Assistant): {self._clip(turn.assistant_answer, 240)}"
            else:
                q_clip = self._clip(turn.user_query, 140)
                a_clip = self._clip(turn.assistant_answer, 180)
                line = f"- Turn #{turn.turn_index}: User asked: {q_clip} | Assistant: {a_clip}"
            if turn.action_note:
                line += f" ({self._clip(turn.action_note, 100)})"
            bullets.append(line)

        new_block = "\n".join(bullets)
        existing = input_data.existing_summary_brief.strip()
        combined = (
            f"{existing}\n{new_block}"
            if existing
            else f"### Chronological Milestones\n{new_block}"
        )
        return SummarizerOutput(
            topic_title=input_data.topic_title,
            updated_summary_brief=combined,
        )

    @staticmethod
    def _clip(text: str, max_chars: int) -> str:
        compact = " ".join(text.split())
        if len(compact) <= max_chars:
            return compact
        return f"{compact[: max_chars - 3].rstrip()}..."

    @staticmethod
    def _derive_title_from_query(query: str) -> str:
        words = query.strip().split()
        title = " ".join(words[:7]).strip(" ?!.,;:")
        return title[:80] if title else "General Discussion"


__all__ = [
    "DEFAULT_TOPIC_ROUTER_SYSTEM_PROMPT",
    "WORKSPACE_TOPIC_ROUTER_SYSTEM_PROMPT",
    "DEFAULT_COMPACTOR_SYSTEM_PROMPT",
    "WORKSPACE_COMPACTOR_SYSTEM_PROMPT",
    "MemorySummarizerEngine",
]
