"""Stage-0 Workspace Engagement Gate powered by ``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``.

Decision hierarchy (anti-nuisance precision-first design):
1. Deterministic absolute ENGAGE overrides (0 ms, bypass DeBERTa):
   - Active ``WAITING_HIL`` response from the assigned user or workspace Admin/Owner.
   - Explicit ``@AI`` / ``@Rem`` mention.
   - Direct reply to an assistant message.
2. Deterministic SILENT suppressions (0 ms, bypass DeBERTa):
   - Channel/thread mode is ``mention_only``.
   - Message explicitly ``@mentions`` another human teammate (without mentioning AI).
   - Direct reply to a human teammate's message.
   - Trivial social chatter / emoji-only / short reactions.
   - Per-stream auto-engage cooldown still active.
3. Zero-Shot NLI Classification (``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``):
   - Receives a compact 3-message speaker-attributed context window + current message.
   - Engages ONLY when entailment probability >= threshold (default ``0.80``, tunable in
     ``runtime_config.router_execution.workspace_engagement``).
   - Fails closed to SILENT if classifier is disabled or unavailable.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import re
import time
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from clients.classifier_client import (
    ZeroShotClassificationResult,
    classify_zero_shot,
)
from core.runtime_config import get_runtime_config
from modules.model_memory.shared.topic_drift import is_trivial_social_turn

_AI_MENTION_RE = re.compile(r"(?:^|\s)@(?:rem|ai|assistant)\b", re.IGNORECASE)
_EMOJI_OR_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)

ClassifierFn = Callable[..., Awaitable[ZeroShotClassificationResult | None]]


def detect_ai_mention(text: str) -> bool:
    """Return True if message text contains an explicit `@rem`, `@ai`, or `@assistant` mention."""
    return bool(_AI_MENTION_RE.search(text or ""))


class EngagementContextMessage(BaseModel):
    """Compact recent channel/thread message providing speaker context to DeBERTa."""

    speaker_type: Literal["human", "assistant", "system"] = "human"
    sender_name: str | None = None
    content: str = ""


class EngagementRequest(BaseModel):
    """Input to ``WorkspaceEngagementClassifier.evaluate``."""

    stream_id: UUID
    message_text: str = Field(default="")
    sender_name: str | None = None
    ai_mode: Literal["auto_assist", "mention_only"] = "auto_assist"
    mentions_ai: bool = False
    has_human_mentions: bool = False
    reply_to_sender_type: Literal["human", "assistant", "system"] | None = None
    has_pending_hil_for_sender: bool = False
    recent_messages: list[EngagementContextMessage] = Field(default_factory=list)


class EngagementDecision(BaseModel):
    """Structured Stage-0 decision indicating whether the AI should join the conversation."""

    engage: bool
    source: Literal[
        "hil_resume",
        "mention",
        "reply_to_ai",
        "mention_only_mode",
        "human_mention_suppressed",
        "reply_to_human_suppressed",
        "trivial_social_suppressed",
        "cooldown_suppressed",
        "deberta_auto",
        "deberta_below_threshold",
        "classifier_unavailable_fail_closed",
        "empty_message",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    latency_ms: float = Field(default=0.0, ge=0.0)


class WorkspaceEngagementClassifier:
    """Precision-first engagement gate combining deterministic overrides with DeBERTa NLI."""

    def __init__(
        self,
        *,
        classifier_fn: ClassifierFn | None = None,
        threshold_override: float | None = None,
        cooldown_sec_override: float | None = None,
        context_window_override: int | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._classifier_fn = classifier_fn or classify_zero_shot
        self._threshold_override = threshold_override
        self._cooldown_sec_override = cooldown_sec_override
        self._context_window_override = context_window_override
        self._clock = clock_fn or time.monotonic
        self._last_auto_engage: dict[UUID, float] = {}

    def _resolve_config(self) -> tuple[float, float, int, str, str, str]:
        cfg = get_runtime_config().router_execution.workspace_engagement
        threshold = (
            self._threshold_override
            if self._threshold_override is not None
            else cfg.auto_engage_threshold
        )
        cooldown = (
            self._cooldown_sec_override
            if self._cooldown_sec_override is not None
            else cfg.cooldown_sec
        )
        window = (
            self._context_window_override
            if self._context_window_override is not None
            else cfg.context_window_messages
        )
        return (
            float(threshold),
            float(cooldown),
            int(window),
            cfg.engage_label,
            cfg.silent_label,
            cfg.hypothesis_template,
        )

    def clear_cooldown(self, stream_id: UUID | None = None) -> None:
        if stream_id is None:
            self._last_auto_engage.clear()
        else:
            self._last_auto_engage.pop(stream_id, None)

    @staticmethod
    def build_classifier_input(
        *,
        current_text: str,
        sender_name: str | None,
        recent_messages: list[EngagementContextMessage],
        window_size: int,
    ) -> str:
        """Format a compact speaker-attributed context window + current message for DeBERTa."""
        lines: list[str] = []
        if window_size > 0 and recent_messages:
            for msg in recent_messages[-window_size:]:
                content = " ".join((msg.content or "").split())[:240]
                if not content or is_trivial_social_turn(content):
                    continue
                if msg.speaker_type == "assistant":
                    label = "Assistant"
                else:
                    label = (msg.sender_name or "Teammate").strip() or "Teammate"
                lines.append(f"[{label}]: {content}")

        cur_clean = " ".join((current_text or "").split())[:600]
        if lines:
            cur_label = (sender_name or "Teammate").strip() or "Teammate"
            lines.append(f"[Current message by {cur_label}]: {cur_clean}")
            return "\n".join(lines)
        return cur_clean

    async def evaluate(self, request: EngagementRequest) -> EngagementDecision:
        start = time.perf_counter()
        cleaned = (request.message_text or "").strip()

        # 1. Absolute ENGAGE triggers (0 ms, bypass mode & DeBERTa)
        if request.has_pending_hil_for_sender:
            return EngagementDecision(
                engage=True,
                source="hil_resume",
                confidence=1.0,
                reason="Pending HIL action assigned to sender or admin.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if request.mentions_ai or detect_ai_mention(cleaned):
            return EngagementDecision(
                engage=True,
                source="mention",
                confidence=1.0,
                reason="Explicit AI mention requires response.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if request.reply_to_sender_type == "assistant":
            return EngagementDecision(
                engage=True,
                source="reply_to_ai",
                confidence=1.0,
                reason="Direct reply to an assistant message.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if not cleaned:
            return EngagementDecision(
                engage=False,
                source="empty_message",
                confidence=1.0,
                reason="Empty message.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        # 2. Deterministic SILENT suppressions (0 ms)
        if request.ai_mode == "mention_only":
            return EngagementDecision(
                engage=False,
                source="mention_only_mode",
                confidence=1.0,
                reason="Channel/thread is configured in mention_only mode.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if request.has_human_mentions:
            return EngagementDecision(
                engage=False,
                source="human_mention_suppressed",
                confidence=1.0,
                reason="Message explicitly @mentions another human teammate.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if request.reply_to_sender_type == "human":
            return EngagementDecision(
                engage=False,
                source="reply_to_human_suppressed",
                confidence=1.0,
                reason="Direct reply to a human teammate message.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        if _EMOJI_OR_PUNCT_ONLY_RE.match(cleaned) or is_trivial_social_turn(cleaned):
            return EngagementDecision(
                engage=False,
                source="trivial_social_suppressed",
                confidence=1.0,
                reason="Trivial social message or emoji reaction suppressed.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        threshold, cooldown_sec, window_size, engage_label, silent_label, template = (
            self._resolve_config()
        )

        if cooldown_sec > 0:
            last_ts = self._last_auto_engage.get(request.stream_id)
            if last_ts is not None and (self._clock() - last_ts) < cooldown_sec:
                return EngagementDecision(
                    engage=False,
                    source="cooldown_suppressed",
                    confidence=1.0,
                    reason=f"Auto-engage cooldown ({cooldown_sec:.0f}s) active for stream.",
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                )

        # 3. Zero-Shot DeBERTa NLI inference
        formatted_input = self.build_classifier_input(
            current_text=cleaned,
            sender_name=request.sender_name,
            recent_messages=request.recent_messages,
            window_size=window_size,
        )
        result = await self._classifier_fn(
            formatted_input,
            [engage_label, silent_label],
            hypothesis_template=template,
            multi_label=False,
        )
        if result is None:
            return EngagementDecision(
                engage=False,
                source="classifier_unavailable_fail_closed",
                confidence=0.0,
                reason="Zero-shot classifier unavailable; failing closed to Mention-Only.",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        engage_prob = result.score_for(engage_label)
        if engage_prob >= threshold:
            self._last_auto_engage[request.stream_id] = self._clock()
            return EngagementDecision(
                engage=True,
                source="deberta_auto",
                confidence=engage_prob,
                reason=(
                    f"DeBERTa NLI score {engage_prob:.3f} >= threshold {threshold:.2f}."
                ),
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        return EngagementDecision(
            engage=False,
            source="deberta_below_threshold",
            confidence=engage_prob,
            reason=f"DeBERTa NLI score {engage_prob:.3f} < threshold {threshold:.2f}.",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


__all__ = [
    "EngagementContextMessage",
    "EngagementDecision",
    "EngagementRequest",
    "WorkspaceEngagementClassifier",
    "detect_ai_mention",
]
