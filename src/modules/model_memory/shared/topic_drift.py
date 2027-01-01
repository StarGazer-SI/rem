import hashlib
import json
import re

from core.runtime_config import get_runtime_config
from modules.model_memory.shared.schema import (
    DriftHint,
    DriftHintDecision,
    TopicAction,
    TopicCandidate,
    TopicRouterOutput,
)
from utils.tokenizer import count_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ELLIPSIS = "..."

# Detects short/referential replies that depend on the current focus topic
# (e.g. "I approved!", "ok fine", "compare that with Q4", "make it a table").
_ANAPHORIC_TOKENS_RE = re.compile(
    r"\b(?:it|that|this|those|these|them|they|he|she|above|previous|earlier|same|"
    r"continue|proceed|approved?|reject(?:ed)?|ok(?:ay)?|fine|yes|yep|yeah|sure|no|"
    r"nope|go\s+ahead|do\s+it|looks\s+good|sounds\s+good|thanks|thank\s+you|fix\s+it|"
    r"update\s+it|expand|elaborate|more\s+details?|why|how\s+so)\b",
    re.IGNORECASE,
)


# Detects trivial conversational greetings / small talk / pleasantries that should
# never spawn a separate Topic Bucket when an active conversation topic already exists.
_TRIVIAL_SOCIAL_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|yo|sup|hiya|howdy|good\s+(?:morning|afternoon|evening|night))"
    r"(?:[\s,!?.:-]+(?:there|rem|assistant|buddy|mate|bro|man|friend|everyone|team|all|guys))?"
    r"(?:[\s,!?.:-]+(?:how\s+(?:are\s+you|is\s+it\s+going|r\s+u|ya\s+doin(?:g)?)|"
    r"what(?:'s|\s+is|\s+are)?\s+(?:up|new|ya\s+doin(?:g)?|you\s+doing)|"
    r"w(?:hat\s+)?ya\s+doin(?:g)?|u\s+there|are\s+you\s+there))?"
    r"|(?:how\s+(?:are\s+you|is\s+it\s+going|r\s+u)|what(?:'s|\s+is)?\s+up|"
    r"what\s+(?:are\s+you|ya)\s+doin(?:g)?)"
    r"|(?:thanks?(?:\s+you)?(?:\s+(?:so\s+much|a\s+lot|rem))?|ty|thx|appreciate\s+it)"
    r"|(?:ok(?:ay)?|cool|nice|great|got\s+it|alright|sure|bye|goodbye|see\s+ya|gn|gm|lol|lmao|haha+|omw|brb|np)"
    r")[\s!?.]*$",
    re.IGNORECASE,
)

_SUBSTANTIVE_MEMORY_OR_TASK_RE = re.compile(
    r"\b(?:what\s+did\s+i|before|earlier|previous|last\s+(?:message|question|turn)|"
    r"remember|summary|summarize|analyze|compare|explain|document|pdf|file|chart|table|"
    r"report|sql|search|find|policy|code|bug|error|fix|create|write|draft)\b",
    re.IGNORECASE,
)


def is_short_referential_followup(query: str) -> bool:
    """Return True if ``query`` looks like a short confirmation or anaphoric follow-up."""
    cleaned = (query or "").strip()
    if not cleaned:
        return True
    words = cleaned.split()
    if len(words) <= 5:
        return True
    if len(words) <= 14 and bool(_ANAPHORIC_TOKENS_RE.search(cleaned)):
        return True
    return False


def is_trivial_social_turn(query: str) -> bool:
    """Return True for short greetings/check-ins/pleasantries that should not fragment topics."""
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return True
    if len(cleaned.split()) > 10:
        return False
    if _SUBSTANTIVE_MEMORY_OR_TASK_RE.search(cleaned):
        return False
    return bool(_TRIVIAL_SOCIAL_RE.match(cleaned))


class TopicDriftEngine:
    """Pure in-memory referee for Topic Bucket v2 hysteresis, dedup, and brief budgeting."""

    def __init__(
        self,
        active_sticky_threshold: float | None = None,
        return_topic_threshold: float | None = None,
        return_margin: float | None = None,
        dedup_threshold: float | None = None,
        default_max_brief_tokens: int | None = None,
    ) -> None:
        self._active_sticky_override = active_sticky_threshold
        self._return_topic_override = return_topic_threshold
        self._return_margin_override = return_margin
        self._dedup_override = dedup_threshold
        self._default_max_brief_override = default_max_brief_tokens

        for name, val in (
            ("active_sticky_threshold", active_sticky_threshold),
            ("return_topic_threshold", return_topic_threshold),
            ("return_margin", return_margin),
            ("dedup_threshold", dedup_threshold),
        ):
            if val is not None and not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {val}).")
        if default_max_brief_tokens is not None and default_max_brief_tokens < 1:
            raise ValueError(
                f"default_max_brief_tokens must be >= 1 (got {default_max_brief_tokens})."
            )

    @property
    def active_sticky_threshold(self) -> float:
        return (
            self._active_sticky_override
            if self._active_sticky_override is not None
            else get_runtime_config().memory_config.active_sticky_threshold
        )

    @property
    def return_topic_threshold(self) -> float:
        return (
            self._return_topic_override
            if self._return_topic_override is not None
            else get_runtime_config().memory_config.return_topic_threshold
        )

    @property
    def return_margin(self) -> float:
        return (
            self._return_margin_override
            if self._return_margin_override is not None
            else get_runtime_config().memory_config.return_margin
        )

    @property
    def dedup_threshold(self) -> float:
        return (
            self._dedup_override
            if self._dedup_override is not None
            else get_runtime_config().memory_config.dedup_threshold
        )

    @property
    def default_max_brief_tokens(self) -> int:
        return (
            self._default_max_brief_override
            if self._default_max_brief_override is not None
            else get_runtime_config().memory_config.default_max_brief_tokens
        )

    def evaluate_drift(self, candidates: list[TopicCandidate]) -> DriftHint:
        """Compute a deterministic hysteresis hint from up to 4 candidate topics."""
        if not candidates:
            return DriftHint(
                decision=DriftHintDecision.LLM_DECIDE,
                recommended_topic_id=None,
                top_similarity=0.0,
                reason="No existing topic candidates; create initial topic bucket.",
            )

        focus_candidates = [c for c in candidates if c.is_current_focus]
        older_candidates = [c for c in candidates if not c.is_current_focus]

        focus = (
            max(focus_candidates, key=lambda c: c.similarity_score)
            if focus_candidates
            else None
        )
        best_older = (
            max(older_candidates, key=lambda c: c.similarity_score)
            if older_candidates
            else None
        )
        top_similarity = max(c.similarity_score for c in candidates)

        # Back-and-forth return: an older topic strongly matches and clearly beats focus.
        if best_older is not None and best_older.similarity_score >= self.return_topic_threshold:
            focus_score = focus.similarity_score if focus is not None else 0.0
            if focus is None or (best_older.similarity_score - focus_score) >= self.return_margin:
                return DriftHint(
                    decision=DriftHintDecision.UPSERT_EXISTING,
                    recommended_topic_id=best_older.topic_id,
                    top_similarity=top_similarity,
                    reason=(
                        f"Older topic '{best_older.title}' matched strongly "
                        f"({best_older.similarity_score:.2f} vs focus {focus_score:.2f})."
                    ),
                )

        # Hysteresis stickiness: stay on active focus topic to prevent topic thrashing.
        if focus is not None and focus.similarity_score >= self.active_sticky_threshold:
            return DriftHint(
                decision=DriftHintDecision.UPSERT_ACTIVE,
                recommended_topic_id=focus.topic_id,
                top_similarity=top_similarity,
                reason=(
                    f"Active focus topic '{focus.title}' passed sticky threshold "
                    f"({focus.similarity_score:.2f} >= {self.active_sticky_threshold:.2f})."
                ),
            )

        return DriftHint(
            decision=DriftHintDecision.LLM_DECIDE,
            recommended_topic_id=None,
            top_similarity=top_similarity,
            reason=(
                f"Ambiguous drift or new subject (top similarity {top_similarity:.2f}); "
                "deferring topic routing to async Option B Topic Router."
            ),
        )

    def resolve_dedup_routing(
        self,
        output: TopicRouterOutput,
        nearest_existing_topic: TopicCandidate | None,
    ) -> tuple[TopicRouterOutput, bool]:
        """Convert a near-duplicate CREATE_NEW routing decision into UPSERT_EXISTING.

        Because dedup runs during routing (BEFORE compaction), the existing topic's
        summary_brief is NEVER overwritten — the new turn simply appends to its raw block!
        """
        if output.topic_action != TopicAction.CREATE_NEW:
            return output, False
        if nearest_existing_topic is None:
            return output, False
        if nearest_existing_topic.similarity_score < self.dedup_threshold:
            return output, False

        return (
            TopicRouterOutput(
                topic_action=TopicAction.UPSERT_EXISTING,
                target_topic_id=nearest_existing_topic.topic_id,
                topic_title=nearest_existing_topic.title,
                secondary_topic_id=output.secondary_topic_id
                if output.secondary_topic_id != nearest_existing_topic.topic_id
                else None,
                reason=(
                    f"Semantic dedup ({nearest_existing_topic.similarity_score:.2f} >= "
                    f"{self.dedup_threshold:.2f}) routed into existing topic "
                    f"'{nearest_existing_topic.title}'."
                ),
            ),
            True,
        )

    def enforce_brief_budget(
        self,
        summary_brief: str,
        max_tokens: int | None = None,
    ) -> str:
        """Trim a Two-Band Living Topic Brief cleanly at line/sentence/word boundaries."""
        limit = max_tokens if max_tokens is not None else max(self.default_max_brief_tokens, 2000)
        if limit < 1:
            raise ValueError(f"max_tokens must be >= 1 (got {limit}).")

        cleaned = (summary_brief or "").strip()
        if not cleaned or count_tokens(cleaned) <= limit:
            return cleaned

        lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
        if len(lines) > 1:
            kept_lines: list[str] = []
            for line in lines:
                candidate = "\n".join([*kept_lines, line])
                if count_tokens(candidate) <= limit:
                    kept_lines.append(line)
                else:
                    break
            if kept_lines:
                return "\n".join(kept_lines)

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        if len(sentences) > 1:
            kept_sentences: list[str] = []
            for sentence in sentences:
                candidate = " ".join([*kept_sentences, sentence])
                if count_tokens(candidate) <= limit:
                    kept_sentences.append(sentence)
                else:
                    break
            if kept_sentences:
                return " ".join(kept_sentences)

        words = cleaned.split()
        if len(words) > 1:
            low, high = 1, len(words)
            best = ""
            while low <= high:
                mid = (low + high) // 2
                candidate = f"{' '.join(words[:mid])}{_ELLIPSIS}"
                if count_tokens(candidate) <= limit:
                    best = candidate
                    low = mid + 1
                else:
                    high = mid - 1
            if best:
                return best

        low, high = 1, len(cleaned)
        best = ""
        while low <= high:
            mid = (low + high) // 2
            candidate = cleaned[:mid]
            if count_tokens(candidate) <= limit:
                best = candidate
                low = mid + 1
            else:
                high = mid - 1
        return best

    @staticmethod
    def compute_content_hash(
        user_query: str = "",
        assistant_answer: str = "",
        action_note: str | None = None,
        *,
        sender_name: str | None = None,
    ) -> str:
        """Compute a deterministic SHA-256 hex digest for turn deduplication/idempotency."""

        def _norm(value: str | None) -> str:
            if not value:
                return ""
            return value.replace("\r\n", "\n").replace("\r", "\n").strip()

        payload: dict[str, str] = {
            "action": _norm(action_note),
            "assistant": _norm(assistant_answer),
            "user": _norm(user_query),
        }
        if sender_name is not None:
            payload["sender"] = _norm(sender_name)

        canonical = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["TopicDriftEngine", "is_short_referential_followup", "is_trivial_social_turn"]
