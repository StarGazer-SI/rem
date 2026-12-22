import hashlib
import json
import re

from core.runtime_config import get_runtime_config
from modules.model_memory.personal_chat.schema import (
    DriftHint,
    DriftHintDecision,
    SummarizerOutput,
    TopicAction,
    TopicCandidate,
)
from utils.tokenizer import count_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ELLIPSIS = "..."


class TopicDriftEngine:
    """Pure in-memory referee for Topic Bucket hysteresis, semantic dedup, and brief budgeting."""

    def __init__(
        self,
        active_sticky_threshold: float | None = None,
        return_topic_threshold: float | None = None,
        return_margin: float | None = None,
        dedup_threshold: float | None = None,
        default_max_brief_tokens: int | None = None,
    ) -> None:
        m_cfg = get_runtime_config().memory_config
        active_sticky_threshold = (
            active_sticky_threshold
            if active_sticky_threshold is not None
            else m_cfg.active_sticky_threshold
        )
        return_topic_threshold = (
            return_topic_threshold
            if return_topic_threshold is not None
            else m_cfg.return_topic_threshold
        )
        return_margin = (
            return_margin if return_margin is not None else m_cfg.return_margin
        )
        dedup_threshold = (
            dedup_threshold if dedup_threshold is not None else m_cfg.dedup_threshold
        )
        default_max_brief_tokens = (
            default_max_brief_tokens
            if default_max_brief_tokens is not None
            else m_cfg.default_max_brief_tokens
        )
        for name, val in (
            ("active_sticky_threshold", active_sticky_threshold),
            ("return_topic_threshold", return_topic_threshold),
            ("return_margin", return_margin),
            ("dedup_threshold", dedup_threshold),
        ):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {val}).")
        if default_max_brief_tokens < 1:
            raise ValueError(
                f"default_max_brief_tokens must be >= 1 (got {default_max_brief_tokens})."
            )

        self.active_sticky_threshold = active_sticky_threshold
        self.return_topic_threshold = return_topic_threshold
        self.return_margin = return_margin
        self.dedup_threshold = dedup_threshold
        self.default_max_brief_tokens = default_max_brief_tokens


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

        # Hysteresis stickiness: stay on the active focus topic to prevent thrashing.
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
                "deferring topic decision to summarizer."
            ),
        )


    def resolve_dedup(
        self,
        output: SummarizerOutput,
        nearest_existing_topic: TopicCandidate | None,
    ) -> tuple[SummarizerOutput, bool]:
        """Convert a near-duplicate CREATE_NEW proposal into UPSERT_EXISTING."""
        if output.topic_action != TopicAction.CREATE_NEW:
            return output, False
        if nearest_existing_topic is None:
            return output, False
        if nearest_existing_topic.similarity_score < self.dedup_threshold:
            return output, False

        payload = output.model_dump()
        payload["topic_action"] = TopicAction.UPSERT_EXISTING
        payload["target_topic_id"] = nearest_existing_topic.topic_id
        payload["topic_title"] = nearest_existing_topic.title
        return SummarizerOutput.model_validate(payload), True


    def enforce_brief_budget(
        self,
        summary_brief: str,
        max_tokens: int | None = None,
    ) -> str:
        """Trim a Living Topic Brief cleanly at line/sentence/word boundaries to stay within max_tokens."""
        limit = max_tokens if max_tokens is not None else self.default_max_brief_tokens
        if limit < 1:
            raise ValueError(f"max_tokens must be >= 1 (got {limit}).")

        cleaned = (summary_brief or "").strip()
        if not cleaned or count_tokens(cleaned) <= limit:
            return cleaned

        # 1. Preserve bullet/paragraph line boundaries first.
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

        # 2. Fall back to sentence boundaries on single-block text.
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

        # 3. Binary-search word truncation for oversized single sentences.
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

        # 4. Character fallback for a single giant token/string.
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
        user_query: str,
        assistant_answer: str,
        tool_summary: str | None = None,
    ) -> str:
        """Compute a deterministic SHA-256 hex digest for turn deduplication/idempotency."""

        def _norm(value: str | None) -> str:
            if not value:
                return ""
            return value.replace("\r\n", "\n").replace("\r", "\n").strip()

        canonical = json.dumps(
            {
                "assistant": _norm(assistant_answer),
                "tools": _norm(tool_summary),
                "user": _norm(user_query),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["TopicDriftEngine"]
