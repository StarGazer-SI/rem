from uuid import uuid4

import pytest

from modules.model_memory.personal_chat.schema import (
    DriftHintDecision,
    TopicAction,
    TopicCandidate,
    TopicRouterOutput,
)
from modules.model_memory.personal_chat.topic_drift import (
    TopicDriftEngine,
    is_short_referential_followup,
    is_trivial_social_turn,
)
from utils.tokenizer import count_tokens


def _make_candidate(
    title: str,
    similarity: float,
    *,
    is_current_focus: bool = False,
) -> TopicCandidate:
    return TopicCandidate(
        topic_id=uuid4(),
        title=title,
        similarity_score=similarity,
        is_current_focus=is_current_focus,
    )


def test_constructor_validates_thresholds() -> None:
    with pytest.raises(ValueError, match="active_sticky_threshold"):
        TopicDriftEngine(active_sticky_threshold=1.5)
    with pytest.raises(ValueError, match="default_max_brief_tokens"):
        TopicDriftEngine(default_max_brief_tokens=0)


def test_evaluate_drift_empty_candidates_returns_llm_decide() -> None:
    engine = TopicDriftEngine()
    hint = engine.evaluate_drift([])
    assert hint.decision == DriftHintDecision.LLM_DECIDE
    assert hint.recommended_topic_id is None
    assert hint.top_similarity == 0.0


def test_evaluate_drift_sticky_active_topic() -> None:
    engine = TopicDriftEngine()
    focus = _make_candidate("Memory Management", 0.84, is_current_focus=True)
    older = _make_candidate("Window Viewport", 0.41, is_current_focus=False)

    hint = engine.evaluate_drift([focus, older])
    assert hint.decision == DriftHintDecision.UPSERT_ACTIVE
    assert hint.recommended_topic_id == focus.topic_id
    assert hint.top_similarity == pytest.approx(0.84)


def test_evaluate_drift_back_and_forth_returns_to_older_topic() -> None:
    engine = TopicDriftEngine()
    focus = _make_candidate("Window Viewport", 0.45, is_current_focus=True)
    older = _make_candidate("Memory Management", 0.81, is_current_focus=False)

    hint = engine.evaluate_drift([focus, older])
    assert hint.decision == DriftHintDecision.UPSERT_EXISTING
    assert hint.recommended_topic_id == older.topic_id


def test_evaluate_drift_older_topic_beats_high_focus_when_margin_clear() -> None:
    engine = TopicDriftEngine()
    focus = _make_candidate("Window Viewport", 0.79, is_current_focus=True)
    older = _make_candidate("Memory Management", 0.92, is_current_focus=False)

    hint = engine.evaluate_drift([focus, older])
    assert hint.decision == DriftHintDecision.UPSERT_EXISTING
    assert hint.recommended_topic_id == older.topic_id


def test_evaluate_drift_ambiguous_or_brand_new_defers_to_option_b_llm() -> None:
    engine = TopicDriftEngine()
    # Ambiguous band: older >= 0.72, but margin over focus (0.04) < return_margin (0.08) and focus < 0.78
    focus = _make_candidate("Redis Caching", 0.70, is_current_focus=True)
    older = _make_candidate("Redis Locks", 0.74, is_current_focus=False)
    hint_ambiguous = engine.evaluate_drift([focus, older])
    assert hint_ambiguous.decision == DriftHintDecision.LLM_DECIDE
    assert hint_ambiguous.recommended_topic_id is None

    # Brand-new subject: both low
    low_focus = _make_candidate("Memory Management", 0.25, is_current_focus=True)
    hint_new = engine.evaluate_drift([low_focus])
    assert hint_new.decision == DriftHintDecision.LLM_DECIDE
    assert hint_new.recommended_topic_id is None


def test_resolve_dedup_routing_converts_duplicate_create_new_before_creation() -> None:
    engine = TopicDriftEngine()
    existing = _make_candidate("Memory & Redis", 0.89, is_current_focus=False)
    proposal = TopicRouterOutput(
        topic_action=TopicAction.CREATE_NEW,
        target_topic_id=None,
        topic_title="Redis Caching",
        secondary_topic_id=existing.topic_id,
        reason="Proposed duplicate topic.",
    )

    resolved, converted = engine.resolve_dedup_routing(proposal, existing)
    assert converted is True
    assert resolved.topic_action == TopicAction.UPSERT_EXISTING
    assert resolved.target_topic_id == existing.topic_id
    assert resolved.topic_title == "Memory & Redis"
    assert resolved.secondary_topic_id is None


def test_resolve_dedup_routing_keeps_genuinely_new_or_already_upsert_unchanged() -> None:
    engine = TopicDriftEngine()
    existing = _make_candidate("Memory & Redis", 0.62, is_current_focus=False)
    proposal = TopicRouterOutput(
        topic_action=TopicAction.CREATE_NEW,
        topic_title="Window Viewport",
        reason="New CSS topic.",
    )
    resolved, converted = engine.resolve_dedup_routing(proposal, existing)
    assert converted is False
    assert resolved.topic_action == TopicAction.CREATE_NEW
    assert resolved.target_topic_id is None

    upsert = TopicRouterOutput(
        topic_action=TopicAction.UPSERT_ACTIVE,
        target_topic_id=existing.topic_id,
        topic_title="Memory & Redis",
        reason="Continue active topic.",
    )
    resolved_u, converted_u = engine.resolve_dedup_routing(upsert, existing)
    assert converted_u is False
    assert resolved_u is upsert


def test_is_short_referential_followup_catches_confirmations_and_ignores_new_topics() -> None:
    assert is_short_referential_followup("I approved!") is True
    assert is_short_referential_followup("ok fine") is True
    assert is_short_referential_followup("Yes, go ahead.") is True
    assert is_short_referential_followup("What about that?") is True
    assert is_short_referential_followup("Sounds good") is True

    assert (
        is_short_referential_followup(
            "How do I configure sourdough fermentation temperature in a Dutch oven?"
        )
        is False
    )
    assert (
        is_short_referential_followup(
            "Explain Kubernetes horizontal pod autoscaler metrics"
        )
        is False
    )


def test_enforce_brief_budget_trims_cleanly_within_token_limit() -> None:
    engine = TopicDriftEngine()
    short = "- Key fact: Postgres is source of truth (Turn #1)."
    assert engine.enforce_brief_budget(short, max_tokens=50) == short

    # Multi-line brief exceeding budget trims cleanly at line boundaries
    long_lines = "\n".join(
        f"- Decision #{i}: Keep Redis TTL at 24h and fallback to Postgres on miss (Turn #{i})."
        for i in range(1, 25)
    )
    trimmed_lines = engine.enforce_brief_budget(long_lines, max_tokens=60)
    assert count_tokens(trimmed_lines) <= 60
    assert trimmed_lines.startswith("- Decision #1:")
    assert not trimmed_lines.endswith("...")

    # Single oversized sentence trims cleanly at word boundaries
    single_sentence = " ".join(["architecture"] * 120)
    trimmed_words = engine.enforce_brief_budget(single_sentence, max_tokens=20)
    assert count_tokens(trimmed_words) <= 20
    assert trimmed_words.endswith("...")


def test_compute_content_hash_is_deterministic_and_normalizes_newlines() -> None:
    h1 = TopicDriftEngine.compute_content_hash(
        user_query="  Back to memory\r\n",
        assistant_answer="Redis TTL is 24h.\r\nPostgres is source of truth.",
        action_note=None,
    )
    h2 = TopicDriftEngine.compute_content_hash(
        user_query="Back to memory",
        assistant_answer="Redis TTL is 24h.\nPostgres is source of truth.",
        action_note="",
    )
    h3 = TopicDriftEngine.compute_content_hash(
        user_query="Back to memory",
        assistant_answer="Redis TTL is 24h.\nPostgres is source of truth.",
        action_note="inspect_prev_turns(turn_4)",
    )
    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_is_trivial_social_turn_catches_greetings_but_not_memory_or_task_queries() -> None:
    assert is_trivial_social_turn("Hi, rem what ya doin?") is True
    assert is_trivial_social_turn("Hello!") is True
    assert is_trivial_social_turn("Hey Rem, how are you?") is True
    assert is_trivial_social_turn("thanks so much") is True
    assert is_trivial_social_turn("ok") is True

    assert is_trivial_social_turn("Hi, rem what did I asked you before this chat?") is False
    assert is_trivial_social_turn("Compare Q3 and Q4 revenue tables") is False
    assert is_trivial_social_turn("Explain Project Gutenberg classification errors") is False
