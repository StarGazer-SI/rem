from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.runtime_config import get_runtime_config
from shares.route_enums import PipelineRoute


# =============================================================================
# ENUMS
# =============================================================================


class TopicAction(str, Enum):
    """Action selected during background Topic Bucket upsert."""

    UPSERT_ACTIVE = "upsert_active"
    UPSERT_EXISTING = "upsert_existing"
    CREATE_NEW = "create_new"


class MemoryRecordType(str, Enum):
    """Discriminator stored on Qdrant memory payloads."""

    TOPIC = "topic"
    TURN = "turn"


class DriftHintDecision(str, Enum):
    """Deterministic hysteresis recommendation passed to the summarizer."""

    UPSERT_ACTIVE = "upsert_active"
    UPSERT_EXISTING = "upsert_existing"
    LLM_DECIDE = "llm_decide"


# =============================================================================
# DOMAIN & CACHE DTOs
# =============================================================================


class TopicStructuredFacts(BaseModel):
    """Structured priority slots persisted inside `memory.conversation_topics.structured_facts`."""

    key_facts: list[str] = Field(
        default_factory=list,
        description="Verified facts established within this topic.",
    )
    preferences_rules: list[str] = Field(
        default_factory=list,
        description="User preferences, formatting rules, and standing constraints.",
    )
    decisions_approvals: list[str] = Field(
        default_factory=list,
        description="Concrete decisions, approvals, or rejections made.",
    )
    open_items: list[str] = Field(
        default_factory=list,
        description="Unresolved questions, pending tasks, or follow-up items.",
    )
    exact_identifiers: list[str] = Field(
        default_factory=list,
        description="Exact numbers, dates, filenames, SQL tables, or IDs preserved verbatim.",
    )
    superseded_facts: list[str] = Field(
        default_factory=list,
        description="Earlier statements explicitly corrected or replaced by newer turns.",
    )
    active_artifacts: list[str] = Field(
        default_factory=list,
        description="Active workspace documents, uploaded files, or datasets in scope.",
    )


class TopicBrief(BaseModel):
    """Compact Living Topic Brief (~500 tokens max) for a conversation topic bucket."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID = Field(description="Topic bucket UUID (`memory.conversation_topics.id`).")
    conversation_id: UUID = Field(description="Owning conversation UUID.")
    title: str = Field(min_length=1, max_length=160, description="Short topic label.")
    summary_brief: str = Field(
        default="",
        description="Bounded (~500 token) Living Topic Brief with inline (Turn #N) citations.",
    )
    structured_facts: TopicStructuredFacts = Field(
        default_factory=TopicStructuredFacts,
        description="Structured priority slots synced alongside summary_brief.",
    )
    turn_count: int = Field(default=0, ge=0, description="Total turns linked to this topic.")
    last_turn_index: int = Field(
        default=0,
        ge=0,
        description="Most recent chronological turn index in this topic.",
    )
    is_active: bool = Field(
        default=True,
        description="False when cold-archived (>50 turns untouched; still searchable in Qdrant).",
    )
    is_current_focus: bool = Field(
        default=False,
        description="True for the conversation's latest active topic used by snapshot fast-path.",
    )
    version: int = Field(default=1, ge=1, description="Optimistic lock version.")
    score: float | None = Field(
        default=None,
        description="Optional normalized reranker or similarity score from Qdrant retrieval.",
    )
    last_touched_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when this topic was last updated.",
    )


class MemoryTurnSummary(BaseModel):
    """Cached and persisted per-turn summary (JSON-compatible with MCP `TurnDetail`)."""

    model_config = ConfigDict(from_attributes=True)

    turn_id: str = Field(description="String UUID of `memory.memory_turns.id`.")
    turn_index: int = Field(ge=1, description="Chronological turn number within the active branch.")
    summary: str = Field(min_length=1, description="Compact 1-2 sentence summary of the turn.")
    user_query: str | None = Field(
        default=None,
        description="Original user message text (populated for verbatim recent window / inspect cache).",
    )
    assistant_answer: str | None = Field(
        default=None,
        description="Original assistant reply text (populated for verbatim recent window / inspect cache).",
    )
    user_message_id: UUID | None = Field(
        default=None,
        description="FK reference to `chat.messages.id` for the user prompt.",
    )
    assistant_message_id: UUID | None = Field(
        default=None,
        description="FK reference to `chat.messages.id` for the assistant reply.",
    )
    topic_ids: list[UUID] = Field(
        default_factory=list,
        description="Linked topic bucket UUIDs (primary first, optional secondary bridge second).",
    )
    score: float | None = Field(
        default=None,
        description="Optional normalized reranker or similarity score.",
    )
    created_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when this turn was recorded.",
    )


class MemoryTurnPointer(BaseModel):
    """Lightweight older-turn preview injected into working routes for on-demand `inspect_prev_turns`."""

    turn_id: str = Field(description="Turn ID passed to `inspect_prev_turns` if exact detail is needed.")
    summary: str = Field(min_length=1, description="Compact 1-2 sentence preview of the past turn.")
    turn_index: int | None = Field(
        default=None,
        ge=1,
        description="Chronological turn number to disambiguate recency.",
    )
    topic_id: UUID | None = Field(
        default=None,
        description="Primary topic bucket UUID that owns this turn.",
    )
    score: float | None = Field(
        default=None,
        description="Normalized reranker or fusion score.",
    )


# =============================================================================
# PURE ENGINE CONTRACTS (DRIFT, SUMMARIZER, PRUNER)
# =============================================================================


class TopicCandidate(BaseModel):
    """Candidate topic passed to the drift engine and background summarizer (max 4 per turn)."""

    topic_id: UUID = Field(description="Candidate topic bucket UUID.")
    title: str = Field(min_length=1, max_length=160, description="Topic title.")
    summary_brief: str = Field(default="", description="Existing Living Topic Brief.")
    structured_facts: TopicStructuredFacts = Field(
        default_factory=TopicStructuredFacts,
        description="Existing structured priority facts.",
    )
    is_current_focus: bool = Field(
        default=False,
        description="True if this is the conversation's current focus topic.",
    )
    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Semantic similarity score between the new turn and this topic.",
    )
    turn_count: int = Field(default=0, ge=0, description="Turns currently attached to this topic.")
    version: int = Field(default=1, ge=1, description="Current optimistic lock version.")


class DriftHint(BaseModel):
    """Deterministic hysteresis hint generated by `topic_drift.py` before LLM summarization."""

    decision: DriftHintDecision = Field(description="Recommended topic routing hint.")
    recommended_topic_id: UUID | None = Field(
        default=None,
        description="Target topic UUID when decision is UPSERT_ACTIVE or UPSERT_EXISTING.",
    )
    top_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Highest candidate similarity score observed.",
    )
    reason: str = Field(description="Concise explanation of why this hysteresis rule triggered.")


class TurnToSummarize(BaseModel):
    """Single uncompacted turn passed into a batched MemorySummarizerEngine call."""

    turn_index: int = Field(ge=1, description="Chronological turn index within the active branch.")
    user_query: str = Field(min_length=1, description="Raw user prompt for this turn.")
    assistant_answer: str = Field(min_length=1, description="Raw assistant reply for this turn.")
    tool_summary: str | None = Field(
        default=None,
        description="Optional compact summary of MCP tools/actions executed during this turn.",
    )

    @field_validator("user_query", "assistant_answer")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class TurnSummaryItem(BaseModel):
    """Compact 1-2 sentence summary generated for one turn within a compacted batch."""

    turn_index: int = Field(ge=1, description="Chronological turn index summarized.")
    summary: str = Field(
        min_length=1,
        description="Compact 1-2 sentence summary preserving exact numbers/identifiers.",
    )

    @field_validator("summary")
    @classmethod
    def strip_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Turn summary must not be blank.")
        return cleaned


class SummarizerInput(BaseModel):
    """Pure in-memory input payload for a batched (1..N turns) background summarizer LLM call."""

    turns: list[TurnToSummarize] = Field(
        min_length=1,
        max_length=10,
        description="1 to 10 uncompacted turns to summarize together (sorted oldest first).",
    )
    candidate_topics: list[TopicCandidate] = Field(
        default_factory=list,
        max_length=4,
        description="Current focus topic + up to 3 nearest existing topics from Qdrant.",
    )
    drift_hint: DriftHint = Field(description="Deterministic hysteresis hint from topic_drift.")
    max_brief_tokens: int = Field(
        default=500,
        ge=100,
        le=1000,
        description="Target upper token budget for the compacted Living Topic Brief.",
    )

    @model_validator(mode="after")
    def validate_unique_sorted_turns(self) -> "SummarizerInput":
        indices = [t.turn_index for t in self.turns]
        if len(indices) != len(set(indices)):
            raise ValueError("turns must not contain duplicate turn_index values.")
        self.turns = sorted(self.turns, key=lambda t: t.turn_index)
        return self


class SummarizerOutput(BaseModel):
    """Structured JSON contract returned by a single batched background summarizer LLM call."""

    turn_summaries: list[TurnSummaryItem] = Field(
        min_length=1,
        description="Compact 1-2 sentence summary for each turn in the compacted batch.",
    )
    topic_action: TopicAction = Field(
        description="Whether to upsert the active topic, switch to an existing topic, or create a new bucket.",
    )
    target_topic_id: UUID | None = Field(
        default=None,
        description="Target topic UUID for UPSERT_ACTIVE or UPSERT_EXISTING; None for CREATE_NEW.",
    )
    topic_title: str = Field(
        min_length=1,
        max_length=160,
        description="Topic title (existing or newly proposed).",
    )
    updated_summary_brief: str = Field(
        min_length=1,
        description="Compacted (~500 token) Living Topic Brief citing turns inline as `Turn #N:`.",
    )
    updated_structured_facts: TopicStructuredFacts = Field(
        default_factory=TopicStructuredFacts,
        description="Updated priority fact slots for the target topic.",
    )
    secondary_topic_id: UUID | None = Field(
        default=None,
        description="Optional secondary bridge topic UUID if this batch explicitly connects two topics.",
    )
    secondary_bridge_note: str | None = Field(
        default=None,
        description="Short decision/fact note to append to the secondary bridge topic when linked.",
    )

    @field_validator("topic_title", "updated_summary_brief")
    @classmethod
    def clean_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("secondary_bridge_note")
    @classmethod
    def clean_optional_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_topic_action_invariants(self) -> "SummarizerOutput":
        indices = [item.turn_index for item in self.turn_summaries]
        if len(indices) != len(set(indices)):
            raise ValueError("turn_summaries must not contain duplicate turn_index values.")
        self.turn_summaries = sorted(self.turn_summaries, key=lambda i: i.turn_index)

        if self.topic_action in (TopicAction.UPSERT_ACTIVE, TopicAction.UPSERT_EXISTING):
            if self.target_topic_id is None:
                raise ValueError(
                    f"target_topic_id is required when topic_action is '{self.topic_action.value}'."
                )
        elif self.topic_action == TopicAction.CREATE_NEW:
            self.target_topic_id = None

        if self.secondary_topic_id is not None and self.secondary_topic_id == self.target_topic_id:
            self.secondary_topic_id = None
            self.secondary_bridge_note = None

        return self


class MemoryPruneBudget(BaseModel):
    """Dynamic Top-K Pruning parameters applied to Two-Anchor normalized memory candidates."""

    max_k: int = Field(ge=1, description="Maximum number of items to retain.")
    min_score: float = Field(ge=0.0, le=1.0, description="Absolute minimum calibrated score floor.")
    relative_ratio: float = Field(
        ge=0.0,
        le=1.0,
        description="Minimum fraction of the #1 candidate score required to keep subsequent items.",
    )
    token_budget: int = Field(ge=1, description="Maximum combined token budget for retained items.")


DEFAULT_TOPIC_PRUNE_BUDGET = MemoryPruneBudget(
    max_k=2,
    min_score=0.45,
    relative_ratio=0.65,
    token_budget=1000,
)
DEFAULT_TURN_PRUNE_BUDGET = MemoryPruneBudget(
    max_k=5,
    min_score=0.35,
    relative_ratio=0.55,
    token_budget=300,
)


# =============================================================================
# PIPELINE REQUEST / RESPONSE CONTRACTS & PORT
# =============================================================================


class MemoryReadRequest(BaseModel):
    """Input to the Memory Read LangGraph pipeline (`ConversationMemoryPort.read_context`)."""

    user_id: UUID = Field(description="Owning user UUID for strict per-user Qdrant/DB isolation.")
    conversation_id: UUID = Field(description="Active conversation UUID (strictly scoped).")
    query: str = Field(default="", description="Incoming user query used for semantic topic/turn recall.")
    route: PipelineRoute = Field(
        default=PipelineRoute.SINGLE_STEP,
        description="Selected pipeline route controlling memory depth and latency budget.",
    )
    recent_turns_limit: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.recent_turns_limit,
        ge=1,
        le=5,
        description="Number of most recent active-branch turns to include in the sliding window.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()


class MemoryReadContext(BaseModel):
    """Assembled route-specific memory payload injected into the LLM prompt."""

    route: PipelineRoute = Field(description="Route for which this memory context was assembled.")
    topic_briefs: list[TopicBrief] = Field(
        default_factory=list,
        description="0-1 active focus brief for snapshot; 0-2 dynamically pruned briefs for working routes.",
    )
    recent_turns: list[MemoryTurnSummary] = Field(
        default_factory=list,
        description="Up to 3 most recent active-branch turns (oldest first).",
    )
    relevant_turns: list[MemoryTurnPointer] = Field(
        default_factory=list,
        description="0-5 dynamically pruned older turn pointers (always empty on snapshot).",
    )
    cache_hit: bool = Field(
        default=False,
        description="True when hot working memory was served directly from Redis.",
    )
    reranker_fallback_used: bool = Field(
        default=False,
        description="True when Qdrant RRF fallback ran without score thresholds.",
    )


class MemoryWriteRequest(BaseModel):
    """Input to the asynchronous Memory Write LangGraph pipeline after `chat.messages` commits."""

    user_id: UUID = Field(description="Owning user UUID.")
    conversation_id: UUID = Field(description="Active conversation UUID.")
    turn_index: int = Field(ge=1, description="Chronological turn number within the active branch.")
    user_message_id: UUID | None = Field(
        default=None,
        description="Persisted `chat.messages.id` for the user turn.",
    )
    assistant_message_id: UUID = Field(
        description="Persisted `chat.messages.id` for the assistant turn (idempotency anchor).",
    )
    user_query: str = Field(min_length=1, description="Raw user prompt text.")
    assistant_answer: str = Field(min_length=1, description="Raw assistant reply text.")
    tool_summary: str | None = Field(
        default=None,
        description="Optional compact trace of MCP tool calls made during this turn.",
    )
    cold_archive_turn_gap: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.cold_archive_turn_gap,
        ge=5,
        description="Mark untouched topics cold (`is_active=False`) after this many turns.",
    )
    compaction_token_threshold: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.compaction_token_threshold,
        ge=200,
        description="Trigger batched background summarization once uncompacted turns reach this token threshold.",
    )
    drift_flush_threshold: float = Field(
        default_factory=lambda: get_runtime_config().memory_config.drift_flush_threshold,
        ge=0.0,
        le=1.0,
        description="Flush uncompacted turns early when similarity to the current focus topic drops below this threshold.",
    )

    @field_validator("user_query", "assistant_answer")
    @classmethod
    def clean_turn_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Turn text must not be blank.")
        return cleaned


class MemoryWriteResult(BaseModel):
    """Outcome summary returned by the Memory Write LangGraph pipeline."""

    skipped: bool = Field(
        default=False,
        description="True when turn was already recorded (idempotency or unchanged content hash).",
    )
    compaction_triggered: bool = Field(
        default=False,
        description="True when batch compaction ran; False when turn was only buffered in Redis hot state.",
    )
    skip_reason: str | None = Field(
        default=None,
        description="Reason when skipped is True.",
    )
    turn_id: UUID | None = Field(
        default=None,
        description="Persisted `memory.memory_turns.id` for the triggering turn (when compacted).",
    )
    compacted_turn_ids: list[UUID] = Field(
        default_factory=list,
        description="All `memory.memory_turns.id` rows written during this batch compaction.",
    )
    primary_topic_id: UUID | None = Field(
        default=None,
        description="Primary `memory.conversation_topics.id` updated or created.",
    )
    secondary_topic_id: UUID | None = Field(
        default=None,
        description="Optional secondary bridge topic UUID updated.",
    )
    topic_action_applied: TopicAction | None = Field(
        default=None,
        description="Final topic action persisted after semantic dedup check.",
    )
    dedup_converted_to_upsert: bool = Field(
        default=False,
        description="True when a CREATE_NEW proposal matched >= 0.85 similarity and converted to UPSERT_EXISTING.",
    )
    cold_archived_topic_ids: list[UUID] = Field(
        default_factory=list,
        description="Topic UUIDs transitioned to `is_active=False` during this write.",
    )


@runtime_checkable
class ConversationMemoryPort(Protocol):
    """Decoupled interface consumed by chat orchestration and router pipelines."""

    async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext: ...

    async def record_turn(self, request: MemoryWriteRequest) -> MemoryWriteResult: ...


__all__ = [
    "TopicAction",
    "MemoryRecordType",
    "DriftHintDecision",
    "TopicStructuredFacts",
    "TopicBrief",
    "MemoryTurnSummary",
    "MemoryTurnPointer",
    "TopicCandidate",
    "DriftHint",
    "TurnToSummarize",
    "TurnSummaryItem",
    "SummarizerInput",
    "SummarizerOutput",
    "MemoryPruneBudget",
    "DEFAULT_TOPIC_PRUNE_BUDGET",
    "DEFAULT_TURN_PRUNE_BUDGET",
    "MemoryReadRequest",
    "MemoryReadContext",
    "MemoryWriteRequest",
    "MemoryWriteResult",
    "ConversationMemoryPort",
]
