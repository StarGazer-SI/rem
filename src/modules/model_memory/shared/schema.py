from datetime import datetime
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.runtime_config import get_runtime_config
from shares.route_enums import PipelineRoute
from utils.tokenizer import count_tokens


# =============================================================================
# ENUMS & SCOPING
# =============================================================================


class MemoryScopeType(str, Enum):
    """Tenant isolation scope for Topic Bucket conversational memory."""

    PERSONAL = "personal"
    WORKSPACE = "workspace"


class MemoryCategory(str, Enum):
    """Category of a standing user/folder/workspace memory entry."""

    PREFERENCE = "preference"
    RULE = "rule"
    FACT = "fact"
    WORKFLOW = "workflow"


class TopicAction(str, Enum):
    """Action selected during background Topic Bucket routing / upsert."""

    UPSERT_ACTIVE = "upsert_active"
    UPSERT_EXISTING = "upsert_existing"
    CREATE_NEW = "create_new"


class MemoryRecordType(str, Enum):
    """Discriminator stored on Qdrant memory payloads (Topic Bucket v2 is TOPIC-only)."""

    TOPIC = "topic"


class DriftHintDecision(str, Enum):
    """Deterministic hysteresis recommendation passed to the Option B Topic Router."""

    UPSERT_ACTIVE = "upsert_active"
    UPSERT_EXISTING = "upsert_existing"
    LLM_DECIDE = "llm_decide"


class OutboxOp(str, Enum):
    """PostgreSQL -> Qdrant transactional outbox operation types."""

    UPSERT_TOPIC = "upsert_topic"
    UPDATE_TOPIC_FLAGS = "update_topic_flags"
    DELETE_CONVERSATION = "delete_conversation"


class MemoryScope(BaseModel):
    """Resolved multi-tenant memory scope (Personal user or Workspace channel/thread)."""

    scope_type: MemoryScopeType = MemoryScopeType.PERSONAL
    tenant_id: UUID = Field(
        description="Owner user UUID for personal memory, or workspace UUID for workspace memory."
    )
    stream_id: UUID = Field(
        description="Conversation UUID for personal chat, or channel/thread UUID for workspace chat."
    )

    @property
    def cache_prefix(self) -> str:
        return "memory" if self.scope_type == MemoryScopeType.PERSONAL else "ws_memory"


# =============================================================================
# DOMAIN & ACTION TRACE DTOs
# =============================================================================


class TurnToolAction(BaseModel):
    """Compact summary of one tool invoked during a turn (no raw SQL or internal IDs)."""

    tool: str = Field(min_length=1, max_length=120)
    target: str | None = Field(default=None, max_length=160)
    ok: bool = Field(default=True)
    note: str | None = Field(default=None, max_length=240)


class DelegatedTaskAction(BaseModel):
    """Outcome-level summary of a sub-agent task delegated during multi_step/agentic runs."""

    title: str = Field(min_length=1, max_length=160)
    status: str = Field(default="succeeded", max_length=32)
    outcome: str | None = Field(default=None, max_length=280)


class HilDecisionAction(BaseModel):
    """Recorded user approval/rejection decision for a turn."""

    action: str = Field(min_length=1, max_length=160)
    decision: str = Field(min_length=1, max_length=32)


class TurnActionTrace(BaseModel):
    """Compact execution footprint attached to a raw turn in memory_turns.action_trace."""

    route: str | None = Field(default=None, max_length=32)
    tools: list[TurnToolAction] = Field(default_factory=list)
    delegated_tasks: list[DelegatedTaskAction] = Field(default_factory=list)
    hil_decisions: list[HilDecisionAction] = Field(default_factory=list)
    documents_touched: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.tools
            or self.delegated_tasks
            or self.hil_decisions
            or self.documents_touched
        )

    def to_compact_note(self) -> str:
        """Render a concise single-line factual summary suitable for compaction or inspect_prev_turns."""
        bits: list[str] = []
        if self.tools:
            tool_labels = []
            for item in self.tools[:6]:
                part = item.tool
                if item.target:
                    part = f"{part}({item.target})"
                if not item.ok:
                    part = f"{part}[failed]"
                tool_labels.append(part)
            bits.append("Tools: " + ", ".join(tool_labels))
        if self.delegated_tasks:
            task_labels = []
            for t in self.delegated_tasks[:4]:
                seg = f"{t.title} ({t.status})"
                if t.outcome:
                    seg += f": {t.outcome[:100]}"
                task_labels.append(seg)
            bits.append("Delegated: " + "; ".join(task_labels))
        if self.hil_decisions:
            bits.append(
                "Approvals: "
                + ", ".join(f"{h.action}={h.decision}" for h in self.hil_decisions[:4])
            )
        if self.documents_touched:
            bits.append("Docs: " + ", ".join(self.documents_touched[:5]))
        return " | ".join(bits)


class MemoryTurnSummary(BaseModel):
    """Per-turn raw memory record supporting both paired personal turns and atomic workspace turns."""

    model_config = ConfigDict(from_attributes=True)

    turn_id: str = Field(description="String UUID of the memory turn row.")
    turn_index: int = Field(ge=1, description="Chronological turn number within the active stream.")
    speaker_type: Literal["paired", "human", "assistant"] = Field(
        default="paired",
        description="'paired' for Personal Chat user+assistant turn; 'human' or 'assistant' for atomic Workspace messages.",
    )
    sender_user_id: UUID | None = Field(
        default=None,
        description="Author user UUID for workspace human messages.",
    )
    sender_name: str | None = Field(
        default=None,
        description="Safe non-PII display name for workspace speaker attribution.",
    )
    message_id: UUID | None = Field(
        default=None,
        description="Canonical message UUID for atomic workspace turns.",
    )
    reply_to_message_id: UUID | None = Field(
        default=None,
        description="Optional parent message UUID this workspace message replied to.",
    )
    summary: str | None = Field(
        default=None,
        description="Deprecated in v2 (raw turns + Topic Briefs replace per-turn summaries).",
    )
    user_query: str | None = Field(
        default=None,
        description="Original user message text.",
    )
    assistant_answer: str | None = Field(
        default=None,
        description="Original assistant reply text.",
    )
    user_message_id: UUID | None = Field(
        default=None,
        description="FK reference to user message ID.",
    )
    assistant_message_id: UUID | None = Field(
        default=None,
        description="FK reference to assistant message ID.",
    )
    topic_id: UUID | None = Field(
        default=None,
        description="Primary Topic Bucket UUID owning this turn.",
    )
    secondary_topic_id: UUID | None = Field(
        default=None,
        description="Optional secondary bridge Topic Bucket UUID.",
    )
    topic_ids: list[UUID] = Field(
        default_factory=list,
        description="Convenience list of linked topic IDs (primary first, optional secondary second).",
    )
    is_compacted: bool = Field(
        default=False,
        description="False while part of the topic's active uncompacted raw block; True once compacted.",
    )
    token_count: int = Field(default=0, ge=0)
    action_trace: TurnActionTrace | None = Field(
        default=None,
        description="Compact tools/delegation/HIL footprint recorded for this turn.",
    )
    score: float | None = Field(default=None)
    created_at: datetime | None = Field(default=None)


class MemoryTurnPointer(BaseModel):
    """Legacy pointer DTO kept for backwards compatibility with downstream schema imports."""

    turn_id: str
    summary: str = ""
    turn_index: int | None = Field(default=None, ge=1)
    topic_id: UUID | None = None
    score: float | None = None


class TopicBrief(BaseModel):
    """Topic Bucket v2 record pairing a Two-Band Living Topic Brief with its uncompacted raw turns."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID = Field(description="Topic bucket UUID.")
    conversation_id: UUID = Field(
        description="Owning stream UUID (conversation_id for personal; channel_id or thread_id for workspace)."
    )
    title: str = Field(min_length=1, max_length=160, description="Short topic label.")
    summary_brief: str = Field(
        default="",
        description="Two-Band Living Topic Brief (1,200-2,000 tokens max) with inline `Turn #N:` anchors.",
    )
    turn_count: int = Field(default=0, ge=0, description="Total compacted turns in this topic.")
    uncompacted_token_est: int = Field(
        default=0,
        ge=0,
        description="Running token estimate of uncompacted active turns in this topic.",
    )
    last_turn_index: int = Field(
        default=0,
        ge=0,
        description="Most recent chronological turn index assigned to this topic.",
    )
    is_active: bool = Field(
        default=True,
        description="False when cold-archived (>50 turns untouched; still searchable in Qdrant).",
    )
    is_current_focus: bool = Field(
        default=False,
        description="True for the stream's latest active topic.",
    )
    needs_recompaction: bool = Field(
        default=False,
        description="True after a branch switch or mid-topic fork invalidated the prior brief.",
    )
    version: int = Field(default=1, ge=1, description="Optimistic lock version.")
    qdrant_synced_version: int = Field(default=0, ge=0)
    score: float | None = Field(
        default=None,
        description="Optional normalized reranker or similarity score from Dynamic Topic RAG.",
    )
    last_touched_at: datetime | None = Field(default=None)
    uncompacted_turns: list[MemoryTurnSummary] = Field(
        default_factory=list,
        description="Active uncompacted raw turns belonging to this Topic Bucket (oldest first).",
    )


# =============================================================================
# PURE ENGINE CONTRACTS (DRIFT, TOPIC ROUTER, TWO-BAND SUMMARIZER, PRUNER)
# =============================================================================


class TopicCandidate(BaseModel):
    """Candidate topic passed to the drift engine and Option B background topic router."""

    topic_id: UUID
    title: str = Field(min_length=1, max_length=160)
    summary_brief: str = Field(default="")
    uncompacted_preview: str = Field(default="")
    is_current_focus: bool = Field(default=False)
    similarity_score: float = Field(ge=0.0, le=1.0)
    turn_count: int = Field(default=0, ge=0)
    version: int = Field(default=1, ge=1)


class DriftHint(BaseModel):
    """Deterministic hysteresis hint generated by `topic_drift.py`."""

    decision: DriftHintDecision
    recommended_topic_id: UUID | None = None
    top_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str


class TopicRouterInput(BaseModel):
    """Input to the Option B async background LLM Topic Router for ambiguous/short turns."""

    turn_index: int = Field(ge=1)
    user_query: str = Field(default="")
    assistant_answer: str = Field(default="")
    speaker_type: Literal["paired", "human", "assistant"] = Field(default="paired")
    sender_name: str | None = Field(default=None)
    action_note: str | None = None
    previous_turn_preview: str | None = Field(
        default=None,
        description="Immediately preceding turn preview to resolve short replies like 'I approved!' or 'ok fine'.",
    )
    candidate_topics: list[TopicCandidate] = Field(default_factory=list, max_length=4)
    drift_hint: DriftHint

    @model_validator(mode="after")
    def validate_content_present(self) -> "TopicRouterInput":
        self.user_query = (self.user_query or "").strip()
        self.assistant_answer = (self.assistant_answer or "").strip()
        if self.speaker_type == "paired":
            if not self.user_query or not self.assistant_answer:
                raise ValueError(
                    "user_query and assistant_answer must be non-empty for paired turns."
                )
        elif self.speaker_type == "human":
            if not self.user_query:
                raise ValueError("user_query must be non-empty for human turns.")
        elif self.speaker_type == "assistant":
            if not self.assistant_answer:
                raise ValueError("assistant_answer must be non-empty for assistant turns.")
        return self


class TopicRouterOutput(BaseModel):
    """Validated routing decision returned by Option B async Topic Router."""

    topic_action: TopicAction
    target_topic_id: UUID | None = None
    topic_title: str = Field(min_length=1, max_length=160)
    secondary_topic_id: UUID | None = None
    reason: str = Field(default="")

    @field_validator("topic_title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("topic_title must not be blank.")
        return cleaned[:160]

    @model_validator(mode="after")
    def validate_invariants(self) -> "TopicRouterOutput":
        if self.topic_action in (TopicAction.UPSERT_ACTIVE, TopicAction.UPSERT_EXISTING):
            if self.target_topic_id is None:
                raise ValueError(
                    f"target_topic_id is required when topic_action='{self.topic_action.value}'."
                )
        elif self.topic_action == TopicAction.CREATE_NEW:
            self.target_topic_id = None
        if self.secondary_topic_id is not None and self.secondary_topic_id == self.target_topic_id:
            self.secondary_topic_id = None
        return self


class TurnToSummarize(BaseModel):
    """Single uncompacted raw turn passed into a per-topic Two-Band compaction call."""

    turn_index: int = Field(ge=1)
    user_query: str = Field(default="")
    assistant_answer: str = Field(default="")
    speaker_type: Literal["paired", "human", "assistant"] = Field(default="paired")
    sender_name: str | None = Field(default=None)
    action_note: str | None = Field(
        default=None,
        description="Compact action_trace summary (tools called, delegated sub-tasks, HIL decisions).",
    )

    @model_validator(mode="after")
    def validate_turn_text(self) -> "TurnToSummarize":
        self.user_query = (self.user_query or "").strip()
        self.assistant_answer = (self.assistant_answer or "").strip()
        if self.speaker_type == "paired":
            if not self.user_query or not self.assistant_answer:
                raise ValueError("Field must not be blank.")
        elif self.speaker_type == "human":
            if not self.user_query:
                raise ValueError("user_query must not be blank for human turn.")
        elif self.speaker_type == "assistant":
            if not self.assistant_answer:
                raise ValueError("assistant_answer must not be blank for assistant turn.")
        return self


class SummarizerInput(BaseModel):
    """Input payload for compacting a single Topic Bucket's uncompacted raw turns into its Two-Band brief."""

    topic_id: UUID | None = None
    topic_title: str = Field(min_length=1, max_length=160)
    existing_summary_brief: str = Field(default="")
    turns: list[TurnToSummarize] = Field(min_length=1, max_length=60)
    max_brief_tokens: int = Field(default=1500, ge=200, le=4000)
    hard_cap_tokens: int = Field(default=2000, ge=300, le=6000)

    @model_validator(mode="after")
    def validate_unique_sorted_turns(self) -> "SummarizerInput":
        indices = [t.turn_index for t in self.turns]
        if len(indices) != len(set(indices)):
            raise ValueError("turns must not contain duplicate turn_index values.")
        self.turns = sorted(self.turns, key=lambda t: t.turn_index)
        return self


class SummarizerOutput(BaseModel):
    """Compact structured output from the Two-Band anti-erosion Topic Bucket summarizer."""

    topic_title: str = Field(min_length=1, max_length=160)
    updated_summary_brief: str = Field(
        min_length=1,
        description="Two-Band Living Topic Brief (Pinned Rules/Decisions + Chronological Turn #N Milestones + Open Items).",
    )

    @field_validator("topic_title", "updated_summary_brief")
    @classmethod
    def clean_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class MemoryPruneBudget(BaseModel):
    """Dynamic Top-K Pruning parameters applied to Two-Anchor normalized topic candidates."""

    max_k: int = Field(ge=1)
    min_score: float = Field(ge=0.0, le=1.0)
    relative_ratio: float = Field(ge=0.0, le=1.0)
    token_budget: int = Field(ge=1)


DEFAULT_TOPIC_PRUNE_BUDGET = MemoryPruneBudget(
    max_k=2,
    min_score=0.45,
    relative_ratio=0.65,
    token_budget=3500,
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
    """Input to the shared Topic Bucket v2 Memory Read LangGraph pipeline."""

    user_id: UUID | None = None
    workspace_id: UUID | None = None
    scope_type: MemoryScopeType = MemoryScopeType.PERSONAL
    conversation_id: UUID
    query: str = Field(default="")
    route: PipelineRoute = Field(default=PipelineRoute.SINGLE_STEP)
    recent_turns_limit: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.recent_turns_limit,
        ge=1,
        le=20,
    )
    precomputed_dense_vector: list[float] | None = Field(
        default=None,
        repr=False,
        description="Optional shared query dense vector to avoid duplicate embedding calls.",
    )
    precomputed_sparse_indices: list[int] | None = Field(default=None, repr=False)
    precomputed_sparse_values: list[float] | None = Field(default=None, repr=False)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_scope(self) -> "MemoryReadRequest":
        if self.workspace_id is not None and self.user_id is None:
            self.scope_type = MemoryScopeType.WORKSPACE
        if self.scope_type == MemoryScopeType.PERSONAL and self.user_id is None:
            raise ValueError("user_id is required for personal memory read requests.")
        if self.scope_type == MemoryScopeType.WORKSPACE and self.workspace_id is None:
            raise ValueError("workspace_id is required for workspace memory read requests.")
        return self

    @property
    def resolved_tenant_id(self) -> UUID:
        if self.scope_type == MemoryScopeType.WORKSPACE:
            assert self.workspace_id is not None
            return self.workspace_id
        assert self.user_id is not None
        return self.user_id

    @property
    def resolved_scope(self) -> MemoryScope:
        return MemoryScope(
            scope_type=self.scope_type,
            tenant_id=self.resolved_tenant_id,
            stream_id=self.conversation_id,
        )


class MemoryReadContext(BaseModel):
    """Assembled route-specific Topic Bucket v2 context for KV-cache-friendly prompt injection."""

    route: PipelineRoute
    primary_topic: TopicBrief | None = Field(
        default=None,
        description="Primary Topic Bucket: `summary_brief` -> Zone 1, `uncompacted_turns` -> Zone 2.",
    )
    secondary_topics: list[TopicBrief] = Field(
        default_factory=list,
        description="Optional 2nd strongly matched Topic Bucket -> Zone 3 (never busts Zone 1+2 KV cache).",
    )
    topic_briefs: list[TopicBrief] = Field(
        default_factory=list,
        description="Combined list `[primary_topic, *secondary_topics]` for compatibility.",
    )
    recent_turns: list[MemoryTurnSummary] = Field(
        default_factory=list,
        description="Primary topic's uncompacted raw turns (or immediate fallback window, oldest first).",
    )
    relevant_turns: list[MemoryTurnPointer] = Field(
        default_factory=list,
        description="Always empty in v2 (per-turn Qdrant vectors removed; use `Turn #N` + `inspect_prev_turns`).",
    )
    topic_count: int = Field(default=0, ge=0)
    topic_shift_suspected: bool = Field(
        default=False,
        description="True when >1 topic exists, none passed min_score, and query appears to be a substantive new subject.",
    )
    cache_hit: bool = Field(default=False)
    reranker_fallback_used: bool = Field(default=False)


class MemoryWriteRequest(BaseModel):
    """Input to the asynchronous shared Topic Bucket v2 Memory Write LangGraph pipeline."""

    user_id: UUID | None = None
    workspace_id: UUID | None = None
    scope_type: MemoryScopeType = MemoryScopeType.PERSONAL
    conversation_id: UUID
    turn_index: int = Field(ge=1)
    speaker_type: Literal["paired", "human", "assistant"] = Field(default="paired")
    sender_user_id: UUID | None = None
    sender_name: str | None = None
    message_id: UUID | None = None
    reply_to_message_id: UUID | None = None
    user_message_id: UUID | None = None
    assistant_message_id: UUID | None = None
    user_query: str = Field(default="")
    assistant_answer: str = Field(default="")
    route_used: str | None = Field(default=None)
    action_trace: TurnActionTrace | None = Field(default=None)
    tool_summary: str | None = Field(
        default=None,
        description="Legacy string tool trace (automatically folded into action_trace when provided).",
    )
    cold_archive_turn_gap: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.cold_archive_turn_gap,
        ge=5,
    )
    compaction_token_threshold: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.compaction_token_threshold,
        ge=200,
    )
    max_uncompacted_turns: int = Field(
        default_factory=lambda: get_runtime_config().memory_config.max_uncompacted_batch,
        ge=5,
    )

    @model_validator(mode="after")
    def validate_write_request(self) -> "MemoryWriteRequest":
        if self.workspace_id is not None and self.user_id is None:
            self.scope_type = MemoryScopeType.WORKSPACE
        if self.scope_type == MemoryScopeType.PERSONAL and self.user_id is None:
            raise ValueError("user_id is required for personal memory write requests.")
        if self.scope_type == MemoryScopeType.WORKSPACE and self.workspace_id is None:
            raise ValueError("workspace_id is required for workspace memory write requests.")

        self.user_query = (self.user_query or "").strip()
        self.assistant_answer = (self.assistant_answer or "").strip()

        if self.speaker_type == "paired":
            if not self.user_query or not self.assistant_answer:
                raise ValueError("Turn text must not be blank.")
            if self.assistant_message_id is None:
                raise ValueError("assistant_message_id is required for paired turns.")
            if self.message_id is None:
                self.message_id = self.assistant_message_id
        elif self.speaker_type == "human":
            if not self.user_query:
                raise ValueError("user_query must not be blank for human turns.")
            if self.message_id is None:
                self.message_id = self.user_message_id
            if self.message_id is None:
                raise ValueError("message_id or user_message_id is required for human turns.")
        elif self.speaker_type == "assistant":
            if not self.assistant_answer:
                raise ValueError("assistant_answer must not be blank for assistant turns.")
            if self.message_id is None:
                self.message_id = self.assistant_message_id
            if self.message_id is None:
                raise ValueError("message_id or assistant_message_id is required for assistant turns.")
        return self

    @property
    def resolved_tenant_id(self) -> UUID:
        if self.scope_type == MemoryScopeType.WORKSPACE:
            assert self.workspace_id is not None
            return self.workspace_id
        assert self.user_id is not None
        return self.user_id

    @property
    def resolved_scope(self) -> MemoryScope:
        return MemoryScope(
            scope_type=self.scope_type,
            tenant_id=self.resolved_tenant_id,
            stream_id=self.conversation_id,
        )

    @property
    def anchor_message_id(self) -> UUID:
        anchor = self.message_id or self.assistant_message_id or self.user_message_id
        assert anchor is not None
        return anchor


class MemoryWriteResult(BaseModel):
    """Outcome summary returned by the shared Topic Bucket v2 Memory Write LangGraph pipeline."""

    skipped: bool = Field(default=False)
    compaction_triggered: bool = Field(default=False)
    skip_reason: str | None = Field(default=None)
    turn_id: UUID | None = Field(default=None)
    compacted_turn_ids: list[UUID] = Field(default_factory=list)
    primary_topic_id: UUID | None = Field(default=None)
    secondary_topic_id: UUID | None = Field(default=None)
    topic_action_applied: TopicAction | None = Field(default=None)
    topic_routed_via_llm: bool = Field(default=False)
    dedup_converted_to_upsert: bool = Field(default=False)
    cold_archived_topic_ids: list[UUID] = Field(default_factory=list)


@runtime_checkable
class ConversationMemoryPort(Protocol):
    """Decoupled interface consumed by chat orchestration and router pipelines."""

    async def read_context(self, request: MemoryReadRequest) -> MemoryReadContext: ...

    async def record_turn(self, request: MemoryWriteRequest) -> MemoryWriteResult: ...


# =============================================================================
# SHARED ZONE-1 BUDGETING HELPER (Tier 2/3 Personal & Workspace Shared Memory)
# =============================================================================


def select_within_token_budget(
    rows: list[Any],
    budget: int,
) -> tuple[list[tuple[Any, bool]], int, int]:
    """Return `[(row, included_in_prompt), ...]`, total tokens, and active prompt tokens.

    Assumes `rows` are sorted `(is_pinned DESC, updated_at DESC)` so pinned entries win first.
    """
    annotated: list[tuple[Any, bool]] = []
    used_total = 0
    active_tokens = 0
    for row in rows:
        tok = max(1, int(getattr(row, "token_count", 0) or count_tokens(row.content)))
        used_total += tok
        if active_tokens + tok <= budget:
            active_tokens += tok
            annotated.append((row, True))
        else:
            annotated.append((row, False))
    return annotated, used_total, active_tokens


__all__ = [
    "MemoryScopeType",
    "MemoryScope",
    "MemoryCategory",
    "TopicAction",
    "MemoryRecordType",
    "DriftHintDecision",
    "OutboxOp",
    "TurnToolAction",
    "DelegatedTaskAction",
    "HilDecisionAction",
    "TurnActionTrace",
    "TopicBrief",
    "MemoryTurnSummary",
    "MemoryTurnPointer",
    "TopicCandidate",
    "DriftHint",
    "TopicRouterInput",
    "TopicRouterOutput",
    "TurnToSummarize",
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
    "select_within_token_budget",
]
