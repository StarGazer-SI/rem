from datetime import datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, field_validator, model_validator

from base.schema import BaseSchema
from modules.personal_chat.agent.model import (
    HILStatus,
    RunStatus,
    StepStatus,
    StepType,
)
from modules.personal_chat.chat.schema import (
    MessageAttachmentItem,
    MessageCitationItem,
)
from shares.route_enums import PipelineRoute
from utils.schema_response import SchemaResponseDetails


class SendChatMessageRequest(BaseSchema):
    """Request payload to send a new user message and trigger a detached AI turn."""

    content: str = Field(default="", max_length=100_000)
    attachment_document_ids: list[UUID] = Field(
        default_factory=list,
        max_length=5,
        description="Optional list of user-owned uploaded Document UUIDs attached to this message (images or documents).",
    )
    parent_message_id: UUID | None = Field(
        default=None,
        description="Optional parent message UUID for editing/branching mid-thread (defaults to active_leaf_message_id).",
    )
    stream: bool = Field(
        default=True,
        description="True for live SSE `text/event-stream`; False to await completion and return JSON.",
    )

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str) -> str:
        return value.strip()

    @field_validator("attachment_document_ids")
    @classmethod
    def dedupe_attachments(cls, value: list[UUID]) -> list[UUID]:
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def validate_content_or_attachments(self) -> "SendChatMessageRequest":
        if not self.content and not self.attachment_document_ids:
            raise ValueError("content must not be blank unless at least one attachment is provided.")
        return self


class StartConversationMessageRequest(SendChatMessageRequest):
    """Atomically create a new conversation AND send its opening message in one transaction.

    Eliminates empty 'New Chat' conversations by only persisting a conversation once an actual
    user message (text and/or attachment) is sent.
    """

    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Optional explicit title. When omitted, the server auto-renames based on the first topic.",
    )
    folder_id: UUID | None = Field(
        default=None,
        description="Optional parent folder UUID owned by the current user.",
    )
    custom_instructions: str | None = Field(
        default=None,
        max_length=8000,
        description="Optional per-conversation custom instructions layered over folder instructions.",
    )
    model_override: str | None = Field(
        default=None,
        max_length=128,
        description="Optional LLM model override for this conversation.",
    )

    @field_validator("title")
    @classmethod
    def clean_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title must not be blank.")
        return cleaned

    @field_validator("custom_instructions", "model_override")
    @classmethod
    def clean_optional_meta(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class RegenerateMessageRequest(BaseSchema):
    """Request payload to regenerate an assistant reply as a new sibling branch."""

    stream: bool = Field(default=True)


class ResumeRunRequest(BaseSchema):
    """Request payload to resume a checkpointed run from the exact node where it failed or paused."""

    user_guidance: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional guidance supplied when resuming from a soft checkpoint or error.",
    )
    stream: bool = Field(
        default=True,
        description="True for live SSE `text/event-stream`; False to await completion and return JSON.",
    )

    @field_validator("user_guidance")
    @classmethod
    def clean_guidance(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AgentStepResponse(BaseSchema):
    """Serialized audit trace for one discrete RAG, tool, subagent, or doc step (no internal tool_name)."""

    id: UUID
    run_id: UUID
    step_index: int
    step_type: StepType
    mcp_tool_id: UUID | None = None
    tool_display_name: str | None = None
    status: StepStatus
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] | None = None
    error_message: str | None = None
    latency_ms: int | None = None
    started_at: datetime
    completed_at: datetime | None = None


class AgentRunResponse(BaseSchema):
    """Audit summary, latency, token usage, and exact Decimal cost for an AI run."""

    id: UUID
    conversation_id: UUID
    owner_user_id: UUID
    trigger_message_id: UUID
    response_message_id: UUID | None = None
    route: PipelineRoute
    status: RunStatus
    router_reason: str | None = None
    plan_json: dict[str, Any] | None = None
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: Decimal = Field(default=Decimal("0.000000"))
    latency_ms: int | None = None
    error_message: str | None = None
    resumable: bool = Field(
        default=False,
        description="True when a durable LangGraph checkpoint exists so this run can be resumed.",
    )
    pause_reason: str | None = Field(
        default=None,
        description="Optional reason for resumable pause ('error' | 'soft_checkpoint' | 'hil').",
    )
    started_at: datetime
    completed_at: datetime | None = None
    created_at: datetime


class AgentRunListResponse(BaseSchema):
    """Keyset-paginated list of agent runs for a conversation."""

    conversation_id: UUID
    runs: list[AgentRunResponse] = Field(default_factory=list)
    next_cursor: str | None = None
    has_more: bool = False
    response_details: SchemaResponseDetails


class AgentStepListResponse(BaseSchema):
    """Ordered list of execution steps for a single agent run."""

    run_id: UUID
    steps: list[AgentStepResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class ChatTurnResponse(BaseSchema):
    """Synchronous JSON response returned when `stream=false`."""

    conversation_id: UUID
    conversation_title: str | None = None
    user_message_id: UUID
    assistant_message_id: UUID
    user_message_created_at: datetime | None = None
    assistant_message_created_at: datetime | None = None
    attachments: list[MessageAttachmentItem] = Field(default_factory=list)
    run: AgentRunResponse
    answer: str
    citations: list[MessageCitationItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class CancelRunResponse(BaseSchema):
    """Response after requesting explicit cancellation of an in-flight background agent run."""

    run_id: UUID
    status: RunStatus
    cancelled: bool
    response_details: SchemaResponseDetails


# =====================================================================
# Human-in-the-Loop (HIL) Approval DTOs (BaseSchema -> camelCase JSON)
# =====================================================================


class HILApprovalResponse(BaseSchema):
    """Durable Human-in-the-Loop approval checkpoint waiting for user decision (no internal tool_name)."""

    id: UUID
    run_id: UUID
    step_id: UUID | None = None
    conversation_id: UUID
    owner_user_id: UUID
    action_type: str
    action_summary: str
    tool_display_name: str | None = None
    proposed_payload: dict[str, Any] = Field(default_factory=dict)
    status: HILStatus
    user_feedback: str | None = None
    decided_at: datetime | None = None
    expires_at: datetime
    created_at: datetime


class HILApprovalListResponse(BaseSchema):
    """Inbox view of active non-expired pending HIL approvals."""

    approvals: list[HILApprovalResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class HILApprovalDetailResponse(BaseSchema):
    """Detailed view of a single HIL approval record."""

    approval: HILApprovalResponse
    response_details: SchemaResponseDetails


class DecideHILRequest(BaseSchema):
    """User decision payload to approve or reject a pending HIL checkpoint."""

    decision: Literal["approved", "rejected"]
    user_feedback: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional approval guidance or rejection rationale.",
    )
    stream: bool = Field(
        default=True,
        description="True for live SSE `text/event-stream`; False to await resumed completion and return JSON.",
    )

    @field_validator("user_feedback")
    @classmethod
    def clean_feedback(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


__all__ = [
    "SendChatMessageRequest",
    "StartConversationMessageRequest",
    "RegenerateMessageRequest",
    "ResumeRunRequest",
    "AgentStepResponse",
    "AgentRunResponse",
    "AgentRunListResponse",
    "AgentStepListResponse",
    "ChatTurnResponse",
    "CancelRunResponse",
    "HILApprovalResponse",
    "HILApprovalListResponse",
    "HILApprovalDetailResponse",
    "DecideHILRequest",
]
