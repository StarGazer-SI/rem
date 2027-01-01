from typing import Any

from pydantic import BaseModel, Field


class ValidatedTurnLookup(BaseModel):
    """Sanitized and thread-isolated turn lookup arguments."""

    thread_id: str = Field(description="Enforced active conversation thread ID.")
    turn_ids: list[str] = Field(description="Deduplicated, validated turn IDs to fetch.")


class TurnDetail(BaseModel):
    """Stored raw details + action_trace of a previous conversation turn."""

    turn_id: str = Field(description="Unique identifier of the conversation turn.")
    turn_index: int | None = Field(
        default=None,
        ge=1,
        description="Optional chronological turn number within the thread.",
    )
    user_query: str | None = Field(
        default=None,
        description="User message from that turn.",
    )
    assistant_answer: str | None = Field(
        default=None,
        description="Assistant response produced in that turn.",
    )
    action_trace: dict[str, Any] | None = Field(
        default=None,
        description="Compact tools, delegated sub-task outcomes, and HIL decisions executed on that turn.",
    )
    summary: str | None = Field(
        default=None,
        description="Optional legacy summary if present.",
    )


class InspectPrevTurnsResponse(BaseModel):
    """Result of inspecting specific previous turns within a conversation thread."""

    thread_id: str = Field(description="Conversation thread ID queried.")
    turns: list[TurnDetail] = Field(
        default_factory=list,
        description="Retrieved turn records for matching turn IDs.",
    )
    missing_turn_ids: list[str] = Field(
        default_factory=list,
        description="Requested turn IDs not found in memory.",
    )
