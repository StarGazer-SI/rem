from datetime import datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, field_validator

from base.schema import BaseSchema
from modules.personal_chat.chat.model import (
    CitationType,
    ConversationStatus,
    MessageRole,
    MessageStatus,
    Visibility,
)
from modules.personal_chat.folders.schema import (
    DeleteResourceResponse,
    PinDocumentRequest,
    PinnedDocumentItem,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
)
from modules.rag.ingestion_pipeline.model import IngestionStatus
from utils.schema_response import SchemaResponseDetails


# =====================================================================
# Conversation CRUD DTOs (BaseSchema -> camelCase JSON)
# =====================================================================


class CreateConversationRequest(BaseSchema):
    """Payload to start a new personal chat conversation."""

    title: str = Field(
        default="New Chat",
        min_length=1,
        max_length=255,
        description="Conversation title.",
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
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title must not be blank.")
        return cleaned

    @field_validator("custom_instructions", "model_override")
    @classmethod
    def clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UpdateConversationRequest(BaseSchema):
    """Partial update payload for an existing conversation."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    folder_id: UUID | None = Field(default=None)
    custom_instructions: str | None = Field(default=None, max_length=8000)
    model_override: str | None = Field(default=None, max_length=128)
    status: ConversationStatus | None = Field(default=None)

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
    def clean_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ConversationResponse(BaseSchema):
    """Core representation of a personal chat conversation."""

    id: UUID
    owner_user_id: UUID
    folder_id: UUID | None = None
    title: str
    custom_instructions: str | None = None
    model_override: str | None = None
    visibility: Visibility = Visibility.PRIVATE
    status: ConversationStatus = ConversationStatus.ACTIVE
    active_leaf_message_id: UUID | None = None
    forked_from_conversation_id: UUID | None = None
    forked_from_message_id: UUID | None = None
    turn_count: int = 0
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ConversationDetailResponse(BaseSchema):
    """Single-conversation response wrapper."""

    conversation: ConversationResponse
    response_details: SchemaResponseDetails


class ConversationListResponse(BaseSchema):
    """Keyset-paginated list of personal chat conversations."""

    conversations: list[ConversationResponse] = Field(default_factory=list)
    next_cursor: str | None = Field(
        default=None,
        description="Opaque keyset cursor for fetching the next older page of conversations.",
    )
    has_more: bool = Field(
        default=False,
        description="True when additional older conversations exist beyond this page.",
    )
    response_details: SchemaResponseDetails


# =====================================================================
# Messages, Citations & Message/Thread Branching DTOs
# =====================================================================


class MessageCitationItem(BaseSchema):
    """Verifiable provenance citation attached to an assistant message."""

    id: UUID
    citation_index: int = Field(ge=1)
    citation_type: CitationType
    document_id: UUID | None = None
    document_filename: str | None = None
    file_type: str | None = None
    mime_type: str | None = None
    chunk_asset_id: UUID | None = None
    tabular_table_id: UUID | None = None
    duckdb_table_name: str | None = None
    qdrant_chunk_id: UUID | None = None
    page_number: int | None = None
    section_path: str | None = Field(
        default=None,
        description="Optional section hierarchy breadcrumb (kept distinct from verbatim excerpt).",
    )
    relevance_score: Decimal | None = Field(
        default=None,
        description="Exact Decimal relevance score preserved without float rounding.",
    )
    excerpt: str | None = Field(
        default=None,
        description="Verbatim passage/table text from the cited document chunk.",
    )
    bbox: list[int] | None = Field(
        default=None,
        description="Optional bounding box for PDF/image visual highlighting.",
    )
    cited_in_answer: bool = Field(
        default=True,
        description="True when `[citationIndex]` was explicitly cited inline in the assistant answer.",
    )
    image_url: str | None = Field(
        default=None,
        description="Optional short-lived presigned S3 download URL for image_asset citations.",
    )
    external_url: str | None = Field(
        default=None,
        description="Direct public HTTP/HTTPS URL for external_url web citations.",
    )
    source_title: str | None = Field(
        default=None,
        description="Page/article title for external_url web citations.",
    )


class MessageAttachmentItem(BaseSchema):
    """User-uploaded file or image attachment persisted on a chat message."""

    document_id: UUID
    filename: str
    file_type: str
    mime_type: str | None = None
    file_size_bytes: int | None = None
    kind: Literal["image", "document"] = "document"
    status: IngestionStatus = IngestionStatus.PENDING
    preview_url: str | None = Field(
        default=None,
        description="Optional short-lived presigned S3 GET URL for image attachments.",
    )


class BranchMessageItem(BaseSchema):
    """Single message along the active branch with `< branch_index / branch_count >` sibling info."""

    id: UUID
    conversation_id: UUID
    parent_message_id: UUID | None = None
    turn_index: int = Field(ge=0)
    role: MessageRole
    content: str
    status: MessageStatus = MessageStatus.COMPLETED
    model_name: str | None = None
    token_count: int | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    attachments: list[MessageAttachmentItem] = Field(default_factory=list)
    citations: list[MessageCitationItem] = Field(default_factory=list)
    branch_index: int = Field(
        default=1,
        ge=1,
        description="1-based index of this message among its siblings sharing parent_message_id.",
    )
    branch_count: int = Field(
        default=1,
        ge=1,
        description="Total sibling variants sharing the same parent_message_id.",
    )
    sibling_ids: list[UUID] = Field(
        default_factory=list,
        description="Ordered list of sibling message UUIDs for `< k / N >` branch navigation.",
    )
    created_at: datetime


class ConversationMessagesResponse(BaseSchema):
    """Keyset-paginated active-branch transcript (`root -> active_leaf_message_id`) with branch metadata."""

    conversation_id: UUID
    active_leaf_message_id: UUID | None = None
    messages: list[BranchMessageItem] = Field(default_factory=list)
    next_cursor: str | None = Field(
        default=None,
        description="Opaque keyset cursor (`before_cursor`) to load older messages in this branch.",
    )
    has_more: bool = Field(
        default=False,
        description="True when older messages exist before the oldest message on this page.",
    )
    response_details: SchemaResponseDetails


class MessageOutlineItem(BaseSchema):
    """Lightweight user-turn index item for quick turn-jump navigation in long conversations."""

    id: UUID
    turn_index: int = Field(ge=0)
    preview: str
    created_at: datetime


class ConversationMessageOutlineResponse(BaseSchema):
    """Ordered active-branch index of user messages for jump-to-turn navigation."""

    conversation_id: UUID
    active_leaf_message_id: UUID | None = None
    items: list[MessageOutlineItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class SwitchBranchRequest(BaseSchema):
    """Request to switch the active message branch to the selected sibling/target message."""

    target_message_id: UUID = Field(
        description="Message UUID on the desired branch (resolved downward to its latest leaf)."
    )


class SwitchBranchResponse(BaseSchema):
    """Result after switching active conversation branch and syncing memory."""

    conversation_id: UUID
    previous_leaf_message_id: UUID | None = None
    active_leaf_message_id: UUID
    messages: list[BranchMessageItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class ForkConversationRequest(BaseSchema):
    """Copy-on-Fork request creating a new independent conversation from a message point."""

    source_message_id: UUID = Field(
        description="Message UUID (inclusive) up to which linear history is copied into the fork."
    )
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Optional title for the forked conversation (defaults to 'Fork of <title>').",
    )
    folder_id: UUID | None = Field(
        default=None,
        description="Optional destination folder UUID (defaults to the source conversation's folder).",
    )
    copy_pinned_documents: bool = Field(
        default=True,
        description="Whether to copy the source conversation's pinned RAG documents into the fork.",
    )

    @field_validator("title")
    @classmethod
    def clean_optional_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Fork title must not be blank.")
        return cleaned


class ForkConversationResponse(BaseSchema):
    """Response returned after creating an independent Copy-on-Fork conversation."""

    conversation: ConversationResponse
    copied_message_count: int = Field(ge=0)
    response_details: SchemaResponseDetails


# =====================================================================
# Effective Context Resolver DTO
# =====================================================================


class EffectiveChatContext(BaseSchema):
    """Resolved execution context injected into QueryRouter for a conversation turn."""

    conversation_id: UUID = Field(description="Active conversation UUID.")
    folder_id: UUID | None = Field(
        default=None,
        description="Parent folder UUID if the conversation belongs to a folder.",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Merged Folder + Conversation custom instructions (None when both blank).",
    )
    effective_model: str = Field(
        description="Resolved LLM model (conversation override -> folder default -> MAIN_LLM_MODEL_NAME)."
    )
    pinned_document_ids: list[UUID] | None = Field(
        default=None,
        description="Deduplicated Folder + Conversation pinned document UUIDs, or None when unpinned.",
    )


__all__ = [
    "CreateConversationRequest",
    "UpdateConversationRequest",
    "ConversationResponse",
    "ConversationDetailResponse",
    "ConversationListResponse",
    "MessageCitationItem",
    "BranchMessageItem",
    "ConversationMessagesResponse",
    "SwitchBranchRequest",
    "SwitchBranchResponse",
    "ForkConversationRequest",
    "ForkConversationResponse",
    "EffectiveChatContext",
    "PinDocumentRequest",
    "PinnedDocumentItem",
    "PinnedDocumentResponse",
    "PinnedDocumentListResponse",
    "DeleteResourceResponse",
]
