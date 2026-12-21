from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from base.schema import BaseSchema
from modules.coworkspace.model import (
    DocAuthorType,
    DocContentFormat,
    WorkspaceDocStatus,
    WorkspaceDocType,
)
from modules.personal_chat.chat.model import Visibility
from utils.schema_response import SchemaResponseDetails

ExportFormat = Literal["docx", "pdf", "md"]
CoAuthorMode = Literal["auto", "edit", "chat"]


class CreateWorkspaceDocumentRequest(BaseSchema):
    """Payload to create a new strictly conversation-scoped CoWorkspace document."""

    conversation_id: UUID = Field(
        description="Required owning conversation UUID (CoWorkspace docs never leak across conversations).",
    )
    title: str = Field(min_length=1, max_length=255)
    doc_type: WorkspaceDocType = Field(default=WorkspaceDocType.DOCUMENT)
    content_format: DocContentFormat = Field(default=DocContentFormat.MARKDOWN)
    initial_content: str = Field(default="", max_length=2_000_000)
    change_summary: str | None = Field(default=None, max_length=500)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be blank.")
        return cleaned


class UpdateWorkspaceDocumentRequest(BaseSchema):
    """Partial update for workspace document metadata (title, status)."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    status: WorkspaceDocStatus | None = Field(default=None)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title must not be blank.")
        return cleaned


class AutoSaveDraftRequest(BaseSchema):
    """Lightweight real-time auto-save payload (coalesces into active revision within window)."""

    content_text: str = Field(max_length=2_000_000)
    title: str | None = Field(default=None, min_length=1, max_length=255)
    base_hash: str | None = Field(
        default=None,
        max_length=64,
        description="Optional SHA-256 content hash the editor started from (409 on conflict if stale).",
    )
    base_version: int | None = Field(
        default=None,
        ge=1,
        description="Optional revision version the editor started from (blocks overwriting newer AI revisions without self-conflicting same-user real-time typing).",
    )
    client_seq: int | None = Field(
        default=None,
        ge=0,
        description="Optional monotonic sequence number per client session to drop stale out-of-order WS frames.",
    )
    force_checkpoint: bool = Field(
        default=False,
        description="Set True to force an immutable version snapshot (e.g., named milestone).",
    )
    change_summary: str | None = Field(default=None, max_length=500)


class AutoSaveDraftResponse(BaseSchema):
    """Compact auto-save response indicating whether the edit was coalesced or snapshotted."""

    document_id: UUID
    version_number: int
    content_hash: str
    coalesced: bool = Field(
        default=True,
        description="True when saved in-place into the current revision; False when a new version snapshot was created.",
    )
    deduplicated: bool = Field(
        default=False,
        description="True when content matched the latest hash and no DB write was needed.",
    )
    saved_at: datetime
    response_details: SchemaResponseDetails


class CreateDocumentRevisionRequest(BaseSchema):
    """Payload to append a new immutable revision v(N+1) from a user edit."""

    content_text: str = Field(max_length=2_000_000)
    change_summary: str | None = Field(default=None, max_length=500)
    source_message_id: UUID | None = Field(default=None)


class RollbackDocumentRequest(BaseSchema):
    """Payload to restore a prior revision by appending a new immutable version."""

    target_version: int = Field(ge=1)
    change_summary: str | None = Field(default=None, max_length=500)


class DocumentRevisionResponse(BaseSchema):
    """Immutable document snapshot with optional hydrated presigned URLs for embedded images."""

    id: UUID
    document_id: UUID
    version_number: int
    author_type: DocAuthorType
    author_user_id: UUID | None = None
    source_message_id: UUID | None = None
    change_summary: str | None = None
    content_text: str
    hydrated_content_text: str | None = Field(
        default=None,
        description="Content with `cowork-asset://<id>` URIs hydrated to fresh presigned S3 URLs for editor display.",
    )
    resolved_assets: dict[str, str] = Field(
        default_factory=dict,
        description="Map of `cowork-asset://<id>` -> fresh presigned S3 URL.",
    )
    content_hash: str
    created_at: datetime


class WorkspaceDocumentSummaryResponse(BaseSchema):
    """Workspace document metadata summary (without full revision text)."""

    id: UUID
    owner_user_id: UUID
    conversation_id: UUID | None = None
    published_ingestion_document_id: UUID | None = None
    title: str
    doc_type: WorkspaceDocType
    content_format: DocContentFormat
    status: WorkspaceDocStatus
    visibility: Visibility
    current_version: int
    current_revision_id: UUID | None = None
    is_locked: bool = False
    locked_by_run_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceDocumentDetailResponse(BaseSchema):
    document: WorkspaceDocumentSummaryResponse
    current_revision: DocumentRevisionResponse | None = None
    response_details: SchemaResponseDetails


class WorkspaceDocumentListResponse(BaseSchema):
    documents: list[WorkspaceDocumentSummaryResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DocumentRevisionDetailResponse(BaseSchema):
    revision: DocumentRevisionResponse
    deduplicated: bool = False
    response_details: SchemaResponseDetails


class DocumentRevisionListResponse(BaseSchema):
    document_id: UUID
    revisions: list[DocumentRevisionResponse] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class DocumentDiffResponse(BaseSchema):
    document_id: UUID
    from_version: int
    to_version: int
    unified_diff: str
    added_lines: int
    removed_lines: int
    changed: bool
    response_details: SchemaResponseDetails


class PublishToRAGResponse(BaseSchema):
    document: WorkspaceDocumentSummaryResponse
    ingestion_document_id: UUID
    ingestion_status: str
    storage_key: str
    response_details: SchemaResponseDetails


class DeleteWorkspaceDocumentResponse(BaseSchema):
    deleted: bool
    document_id: UUID
    response_details: SchemaResponseDetails


# =====================================================================
# Image Upload, Office Import & CoAuthor Collaboration DTOs
# =====================================================================


class UploadCoWorkspaceImageResponse(BaseSchema):
    """Result after uploading an image into a CoWorkspace document."""

    asset_id: UUID
    asset_uri: str = Field(description="Durable URI (`cowork-asset://<uuid>`) saved in revisions.")
    filename: str
    mime_type: str
    file_size_bytes: int
    preview_url: str | None = Field(
        default=None,
        description="Short-lived presigned S3 GET URL for immediate WYSIWYG rendering.",
    )
    markdown: str = Field(
        description="Ready-to-insert durable Markdown image syntax (`![caption](cowork-asset://<uuid>)`).",
    )
    response_details: SchemaResponseDetails


class CoAuthorMessageItem(BaseSchema):
    """Single persisted turn inside a CoWorkspace document's CoAuthor side-panel chat."""

    id: str
    role: Literal["user", "assistant"]
    author_user_id: UUID | None = None
    content: str
    selected_text: str | None = None
    version_after: int | None = None
    document_updated: bool = False
    created_at: datetime


class CoAuthorHistoryResponse(BaseSchema):
    """Persisted document-scoped CoAuthor side-panel chat history."""

    document_id: UUID
    messages: list[CoAuthorMessageItem] = Field(default_factory=list)
    response_details: SchemaResponseDetails


class ClearCoAuthorHistoryResponse(BaseSchema):
    document_id: UUID
    cleared: bool = True
    response_details: SchemaResponseDetails


class CoAuthorRequest(BaseSchema):
    """Instruction sent to the RAG-powered CoAuthor agent inside CoWorkspace."""

    instruction: str = Field(min_length=1, max_length=16_000)
    selected_text: str | None = Field(
        default=None,
        max_length=16_000,
        description="Optional highlighted text snippet in the editor for surgical replacement/review.",
    )
    mode: CoAuthorMode = Field(
        default="auto",
        description="'auto' lets CoAuthor decide between replying or editing; 'edit' forces revision; 'chat' is read-only.",
    )
    stream: bool = Field(
        default=True,
        description="True for live SSE (`text/event-stream`); False for synchronous JSON response.",
    )

    @field_validator("instruction")
    @classmethod
    def clean_instruction(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("instruction must not be blank.")
        return cleaned


class CoAuthorTurnResponse(BaseSchema):
    """Synchronous JSON response for a completed CoAuthor collaboration turn."""

    document_id: UUID
    reply: str
    document_updated: bool = False
    version_number: int
    change_summary: str | None = None
    content_text: str | None = None
    hydrated_content_text: str | None = None
    resolved_assets: dict[str, str] = Field(default_factory=dict)
    added_lines: int = 0
    removed_lines: int = 0
    response_details: SchemaResponseDetails


__all__ = [
    "ExportFormat",
    "CoAuthorMode",
    "CreateWorkspaceDocumentRequest",
    "UpdateWorkspaceDocumentRequest",
    "AutoSaveDraftRequest",
    "AutoSaveDraftResponse",
    "CreateDocumentRevisionRequest",
    "RollbackDocumentRequest",
    "DocumentRevisionResponse",
    "WorkspaceDocumentSummaryResponse",
    "WorkspaceDocumentDetailResponse",
    "WorkspaceDocumentListResponse",
    "DocumentRevisionDetailResponse",
    "DocumentRevisionListResponse",
    "DocumentDiffResponse",
    "PublishToRAGResponse",
    "DeleteWorkspaceDocumentResponse",
    "UploadCoWorkspaceImageResponse",
    "CoAuthorMessageItem",
    "CoAuthorHistoryResponse",
    "ClearCoAuthorHistoryResponse",
    "CoAuthorRequest",
    "CoAuthorTurnResponse",
]
