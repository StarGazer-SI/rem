from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    desc,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk
from modules.personal_chat.chat.model import CHAT_SCHEMA, VISIBILITY_ENUM, Visibility

if TYPE_CHECKING:
    from modules.personal_chat.agent.model import AgentRun
    from modules.personal_chat.chat.model import Conversation, Folder, Message
    from modules.rag.ingestion_pipeline.model import Document
    from modules.system.authentication.auth_model import User


class WorkspaceDocType(str, PyEnum):
    """High-level category of a co-authored workspace document."""

    DOCUMENT = "document"
    MARKDOWN = "markdown"
    CODE = "code"


class DocContentFormat(str, PyEnum):
    """Internal text storage format for co-authored document snapshots."""

    MARKDOWN = "markdown"
    PLAIN_TEXT = "plain_text"


class WorkspaceDocStatus(str, PyEnum):
    """Lifecycle status for a co-authored office document."""

    DRAFT = "draft"
    IN_REVIEW = "in_review"
    FINALIZED = "finalized"
    ARCHIVED = "archived"


class DocAuthorType(str, PyEnum):
    """Whether a document revision was produced by the user or the AI agent."""

    USER = "user"
    AGENT = "agent"


WORKSPACE_DOC_TYPE_ENUM = SAEnum(
    WorkspaceDocType,
    name="workspace_doc_type_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
DOC_CONTENT_FORMAT_ENUM = SAEnum(
    DocContentFormat,
    name="doc_content_format_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
WORKSPACE_DOC_STATUS_ENUM = SAEnum(
    WorkspaceDocStatus,
    name="workspace_doc_status_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
DOC_AUTHOR_TYPE_ENUM = SAEnum(
    DocAuthorType,
    name="doc_author_type_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class WorkspaceDocument(Base, TimestampMixin):
    """Living office document co-authored by user(s) and AI inside a conversation/channel."""

    __tablename__ = "workspace_documents"
    __table_args__ = (
        CheckConstraint("current_version >= 1", name="current_version_positive"),
        Index("ix_chat_ws_docs_owner_status", "owner_user_id", "status"),
        Index("ix_chat_ws_docs_owner_conv", "owner_user_id", "conversation_id"),
        Index("ix_chat_ws_docs_folder", "folder_id"),
        Index("ix_chat_ws_docs_pub_ing", "published_ingestion_document_id"),
        Index("ix_chat_ws_docs_curr_rev", "current_revision_id"),
        Index("ix_chat_ws_docs_lock_run", "locked_by_run_id"),
        Index("ix_chat_ws_docs_ws_channel", "workspace_id", "workspace_channel_id"),
        Index("ix_chat_ws_docs_ws_thread", "workspace_thread_id"),
        {"schema": CHAT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    folder_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.folders.id", ondelete="SET NULL"),
        nullable=True,
    )
    conversation_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    workspace_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
        nullable=True,
    )
    workspace_channel_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.channels.id", ondelete="SET NULL"),
        nullable=True,
    )
    workspace_thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.threads.id", ondelete="SET NULL"),
        nullable=True,
    )
    published_ingestion_document_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.documents.id", ondelete="SET NULL"),
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    doc_type: Mapped[WorkspaceDocType] = mapped_column(
        WORKSPACE_DOC_TYPE_ENUM,
        default=WorkspaceDocType.DOCUMENT,
        server_default=text("'document'"),
        nullable=False,
    )
    content_format: Mapped[DocContentFormat] = mapped_column(
        DOC_CONTENT_FORMAT_ENUM,
        default=DocContentFormat.MARKDOWN,
        server_default=text("'markdown'"),
        nullable=False,
    )
    status: Mapped[WorkspaceDocStatus] = mapped_column(
        WORKSPACE_DOC_STATUS_ENUM,
        default=WorkspaceDocStatus.DRAFT,
        server_default=text("'draft'"),
        nullable=False,
    )
    visibility: Mapped[Visibility] = mapped_column(
        VISIBILITY_ENUM,
        default=Visibility.PRIVATE,
        server_default=text("'private'"),
        nullable=False,
    )
    current_version: Mapped[int] = mapped_column(
        Integer,
        default=1,
        server_default=text("1"),
        nullable=False,
    )
    current_revision_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            f"{CHAT_SCHEMA}.document_revisions.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_workspace_documents_current_revision_id_document_revisions",
        ),
        nullable=True,
    )
    locked_by_run_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("agent.agent_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    coauthor_messages_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        server_default=text("'[]'::jsonb"),
        nullable=False,
    )

    # Relationships
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    folder: Mapped["Folder | None"] = relationship("Folder", back_populates="workspace_documents")
    conversation: Mapped["Conversation | None"] = relationship(
        "Conversation",
        back_populates="workspace_documents",
    )
    published_ingestion_document: Mapped["Document | None"] = relationship(
        "Document",
        foreign_keys=[published_ingestion_document_id],
        viewonly=True,
    )
    revisions: Mapped[list["DocumentRevision"]] = relationship(
        "DocumentRevision",
        back_populates="document",
        foreign_keys="[DocumentRevision.document_id]",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    current_revision: Mapped["DocumentRevision | None"] = relationship(
        "DocumentRevision",
        foreign_keys=[current_revision_id],
        post_update=True,
    )
    locked_by_run: Mapped["AgentRun | None"] = relationship(
        "AgentRun",
        foreign_keys=[locked_by_run_id],
    )


class DocumentRevision(Base, TimestampMixin):
    """Immutable snapshot of a co-authored workspace document."""

    __tablename__ = "document_revisions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_number", name="uq_doc_revisions_doc_version"),
        CheckConstraint("version_number >= 1", name="version_number_positive"),
        Index("ix_chat_doc_rev_doc_ver_desc", "document_id", desc("version_number")),
        Index("ix_chat_doc_rev_author", "author_user_id"),
        Index("ix_chat_doc_rev_msg", "source_message_id"),
        {"schema": CHAT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.workspace_documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    author_type: Mapped[DocAuthorType] = mapped_column(DOC_AUTHOR_TYPE_ENUM, nullable=False)
    author_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    change_summary: Mapped[str | None] = mapped_column(String(500), nullable=True)
    content_text: Mapped[str] = mapped_column(
        Text,
        default="",
        server_default=text("''"),
        nullable=False,
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Relationships
    document: Mapped["WorkspaceDocument"] = relationship(
        "WorkspaceDocument",
        back_populates="revisions",
        foreign_keys=[document_id],
    )
    author_user: Mapped["User | None"] = relationship("User", foreign_keys=[author_user_id], viewonly=True)
    source_message: Mapped["Message | None"] = relationship("Message", foreign_keys=[source_message_id])


__all__ = [
    "WorkspaceDocType",
    "DocContentFormat",
    "WorkspaceDocStatus",
    "DocAuthorType",
    "WorkspaceDocument",
    "DocumentRevision",
]
