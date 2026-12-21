from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum as PyEnum
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    desc,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from modules.personal_chat.agent.model import AgentRun, HILApproval
    from modules.coworkspace.model import WorkspaceDocument
    from modules.rag.ingestion_pipeline.model import ChunkAsset, Document, TabularTable
    from modules.system.authentication.auth_model import User

CHAT_SCHEMA = "chat"


class Visibility(str, PyEnum):
    """Resource visibility scope (Phase 1 personal; Phase 2 group-ready)."""

    PRIVATE = "private"


class ConversationStatus(str, PyEnum):
    """Lifecycle status for a personal chat thread."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    WAITING_HIL = "waiting_hil"


class MessageRole(str, PyEnum):
    """Sender role of a persisted chat message."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MessageStatus(str, PyEnum):
    """Delivery/generation state of a chat message."""

    STREAMING = "streaming"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CitationType(str, PyEnum):
    """Source modality referenced by a message citation."""

    TEXT_CHUNK = "text_chunk"
    IMAGE_ASSET = "image_asset"
    TABULAR_SQL = "tabular_sql"
    EXTERNAL_URL = "external_url"


# Reusable Postgres native enum instances bound to the `chat` schema
VISIBILITY_ENUM = SAEnum(
    Visibility,
    name="visibility_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CONVERSATION_STATUS_ENUM = SAEnum(
    ConversationStatus,
    name="conversation_status_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
MESSAGE_ROLE_ENUM = SAEnum(
    MessageRole,
    name="message_role_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
MESSAGE_STATUS_ENUM = SAEnum(
    MessageStatus,
    name="message_status_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)
CITATION_TYPE_ENUM = SAEnum(
    CitationType,
    name="citation_type_enum",
    schema=CHAT_SCHEMA,
    native_enum=True,
    values_callable=lambda e: [m.value for m in e],
)


class Folder(Base, TimestampMixin):
    """User workspace folder grouping chats with shared custom instructions and pinned RAG docs."""

    __tablename__ = "folders"
    __table_args__ = (
        UniqueConstraint("owner_user_id", "name", name="uq_folders_owner_name"),
        Index("ix_chat_folders_owner_archived", "owner_user_id", "is_archived"),
        {"schema": CHAT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str | None] = mapped_column(String(500), nullable=True)
    custom_instructions: Mapped[str | None] = mapped_column(Text, nullable=True)
    default_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    visibility: Mapped[Visibility] = mapped_column(
        VISIBILITY_ENUM,
        default=Visibility.PRIVATE,
        server_default=text("'private'"),
        nullable=False,
    )
    is_archived: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )

    # Relationships
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    conversations: Mapped[list["Conversation"]] = relationship(
        "Conversation",
        back_populates="folder",
        passive_deletes=True,
    )
    pinned_documents: Mapped[list["FolderDocument"]] = relationship(
        "FolderDocument",
        back_populates="folder",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    workspace_documents: Mapped[list["WorkspaceDocument"]] = relationship(
        "WorkspaceDocument",
        back_populates="folder",
        passive_deletes=True,
    )


class Conversation(Base, TimestampMixin):
    """Personal chat thread supporting message branching, copy-on-fork lineage, and HIL status."""

    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint("turn_count >= 0", name="turn_count_non_negative"),
        Index("ix_chat_conv_owner_last_msg", "owner_user_id", desc("last_message_at")),
        Index(
            "ix_chat_conv_owner_activity_id_desc",
            "owner_user_id",
            desc("last_message_at"),
            desc("id"),
        ),
        Index("ix_chat_conv_owner_folder", "owner_user_id", "folder_id"),
        Index("ix_chat_conv_status", "status"),
        Index("ix_chat_conv_active_leaf", "active_leaf_message_id"),
        Index("ix_chat_conv_fork_conv", "forked_from_conversation_id"),
        Index("ix_chat_conv_fork_msg", "forked_from_message_id"),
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
    title: Mapped[str] = mapped_column(
        String(255),
        default="New Chat",
        server_default=text("'New Chat'"),
        nullable=False,
    )
    custom_instructions: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_override: Mapped[str | None] = mapped_column(String(128), nullable=True)
    visibility: Mapped[Visibility] = mapped_column(
        VISIBILITY_ENUM,
        default=Visibility.PRIVATE,
        server_default=text("'private'"),
        nullable=False,
    )
    status: Mapped[ConversationStatus] = mapped_column(
        CONVERSATION_STATUS_ENUM,
        default=ConversationStatus.ACTIVE,
        server_default=text("'active'"),
        nullable=False,
    )
    active_leaf_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            f"{CHAT_SCHEMA}.messages.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_conversations_active_leaf_message_id_messages",
        ),
        nullable=True,
    )
    forked_from_conversation_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    forked_from_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(
            f"{CHAT_SCHEMA}.messages.id",
            ondelete="SET NULL",
            use_alter=True,
            name="fk_conversations_forked_from_message_id_messages",
        ),
        nullable=True,
    )
    turn_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=True,
    )

    # Relationships
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    folder: Mapped["Folder | None"] = relationship("Folder", back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="conversation",
        foreign_keys="[Message.conversation_id]",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    active_leaf_message: Mapped["Message | None"] = relationship(
        "Message",
        foreign_keys=[active_leaf_message_id],
        post_update=True,
    )
    forked_from_conversation: Mapped["Conversation | None"] = relationship(
        "Conversation",
        remote_side="Conversation.id",
        foreign_keys=[forked_from_conversation_id],
    )
    forked_from_message: Mapped["Message | None"] = relationship(
        "Message",
        foreign_keys=[forked_from_message_id],
        post_update=True,
    )
    pinned_documents: Mapped[list["ConversationDocument"]] = relationship(
        "ConversationDocument",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    workspace_documents: Mapped[list["WorkspaceDocument"]] = relationship(
        "WorkspaceDocument",
        back_populates="conversation",
        passive_deletes=True,
    )
    agent_runs: Mapped[list["AgentRun"]] = relationship(
        "AgentRun",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    hil_approvals: Mapped[list["HILApproval"]] = relationship(
        "HILApproval",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Message(Base, TimestampMixin):
    """Tree-structured chat turn supporting edit/regenerate message branching."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("turn_index >= 0", name="turn_index_non_negative"),
        CheckConstraint(
            "token_count IS NULL OR token_count >= 0",
            name="token_count_non_negative",
        ),
        Index("ix_chat_msg_conv_created", "conversation_id", "created_at"),
        Index(
            "ix_chat_msg_conv_created_id_desc",
            "conversation_id",
            desc("created_at"),
            desc("id"),
        ),
        Index("ix_chat_msg_conv_parent", "conversation_id", "parent_message_id"),
        Index("ix_chat_msg_owner", "owner_user_id"),
        {"schema": CHAT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    parent_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[MessageRole] = mapped_column(MESSAGE_ROLE_ENUM, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[MessageStatus] = mapped_column(
        MESSAGE_STATUS_ENUM,
        default=MessageStatus.COMPLETED,
        server_default=text("'completed'"),
        nullable=False,
    )
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )

    # Relationships
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="messages",
        foreign_keys=[conversation_id],
    )
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    parent_message: Mapped["Message | None"] = relationship(
        "Message",
        remote_side="Message.id",
        foreign_keys=[parent_message_id],
    )
    citations: Mapped[list["MessageCitation"]] = relationship(
        "MessageCitation",
        back_populates="message",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class MessageCitation(Base, TimestampMixin):
    """Verifiable RAG, visual asset, or DuckDB SQL provenance record attached to an assistant message."""

    __tablename__ = "message_citations"
    __table_args__ = (
        UniqueConstraint(
            "message_id",
            "citation_index",
            name="uq_message_citations_msg_idx",
        ),
        CheckConstraint("citation_index >= 1", name="citation_index_positive"),
        Index("ix_chat_cit_doc", "document_id"),
        Index("ix_chat_cit_asset", "chunk_asset_id"),
        Index("ix_chat_cit_tabular", "tabular_table_id"),
        Index("ix_chat_cit_qdrant", "qdrant_chunk_id"),
        {"schema": CHAT_SCHEMA},
    )

    id: Mapped[uuid_pk]
    message_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.documents.id", ondelete="SET NULL"),
        nullable=True,
    )
    chunk_asset_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.chunk_assets.id", ondelete="SET NULL"),
        nullable=True,
    )
    tabular_table_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.tabular_tables.id", ondelete="SET NULL"),
        nullable=True,
    )
    qdrant_chunk_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    citation_index: Mapped[int] = mapped_column(Integer, nullable=False)
    citation_type: Mapped[CitationType] = mapped_column(CITATION_TYPE_ENUM, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    relevance_score: Mapped[Decimal | None] = mapped_column(
        Numeric(6, 5),
        nullable=True,
    )
    excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Relationships
    message: Mapped["Message"] = relationship("Message", back_populates="citations")
    document: Mapped["Document | None"] = relationship("Document", foreign_keys=[document_id], viewonly=True)
    chunk_asset: Mapped["ChunkAsset | None"] = relationship("ChunkAsset", foreign_keys=[chunk_asset_id], viewonly=True)
    tabular_table: Mapped["TabularTable | None"] = relationship(
        "TabularTable",
        foreign_keys=[tabular_table_id],
        viewonly=True,
    )


class FolderDocument(Base, TimestampMixin):
    """Many-to-many join pinning uploaded RAG documents to a Folder."""

    __tablename__ = "folder_documents"
    __table_args__ = (
        Index("ix_chat_folder_docs_doc", "document_id"),
        Index("ix_chat_folder_docs_user", "pinned_by_user_id"),
        {"schema": CHAT_SCHEMA},
    )

    folder_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.folders.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    pinned_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Relationships
    folder: Mapped["Folder"] = relationship("Folder", back_populates="pinned_documents")
    document: Mapped["Document"] = relationship("Document", foreign_keys=[document_id], viewonly=True)
    pinned_by: Mapped["User"] = relationship("User", foreign_keys=[pinned_by_user_id], viewonly=True)


class ConversationDocument(Base, TimestampMixin):
    """Many-to-many join pinning uploaded RAG documents to a single Conversation."""

    __tablename__ = "conversation_documents"
    __table_args__ = (
        Index("ix_chat_conv_docs_doc", "document_id"),
        Index("ix_chat_conv_docs_user", "pinned_by_user_id"),
        {"schema": CHAT_SCHEMA},
    )

    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{CHAT_SCHEMA}.conversations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("ingestion.documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    pinned_by_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Relationships
    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="pinned_documents")
    document: Mapped["Document"] = relationship("Document", foreign_keys=[document_id], viewonly=True)
    pinned_by: Mapped["User"] = relationship("User", foreign_keys=[pinned_by_user_id], viewonly=True)


__all__ = [
    "CHAT_SCHEMA",
    "Visibility",
    "ConversationStatus",
    "MessageRole",
    "MessageStatus",
    "CitationType",
    "VISIBILITY_ENUM",
    "Folder",
    "Conversation",
    "Message",
    "MessageCitation",
    "FolderDocument",
    "ConversationDocument",
]
