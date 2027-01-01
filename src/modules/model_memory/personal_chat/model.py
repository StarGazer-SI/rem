from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from modules.personal_chat.chat.model import Conversation, Folder, Message
    from modules.system.authentication.auth_model import User

MEMORY_SCHEMA = "memory"


class ConversationTopic(Base, TimestampMixin):
    """Topic Bucket within a conversation storing a Two-Band Living Topic Brief and Qdrant sync state."""

    __tablename__ = "conversation_topics"
    __table_args__ = (
        CheckConstraint("turn_count >= 0", name="turn_count_non_negative"),
        CheckConstraint("last_turn_index >= 0", name="last_turn_index_non_negative"),
        CheckConstraint("version >= 1", name="version_positive"),
        Index(
            "ix_mem_topics_conv_active",
            "conversation_id",
            "is_active",
            desc("last_touched_at"),
        ),
        Index(
            "ix_mem_topics_conv_focus",
            "conversation_id",
            unique=True,
            postgresql_where=text("is_current_focus = true"),
        ),
        Index("ix_mem_topics_owner", "owner_user_id"),
        Index("ix_mem_topics_qdrant", "qdrant_point_id"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    summary_brief: Mapped[str] = mapped_column(
        Text,
        default="",
        server_default=text("''"),
        nullable=False,
    )
    turn_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    uncompacted_token_est: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    last_turn_index: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    qdrant_point_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    is_current_focus: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    needs_recompaction: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(
        Integer,
        default=1,
        server_default=text("1"),
        nullable=False,
    )
    qdrant_synced_version: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    last_touched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        foreign_keys=[conversation_id],
        viewonly=True,
    )
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    turns: Mapped[list["MemoryTurn"]] = relationship(
        "MemoryTurn",
        foreign_keys="MemoryTurn.topic_id",
        back_populates="topic",
    )


class MemoryTurn(Base, TimestampMixin):
    """Per-turn raw memory ledger with topic ownership, compaction state, and compact action_trace."""

    __tablename__ = "memory_turns"
    __table_args__ = (
        UniqueConstraint(
            "conversation_id",
            "assistant_message_id",
            name="uq_memory_turns_conv_assistant_msg",
        ),
        CheckConstraint("turn_index >= 1", name="turn_index_positive"),
        Index(
            "ix_mem_turns_conv_branch_idx",
            "conversation_id",
            "is_active_branch",
            desc("turn_index"),
        ),
        Index(
            "ix_mem_turns_topic_uncompacted",
            "topic_id",
            "is_active_branch",
            "is_compacted",
            "turn_index",
        ),
        Index(
            "ix_mem_turns_secondary_topic",
            "secondary_topic_id",
            postgresql_where=text("secondary_topic_id IS NOT NULL"),
        ),
        Index("ix_mem_turns_owner", "owner_user_id"),
        Index("ix_mem_turns_user_msg", "user_message_id"),
        Index("ix_mem_turns_asst_msg", "assistant_message_id"),
        Index("ix_mem_turns_hash", "conversation_id", "original_content_hash"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MEMORY_SCHEMA}.conversation_topics.id", ondelete="SET NULL"),
        nullable=True,
    )
    secondary_topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MEMORY_SCHEMA}.conversation_topics.id", ondelete="SET NULL"),
        nullable=True,
    )
    user_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    assistant_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    is_compacted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    is_active_branch: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    token_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    action_trace: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    original_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Relationships
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        foreign_keys=[conversation_id],
        viewonly=True,
    )
    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    topic: Mapped["ConversationTopic | None"] = relationship(
        "ConversationTopic",
        foreign_keys=[topic_id],
        back_populates="turns",
    )
    secondary_topic: Mapped["ConversationTopic | None"] = relationship(
        "ConversationTopic",
        foreign_keys=[secondary_topic_id],
        viewonly=True,
    )
    user_message: Mapped["Message | None"] = relationship(
        "Message",
        foreign_keys=[user_message_id],
        viewonly=True,
    )
    assistant_message: Mapped["Message | None"] = relationship(
        "Message",
        foreign_keys=[assistant_message_id],
        viewonly=True,
    )


class MemorySyncOutbox(Base, TimestampMixin):
    """Transactional outbox ensuring PostgreSQL -> Qdrant eventual consistency on mutations/deletes."""

    __tablename__ = "sync_outbox"
    __table_args__ = (
        Index("ix_mem_outbox_conv_created", "conversation_id", "created_at"),
        Index("ix_mem_outbox_created", "created_at"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )
    conversation_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )
    topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=True,
    )
    op: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        server_default=text("'{}'::jsonb"),
        nullable=False,
    )
    attempts: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )


class UserMemory(Base, TimestampMixin):
    """Tier 2 private global user memory (standing preferences, rules, facts; never RAG-filtered)."""

    __tablename__ = "user_memories"
    __table_args__ = (
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        Index(
            "ix_mem_user_memories_owner_pinned",
            "owner_user_id",
            desc("is_pinned"),
            desc("updated_at"),
        ),
        Index(
            "ix_mem_user_memories_source_conv",
            "source_conversation_id",
            postgresql_where=text("source_conversation_id IS NOT NULL"),
        ),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    category: Mapped[str] = mapped_column(
        String(32),
        default="preference",
        server_default=text("'preference'"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    is_pinned: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    source_conversation_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="SET NULL"),
        nullable=True,
    )

    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)


class FolderMemory(Base, TimestampMixin):
    """Tier 3 private project/folder memory scoped to a user-owned folder (never RAG-filtered)."""

    __tablename__ = "folder_memories"
    __table_args__ = (
        CheckConstraint("token_count >= 0", name="token_count_non_negative"),
        Index(
            "ix_mem_folder_memories_folder_pinned",
            "folder_id",
            desc("is_pinned"),
            desc("updated_at"),
        ),
        Index("ix_mem_folder_memories_owner", "owner_user_id"),
        Index(
            "ix_mem_folder_memories_source_conv",
            "source_conversation_id",
            postgresql_where=text("source_conversation_id IS NOT NULL"),
        ),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    owner_user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="CASCADE"),
        nullable=False,
    )
    folder_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.folders.id", ondelete="CASCADE"),
        nullable=False,
    )
    category: Mapped[str] = mapped_column(
        String(32),
        default="fact",
        server_default=text("'fact'"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    is_pinned: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    source_conversation_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("chat.conversations.id", ondelete="SET NULL"),
        nullable=True,
    )

    owner: Mapped["User"] = relationship("User", foreign_keys=[owner_user_id], viewonly=True)
    folder: Mapped["Folder"] = relationship("Folder", foreign_keys=[folder_id], viewonly=True)


__all__ = [
    "MEMORY_SCHEMA",
    "ConversationTopic",
    "MemoryTurn",
    "MemorySyncOutbox",
    "UserMemory",
    "FolderMemory",
]
