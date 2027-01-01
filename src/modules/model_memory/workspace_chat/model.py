from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    desc,
    text,
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from base.postgres_base import Base, TimestampMixin, uuid_pk
from modules.model_memory.shared.mixins import (
    MEMORY_SCHEMA,
    MemorySyncOutboxColumnsMixin,
    MemoryTurnColumnsMixin,
    ScopedMemoryEntryColumnsMixin,
    TopicBucketColumnsMixin,
)

if TYPE_CHECKING:
    from modules.workspace.model import (
        Workspace,
        WorkspaceChannel,
        WorkspaceMessage,
        WorkspaceThread,
    )


class WorkspaceConversationTopic(Base, TimestampMixin, TopicBucketColumnsMixin):
    """Topic Bucket v2 scoped to a Workspace channel or reply thread (`stream_id = thread_id or channel_id`)."""

    __tablename__ = "ws_conversation_topics"
    __table_args__ = (
        CheckConstraint("turn_count >= 0", name="ws_turn_count_non_negative"),
        CheckConstraint("last_turn_index >= 0", name="ws_last_turn_index_non_negative"),
        CheckConstraint("version >= 1", name="ws_version_positive"),
        Index(
            "ix_ws_mem_topics_stream_active",
            "stream_id",
            "is_active",
            desc("last_touched_at"),
        ),
        Index(
            "ix_ws_mem_topics_stream_focus",
            "stream_id",
            unique=True,
            postgresql_where=text("is_current_focus = true"),
        ),
        Index("ix_ws_mem_topics_workspace", "workspace_id"),
        Index("ix_ws_mem_topics_channel", "channel_id"),
        Index("ix_ws_mem_topics_thread", "thread_id"),
        Index("ix_ws_mem_topics_qdrant", "qdrant_point_id"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    stream_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )

    turns: Mapped[list["WorkspaceMemoryTurn"]] = relationship(
        "WorkspaceMemoryTurn",
        foreign_keys="WorkspaceMemoryTurn.topic_id",
        back_populates="topic",
    )

    @property
    def conversation_id(self) -> UUID:
        return self.stream_id


class WorkspaceMemoryTurn(Base, TimestampMixin, MemoryTurnColumnsMixin):
    """Atomic per-message raw memory ledger for multi-user Workspace channels & threads."""

    __tablename__ = "ws_memory_turns"
    __table_args__ = (
        UniqueConstraint(
            "stream_id",
            "message_id",
            name="uq_ws_memory_turns_stream_msg",
        ),
        CheckConstraint("turn_index >= 1", name="ws_turn_index_positive"),
        Index(
            "ix_ws_mem_turns_stream_idx",
            "stream_id",
            "is_active_branch",
            desc("turn_index"),
        ),
        Index(
            "ix_ws_mem_turns_topic_uncompacted",
            "topic_id",
            "is_active_branch",
            "is_compacted",
            "turn_index",
        ),
        Index(
            "ix_ws_mem_turns_secondary_topic",
            "secondary_topic_id",
            postgresql_where=text("secondary_topic_id IS NOT NULL"),
        ),
        Index("ix_ws_mem_turns_workspace", "workspace_id"),
        Index("ix_ws_mem_turns_msg", "message_id"),
        Index("ix_ws_mem_turns_sender", "sender_user_id"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    channel_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.channels.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.threads.id", ondelete="CASCADE"),
        nullable=True,
    )
    stream_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )
    topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MEMORY_SCHEMA}.ws_conversation_topics.id", ondelete="SET NULL"),
        nullable=True,
    )
    secondary_topic_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey(f"{MEMORY_SCHEMA}.ws_conversation_topics.id", ondelete="SET NULL"),
        nullable=True,
    )
    speaker_type: Mapped[str] = mapped_column(
        String(16),
        default="human",
        server_default=text("'human'"),
        nullable=False,
    )
    sender_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    reply_to_message_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.messages.id", ondelete="SET NULL"),
        nullable=True,
    )

    topic: Mapped["WorkspaceConversationTopic | None"] = relationship(
        "WorkspaceConversationTopic",
        foreign_keys=[topic_id],
        back_populates="turns",
    )


class WorkspaceMemorySyncOutbox(Base, TimestampMixin, MemorySyncOutboxColumnsMixin):
    """Transactional outbox ensuring PostgreSQL -> Workspace Qdrant eventual consistency."""

    __tablename__ = "ws_sync_outbox"
    __table_args__ = (
        Index("ix_ws_mem_outbox_stream_created", "stream_id", "created_at"),
        Index("ix_ws_mem_outbox_created", "created_at"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )
    stream_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
    )

    @property
    def owner_user_id(self) -> UUID:
        return self.workspace_id

    @property
    def conversation_id(self) -> UUID:
        return self.stream_id


class WorkspaceMemory(Base, TimestampMixin, ScopedMemoryEntryColumnsMixin):
    """Team-shared standing Workspace memory injected into Zone 1 (strictly isolated from personal UserMemory)."""

    __tablename__ = "ws_memories"
    __table_args__ = (
        CheckConstraint("token_count >= 0", name="ws_memory_token_count_non_negative"),
        Index(
            "ix_ws_mem_entries_workspace_pinned",
            "workspace_id",
            desc("is_pinned"),
            desc("updated_at"),
        ),
        Index("ix_ws_mem_entries_creator", "created_by_user_id"),
        {"schema": MEMORY_SCHEMA},
    )

    id: Mapped[uuid_pk]
    workspace_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
        nullable=False,
    )
    created_by_user_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("auth.users.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_channel_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("workspace.channels.id", ondelete="SET NULL"),
        nullable=True,
    )


__all__ = [
    "MEMORY_SCHEMA",
    "WorkspaceConversationTopic",
    "WorkspaceMemoryTurn",
    "WorkspaceMemorySyncOutbox",
    "WorkspaceMemory",
]
