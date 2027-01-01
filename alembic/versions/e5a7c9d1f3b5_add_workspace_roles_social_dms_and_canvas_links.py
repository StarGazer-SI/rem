"""Add Workspace custom roles, invites, categories, per-user sidebar prefs, DMs, social features & CoWorkspace canvas links.

Revision ID: e5a7c9d1f3b5
Revises: d4f6a8b0c2e4
Create Date: 2027-01-01 19:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "e5a7c9d1f3b5"
down_revision: Union[str, Sequence[str], None] = "d4f6a8b0c2e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Enum for channel types (text, announcement, forum, dm)
    channel_type_enum = postgresql.ENUM(
        "text",
        "announcement",
        "forum",
        "dm",
        name="channel_type_enum",
        schema="workspace",
        create_type=False,
    )
    channel_type_enum.create(op.get_bind(), checkfirst=True)

    # 2. workspace.channel_categories (must exist before channels.category_id FK)
    op.create_table(
        "channel_categories",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("sort_order", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "is_collapsed_default",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("workspace_id", "name", name="uq_ws_categories_ws_name"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_categories_ws_order",
        "channel_categories",
        ["workspace_id", "sort_order"],
        schema="workspace",
    )

    # 3. Extend workspace.channels
    op.add_column(
        "channels",
        sa.Column(
            "category_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channel_categories.id", ondelete="SET NULL"),
            nullable=True,
        ),
        schema="workspace",
    )
    op.add_column(
        "channels",
        sa.Column(
            "channel_type",
            channel_type_enum,
            nullable=False,
            server_default=sa.text("'text'"),
        ),
        schema="workspace",
    )
    op.add_column(
        "channels",
        sa.Column("sort_order", sa.Integer(), nullable=False, server_default=sa.text("0")),
        schema="workspace",
    )
    op.add_column(
        "channels",
        sa.Column("dm_key", sa.String(255), nullable=True),
        schema="workspace",
    )
    op.add_column(
        "channels",
        sa.Column(
            "available_tags",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_channels_category_order",
        "channels",
        ["workspace_id", "category_id", "sort_order"],
        schema="workspace",
    )
    op.create_index(
        "ix_ws_channels_dm_key",
        "channels",
        ["workspace_id", "dm_key"],
        unique=True,
        postgresql_where=sa.text("dm_key IS NOT NULL"),
        schema="workspace",
    )

    # 4. Extend workspace.threads (Forum tags, Solved Answer & CoWorkspace doc quote bridge)
    op.add_column(
        "threads",
        sa.Column(
            "tags",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema="workspace",
    )
    op.add_column(
        "threads",
        sa.Column("solved_message_id", postgresql.UUID(as_uuid=True), nullable=True),
        schema="workspace",
    )
    op.add_column(
        "threads",
        sa.Column(
            "source_document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chat.workspace_documents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        schema="workspace",
    )
    op.add_column(
        "threads",
        sa.Column("source_document_quote", sa.Text(), nullable=True),
        schema="workspace",
    )
    op.create_foreign_key(
        "fk_ws_threads_solved_message_id",
        "threads",
        "messages",
        ["solved_message_id"],
        ["id"],
        source_schema="workspace",
        referent_schema="workspace",
        ondelete="SET NULL",
    )

    # 5. Extend workspace.messages (role mentions, edits & soft-delete)
    op.add_column(
        "messages",
        sa.Column(
            "mentioned_role_ids",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema="workspace",
    )
    op.add_column(
        "messages",
        sa.Column("edited_at", sa.DateTime(timezone=True), nullable=True),
        schema="workspace",
    )
    op.add_column(
        "messages",
        sa.Column(
            "is_deleted",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        schema="workspace",
    )
    op.add_column(
        "messages",
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        schema="workspace",
    )

    # 6. Extend chat.workspace_documents for multi-user Workspace channel/thread attachment
    op.add_column(
        "workspace_documents",
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=True,
        ),
        schema="chat",
    )
    op.add_column(
        "workspace_documents",
        sa.Column(
            "workspace_channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="SET NULL"),
            nullable=True,
        ),
        schema="chat",
    )
    op.add_column(
        "workspace_documents",
        sa.Column(
            "workspace_thread_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.threads.id", ondelete="SET NULL"),
            nullable=True,
        ),
        schema="chat",
    )
    op.create_index(
        "ix_chat_ws_docs_ws_channel",
        "workspace_documents",
        ["workspace_id", "workspace_channel_id"],
        schema="chat",
    )
    op.create_index(
        "ix_chat_ws_docs_ws_thread",
        "workspace_documents",
        ["workspace_thread_id"],
        schema="chat",
    )

    # 7. workspace.custom_roles
    op.create_table(
        "custom_roles",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(64), nullable=False),
        sa.Column(
            "color",
            sa.String(16),
            nullable=False,
            server_default=sa.text("'#6366f1'"),
        ),
        sa.Column("position", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "is_default",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "is_mentionable",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column(
            "permissions",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("workspace_id", "name", name="uq_ws_custom_roles_ws_name"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_custom_roles_ws_pos",
        "custom_roles",
        ["workspace_id", sa.literal_column("position DESC")],
        schema="workspace",
    )

    # 8. workspace.member_roles
    op.create_table(
        "member_roles",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "member_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspace_members.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "role_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.custom_roles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("member_id", "role_id", name="uq_ws_member_roles_member_role"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_member_roles_workspace",
        "member_roles",
        ["workspace_id"],
        schema="workspace",
    )
    op.create_index(
        "ix_ws_member_roles_role",
        "member_roles",
        ["role_id"],
        schema="workspace",
    )

    # 9. workspace.channel_role_access
    op.create_table(
        "channel_role_access",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "role_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.custom_roles.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("channel_id", "role_id", name="uq_ws_channel_role_access"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_channel_role_access_role",
        "channel_role_access",
        ["role_id"],
        schema="workspace",
    )

    # 10. workspace.invites
    op.create_table(
        "invites",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("code", sa.String(32), nullable=False),
        sa.Column(
            "created_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "default_role_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.custom_roles.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("max_uses", sa.Integer(), nullable=True),
        sa.Column("uses_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "is_revoked",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("code", name="uq_ws_invites_code"),
        sa.CheckConstraint("uses_count >= 0", name="ws_invite_uses_non_negative"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_invites_workspace",
        "invites",
        ["workspace_id", "is_revoked"],
        schema="workspace",
    )

    # 11. workspace.user_sidebar_preferences
    op.create_table(
        "user_sidebar_preferences",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "category_order",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "channel_orders",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "dm_order",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "collapsed_category_ids",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("workspace_id", "user_id", name="uq_ws_sidebar_pref_ws_user"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_sidebar_pref_user",
        "user_sidebar_preferences",
        ["user_id"],
        schema="workspace",
    )

    # 12. workspace.message_reactions
    op.create_table(
        "message_reactions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.messages.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("emoji", sa.String(32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "message_id", "user_id", "emoji", name="uq_ws_reaction_msg_user_emoji"
        ),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_reactions_message",
        "message_reactions",
        ["message_id"],
        schema="workspace",
    )
    op.create_index(
        "ix_ws_reactions_channel",
        "message_reactions",
        ["channel_id"],
        schema="workspace",
    )

    # 13. workspace.pinned_messages
    op.create_table(
        "pinned_messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "thread_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.messages.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "pinned_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("channel_id", "message_id", name="uq_ws_pinned_channel_msg"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_pinned_channel_thread",
        "pinned_messages",
        ["channel_id", "thread_id"],
        schema="workspace",
    )

    # 14. workspace.channel_read_states
    op.create_table(
        "channel_read_states",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "thread_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "last_read_turn_index",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "last_read_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("last_read_turn_index >= 0", name="ws_read_turn_non_negative"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_read_state_channel_user",
        "channel_read_states",
        ["channel_id", "user_id"],
        unique=True,
        postgresql_where=sa.text("thread_id IS NULL"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_read_state_thread_user",
        "channel_read_states",
        ["thread_id", "user_id"],
        unique=True,
        postgresql_where=sa.text("thread_id IS NOT NULL"),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_read_state_ws_user",
        "channel_read_states",
        ["workspace_id", "user_id"],
        schema="workspace",
    )

    # 15. workspace.message_attachments
    op.create_table(
        "message_attachments",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.messages.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "uploaded_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("mime_type", sa.String(128), nullable=True),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("storage_key", sa.String(512), nullable=False),
        sa.Column(
            "ingestion_document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("ingestion.documents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        schema="workspace",
    )
    op.create_index(
        "ix_ws_attachments_message",
        "message_attachments",
        ["message_id"],
        schema="workspace",
    )
    op.create_index(
        "ix_ws_attachments_workspace",
        "message_attachments",
        ["workspace_id"],
        schema="workspace",
    )


def downgrade() -> None:
    op.drop_table("message_attachments", schema="workspace")
    op.drop_table("channel_read_states", schema="workspace")
    op.drop_table("pinned_messages", schema="workspace")
    op.drop_table("message_reactions", schema="workspace")
    op.drop_table("user_sidebar_preferences", schema="workspace")
    op.drop_table("invites", schema="workspace")
    op.drop_table("channel_role_access", schema="workspace")
    op.drop_table("member_roles", schema="workspace")
    op.drop_table("custom_roles", schema="workspace")

    op.drop_index("ix_chat_ws_docs_ws_thread", table_name="workspace_documents", schema="chat")
    op.drop_index("ix_chat_ws_docs_ws_channel", table_name="workspace_documents", schema="chat")
    op.drop_column("workspace_documents", "workspace_thread_id", schema="chat")
    op.drop_column("workspace_documents", "workspace_channel_id", schema="chat")
    op.drop_column("workspace_documents", "workspace_id", schema="chat")

    op.drop_column("messages", "deleted_at", schema="workspace")
    op.drop_column("messages", "is_deleted", schema="workspace")
    op.drop_column("messages", "edited_at", schema="workspace")
    op.drop_column("messages", "mentioned_role_ids", schema="workspace")

    op.drop_constraint(
        "fk_ws_threads_solved_message_id",
        "threads",
        schema="workspace",
        type_="foreignkey",
    )
    op.drop_column("threads", "source_document_quote", schema="workspace")
    op.drop_column("threads", "source_document_id", schema="workspace")
    op.drop_column("threads", "solved_message_id", schema="workspace")
    op.drop_column("threads", "tags", schema="workspace")

    op.drop_index("ix_ws_channels_dm_key", table_name="channels", schema="workspace")
    op.drop_index("ix_ws_channels_category_order", table_name="channels", schema="workspace")
    op.drop_column("channels", "available_tags", schema="workspace")
    op.drop_column("channels", "dm_key", schema="workspace")
    op.drop_column("channels", "sort_order", schema="workspace")
    op.drop_column("channels", "channel_type", schema="workspace")
    op.drop_column("channels", "category_id", schema="workspace")

    op.drop_table("channel_categories", schema="workspace")

    postgresql.ENUM(name="channel_type_enum", schema="workspace").drop(
        op.get_bind(), checkfirst=True
    )
