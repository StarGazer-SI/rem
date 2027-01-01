"""Add Workspace Chat domain tables and isolated Workspace Topic Bucket memory tables.

Revision ID: d4f6a8b0c2e4
Revises: c3e5f7a91024
Create Date: 2027-01-01 18:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "d4f6a8b0c2e4"
down_revision: Union[str, Sequence[str], None] = "c3e5f7a91024"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS workspace")
    op.execute("CREATE SCHEMA IF NOT EXISTS memory")

    workspace_role_enum = postgresql.ENUM(
        "owner", "admin", "member", name="workspace_role_enum", schema="workspace", create_type=False
    )
    channel_visibility_enum = postgresql.ENUM(
        "public", "private", name="channel_visibility_enum", schema="workspace", create_type=False
    )
    channel_ai_mode_enum = postgresql.ENUM(
        "auto_assist", "mention_only", name="channel_ai_mode_enum", schema="workspace", create_type=False
    )
    ws_message_sender_enum = postgresql.ENUM(
        "human", "assistant", "system", name="ws_message_sender_enum", schema="workspace", create_type=False
    )
    ws_message_status_enum = postgresql.ENUM(
        "streaming", "completed", "failed", "cancelled", name="ws_message_status_enum", schema="workspace", create_type=False
    )
    ws_run_status_enum = postgresql.ENUM(
        "queued", "running", "waiting_hil", "completed", "failed", "cancelled",
        name="ws_run_status_enum", schema="workspace", create_type=False,
    )
    ws_hil_status_enum = postgresql.ENUM(
        "pending", "approved", "rejected", "expired", name="ws_hil_status_enum", schema="workspace", create_type=False
    )

    for enum_type in (
        workspace_role_enum,
        channel_visibility_enum,
        channel_ai_mode_enum,
        ws_message_sender_enum,
        ws_message_status_enum,
        ws_run_status_enum,
        ws_hil_status_enum,
    ):
        enum_type.create(op.get_bind(), checkfirst=True)

    # 1. workspace.workspaces
    op.create_table(
        "workspaces",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("slug", sa.String(120), nullable=False),
        sa.Column("description", sa.String(500), nullable=True),
        sa.Column(
            "created_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("default_model", sa.String(128), nullable=True),
        sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("slug", name="uq_workspaces_slug"),
        schema="workspace",
    )
    op.create_index("ix_ws_created_by", "workspaces", ["created_by_user_id"], schema="workspace")
    op.create_index("ix_ws_archived", "workspaces", ["is_archived"], schema="workspace")

    # 2. workspace.workspace_members
    op.create_table(
        "workspace_members",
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
        sa.Column("role", workspace_role_enum, nullable=False, server_default=sa.text("'member'")),
        sa.Column("joined_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "user_id", name="uq_ws_member_workspace_user"),
        schema="workspace",
    )
    op.create_index("ix_ws_members_user", "workspace_members", ["user_id"], schema="workspace")
    op.create_index("ix_ws_members_ws_role", "workspace_members", ["workspace_id", "role"], schema="workspace")

    # 3. workspace.channels
    op.create_table(
        "channels",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("description", sa.String(500), nullable=True),
        sa.Column("custom_instructions", sa.Text(), nullable=True),
        sa.Column("visibility", channel_visibility_enum, nullable=False, server_default=sa.text("'public'")),
        sa.Column("ai_mode", channel_ai_mode_enum, nullable=False, server_default=sa.text("'auto_assist'")),
        sa.Column(
            "created_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("turn_counter", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("last_message_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "name", name="uq_ws_channels_workspace_name"),
        sa.CheckConstraint("turn_counter >= 0", name="ws_channel_turn_counter_non_negative"),
        schema="workspace",
    )
    op.create_index("ix_ws_channels_workspace_archived", "channels", ["workspace_id", "is_archived"], schema="workspace")
    op.create_index("ix_ws_channels_last_msg", "channels", ["workspace_id", sa.literal_column("last_message_at DESC")], schema="workspace")

    # 4. workspace.channel_members
    op.create_table(
        "channel_members",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "channel_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "added_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("channel_id", "user_id", name="uq_ws_channel_member_channel_user"),
        schema="workspace",
    )
    op.create_index("ix_ws_channel_members_user", "channel_members", ["user_id"], schema="workspace")

    # 5. workspace.threads
    op.create_table(
        "threads",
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
        sa.Column("parent_message_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column(
            "created_by_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ai_mode", channel_ai_mode_enum, nullable=False, server_default=sa.text("'auto_assist'")),
        sa.Column("turn_counter", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("last_message_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("turn_counter >= 0", name="ws_thread_turn_counter_non_negative"),
        schema="workspace",
    )
    op.create_index("ix_ws_threads_channel_last_msg", "threads", ["channel_id", sa.literal_column("last_message_at DESC")], schema="workspace")
    op.create_index("ix_ws_threads_parent_msg", "threads", ["parent_message_id"], schema="workspace")

    # 6. workspace.messages
    op.create_table(
        "messages",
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
        sa.Column("sender_type", ws_message_sender_enum, nullable=False, server_default=sa.text("'human'")),
        sa.Column(
            "sender_user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("auth.users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "reply_to_message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspace.messages.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("content", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("status", ws_message_status_enum, nullable=False, server_default=sa.text("'completed'")),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("mentions_ai", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("mentioned_user_ids", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("citations_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("metadata_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("turn_index >= 1", name="ws_msg_turn_index_positive"),
        schema="workspace",
    )
    op.create_foreign_key(
        "fk_ws_threads_parent_message_id",
        "threads",
        "messages",
        ["parent_message_id"],
        ["id"],
        source_schema="workspace",
        referent_schema="workspace",
        ondelete="SET NULL",
    )
    op.create_index("ix_ws_messages_channel_thread_created", "messages", ["channel_id", "thread_id", sa.literal_column("created_at DESC")], schema="workspace")
    op.create_index("ix_ws_messages_channel_thread_turn", "messages", ["channel_id", "thread_id", sa.literal_column("turn_index DESC")], schema="workspace")
    op.create_index("ix_ws_messages_workspace", "messages", ["workspace_id"], schema="workspace")
    op.create_index("ix_ws_messages_sender", "messages", ["sender_user_id"], schema="workspace")

    # 7. workspace.agent_runs
    op.create_table(
        "agent_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("channel_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"), nullable=False),
        sa.Column("thread_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"), nullable=True),
        sa.Column("trigger_message_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.messages.id", ondelete="SET NULL"), nullable=True),
        sa.Column("response_message_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.messages.id", ondelete="SET NULL"), nullable=True),
        sa.Column("triggered_by_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("trigger_source", sa.String(32), nullable=False),
        sa.Column("trigger_confidence", sa.Float(), nullable=False, server_default=sa.text("1.0")),
        sa.Column("route", sa.String(32), nullable=True),
        sa.Column("status", ws_run_status_enum, nullable=False, server_default=sa.text("'queued'")),
        sa.Column("router_reason", sa.String(500), nullable=True),
        sa.Column("model_name", sa.String(128), nullable=True),
        sa.Column("checkpoint_state", postgresql.JSONB(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        schema="workspace",
    )
    op.create_index("ix_ws_runs_stream_status", "agent_runs", ["channel_id", "thread_id", "status"], schema="workspace")
    op.create_index("ix_ws_runs_workspace", "agent_runs", ["workspace_id"], schema="workspace")

    # 8. workspace.hil_approvals
    op.create_table(
        "hil_approvals",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("channel_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"), nullable=False),
        sa.Column("thread_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"), nullable=True),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.agent_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("assigned_to_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("decided_by_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("tool_name", sa.String(160), nullable=False),
        sa.Column("action_summary", sa.Text(), nullable=False),
        sa.Column("payload_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("status", ws_hil_status_enum, nullable=False, server_default=sa.text("'pending'")),
        sa.Column("user_feedback", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        schema="workspace",
    )
    op.create_index("ix_ws_hil_stream_status", "hil_approvals", ["channel_id", "thread_id", "status"], schema="workspace")
    op.create_index("ix_ws_hil_assigned", "hil_approvals", ["assigned_to_user_id", "status"], schema="workspace")
    op.create_index("ix_ws_hil_run", "hil_approvals", ["run_id"], schema="workspace")

    # 9. workspace.mcp_connections
    op.create_table(
        "mcp_connections",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("mcp_server_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("mcp.mcp_servers.id", ondelete="CASCADE"), nullable=False),
        sa.Column("configured_by_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("encrypted_credentials", sa.LargeBinary(), nullable=True),
        sa.Column("is_enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "mcp_server_id", name="uq_ws_mcp_conn_ws_server"),
        schema="workspace",
    )
    op.create_index("ix_ws_mcp_conn_workspace", "mcp_connections", ["workspace_id", "is_enabled"], schema="workspace")

    # 10. memory.ws_conversation_topics
    op.create_table(
        "ws_conversation_topics",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("channel_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"), nullable=False),
        sa.Column("thread_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"), nullable=True),
        sa.Column("stream_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column("summary_brief", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("turn_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("uncompacted_token_est", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_turn_index", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("qdrant_point_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("is_current_focus", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("needs_recompaction", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("version", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("qdrant_synced_version", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("last_touched_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("turn_count >= 0", name="ws_turn_count_non_negative"),
        sa.CheckConstraint("last_turn_index >= 0", name="ws_last_turn_index_non_negative"),
        sa.CheckConstraint("version >= 1", name="ws_version_positive"),
        schema="memory",
    )
    op.create_index("ix_ws_mem_topics_stream_active", "ws_conversation_topics", ["stream_id", "is_active", sa.literal_column("last_touched_at DESC")], schema="memory")
    op.create_index("ix_ws_mem_topics_stream_focus", "ws_conversation_topics", ["stream_id"], unique=True, postgresql_where=sa.text("is_current_focus = true"), schema="memory")
    op.create_index("ix_ws_mem_topics_workspace", "ws_conversation_topics", ["workspace_id"], schema="memory")
    op.create_index("ix_ws_mem_topics_channel", "ws_conversation_topics", ["channel_id"], schema="memory")
    op.create_index("ix_ws_mem_topics_thread", "ws_conversation_topics", ["thread_id"], schema="memory")
    op.create_index("ix_ws_mem_topics_qdrant", "ws_conversation_topics", ["qdrant_point_id"], schema="memory")

    # 11. memory.ws_memory_turns
    op.create_table(
        "ws_memory_turns",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("channel_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.channels.id", ondelete="CASCADE"), nullable=False),
        sa.Column("thread_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.threads.id", ondelete="CASCADE"), nullable=True),
        sa.Column("stream_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("topic_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("memory.ws_conversation_topics.id", ondelete="SET NULL"), nullable=True),
        sa.Column("secondary_topic_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("memory.ws_conversation_topics.id", ondelete="SET NULL"), nullable=True),
        sa.Column("speaker_type", sa.String(16), nullable=False, server_default=sa.text("'human'")),
        sa.Column("sender_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("message_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.messages.id", ondelete="SET NULL"), nullable=True),
        sa.Column("reply_to_message_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.messages.id", ondelete="SET NULL"), nullable=True),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("is_compacted", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("is_active_branch", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("action_trace", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("original_content_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("stream_id", "message_id", name="uq_ws_memory_turns_stream_msg"),
        sa.CheckConstraint("turn_index >= 1", name="ws_turn_index_positive"),
        schema="memory",
    )
    op.create_index("ix_ws_mem_turns_stream_idx", "ws_memory_turns", ["stream_id", "is_active_branch", sa.literal_column("turn_index DESC")], schema="memory")
    op.create_index("ix_ws_mem_turns_topic_uncompacted", "ws_memory_turns", ["topic_id", "is_active_branch", "is_compacted", "turn_index"], schema="memory")
    op.create_index("ix_ws_mem_turns_secondary_topic", "ws_memory_turns", ["secondary_topic_id"], postgresql_where=sa.text("secondary_topic_id IS NOT NULL"), schema="memory")
    op.create_index("ix_ws_mem_turns_workspace", "ws_memory_turns", ["workspace_id"], schema="memory")
    op.create_index("ix_ws_mem_turns_msg", "ws_memory_turns", ["message_id"], schema="memory")
    op.create_index("ix_ws_mem_turns_sender", "ws_memory_turns", ["sender_user_id"], schema="memory")

    # 12. memory.ws_sync_outbox
    op.create_table(
        "ws_sync_outbox",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("stream_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("topic_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("op", sa.String(32), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        schema="memory",
    )
    op.create_index("ix_ws_mem_outbox_stream_created", "ws_sync_outbox", ["stream_id", "created_at"], schema="memory")
    op.create_index("ix_ws_mem_outbox_created", "ws_sync_outbox", ["created_at"], schema="memory")

    # 13. memory.ws_memories
    op.create_table(
        "ws_memories",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("workspace_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_by_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("auth.users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("source_channel_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("workspace.channels.id", ondelete="SET NULL"), nullable=True),
        sa.Column("category", sa.String(32), nullable=False, server_default=sa.text("'fact'")),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("is_pinned", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("token_count >= 0", name="ws_memory_token_count_non_negative"),
        schema="memory",
    )
    op.create_index("ix_ws_mem_entries_workspace_pinned", "ws_memories", ["workspace_id", sa.literal_column("is_pinned DESC"), sa.literal_column("updated_at DESC")], schema="memory")
    op.create_index("ix_ws_mem_entries_creator", "ws_memories", ["created_by_user_id"], schema="memory")


def downgrade() -> None:
    op.drop_table("ws_memories", schema="memory")
    op.drop_table("ws_sync_outbox", schema="memory")
    op.drop_table("ws_memory_turns", schema="memory")
    op.drop_table("ws_conversation_topics", schema="memory")

    op.drop_table("mcp_connections", schema="workspace")
    op.drop_table("hil_approvals", schema="workspace")
    op.drop_table("agent_runs", schema="workspace")
    op.drop_constraint("fk_ws_threads_parent_message_id", "threads", schema="workspace", type_="foreignkey")
    op.drop_table("messages", schema="workspace")
    op.drop_table("threads", schema="workspace")
    op.drop_table("channel_members", schema="workspace")
    op.drop_table("channels", schema="workspace")
    op.drop_table("workspace_members", schema="workspace")
    op.drop_table("workspaces", schema="workspace")

    for name in (
        "ws_hil_status_enum",
        "ws_run_status_enum",
        "ws_message_status_enum",
        "ws_message_sender_enum",
        "channel_ai_mode_enum",
        "channel_visibility_enum",
        "workspace_role_enum",
    ):
        postgresql.ENUM(name=name, schema="workspace").drop(op.get_bind(), checkfirst=True)
