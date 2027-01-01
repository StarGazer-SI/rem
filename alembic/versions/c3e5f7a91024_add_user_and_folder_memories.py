"""add_user_and_folder_memories

Revision ID: c3e5f7a91024
Revises: b2d4e6f80912
Create Date: 2027-01-01 10:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "c3e5f7a91024"
down_revision: Union[str, Sequence[str], None] = "b2d4e6f80912"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create Tier 2 (memory.user_memories) and Tier 3 (memory.folder_memories) tables."""
    op.execute("CREATE SCHEMA IF NOT EXISTS memory")

    op.create_table(
        "user_memories",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("owner_user_id", sa.UUID(), nullable=False),
        sa.Column(
            "category",
            sa.String(length=32),
            server_default=sa.text("'preference'"),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("is_pinned", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("source_conversation_id", sa.UUID(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("token_count >= 0", name=op.f("ck_user_memories_token_count_non_negative")),
        sa.ForeignKeyConstraint(
            ["owner_user_id"],
            ["auth.users.id"],
            name=op.f("fk_user_memories_owner_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_conversation_id"],
            ["chat.conversations.id"],
            name=op.f("fk_user_memories_source_conversation_id_conversations"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_memories")),
        schema="memory",
    )
    op.create_index(
        "ix_mem_user_memories_owner_pinned",
        "user_memories",
        ["owner_user_id", sa.text("is_pinned DESC"), sa.text("updated_at DESC")],
        unique=False,
        schema="memory",
    )
    op.create_index(
        "ix_mem_user_memories_source_conv",
        "user_memories",
        ["source_conversation_id"],
        unique=False,
        schema="memory",
        postgresql_where=sa.text("source_conversation_id IS NOT NULL"),
    )

    op.create_table(
        "folder_memories",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("owner_user_id", sa.UUID(), nullable=False),
        sa.Column("folder_id", sa.UUID(), nullable=False),
        sa.Column(
            "category",
            sa.String(length=32),
            server_default=sa.text("'fact'"),
            nullable=False,
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("is_pinned", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("source_conversation_id", sa.UUID(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("token_count >= 0", name=op.f("ck_folder_memories_token_count_non_negative")),
        sa.ForeignKeyConstraint(
            ["owner_user_id"],
            ["auth.users.id"],
            name=op.f("fk_folder_memories_owner_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["folder_id"],
            ["chat.folders.id"],
            name=op.f("fk_folder_memories_folder_id_folders"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_conversation_id"],
            ["chat.conversations.id"],
            name=op.f("fk_folder_memories_source_conversation_id_conversations"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_folder_memories")),
        schema="memory",
    )
    op.create_index(
        "ix_mem_folder_memories_folder_pinned",
        "folder_memories",
        ["folder_id", sa.text("is_pinned DESC"), sa.text("updated_at DESC")],
        unique=False,
        schema="memory",
    )
    op.create_index(
        "ix_mem_folder_memories_owner",
        "folder_memories",
        ["owner_user_id"],
        unique=False,
        schema="memory",
    )
    op.create_index(
        "ix_mem_folder_memories_source_conv",
        "folder_memories",
        ["source_conversation_id"],
        unique=False,
        schema="memory",
        postgresql_where=sa.text("source_conversation_id IS NOT NULL"),
    )


def downgrade() -> None:
    """Drop Tier 2 and Tier 3 memory tables."""
    op.drop_index("ix_mem_folder_memories_source_conv", table_name="folder_memories", schema="memory")
    op.drop_index("ix_mem_folder_memories_owner", table_name="folder_memories", schema="memory")
    op.drop_index("ix_mem_folder_memories_folder_pinned", table_name="folder_memories", schema="memory")
    op.drop_table("folder_memories", schema="memory")

    op.drop_index("ix_mem_user_memories_source_conv", table_name="user_memories", schema="memory")
    op.drop_index("ix_mem_user_memories_owner_pinned", table_name="user_memories", schema="memory")
    op.drop_table("user_memories", schema="memory")
