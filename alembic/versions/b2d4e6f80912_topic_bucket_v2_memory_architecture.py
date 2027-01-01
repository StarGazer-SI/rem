"""topic_bucket_v2_memory_architecture

Revision ID: b2d4e6f80912
Revises: a1c2e3f4b506
Create Date: 2027-01-01 10:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b2d4e6f80912"
down_revision: Union[str, Sequence[str], None] = "a1c2e3f4b506"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade memory schema to Topic Bucket v2 (per-topic raw turns, no turn summaries, outbox)."""
    op.execute("CREATE SCHEMA IF NOT EXISTS memory")

    # 1. Evolve memory.conversation_topics
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.conversation_topics
                ADD COLUMN IF NOT EXISTS uncompacted_token_est INTEGER NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS needs_recompaction BOOLEAN NOT NULL DEFAULT false,
                ADD COLUMN IF NOT EXISTS qdrant_synced_version INTEGER NOT NULL DEFAULT 0
            """
        )
    )
    op.execute(
        sa.text(
            """
            UPDATE memory.conversation_topics
            SET qdrant_synced_version = version
            WHERE qdrant_synced_version = 0
            """
        )
    )
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.conversation_topics
                DROP COLUMN IF EXISTS structured_facts
            """
        )
    )

    # 2. Evolve memory.memory_turns
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.memory_turns
                ADD COLUMN IF NOT EXISTS topic_id UUID NULL
                    REFERENCES memory.conversation_topics(id) ON DELETE SET NULL,
                ADD COLUMN IF NOT EXISTS secondary_topic_id UUID NULL
                    REFERENCES memory.conversation_topics(id) ON DELETE SET NULL,
                ADD COLUMN IF NOT EXISTS is_compacted BOOLEAN NOT NULL DEFAULT false,
                ADD COLUMN IF NOT EXISTS token_count INTEGER NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS action_trace JSONB NOT NULL DEFAULT '{}'::jsonb
            """
        )
    )

    # Backfill primary/secondary topic_id from legacy memory_turn_topics before dropping it
    op.execute(
        sa.text(
            """
            DO $$
            BEGIN
                IF to_regclass('memory.memory_turn_topics') IS NOT NULL THEN
                    UPDATE memory.memory_turns mt
                    SET topic_id = mtt.topic_id,
                        is_compacted = true
                    FROM memory.memory_turn_topics mtt
                    WHERE mtt.turn_id = mt.id AND mtt.is_primary = true;

                    UPDATE memory.memory_turns mt
                    SET secondary_topic_id = mtt.topic_id
                    FROM memory.memory_turn_topics mtt
                    WHERE mtt.turn_id = mt.id AND mtt.is_primary = false;

                    DROP TABLE memory.memory_turn_topics;
                END IF;
            END $$;
            """
        )
    )

    op.execute(sa.text("DROP INDEX IF EXISTS memory.ix_mem_turns_qdrant"))
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.memory_turns
                DROP COLUMN IF EXISTS summary,
                DROP COLUMN IF EXISTS qdrant_point_id
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE INDEX IF NOT EXISTS ix_mem_turns_topic_uncompacted
                ON memory.memory_turns (topic_id, is_active_branch, is_compacted, turn_index)
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE INDEX IF NOT EXISTS ix_mem_turns_secondary_topic
                ON memory.memory_turns (secondary_topic_id)
                WHERE secondary_topic_id IS NOT NULL
            """
        )
    )

    # 3. Create memory.sync_outbox for reliable PostgreSQL -> Qdrant reconciliation
    op.create_table(
        "sync_outbox",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("owner_user_id", sa.UUID(), nullable=False),
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("topic_id", sa.UUID(), nullable=True),
        sa.Column("op", sa.String(length=32), nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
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
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sync_outbox")),
        schema="memory",
    )
    op.create_index(
        "ix_mem_outbox_conv_created",
        "sync_outbox",
        ["conversation_id", "created_at"],
        unique=False,
        schema="memory",
    )
    op.create_index(
        "ix_mem_outbox_created",
        "sync_outbox",
        ["created_at"],
        unique=False,
        schema="memory",
    )


def downgrade() -> None:
    """Revert Topic Bucket v2 schema changes back to v1."""
    op.drop_index("ix_mem_outbox_created", table_name="sync_outbox", schema="memory")
    op.drop_index("ix_mem_outbox_conv_created", table_name="sync_outbox", schema="memory")
    op.drop_table("sync_outbox", schema="memory")

    op.execute(sa.text("DROP INDEX IF EXISTS memory.ix_mem_turns_secondary_topic"))
    op.execute(sa.text("DROP INDEX IF EXISTS memory.ix_mem_turns_topic_uncompacted"))
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.memory_turns
                ADD COLUMN IF NOT EXISTS summary TEXT NOT NULL DEFAULT '',
                ADD COLUMN IF NOT EXISTS qdrant_point_id UUID NULL
            """
        )
    )
    op.create_index(
        "ix_mem_turns_qdrant",
        "memory_turns",
        ["qdrant_point_id"],
        unique=False,
        schema="memory",
    )
    op.create_table(
        "memory_turn_topics",
        sa.Column("turn_id", sa.UUID(), nullable=False),
        sa.Column("topic_id", sa.UUID(), nullable=False),
        sa.Column("is_primary", sa.Boolean(), server_default=sa.text("true"), nullable=False),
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
        sa.ForeignKeyConstraint(
            ["topic_id"],
            ["memory.conversation_topics.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["turn_id"],
            ["memory.memory_turns.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("turn_id", "topic_id"),
        schema="memory",
    )
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.memory_turns
                DROP COLUMN IF EXISTS topic_id,
                DROP COLUMN IF EXISTS secondary_topic_id,
                DROP COLUMN IF EXISTS is_compacted,
                DROP COLUMN IF EXISTS token_count,
                DROP COLUMN IF EXISTS action_trace
            """
        )
    )
    op.execute(
        sa.text(
            """
            ALTER TABLE memory.conversation_topics
                ADD COLUMN IF NOT EXISTS structured_facts JSONB NOT NULL DEFAULT '{}'::jsonb,
                DROP COLUMN IF EXISTS uncompacted_token_est,
                DROP COLUMN IF EXISTS needs_recompaction,
                DROP COLUMN IF EXISTS qdrant_synced_version
            """
        )
    )
