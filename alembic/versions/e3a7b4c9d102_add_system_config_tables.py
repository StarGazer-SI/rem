"""add_system_config_tables

Revision ID: e3a7b4c9d102
Revises: d2f9a6b3c814
Create Date: 2026-12-22 17:15:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "e3a7b4c9d102"
down_revision: Union[str, Sequence[str], None] = "d2f9a6b3c814"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SYSTEM_SCHEMA = "system"

config_scope_type_enum = postgresql.ENUM(
    "SYSTEM",
    "WORKSPACE",
    name="config_scope_type_enum",
    schema=SYSTEM_SCHEMA,
    create_type=False,
)

config_snapshot_action_enum = postgresql.ENUM(
    "UPDATE",
    "RESET",
    "IMPORT",
    "ROLLBACK",
    "SEED",
    name="config_snapshot_action_enum",
    schema=SYSTEM_SCHEMA,
    create_type=False,
)


def upgrade() -> None:
    """Create system schema, config_version_seq, config_entries, and config_snapshots."""
    op.execute(sa.text(f"CREATE SCHEMA IF NOT EXISTS {SYSTEM_SCHEMA}"))
    op.execute(
        sa.text(f"CREATE SEQUENCE IF NOT EXISTS {SYSTEM_SCHEMA}.config_version_seq START 1")
    )

    op.execute(
        sa.text(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_type t
                    JOIN pg_namespace n ON n.oid = t.typnamespace
                    WHERE t.typname = 'config_scope_type_enum' AND n.nspname = 'system'
                ) THEN
                    CREATE TYPE system.config_scope_type_enum AS ENUM ('SYSTEM', 'WORKSPACE');
                END IF;
                IF NOT EXISTS (
                    SELECT 1 FROM pg_type t
                    JOIN pg_namespace n ON n.oid = t.typnamespace
                    WHERE t.typname = 'config_snapshot_action_enum' AND n.nspname = 'system'
                ) THEN
                    CREATE TYPE system.config_snapshot_action_enum AS ENUM (
                        'UPDATE', 'RESET', 'IMPORT', 'ROLLBACK', 'SEED'
                    );
                END IF;
            END
            $$;
            """
        )
    )

    op.create_table(
        "config_entries",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "scope_type",
            config_scope_type_enum,
            server_default=sa.text("'SYSTEM'"),
            nullable=False,
        ),
        sa.Column("scope_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("section", sa.String(length=80), nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "version",
            sa.BigInteger(),
            server_default=sa.text("nextval('system.config_version_seq')"),
            nullable=False,
        ),
        sa.Column("updated_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("updated_reason", sa.String(length=255), nullable=False),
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
        sa.CheckConstraint(
            "(scope_type = 'SYSTEM' AND scope_id IS NULL) "
            "OR (scope_type <> 'SYSTEM' AND scope_id IS NOT NULL)",
            name="ck_config_entries_ck_sys_cfg_scope_id_consistency",
        ),
        sa.ForeignKeyConstraint(
            ["updated_by_id"],
            ["auth.users.id"],
            name="fk_config_entries_updated_by_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_config_entries"),
        schema=SYSTEM_SCHEMA,
    )

    op.create_index(
        "uq_sys_cfg_system_section",
        "config_entries",
        ["section"],
        unique=True,
        schema=SYSTEM_SCHEMA,
        postgresql_where=sa.text("scope_type = 'SYSTEM' AND scope_id IS NULL"),
    )
    op.create_index(
        "uq_sys_cfg_scoped_section",
        "config_entries",
        ["scope_type", "scope_id", "section"],
        unique=True,
        schema=SYSTEM_SCHEMA,
        postgresql_where=sa.text("scope_id IS NOT NULL"),
    )
    op.create_index(
        "ix_sys_cfg_entries_version",
        "config_entries",
        ["version"],
        unique=False,
        schema=SYSTEM_SCHEMA,
    )
    op.create_index(
        "ix_sys_cfg_entries_updated_by",
        "config_entries",
        ["updated_by_id"],
        unique=False,
        schema=SYSTEM_SCHEMA,
    )

    op.create_table(
        "config_snapshots",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("version", sa.BigInteger(), nullable=False),
        sa.Column(
            "scope_type",
            config_scope_type_enum,
            server_default=sa.text("'SYSTEM'"),
            nullable=False,
        ),
        sa.Column("scope_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("section", sa.String(length=80), nullable=False),
        sa.Column("action", config_snapshot_action_enum, nullable=False),
        sa.Column("previous_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("new_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("changed_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("reason", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(scope_type = 'SYSTEM' AND scope_id IS NULL) "
            "OR (scope_type <> 'SYSTEM' AND scope_id IS NOT NULL)",
            name="ck_config_snapshots_ck_sys_cfg_snap_scope_id_consistency",
        ),
        sa.ForeignKeyConstraint(
            ["changed_by_id"],
            ["auth.users.id"],
            name="fk_config_snapshots_changed_by_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_config_snapshots"),
        sa.UniqueConstraint("version", name="uq_config_snapshots_version"),
        schema=SYSTEM_SCHEMA,
    )

    op.create_index(
        "ix_system_config_snapshots_version",
        "config_snapshots",
        ["version"],
        unique=False,
        schema=SYSTEM_SCHEMA,
    )
    op.create_index(
        "ix_sys_cfg_snapshots_section_created",
        "config_snapshots",
        ["section", sa.text("created_at DESC")],
        unique=False,
        schema=SYSTEM_SCHEMA,
    )
    op.create_index(
        "ix_sys_cfg_snapshots_changed_by",
        "config_snapshots",
        ["changed_by_id"],
        unique=False,
        schema=SYSTEM_SCHEMA,
    )


def downgrade() -> None:
    """Drop config_snapshots, config_entries, config_version_seq, and system config enums."""
    op.drop_index("ix_sys_cfg_snapshots_changed_by", table_name="config_snapshots", schema=SYSTEM_SCHEMA)
    op.drop_index("ix_sys_cfg_snapshots_section_created", table_name="config_snapshots", schema=SYSTEM_SCHEMA)
    op.drop_index("ix_system_config_snapshots_version", table_name="config_snapshots", schema=SYSTEM_SCHEMA)
    op.drop_table("config_snapshots", schema=SYSTEM_SCHEMA)

    op.drop_index("ix_sys_cfg_entries_updated_by", table_name="config_entries", schema=SYSTEM_SCHEMA)
    op.drop_index("ix_sys_cfg_entries_version", table_name="config_entries", schema=SYSTEM_SCHEMA)
    op.drop_index("uq_sys_cfg_scoped_section", table_name="config_entries", schema=SYSTEM_SCHEMA)
    op.drop_index("uq_sys_cfg_system_section", table_name="config_entries", schema=SYSTEM_SCHEMA)
    op.drop_table("config_entries", schema=SYSTEM_SCHEMA)

    op.execute(sa.text(f"DROP SEQUENCE IF EXISTS {SYSTEM_SCHEMA}.config_version_seq"))
    op.execute(sa.text(f"DROP TYPE IF EXISTS {SYSTEM_SCHEMA}.config_snapshot_action_enum"))
    op.execute(sa.text(f"DROP TYPE IF EXISTS {SYSTEM_SCHEMA}.config_scope_type_enum"))
