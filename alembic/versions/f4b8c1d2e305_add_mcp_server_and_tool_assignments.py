"""add_mcp_server_and_tool_assignments

Revision ID: f4b8c1d2e305
Revises: e3a7b4c9d102
Create Date: 2026-12-23 15:25:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "f4b8c1d2e305"
down_revision: Union[str, Sequence[str], None] = "e3a7b4c9d102"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MCP_SCHEMA = "mcp"

access_scope_enum = postgresql.ENUM(
    "shared_default",
    "assigned_only",
    name="access_scope_enum",
    schema=MCP_SCHEMA,
    create_type=False,
)


def upgrade() -> None:
    """Add access_scope to mcp_servers/mcp_tools and create server/tool assignment tables."""
    op.execute(sa.text(f"CREATE SCHEMA IF NOT EXISTS {MCP_SCHEMA}"))
    op.execute(
        sa.text(
            """
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_type t
                    JOIN pg_namespace n ON n.oid = t.typnamespace
                    WHERE t.typname = 'access_scope_enum' AND n.nspname = 'mcp'
                ) THEN
                    CREATE TYPE mcp.access_scope_enum AS ENUM ('shared_default', 'assigned_only');
                END IF;
            END
            $$;
            """
        )
    )

    op.add_column(
        "mcp_servers",
        sa.Column(
            "access_scope",
            access_scope_enum,
            server_default=sa.text("'shared_default'"),
            nullable=False,
        ),
        schema=MCP_SCHEMA,
    )
    op.add_column(
        "mcp_tools",
        sa.Column(
            "access_scope",
            access_scope_enum,
            server_default=sa.text("'shared_default'"),
            nullable=False,
        ),
        schema=MCP_SCHEMA,
    )

    op.create_table(
        "mcp_server_assignments",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("server_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("role_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("assigned_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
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
            "(user_id IS NOT NULL AND role_id IS NULL) OR (user_id IS NULL AND role_id IS NOT NULL)",
            name="ck_mcp_server_assignments_mcp_srv_assign_single_target",
        ),
        sa.ForeignKeyConstraint(
            ["server_id"],
            [f"{MCP_SCHEMA}.mcp_servers.id"],
            name="fk_mcp_server_assignments_server_id_mcp_servers",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["auth.users.id"],
            name="fk_mcp_server_assignments_user_id_users",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["role_id"],
            ["rbac.roles.id"],
            name="fk_mcp_server_assignments_role_id_roles",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["assigned_by_user_id"],
            ["auth.users.id"],
            name="fk_mcp_server_assignments_assigned_by_user_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_mcp_server_assignments"),
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "uq_mcp_srv_assign_server_user",
        "mcp_server_assignments",
        ["server_id", "user_id"],
        unique=True,
        schema=MCP_SCHEMA,
        postgresql_where=sa.text("user_id IS NOT NULL"),
    )
    op.create_index(
        "uq_mcp_srv_assign_server_role",
        "mcp_server_assignments",
        ["server_id", "role_id"],
        unique=True,
        schema=MCP_SCHEMA,
        postgresql_where=sa.text("role_id IS NOT NULL"),
    )
    op.create_index(
        "ix_mcp_srv_assign_server",
        "mcp_server_assignments",
        ["server_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_srv_assign_user",
        "mcp_server_assignments",
        ["user_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_srv_assign_role",
        "mcp_server_assignments",
        ["role_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_srv_assign_assigned_by",
        "mcp_server_assignments",
        ["assigned_by_user_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )

    op.create_table(
        "mcp_tool_assignments",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tool_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("role_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("assigned_by_user_id", postgresql.UUID(as_uuid=True), nullable=True),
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
            "(user_id IS NOT NULL AND role_id IS NULL) OR (user_id IS NULL AND role_id IS NOT NULL)",
            name="ck_mcp_tool_assignments_mcp_tool_assign_single_target",
        ),
        sa.ForeignKeyConstraint(
            ["tool_id"],
            [f"{MCP_SCHEMA}.mcp_tools.id"],
            name="fk_mcp_tool_assignments_tool_id_mcp_tools",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["auth.users.id"],
            name="fk_mcp_tool_assignments_user_id_users",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["role_id"],
            ["rbac.roles.id"],
            name="fk_mcp_tool_assignments_role_id_roles",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["assigned_by_user_id"],
            ["auth.users.id"],
            name="fk_mcp_tool_assignments_assigned_by_user_id_users",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_mcp_tool_assignments"),
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "uq_mcp_tool_assign_tool_user",
        "mcp_tool_assignments",
        ["tool_id", "user_id"],
        unique=True,
        schema=MCP_SCHEMA,
        postgresql_where=sa.text("user_id IS NOT NULL"),
    )
    op.create_index(
        "uq_mcp_tool_assign_tool_role",
        "mcp_tool_assignments",
        ["tool_id", "role_id"],
        unique=True,
        schema=MCP_SCHEMA,
        postgresql_where=sa.text("role_id IS NOT NULL"),
    )
    op.create_index(
        "ix_mcp_tool_assign_tool",
        "mcp_tool_assignments",
        ["tool_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_tool_assign_user",
        "mcp_tool_assignments",
        ["user_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_tool_assign_role",
        "mcp_tool_assignments",
        ["role_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )
    op.create_index(
        "ix_mcp_tool_assign_assigned_by",
        "mcp_tool_assignments",
        ["assigned_by_user_id"],
        unique=False,
        schema=MCP_SCHEMA,
    )


def downgrade() -> None:
    """Drop server/tool assignment tables, access_scope columns, and access_scope_enum."""
    op.drop_index("ix_mcp_tool_assign_assigned_by", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_tool_assign_role", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_tool_assign_user", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_tool_assign_tool", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_index("uq_mcp_tool_assign_tool_role", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_index("uq_mcp_tool_assign_tool_user", table_name="mcp_tool_assignments", schema=MCP_SCHEMA)
    op.drop_table("mcp_tool_assignments", schema=MCP_SCHEMA)

    op.drop_index("ix_mcp_srv_assign_assigned_by", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_srv_assign_role", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_srv_assign_user", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_index("ix_mcp_srv_assign_server", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_index("uq_mcp_srv_assign_server_role", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_index("uq_mcp_srv_assign_server_user", table_name="mcp_server_assignments", schema=MCP_SCHEMA)
    op.drop_table("mcp_server_assignments", schema=MCP_SCHEMA)

    op.drop_column("mcp_tools", "access_scope", schema=MCP_SCHEMA)
    op.drop_column("mcp_servers", "access_scope", schema=MCP_SCHEMA)

    op.execute(sa.text("DROP TYPE IF EXISTS mcp.access_scope_enum"))
