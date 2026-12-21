"""add_coauthor_messages_json_to_workspace_documents

Revision ID: d2f9a6b3c814
Revises: c4e8a91b2f30
Create Date: 2026-12-21 14:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "d2f9a6b3c814"
down_revision: Union[str, Sequence[str], None] = "c4e8a91b2f30"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add durable document-scoped CoAuthor chat history JSONB column to chat.workspace_documents."""
    op.add_column(
        "workspace_documents",
        sa.Column(
            "coauthor_messages_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        schema="chat",
    )


def downgrade() -> None:
    """Drop coauthor_messages_json column from chat.workspace_documents."""
    op.drop_column(
        "workspace_documents",
        "coauthor_messages_json",
        schema="chat",
    )
