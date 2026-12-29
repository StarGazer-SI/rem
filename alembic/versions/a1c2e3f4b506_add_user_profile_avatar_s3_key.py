"""add_user_profile_avatar_s3_key

Revision ID: a1c2e3f4b506
Revises: f4b8c1d2e305
Create Date: 2026-12-29 20:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "a1c2e3f4b506"
down_revision: Union[str, Sequence[str], None] = "f4b8c1d2e305"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add avatar_s3_key column to profile.user_profiles for verified profile photos."""
    op.execute(
        sa.text(
            """
            ALTER TABLE profile.user_profiles
            ADD COLUMN IF NOT EXISTS avatar_s3_key VARCHAR(500) NULL
            """
        )
    )


def downgrade() -> None:
    """Remove avatar_s3_key column from profile.user_profiles."""
    op.execute(
        sa.text(
            """
            ALTER TABLE profile.user_profiles
            DROP COLUMN IF EXISTS avatar_s3_key
            """
        )
    )
