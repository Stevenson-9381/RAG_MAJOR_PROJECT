"""answer cache table and message cached/model columns

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-13 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Create answer_cache table
    op.create_table(
        "answer_cache",
        sa.Column("key", sa.Text(), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("sources_json", sa.Text(), nullable=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.Text(), nullable=False),
        sa.Column("hits", sa.Integer(), nullable=False, server_default="0"),
    )
    with op.batch_alter_table("answer_cache") as batch_op:
        batch_op.create_index("idx_answer_cache_user_id", ["user_id"])
        batch_op.create_index("idx_answer_cache_expires_at", ["expires_at"])

    # 2. Add cached and model columns to messages
    with op.batch_alter_table("messages") as batch_op:
        batch_op.add_column(sa.Column("cached", sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column("model", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("messages") as batch_op:
        batch_op.drop_column("model")
        batch_op.drop_column("cached")

    op.drop_table("answer_cache")
