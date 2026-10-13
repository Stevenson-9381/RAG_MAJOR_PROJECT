"""vision cache and images described

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-13 16:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.engine.reflection import Inspector


# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = Inspector.from_engine(bind)

    # 1. Create vision_cache table if not exists
    tables = insp.get_table_names()
    if "vision_cache" not in tables:
        op.create_table(
            "vision_cache",
            sa.Column("hash", sa.Text(), primary_key=True),
            sa.Column("model", sa.Text(), nullable=False),
            sa.Column("prompt_version", sa.Text(), nullable=False),
            sa.Column("result_json", sa.Text(), nullable=False),
            sa.Column("created_at", sa.Text(), nullable=False),
        )

    # 2. Add images_described column to documents table if not exists
    if "documents" in tables:
        cols = [c["name"] for c in insp.get_columns("documents")]
        if "images_described" not in cols:
            op.add_column(
                "documents",
                sa.Column("images_described", sa.Integer(), nullable=False, server_default="0"),
            )


def downgrade() -> None:
    bind = op.get_bind()
    insp = Inspector.from_engine(bind)
    tables = insp.get_table_names()

    if "vision_cache" in tables:
        op.drop_table("vision_cache")

    if "documents" in tables:
        cols = [c["name"] for c in insp.get_columns("documents")]
        if "images_described" in cols:
            with op.batch_alter_table("documents") as batch_op:
                batch_op.drop_column("images_described")
