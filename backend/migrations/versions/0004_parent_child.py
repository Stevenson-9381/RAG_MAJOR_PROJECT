"""parent child chunking

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-13 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = (bind.dialect.name == "postgresql")

    if is_pg:
        # 1. Create parents table in Postgres
        op.execute(
            """
            CREATE TABLE IF NOT EXISTS parents (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page INT NOT NULL,
                parent_index INT NOT NULL,
                content TEXT NOT NULL,
                CONSTRAINT uq_parents_user_filename_parent UNIQUE (user_id, filename, parent_index)
            );
            CREATE INDEX IF NOT EXISTS ix_parents_user_id_filename ON parents(user_id, filename);
            """
        )

        # 2. Add nullable parent_id column with ON DELETE CASCADE foreign key to chunks
        op.execute(
            """
            ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent_id BIGINT REFERENCES parents(id) ON DELETE CASCADE;
            CREATE INDEX IF NOT EXISTS ix_chunks_parent_id ON chunks(parent_id);
            """
        )
    else:
        # SQLite support for local dev & testing
        op.create_table(
            "parents",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("user_id", sa.Text(), nullable=False),
            sa.Column("filename", sa.Text(), nullable=False),
            sa.Column("page", sa.Integer(), nullable=False),
            sa.Column("parent_index", sa.Integer(), nullable=False),
            sa.Column("content", sa.Text(), nullable=False),
            sa.UniqueConstraint("user_id", "filename", "parent_index", name="uq_parents_user_filename_parent"),
        )
        with op.batch_alter_table("parents") as batch_op:
            batch_op.create_index("ix_parents_user_id_filename", ["user_id", "filename"])

        inspector = sa.inspect(bind)
        if "chunks" in inspector.get_table_names():
            columns = [c["name"] for c in inspector.get_columns("chunks")]
            if "parent_id" not in columns:
                with op.batch_alter_table("chunks") as batch_op:
                    batch_op.add_column(
                        sa.Column("parent_id", sa.Integer(), sa.ForeignKey("parents.id", ondelete="CASCADE"), nullable=True)
                    )
                    batch_op.create_index("ix_chunks_parent_id", ["parent_id"])


def downgrade() -> None:
    bind = op.get_bind()
    is_pg = (bind.dialect.name == "postgresql")

    if is_pg:
        op.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS parent_id;")
        op.execute("DROP TABLE IF EXISTS parents CASCADE;")
    else:
        inspector = sa.inspect(bind)
        if "chunks" in inspector.get_table_names():
            columns = [c["name"] for c in inspector.get_columns("chunks")]
            if "parent_id" in columns:
                with op.batch_alter_table("chunks") as batch_op:
                    batch_op.drop_column("parent_id")
        op.drop_table("parents")
