"""initial schema

Revision ID: 0001
Revises: 
Create Date: 2026-10-13 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ─── users ────────────────────────────────────────────────────────────────
    op.create_table(
        "users",
        sa.Column("user_id", sa.Text(), primary_key=True, nullable=False),
        sa.Column("username", sa.Text(), unique=True, nullable=False),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    with op.batch_alter_table("users") as batch_op:
        batch_op.create_index("ix_users_username", ["username"], unique=True)

    # ─── documents ────────────────────────────────────────────────────────────
    op.create_table(
        "documents",
        sa.Column("id", sa.Text(), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("uploaded_at", sa.Text(), nullable=False),
        sa.Column("pages", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("chunks", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("size_kb", sa.Float(), nullable=False, server_default="0.0"),
        sa.UniqueConstraint("user_id", "filename", name="uq_documents_user_id_filename"),
    )
    with op.batch_alter_table("documents") as batch_op:
        batch_op.create_index("ix_documents_user_id", ["user_id"])

    # ─── conversations ────────────────────────────────────────────────────────
    op.create_table(
        "conversations",
        sa.Column("id", sa.Text(), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.Text(), nullable=False),
    )
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.create_index("idx_conversations_user_id", ["user_id"])

    # ─── messages ─────────────────────────────────────────────────────────────
    op.create_table(
        "messages",
        sa.Column("id", sa.Text(), primary_key=True, nullable=False),
        sa.Column(
            "conversation_id",
            sa.Text(),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("sources_json", sa.Text(), nullable=True),
        sa.Column("llm_provider_used", sa.Text(), nullable=True),
        sa.Column("latency_seconds", sa.Float(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    with op.batch_alter_table("messages") as batch_op:
        batch_op.create_index("idx_messages_conversation_id", ["conversation_id"])

    # ─── benchmark_runs ───────────────────────────────────────────────────────
    op.create_table(
        "benchmark_runs",
        sa.Column("id", sa.Text(), primary_key=True, nullable=False),
        sa.Column("run_group_id", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("latency_seconds", sa.Float(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
    )
    with op.batch_alter_table("benchmark_runs") as batch_op:
        batch_op.create_index("idx_benchmark_user_id", ["user_id"])
        batch_op.create_index("idx_benchmark_run_group", ["run_group_id"])

    # ─── embedding_cache ──────────────────────────────────────────────────────
    op.create_table(
        "embedding_cache",
        sa.Column("hash", sa.Text(), primary_key=True, nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.Text(), nullable=False),
    )

    # ─── user_state ───────────────────────────────────────────────────────────
    op.create_table(
        "user_state",
        sa.Column("user_id", sa.Text(), primary_key=True, nullable=False),
        sa.Column("library_version", sa.Integer(), nullable=False, server_default="0"),
    )

    # ─── schema_meta ──────────────────────────────────────────────────────────
    op.create_table(
        "schema_meta",
        sa.Column("key", sa.Text(), primary_key=True, nullable=False),
        sa.Column("value", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("schema_meta")
    op.drop_table("user_state")
    op.drop_table("embedding_cache")
    op.drop_table("benchmark_runs")
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_table("documents")
    op.drop_table("users")
