"""
src/db/schema.py — SQLAlchemy Core Tables
─────────────────────────────────────────
Schema definition using SQLAlchemy 2.0 Core metadata and tables.
Supports SQLite (development) and PostgreSQL (production).
"""

from sqlalchemy import (
    MetaData, Table, Column, Text, Integer, Float, Boolean,
    LargeBinary, ForeignKey, UniqueConstraint, Index
)

metadata = MetaData()

# ─── Users ────────────────────────────────────────────────────────────────────
users = Table(
    "users",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("username", Text, unique=True, nullable=False, index=True),
    Column("email", Text, nullable=True, default=""),
    Column("password_hash", Text, nullable=False),
    Column("created_at", Text, nullable=False),
)

# ─── Documents ────────────────────────────────────────────────────────────────
documents = Table(
    "documents",
    metadata,
    Column("id", Text, primary_key=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("filename", Text, nullable=False),
    Column("uploaded_at", Text, nullable=False),
    Column("pages", Integer, nullable=False, default=0),
    Column("chunks", Integer, nullable=False, default=0),
    Column("size_kb", Float, nullable=False, default=0.0),
    Column("images_described", Integer, nullable=False, server_default="0", default=0),
    UniqueConstraint("user_id", "filename", name="uq_documents_user_id_filename"),
)

# ─── Conversations ────────────────────────────────────────────────────────────
conversations = Table(
    "conversations",
    metadata,
    Column("id", Text, primary_key=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("title", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("updated_at", Text, nullable=False),
)
Index("idx_conversations_user_id", conversations.c.user_id)

# ─── Messages ─────────────────────────────────────────────────────────────────
messages = Table(
    "messages",
    metadata,
    Column("id", Text, primary_key=True),
    Column("conversation_id", Text, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("role", Text, nullable=False),
    Column("content", Text, nullable=False),
    Column("sources_json", Text, nullable=True),
    Column("llm_provider_used", Text, nullable=True),
    Column("latency_seconds", Float, nullable=True),
    Column("prompt_tokens", Integer, nullable=True),
    Column("completion_tokens", Integer, nullable=True),
    Column("cached", Boolean, nullable=True),
    Column("model", Text, nullable=True),
    Column("created_at", Text, nullable=False),
)
Index("idx_messages_conversation_id", messages.c.conversation_id)

# ─── Benchmark Runs ───────────────────────────────────────────────────────────
benchmark_runs = Table(
    "benchmark_runs",
    metadata,
    Column("id", Text, primary_key=True),
    Column("run_group_id", Text, nullable=False, index=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("model", Text, nullable=False),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("latency_seconds", Float, nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("created_at", Text, nullable=False),
)
Index("idx_benchmark_user_id", benchmark_runs.c.user_id)
Index("idx_benchmark_run_group", benchmark_runs.c.run_group_id)

# ─── Embedding Cache ──────────────────────────────────────────────────────────
embedding_cache = Table(
    "embedding_cache",
    metadata,
    Column("hash", Text, primary_key=True),
    Column("embedding", LargeBinary, nullable=False),
    Column("created_at", Text, nullable=False),
)

# ─── User State ───────────────────────────────────────────────────────────────
user_state = Table(
    "user_state",
    metadata,
    Column("user_id", Text, primary_key=True),
    Column("library_version", Integer, nullable=False, server_default="0", default=0),
)

# ─── Answer Cache ─────────────────────────────────────────────────────────────
answer_cache = Table(
    "answer_cache",
    metadata,
    Column("key", Text, primary_key=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("answer", Text, nullable=False),
    Column("sources_json", Text, nullable=True),
    Column("provider", Text, nullable=False),
    Column("model", Text, nullable=True),
    Column("created_at", Text, nullable=False),
    Column("expires_at", Text, nullable=False, index=True),
    Column("hits", Integer, nullable=False, server_default="0", default=0),
)
Index("idx_answer_cache_user_id", answer_cache.c.user_id)
Index("idx_answer_cache_expires_at", answer_cache.c.expires_at)

# ─── Vision Cache ─────────────────────────────────────────────────────────────
vision_cache = Table(
    "vision_cache",
    metadata,
    Column("hash", Text, primary_key=True),
    Column("model", Text, nullable=False),
    Column("prompt_version", Text, nullable=False),
    Column("result_json", Text, nullable=False),
    Column("created_at", Text, nullable=False),
)

# ─── Schema Meta ──────────────────────────────────────────────────────────────
schema_meta = Table(
    "schema_meta",
    metadata,
    Column("key", Text, primary_key=True),
    Column("value", Text, nullable=True),
)

# ─── Parents & Chunks (Parent-Child Chunking & pgvector) ──────────────────────
from sqlalchemy import BigInteger, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector

parents = Table(
    "parents",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("filename", Text, nullable=False),
    Column("page", Integer, nullable=False),
    Column("parent_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    UniqueConstraint("user_id", "filename", "parent_index", name="uq_parents_user_filename_parent"),
)
Index("ix_parents_user_id_filename", parents.c.user_id, parents.c.filename)

chunks = Table(
    "chunks",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("user_id", Text, nullable=False, index=True),
    Column("filename", Text, nullable=False),
    Column("page", Integer, nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("metadata", JSONB, nullable=True),
    Column("embedding", Vector(384), nullable=True),
    Column("parent_id", BigInteger().with_variant(Integer, "sqlite"), ForeignKey("parents.id", ondelete="CASCADE"), nullable=True),
    UniqueConstraint("user_id", "filename", "chunk_index", name="uq_chunks_user_filename_chunk"),
)
Index("ix_chunks_user_id_filename", chunks.c.user_id, chunks.c.filename)
Index("ix_chunks_parent_id", chunks.c.parent_id)

# ─── Session Turns (Last 3 Turns for Follow-Up Query Rewriting) ──────────────
session_turns = Table(
    "session_turns",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("conversation_id", Text, nullable=False, index=True),
    Column("question", Text, nullable=False),
    Column("rewritten_question", Text, nullable=False),
    Column("answer_summary", Text, nullable=False),
    Column("created_at", Text, nullable=False),
)
Index("ix_session_turns_conv_id", session_turns.c.conversation_id, session_turns.c.id)

