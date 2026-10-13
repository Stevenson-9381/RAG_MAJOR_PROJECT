"""
src/agent/checkpointer.py — Agent State Checkpointer (Memory & Postgres)
────────────────────────────────────────────────────────────────────────
Provides state persistence for LangGraph agent workflows, human-in-the-loop
interruptions, and conversation resumption across restarts and pauses.
"""

from __future__ import annotations

from typing import Any, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

from src.config import AGENT_CHECKPOINTER, POSTGRES_URL
from src.logger import get_logger

logger = get_logger("CHECKPOINTER")

# Module-level singletons so state persists across invocations
_shared_memory_saver: Optional[InMemorySaver] = None
_shared_postgres_saver: Optional[BaseCheckpointSaver] = None
_shared_connection_pool: Optional[Any] = None
_postgres_setup_done: bool = False


def get_checkpointer() -> BaseCheckpointSaver:
    """
    Return the active LangGraph checkpoint saver.
    - If AGENT_CHECKPOINTER == 'postgres': uses SYNC PostgresSaver with a psycopg ConnectionPool.
      Calls setup() once at startup. If Postgres is unreachable, logs a warning and falls back to memory.
    - If AGENT_CHECKPOINTER == 'memory' (or fallback): uses InMemorySaver.
    """
    global _shared_memory_saver, _shared_postgres_saver, _shared_connection_pool, _postgres_setup_done

    if _shared_memory_saver is None:
        _shared_memory_saver = InMemorySaver()

    mode = (AGENT_CHECKPOINTER or "memory").strip().lower()

    if mode == "postgres":
        if _shared_postgres_saver is not None:
            return _shared_postgres_saver

        try:
            from psycopg_pool import ConnectionPool
            from langgraph.checkpoint.postgres import PostgresSaver
            from src.config import DATABASE_URL

            pg_url = POSTGRES_URL
            if not pg_url or not pg_url.startswith("postgresql"):
                if DATABASE_URL.startswith("postgresql"):
                    pg_url = DATABASE_URL

            if pg_url.startswith("postgresql+psycopg://"):
                pg_url = pg_url.replace("postgresql+psycopg://", "postgresql://", 1)

            logger.info(f"Connecting to PostgreSQL checkpointer at {pg_url}...")
            # Configure connection pool with connection timeout
            pool = ConnectionPool(
                conninfo=pg_url,
                min_size=1,
                max_size=10,
                timeout=5.0,
                kwargs={"autocommit": True},
            )
            # Test connectivity
            with pool.connection() as conn:
                conn.execute("SELECT 1")

            saver = PostgresSaver(conn=pool)
            if not _postgres_setup_done:
                saver.setup()
                _postgres_setup_done = True
                logger.info("PostgresSaver tables initialized successfully.")

            _shared_connection_pool = pool
            _shared_postgres_saver = saver
            return saver

        except Exception as e:
            logger.warning(
                f"PostgreSQL unreachable or error initializing PostgresSaver ({e}). "
                f"Falling back to InMemorySaver."
            )
            return _shared_memory_saver

    return _shared_memory_saver


def reset_memory_checkpointer() -> None:
    """Utility helper for test isolation to reset memory state."""
    global _shared_memory_saver
    _shared_memory_saver = InMemorySaver()
