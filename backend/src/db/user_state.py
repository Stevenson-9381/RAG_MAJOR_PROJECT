"""
src/db/user_state.py — User State & Library Version Tracking
─────────────────────────────────────────────────────────────
Maintains per-user library_version in the user_state table for cache invalidation.
"""

from __future__ import annotations

from sqlalchemy import select, update, insert
from src.db.engine import transaction, get_connection
from src.db.schema import user_state
from src.logger import get_logger

logger = get_logger("DB_USER_STATE")


def get_library_version(user_id: str) -> int:
    """Return the current library version for user_id (defaults to 0 if not set)."""
    with get_connection() as conn:
        row = conn.execute(
            select(user_state.c.library_version).where(user_state.c.user_id == user_id)
        ).first()
        return int(row[0]) if row is not None else 0


def bump_library_version(user_id: str) -> int:
    """
    Atomically increment and return the library_version for user_id.
    Creates a row with version=1 if none exists.
    """
    with transaction() as conn:
        row = conn.execute(
            select(user_state.c.library_version).where(user_state.c.user_id == user_id)
        ).first()
        if row is None:
            new_version = 1
            conn.execute(
                insert(user_state).values(user_id=user_id, library_version=new_version)
            )
        else:
            new_version = int(row[0]) + 1
            conn.execute(
                update(user_state)
                .where(user_state.c.user_id == user_id)
                .values(library_version=new_version)
            )
        logger.info(f"Bumped library_version for user '{user_id[:8]}' to {new_version}")
        return new_version
