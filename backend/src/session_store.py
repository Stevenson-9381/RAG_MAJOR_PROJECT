"""
src/session_store.py — Last-3-Turns Session Store (SQLAlchemy Core)
────────────────────────────────────────────────────────────────────
Keyed by conversation_id. Stores the last 3 turns:
  question, rewritten_question, answer_summary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

from sqlalchemy import select, delete

from src.db.engine import get_engine, get_connection, transaction
from src.db.schema import session_turns


_TABLE_ENSURED = False


def _ensure_table() -> None:
    global _TABLE_ENSURED
    if not _TABLE_ENSURED:
        session_turns.create(bind=get_engine(), checkfirst=True)
        _TABLE_ENSURED = True


def get_recent_turns(conversation_id: str, limit: int = 3) -> List[Dict[str, str]]:
    """Return up to the last `limit` turns for `conversation_id`, oldest first."""
    if not conversation_id:
        return []
    _ensure_table()
    stmt = (
        select(
            session_turns.c.question,
            session_turns.c.rewritten_question,
            session_turns.c.answer_summary,
        )
        .where(session_turns.c.conversation_id == conversation_id)
        .order_by(session_turns.c.id.desc())
        .limit(limit)
    )
    with get_connection() as conn:
        rows = conn.execute(stmt).fetchall()
    return [
        {
            "question": r[0],
            "rewritten_question": r[1],
            "answer_summary": r[2],
        }
        for r in reversed(rows)
    ]


def save_turn(
    conversation_id: str,
    question: str,
    rewritten_question: str,
    answer_summary: str,
    keep_last: int = 3,
) -> None:
    """Persist a turn and prune older turns beyond `keep_last` for this conversation."""
    if not conversation_id:
        return
    _ensure_table()
    now = datetime.now(timezone.utc).isoformat()
    with transaction() as conn:
        conn.execute(
            session_turns.insert().values(
                conversation_id=conversation_id,
                question=question,
                rewritten_question=rewritten_question,
                answer_summary=(answer_summary or "")[:300],
                created_at=now,
            )
        )
        keep_stmt = (
            select(session_turns.c.id)
            .where(session_turns.c.conversation_id == conversation_id)
            .order_by(session_turns.c.id.desc())
            .limit(keep_last)
        )
        keep_ids = [r[0] for r in conn.execute(keep_stmt).fetchall()]
        if keep_ids:
            conn.execute(
                delete(session_turns).where(
                    session_turns.c.conversation_id == conversation_id,
                    session_turns.c.id.notin_(keep_ids),
                )
            )
