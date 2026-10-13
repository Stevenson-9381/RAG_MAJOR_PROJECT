"""
src/conversation_store.py — Persistent Conversation Storage (SQLAlchemy Core)
──────────────────────────────────────────────────────────────────────────────
Manages conversation and message persistence via unified SQLAlchemy engine.
Supports SQLite and PostgreSQL with cascading deletes and ownership checks.
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

from sqlalchemy import select, update, delete, func, text, desc, asc
from src.db.engine import transaction, get_connection
from src.db.schema import conversations, messages


# ─── Database Setup ───────────────────────────────────────────────────────────

def init_db() -> None:
    """
    Backward-compatibility stub.
    Schema management is handled by Alembic migrations via src/db/migrate.py.
    """
    pass


# ─── Title Generation ────────────────────────────────────────────────────────

def generate_title(first_message: str) -> str:
    """
    Generate a short conversation title from the first user message.
    Takes the first 6-8 words (up to ~50 characters) and adds ellipsis if truncated.
    """
    words = first_message.strip().split()
    if not words:
        return "New Conversation"

    title_words = words[:8]
    title = " ".join(title_words)

    if len(title) > 50:
        title = title[:47].rstrip() + "..."
    elif len(words) > 8:
        title = title.rstrip(".,;:!?") + "..."

    return title


# ─── CRUD Operations ─────────────────────────────────────────────────────────

def _now_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def create_conversation(user_id: str, title: Optional[str] = None) -> str:
    """
    Create a new conversation for a user.
    """
    conv_id = str(uuid.uuid4())
    now = _now_iso()
    with transaction() as conn:
        conn.execute(
            conversations.insert().values(
                id=conv_id,
                user_id=user_id,
                title=title or "New Conversation",
                created_at=now,
                updated_at=now,
            )
        )
    print(f"[CONVERSATION_STORE] Created conversation '{conv_id[:8]}...' for user '{user_id[:8]}...'")
    return conv_id


def list_conversations(user_id: str) -> List[Dict[str, Any]]:
    """
    List all conversations for a user, newest first.
    Returns: id, title, created_at, updated_at, message_count, last_message_preview.
    """
    msg_sub = messages.alias("m_sub")
    subq_last_msg = (
        select(msg_sub.c.content)
        .where(msg_sub.c.conversation_id == conversations.c.id)
        .correlate(conversations)
        .order_by(msg_sub.c.created_at.desc())
        .limit(1)
        .scalar_subquery()
    )

    stmt = (
        select(
            conversations.c.id,
            conversations.c.title,
            conversations.c.created_at,
            conversations.c.updated_at,
            func.count(messages.c.id).label("message_count"),
            subq_last_msg.label("last_message"),
        )
        .outerjoin(messages, messages.c.conversation_id == conversations.c.id)
        .where(conversations.c.user_id == user_id)
        .group_by(
            conversations.c.id,
            conversations.c.title,
            conversations.c.created_at,
            conversations.c.updated_at,
        )
        .order_by(conversations.c.updated_at.desc())
    )

    with get_connection() as conn:
        rows = conn.execute(stmt).mappings().fetchall()

    results = []
    for row in rows:
        last_msg = row["last_message"] or ""
        preview = (last_msg[:100] + "...") if len(last_msg) > 100 else last_msg
        results.append({
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": row["message_count"],
            "last_message_preview": preview,
        })

    return results


def get_conversation(conversation_id: str, user_id: str) -> Optional[dict]:
    """
    Get a full conversation with all its messages.
    Returns None if the conversation doesn't exist or doesn't belong to user_id.
    """
    with get_connection() as conn:
        conv = conn.execute(
            select(
                conversations.c.id,
                conversations.c.user_id,
                conversations.c.title,
                conversations.c.created_at,
                conversations.c.updated_at,
            ).where(
                conversations.c.id == conversation_id,
                conversations.c.user_id == user_id,
            )
        ).mappings().first()

        if not conv:
            return None

        msg_rows = conn.execute(
            select(
                messages.c.id,
                messages.c.role,
                messages.c.content,
                messages.c.sources_json,
                messages.c.llm_provider_used,
                messages.c.latency_seconds,
                messages.c.prompt_tokens,
                messages.c.completion_tokens,
                messages.c.cached,
                messages.c.model,
                messages.c.created_at,
            )
            .where(messages.c.conversation_id == conversation_id)
            .order_by(messages.c.created_at.asc())
        ).mappings().fetchall()

    return {
        "id": conv["id"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": [
            {
                "id": m["id"],
                "role": m["role"],
                "content": m["content"],
                "sources": json.loads(m["sources_json"]) if m["sources_json"] else None,
                "llm_provider_used": m["llm_provider_used"],
                "latency_seconds": m["latency_seconds"],
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
                "cached": m["cached"],
                "model": m["model"],
                "created_at": m["created_at"],
            }
            for m in msg_rows
        ],
    }


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: Optional[list] = None,
    provider: Optional[str] = None,
    latency_seconds: Optional[float] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    cached: Optional[bool] = None,
    model: Optional[str] = None,
) -> str:
    """
    Add a message to an existing conversation and update conversation updated_at.
    """
    msg_id = str(uuid.uuid4())
    now = _now_iso()
    sources_json = json.dumps(sources) if sources else None

    p_toks = prompt_tokens if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) else None
    c_toks = completion_tokens if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) else None
    model_str = model if isinstance(model, str) else None
    cached_val = bool(cached) if cached is not None else False

    with transaction() as conn:
        conn.execute(
            messages.insert().values(
                id=msg_id,
                conversation_id=conversation_id,
                role=role,
                content=content,
                sources_json=sources_json,
                llm_provider_used=provider,
                latency_seconds=latency_seconds,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                cached=cached_val,
                model=model_str,
                created_at=now,
            )
        )
        conn.execute(
            update(conversations)
            .where(conversations.c.id == conversation_id)
            .values(updated_at=now)
        )

    return msg_id


def delete_conversation(conversation_id: str, user_id: str) -> bool:
    """
    Delete a conversation and all its messages.
    Returns True if deleted, False if not found/not owned.
    """
    with transaction() as conn:
        row = conn.execute(
            select(conversations.c.id).where(
                conversations.c.id == conversation_id,
                conversations.c.user_id == user_id,
            )
        ).first()

        if not row:
            return False

        # Explicitly delete messages if foreign key cascade is disabled on some drivers
        conn.execute(delete(messages).where(messages.c.conversation_id == conversation_id))
        conn.execute(delete(conversations).where(conversations.c.id == conversation_id))

    print(f"[CONVERSATION_STORE] Deleted conversation '{conversation_id[:8]}...'")
    return True


def rename_conversation(conversation_id: str, user_id: str, new_title: str) -> bool:
    """
    Rename a conversation's title.
    Returns True if renamed, False if not found/not owned.
    """
    now = _now_iso()
    with transaction() as conn:
        result = conn.execute(
            update(conversations)
            .where(
                conversations.c.id == conversation_id,
                conversations.c.user_id == user_id,
            )
            .values(title=new_title.strip(), updated_at=now)
        )
    return (result.rowcount or 0) > 0


def get_recent_messages(conversation_id: str, limit: int = 8) -> List[Dict[str, str]]:
    """
    Get the most recent messages from a conversation for cache rebuilding.
    Returns messages in chronological order (oldest first within the window).
    """
    with get_connection() as conn:
        rows = conn.execute(
            select(messages.c.role, messages.c.content)
            .where(messages.c.conversation_id == conversation_id)
            .order_by(messages.c.created_at.desc())
            .limit(limit)
        ).mappings().fetchall()

    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def conversation_belongs_to_user(conversation_id: str, user_id: str) -> bool:
    """
    Check if a conversation belongs to a specific user.
    """
    with get_connection() as conn:
        row = conn.execute(
            select(conversations.c.id).where(
                conversations.c.id == conversation_id,
                conversations.c.user_id == user_id,
            )
        ).first()
    return row is not None
