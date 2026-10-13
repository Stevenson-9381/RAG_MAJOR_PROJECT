"""
src/user_store.py — User Registry (SQLAlchemy Core)
────────────────────────────────────────────────────
Manages user accounts persisted in database (SQLite / PostgreSQL)
via unified SQLAlchemy engine.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, func
from src.auth import hash_password, verify_password
from src.db.engine import transaction, get_connection
from src.db.schema import users


# ─── Public API ───────────────────────────────────────────────────────────────

def register_user(username: str, password: str, email: str = "") -> dict:
    """
    Create a new user account.

    VALIDATION:
      - Username must be 3–30 chars, alphanumeric + underscore only
      - Password must be at least 8 characters
      - Username must not already exist

    RETURNS:
      The new user record (without password_hash for safety).

    RAISES:
      ValueError with a human-readable message for all validation failures.
    """
    username = username.strip().lower()
    if len(username) < 3:
        raise ValueError("Username must be at least 3 characters.")
    if len(username) > 30:
        raise ValueError("Username must be 30 characters or fewer.")
    if not all(c.isalnum() or c == "_" for c in username):
        raise ValueError(
            "Username may only contain letters, numbers, and underscores."
        )

    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")

    if username_exists(username):
        raise ValueError(f"Username '{username}' is already taken.")

    user_id = str(uuid.uuid4())
    norm_email = email.strip().lower() if email else ""
    pw_hash = hash_password(password)
    now_iso = datetime.now(timezone.utc).isoformat()

    with transaction() as conn:
        conn.execute(
            users.insert().values(
                user_id=user_id,
                username=username,
                email=norm_email,
                password_hash=pw_hash,
                created_at=now_iso,
            )
        )

    print(f"[USERS] New user registered: '{username}' ({user_id[:8]}...)")

    return {
        "user_id": user_id,
        "username": username,
        "email": norm_email,
        "created_at": now_iso,
    }


def authenticate_user(username: str, password: str) -> Optional[dict]:
    """
    Verify username + password and return the user record if valid.
    """
    username = username.strip().lower()
    with get_connection() as conn:
        row = conn.execute(
            select(
                users.c.user_id,
                users.c.username,
                users.c.email,
                users.c.password_hash,
                users.c.created_at,
            ).where(users.c.username == username)
        ).mappings().first()

    if not row:
        return None

    if not verify_password(password, row["password_hash"]):
        return None

    print(f"[USERS] Authenticated: '{username}' ({row['user_id'][:8]}...)")
    return {
        "user_id": row["user_id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
    }


def get_user_by_id(user_id: str) -> Optional[dict]:
    """
    Fetch a user record by their user_id (UUID).
    """
    with get_connection() as conn:
        row = conn.execute(
            select(
                users.c.user_id,
                users.c.username,
                users.c.email,
                users.c.created_at,
            ).where(users.c.user_id == user_id)
        ).mappings().first()

    if not row:
        return None

    return {
        "user_id": row["user_id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
    }


def get_user_count() -> int:
    """Return total number of registered users."""
    with get_connection() as conn:
        count = conn.execute(select(func.count(users.c.user_id))).scalar()
    return count or 0


def username_exists(username: str) -> bool:
    """Quick check if a username is taken."""
    norm = username.strip().lower()
    with get_connection() as conn:
        exists = conn.execute(
            select(users.c.user_id).where(users.c.username == norm)
        ).first()
    return exists is not None
