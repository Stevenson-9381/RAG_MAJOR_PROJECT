"""
src/db/engine.py — Centralized SQLAlchemy 2.0 Engine & Transaction Helper
──────────────────────────────────────────────────────────────────────────
Single database engine supporting SQLite (local development) and PostgreSQL
(production / CI).
"""

import os
from contextlib import contextmanager
from typing import Generator, Optional
from sqlalchemy import create_engine, event, Engine, Connection
from src.config import DATABASE_URL
from src.logger import get_logger

logger = get_logger("DB_ENGINE")

_engine: Optional[Engine] = None


def create_app_engine(url: Optional[str] = None) -> Engine:
    """Create and configure a SQLAlchemy 2.0 Engine."""
    target_url = url or DATABASE_URL

    if target_url.startswith("postgresql://") and not target_url.startswith("postgresql+psycopg://"):
        target_url = target_url.replace("postgresql://", "postgresql+psycopg://", 1)

    if target_url.startswith("sqlite"):
        # Ensure SQLite target directory exists
        if target_url.startswith("sqlite:///"):
            file_path = target_url[len("sqlite:///"):]
            if file_path and file_path != ":memory:":
                db_dir = os.path.dirname(file_path)
                if db_dir:
                    os.makedirs(db_dir, exist_ok=True)

        eng = create_engine(
            target_url,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(eng, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()

    else:
        eng = create_engine(
            target_url,
            pool_size=5,
            max_overflow=5,
            pool_pre_ping=True,
            pool_recycle=1800,
        )

    logger.info(f"Database engine initialized for: {target_url.split('@')[-1] if '@' in target_url else target_url}")
    return eng


def get_engine(url: Optional[str] = None) -> Engine:
    """Return the singleton database engine, creating it if needed."""
    global _engine
    if url is not None:
        return create_app_engine(url)
    if _engine is None:
        _engine = create_app_engine()
    return _engine


def set_engine(new_engine: Optional[Engine]) -> None:
    """Explicitly override or reset the singleton engine (used by test fixtures)."""
    global _engine
    _engine = new_engine


# Module-level engine instance created once
engine = get_engine()


@contextmanager
def transaction(engine_override: Optional[Engine] = None) -> Generator[Connection, None, None]:
    """
    Context manager for atomic database transactions.
    Automatically commits on success or rolls back on exception.
    """
    eng = engine_override or get_engine()
    with eng.begin() as conn:
        yield conn


@contextmanager
def get_connection(engine_override: Optional[Engine] = None) -> Generator[Connection, None, None]:
    """
    Context manager for non-transactional / read-only database connections.
    """
    eng = engine_override or get_engine()
    with eng.connect() as conn:
        yield conn
