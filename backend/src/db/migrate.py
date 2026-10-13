"""
src/db/migrate.py — Automated Database Migrations
─────────────────────────────────────────────────
Applies Alembic revisions programmatically at application startup.
Supports SQLite and PostgreSQL (using pg_advisory_lock for cluster safety).
"""

import os
import sys
from typing import Optional
from alembic.config import Config
from alembic import command
from sqlalchemy import text
from src.config import DATABASE_URL
from src.db.engine import get_engine
from src.logger import get_logger

logger = get_logger("DB_MIGRATE")

ADVISORY_LOCK_ID = 727272


def run_migrations(target_url: Optional[str] = None) -> None:
    """
    Run Alembic migrations to head.
    On PostgreSQL, acquires an advisory lock (727272) to prevent race conditions
    when multiple worker instances start concurrently.
    """
    db_url = target_url or DATABASE_URL
    if db_url.startswith("postgresql://") and not db_url.startswith("postgresql+psycopg://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)

    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ini_path = os.path.join(backend_dir, "alembic.ini")
    migrations_dir = os.path.join(backend_dir, "migrations")

    alembic_cfg = Config(ini_path)
    alembic_cfg.set_main_option("script_location", migrations_dir)
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    engine = get_engine(db_url)
    is_postgres = db_url.startswith("postgresql")

    logger.info(f"Running database migrations on {'PostgreSQL' if is_postgres else 'SQLite'}...")

    if is_postgres:
        with engine.connect() as conn:
            logger.info(f"Acquiring pg_advisory_lock({ADVISORY_LOCK_ID})...")
            conn.execute(text(f"SELECT pg_advisory_lock({ADVISORY_LOCK_ID})"))
            try:
                alembic_cfg.attributes["connection"] = conn
                command.upgrade(alembic_cfg, "head")
            finally:
                conn.execute(text(f"SELECT pg_advisory_unlock({ADVISORY_LOCK_ID})"))
                logger.info(f"Released pg_advisory_lock({ADVISORY_LOCK_ID}).")
    else:
        command.upgrade(alembic_cfg, "head")

    logger.info("Database migrations completed successfully.")
    _verify_schema_embedding_model(engine)


def _verify_schema_embedding_model(engine) -> None:
    from src.config import EMBEDDING_MODEL
    from src.db.schema import schema_meta
    from sqlalchemy import select
    with engine.begin() as conn:
        row = conn.execute(
            select(schema_meta.c.value).where(schema_meta.c.key == "embedding_model")
        ).first()
        if row and row[0]:
            if row[0] != EMBEDDING_MODEL:
                raise RuntimeError(
                    f"Configured EMBEDDING_MODEL '{EMBEDDING_MODEL}' differs from database embedding model '{row[0]}'. "
                    "Wipe with rebuild_index.py and re-upload."
                )
        else:
            conn.execute(
                schema_meta.insert().values(key="embedding_model", value=EMBEDDING_MODEL)
            )

