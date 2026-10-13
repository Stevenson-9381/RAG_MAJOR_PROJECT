"""
scripts/migrate_legacy.py — Legacy Data Migration to Unified SQLAlchemy Database
───────────────────────────────────────────────────────────────────────────────
Migrates legacy:
  - users.json
  - {user_id}/documents.json
  - chat_history.db (conversations, messages, benchmark_runs)
into the new unified database reached via DATABASE_URL (SQLite or PostgreSQL).

Flags:
  --vectorstore-dir: path to directory containing legacy data
  --dry-run: simulate migration without writing to database
  --database-url: optional target DATABASE_URL override

Safety:
  - Idempotent: skips rows that already exist
  - Read-only on source files (never deletes or modifies legacy data)
"""

import os
import sys
import json
import uuid
import sqlite3
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

# Ensure backend directory is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
POSSIBLE_BACKEND_DIRS = [
    SCRIPT_DIR.parent / "backend",
    SCRIPT_DIR.parent,
    Path.cwd() / "backend",
    Path.cwd(),
]
for p in POSSIBLE_BACKEND_DIRS:
    if (p / "src" / "db").exists():
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
        break

from sqlalchemy import select
from src.db.engine import get_engine, transaction, get_connection
from src.db.schema import (
    users, documents, conversations, messages, benchmark_runs, user_state
)
from src.db.migrate import run_migrations


def migrate_legacy(
    vectorstore_dir: str | Path,
    dry_run: bool = False,
    database_url: Optional[str] = None,
) -> Dict[str, Dict[str, int]]:
    """
    Execute idempotent migration from legacy vectorstore data into target database.
    Returns dictionary with counts: {"category": {"read": N, "inserted": N, "skipped": N}}.
    """
    vs_dir = Path(vectorstore_dir).resolve()
    if not vs_dir.exists():
        raise FileNotFoundError(f"Legacy vectorstore directory not found: {vs_dir}")

    eng = get_engine(database_url)
    run_migrations(database_url)

    stats: Dict[str, Dict[str, int]] = {
        "users": {"read": 0, "inserted": 0, "skipped": 0},
        "documents": {"read": 0, "inserted": 0, "skipped": 0},
        "conversations": {"read": 0, "inserted": 0, "skipped": 0},
        "messages": {"read": 0, "inserted": 0, "skipped": 0},
        "benchmark_runs": {"read": 0, "inserted": 0, "skipped": 0},
    }

    # ── 1. Migrate users.json ────────────────────────────────────────────────
    users_file = vs_dir / "users.json"
    if users_file.exists():
        try:
            with open(users_file, "r", encoding="utf-8") as f:
                user_data = json.load(f).get("users", {})
        except Exception as e:
            print(f"[WARN] Error reading {users_file}: {e}")
            user_data = {}

        with get_connection(eng) as conn:
            existing_uids = set(conn.execute(select(users.c.user_id)).scalars().all())
            existing_unames = set(conn.execute(select(users.c.username)).scalars().all())
            existing_states = set(conn.execute(select(user_state.c.user_id)).scalars().all())

        users_to_insert = []
        states_to_insert = []
        for username_key, u in user_data.items():
            stats["users"]["read"] += 1
            uid = u.get("user_id") or str(uuid.uuid4())
            uname = (u.get("username") or username_key).strip().lower()
            email = (u.get("email") or "").strip().lower()
            pw_hash = u.get("password_hash") or ""
            created_at = u.get("created_at") or ""

            if uid in existing_uids or uname in existing_unames:
                stats["users"]["skipped"] += 1
            else:
                stats["users"]["inserted"] += 1
                existing_uids.add(uid)
                existing_unames.add(uname)
                users_to_insert.append({
                    "user_id": uid,
                    "username": uname,
                    "email": email,
                    "password_hash": pw_hash,
                    "created_at": created_at,
                })
                if uid not in existing_states:
                    states_to_insert.append({"user_id": uid, "library_version": 0})
                    existing_states.add(uid)

        if not dry_run and users_to_insert:
            with transaction(eng) as conn:
                conn.execute(users.insert(), users_to_insert)
                if states_to_insert:
                    conn.execute(user_state.insert(), states_to_insert)

    # ── 2. Migrate {user_id}/documents.json ──────────────────────────────────
    with get_connection(eng) as conn:
        existing_docs = set(conn.execute(select(documents.c.user_id, documents.c.filename)).fetchall())

    docs_to_insert = []
    for child in vs_dir.iterdir():
        if not child.is_dir():
            continue
        doc_file = child / "documents.json"
        if not doc_file.exists():
            continue

        user_id = child.name
        try:
            with open(doc_file, "r", encoding="utf-8") as f:
                docs_list = json.load(f).get("documents", [])
        except Exception as e:
            print(f"[WARN] Error reading {doc_file}: {e}")
            docs_list = []

        for d in docs_list:
            stats["documents"]["read"] += 1
            fname = d.get("filename")
            if not fname:
                continue

            if (user_id, fname) in existing_docs:
                stats["documents"]["skipped"] += 1
            else:
                stats["documents"]["inserted"] += 1
                existing_docs.add((user_id, fname))
                docs_to_insert.append({
                    "id": str(uuid.uuid4()),
                    "user_id": user_id,
                    "filename": fname,
                    "uploaded_at": d.get("uploaded_at") or "",
                    "pages": int(d.get("pages", 0)),
                    "chunks": int(d.get("chunks", 0)),
                    "size_kb": float(d.get("size_kb", 0.0)),
                })

    if not dry_run and docs_to_insert:
        with transaction(eng) as conn:
            conn.execute(documents.insert(), docs_to_insert)

    # ── 3. Migrate chat_history.db ───────────────────────────────────────────
    chat_db_file = vs_dir / "chat_history.db"
    if chat_db_file.exists():
        try:
            src_conn = sqlite3.connect(f"file:{chat_db_file}?mode=ro", uri=True)
            src_conn.row_factory = sqlite3.Row
        except Exception as e:
            print(f"[WARN] Could not connect to {chat_db_file}: {e}")
            src_conn = None

        if src_conn:
            cursor = src_conn.cursor()

            # Conversations
            with get_connection(eng) as conn:
                existing_cids = set(conn.execute(select(conversations.c.id)).scalars().all())

            try:
                cursor.execute("SELECT id, user_id, title, created_at, updated_at FROM conversations")
                conv_rows = cursor.fetchall()
            except sqlite3.OperationalError:
                conv_rows = []

            convs_to_insert = []
            for row in conv_rows:
                stats["conversations"]["read"] += 1
                cid = row["id"]
                if cid in existing_cids:
                    stats["conversations"]["skipped"] += 1
                else:
                    stats["conversations"]["inserted"] += 1
                    existing_cids.add(cid)
                    convs_to_insert.append({
                        "id": cid,
                        "user_id": row["user_id"],
                        "title": row["title"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                    })

            if not dry_run and convs_to_insert:
                with transaction(eng) as conn:
                    conn.execute(conversations.insert(), convs_to_insert)

            # Messages
            with get_connection(eng) as conn:
                existing_mids = set(conn.execute(select(messages.c.id)).scalars().all())

            try:
                cursor.execute("SELECT * FROM messages")
                msg_rows = cursor.fetchall()
            except sqlite3.OperationalError:
                msg_rows = []

            msgs_to_insert = []
            for row in msg_rows:
                stats["messages"]["read"] += 1
                mid = row["id"]
                if mid in existing_mids:
                    stats["messages"]["skipped"] += 1
                else:
                    stats["messages"]["inserted"] += 1
                    existing_mids.add(mid)
                    keys = row.keys()
                    msgs_to_insert.append({
                        "id": mid,
                        "conversation_id": row["conversation_id"],
                        "role": row["role"],
                        "content": row["content"],
                        "sources_json": row["sources_json"] if "sources_json" in keys else None,
                        "llm_provider_used": row["llm_provider_used"] if "llm_provider_used" in keys else None,
                        "latency_seconds": row["latency_seconds"] if "latency_seconds" in keys else None,
                        "prompt_tokens": row["prompt_tokens"] if "prompt_tokens" in keys else None,
                        "completion_tokens": row["completion_tokens"] if "completion_tokens" in keys else None,
                        "created_at": row["created_at"],
                    })

            if not dry_run and msgs_to_insert:
                with transaction(eng) as conn:
                    conn.execute(messages.insert(), msgs_to_insert)

            # Benchmark runs
            with get_connection(eng) as conn:
                existing_bids = set(conn.execute(select(benchmark_runs.c.id)).scalars().all())

            try:
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='benchmark_runs'")
                has_bench = cursor.fetchone() is not None
                if has_bench:
                    cursor.execute("SELECT * FROM benchmark_runs")
                    bench_rows = cursor.fetchall()
                else:
                    bench_rows = []
            except sqlite3.OperationalError:
                bench_rows = []

            bench_to_insert = []
            for row in bench_rows:
                stats["benchmark_runs"]["read"] += 1
                bid = row["id"]
                if bid in existing_bids:
                    stats["benchmark_runs"]["skipped"] += 1
                else:
                    stats["benchmark_runs"]["inserted"] += 1
                    existing_bids.add(bid)
                    bench_to_insert.append({
                        "id": bid,
                        "run_group_id": row["run_group_id"],
                        "user_id": row["user_id"],
                        "model": row["model"],
                        "question": row["question"],
                        "answer": row["answer"],
                        "latency_seconds": row["latency_seconds"],
                        "token_count": row["token_count"],
                        "created_at": row["created_at"],
                    })

            if not dry_run and bench_to_insert:
                with transaction(eng) as conn:
                    conn.execute(benchmark_runs.insert(), bench_to_insert)

            src_conn.close()

    # ── Summary Report ────────────────────────────────────────────────────────
    print("=" * 65)
    print(f"Legacy Migration Summary {'(DRY RUN)' if dry_run else '(COMMITTED)'}")
    print(f"Source: {vs_dir}")
    print("=" * 65)
    print(f"{'Category':<18} | {'Read':<10} | {'Inserted':<10} | {'Skipped':<10}")
    print("-" * 65)
    total_read = sum(v["read"] for v in stats.values())
    total_inserted = sum(v["inserted"] for v in stats.values())
    total_skipped = sum(v["skipped"] for v in stats.values())

    for cat, counts in stats.items():
        print(f"{cat:<18} | {counts['read']:<10} | {counts['inserted']:<10} | {counts['skipped']:<10}")
    print("-" * 65)
    print(f"{'TOTAL':<18} | {total_read:<10} | {total_inserted:<10} | {total_skipped:<10}")
    print("=" * 65)

    if dry_run:
        print("[DRY RUN] No database changes were written.")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Migrate legacy vectorstore data into unified database.")
    parser.add_argument(
        "--vectorstore-dir",
        default=None,
        help="Path to legacy vectorstore directory (default: auto-detected)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate migration without committing database changes",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Target DATABASE_URL (default: config.DATABASE_URL)",
    )
    args = parser.parse_args()

    vs_dir = args.vectorstore_dir
    if not vs_dir:
        candidates = [
            Path("vectorstore"),
            Path("backend/vectorstore"),
            Path("../vectorstore"),
            Path("../backend/vectorstore"),
        ]
        for c in candidates:
            if c.exists() and (c / "users.json").exists():
                vs_dir = str(c)
                break
        if not vs_dir:
            vs_dir = "vectorstore"

    migrate_legacy(
        vectorstore_dir=vs_dir,
        dry_run=args.dry_run,
        database_url=args.database_url,
    )


if __name__ == "__main__":
    main()
