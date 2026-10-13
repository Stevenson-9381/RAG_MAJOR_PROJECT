"""
tests/test_database_store.py — Storage Layer Tests (SQLite & PostgreSQL)
────────────────────────────────────────────────────────────────────────
Verifies:
  - SQLite default execution & PostgreSQL parity when TEST_DATABASE_URL is set
  - Two users can have the same filename
  - Deleting a conversation cascades to its messages
  - 20 threads adding messages concurrently without "database is locked" errors
  - migrate_legacy idempotency and count reporting on a fixture
"""

import os
import sys
import json
import uuid
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Generator

import pytest
from sqlalchemy import select, func, text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.db.engine import get_engine, set_engine, transaction, get_connection, create_app_engine
from src.db.schema import (
    users, documents, conversations, messages, benchmark_runs, user_state
)
from src.db.migrate import run_migrations
from src.user_store import register_user, authenticate_user, get_user_by_id, get_user_count, username_exists
from src.document_store import register_document, get_all_documents, remove_document, is_duplicate
from src.conversation_store import (
    create_conversation, list_conversations, get_conversation,
    add_message, delete_conversation, rename_conversation,
)
from src.analytics import get_analytics_summary
from scripts.migrate_legacy import migrate_legacy


TEST_PG_URL = os.getenv("TEST_DATABASE_URL")
PARAMS = ["sqlite"]
if TEST_PG_URL:
    PARAMS.append("postgres")


@pytest.fixture(params=PARAMS)
def db_context(request, tmp_path) -> Generator[str, None, None]:
    """
    Sets up a clean database instance for SQLite (temp file) and
    optionally PostgreSQL (when TEST_DATABASE_URL is provided in env).
    """
    mode = request.param
    original_engine = get_engine()

    if mode == "sqlite":
        db_file = tmp_path / f"test_{uuid.uuid4().hex[:8]}.db"
        db_url = f"sqlite:///{db_file}"
    else:
        db_url = TEST_PG_URL

    run_migrations(db_url)
    eng = create_app_engine(db_url)
    set_engine(eng)

    # For postgres, clean tables before test
    if mode == "postgres":
        with eng.begin() as conn:
            conn.execute(text("TRUNCATE TABLE messages, conversations, documents, benchmark_runs, user_state, users CASCADE"))

    yield db_url

    # Teardown
    eng.dispose()
    set_engine(original_engine)


# ─── 1. Two users can have the same filename ──────────────────────────────────

def test_two_users_can_have_the_same_filename(db_context):
    user_a = f"user_a_{uuid.uuid4().hex[:8]}"
    user_b = f"user_b_{uuid.uuid4().hex[:8]}"
    shared_filename = "annual_financial_report.pdf"

    # Register for user A
    register_document(user_id=user_a, filename=shared_filename, pages=10, chunks=25, size_kb=150.5)

    # Register same filename for user B
    register_document(user_id=user_b, filename=shared_filename, pages=5, chunks=12, size_kb=80.0)

    docs_a = get_all_documents(user_a)
    docs_b = get_all_documents(user_b)

    assert len(docs_a) == 1
    assert docs_a[0]["filename"] == shared_filename
    assert docs_a[0]["pages"] == 10

    assert len(docs_b) == 1
    assert docs_b[0]["filename"] == shared_filename
    assert docs_b[0]["pages"] == 5

    # Removing user A's document must not affect user B
    assert remove_document(user_a, shared_filename) is True
    assert len(get_all_documents(user_a)) == 0
    assert len(get_all_documents(user_b)) == 1
    assert is_duplicate(user_b, shared_filename) is True


# ─── 2. Deleting a conversation cascades to its messages ──────────────────────

def test_deleting_conversation_cascades_to_messages(db_context):
    user_id = f"user_cascade_{uuid.uuid4().hex[:8]}"
    conv_id = create_conversation(user_id, title="Test Cascade")

    m1 = add_message(conv_id, "user", "What is DocMind?")
    m2 = add_message(conv_id, "assistant", "DocMind is an enterprise RAG assistant.")
    m3 = add_message(conv_id, "user", "How does it store data?")

    # Verify messages exist in database
    with get_connection() as conn:
        count = conn.execute(
            select(func.count(messages.c.id)).where(messages.c.conversation_id == conv_id)
        ).scalar()
        assert count == 3

    # Delete conversation
    deleted = delete_conversation(conv_id, user_id)
    assert deleted is True

    # Verify conversation is gone
    conv = get_conversation(conv_id, user_id)
    assert conv is None

    # Verify messages were removed (cascade)
    with get_connection() as conn:
        remaining_count = conn.execute(
            select(func.count(messages.c.id)).where(messages.c.conversation_id == conv_id)
        ).scalar()
        assert remaining_count == 0


# ─── 3. 20 threads adding messages at once cause no "database is locked" ──────

def test_twenty_threads_adding_messages_concurrently_no_lock_error(db_context):
    user_id = f"user_threads_{uuid.uuid4().hex[:8]}"
    conv_id = create_conversation(user_id, title="Concurrency Stress Test")

    barrier = threading.Barrier(20)
    errors = []
    messages_per_thread = 5

    def worker(thread_idx: int):
        try:
            barrier.wait(timeout=10)
            for m_idx in range(messages_per_thread):
                add_message(
                    conversation_id=conv_id,
                    role="user" if m_idx % 2 == 0 else "assistant",
                    content=f"Message {m_idx} from thread {thread_idx}",
                    latency_seconds=0.1,
                    prompt_tokens=10,
                    completion_tokens=20,
                )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=45)

    assert not errors, f"Encountered concurrency errors: {errors}"

    conv = get_conversation(conv_id, user_id)
    assert conv is not None
    assert len(conv["messages"]) == 20 * messages_per_thread


# ─── 4. migrate_legacy counts and idempotency ──────────────────────────────────

def test_migrate_legacy_fixture_counts_and_idempotency(tmp_path, db_context):
    legacy_dir = tmp_path / "legacy_vectorstore"
    legacy_dir.mkdir(parents=True, exist_ok=True)

    user1_id = f"user1_{uuid.uuid4().hex[:8]}"
    user2_id = f"user2_{uuid.uuid4().hex[:8]}"

    # Create users.json
    users_data = {
        "users": {
            "alice": {
                "user_id": user1_id,
                "username": "alice",
                "email": "alice@example.com",
                "password_hash": "$2b$12$dummyhashalice",
                "created_at": "2026-10-10T10:00:00Z",
            },
            "bob": {
                "user_id": user2_id,
                "username": "bob",
                "email": "bob@example.com",
                "password_hash": "$2b$12$dummyhashbob",
                "created_at": "2026-10-10T11:00:00Z",
            },
        }
    }
    with open(legacy_dir / "users.json", "w", encoding="utf-8") as f:
        json.dump(users_data, f)

    # Create documents.json per user
    user1_dir = legacy_dir / user1_id
    user1_dir.mkdir(parents=True, exist_ok=True)
    with open(user1_dir / "documents.json", "w", encoding="utf-8") as f:
        json.dump({
            "documents": [
                {"filename": "doc1.pdf", "uploaded_at": "2026-10-10T10:05:00Z", "pages": 5, "chunks": 15, "size_kb": 120.0},
                {"filename": "doc2.txt", "uploaded_at": "2026-10-10T10:10:00Z", "pages": 1, "chunks": 3, "size_kb": 15.0},
            ]
        }, f)

    user2_dir = legacy_dir / user2_id
    user2_dir.mkdir(parents=True, exist_ok=True)
    with open(user2_dir / "documents.json", "w", encoding="utf-8") as f:
        json.dump({
            "documents": [
                {"filename": "doc3.csv", "uploaded_at": "2026-10-10T11:05:00Z", "pages": 1, "chunks": 5, "size_kb": 45.0},
            ]
        }, f)

    # Create legacy chat_history.db
    chat_db_path = legacy_dir / "chat_history.db"
    conn = sqlite3.connect(chat_db_path)
    conn.execute("""
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources_json TEXT,
            llm_provider_used TEXT,
            latency_seconds REAL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE benchmark_runs (
            id TEXT PRIMARY KEY,
            run_group_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            model TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            latency_seconds REAL NOT NULL,
            token_count INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conv1_id = str(uuid.uuid4())
    conv2_id = str(uuid.uuid4())
    conn.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)", (conv1_id, user1_id, "Conv 1", "2026-10-10T10:15:00Z", "2026-10-10T10:20:00Z"))
    conn.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)", (conv2_id, user2_id, "Conv 2", "2026-10-10T11:15:00Z", "2026-10-10T11:20:00Z"))

    msg1_id = str(uuid.uuid4())
    msg2_id = str(uuid.uuid4())
    msg3_id = str(uuid.uuid4())
    conn.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (msg1_id, conv1_id, "user", "Q1", None, None, None, None, None, "2026-10-10T10:16:00Z"))
    conn.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (msg2_id, conv1_id, "assistant", "A1", '[]', "groq", 0.5, 10, 20, "2026-10-10T10:17:00Z"))
    conn.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (msg3_id, conv2_id, "user", "Q2", None, None, None, None, None, "2026-10-10T11:16:00Z"))

    bench_id = str(uuid.uuid4())
    conn.execute("INSERT INTO benchmark_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (bench_id, "group1", user1_id, "llama3.1:8b", "BQ", "BA", 1.2, 50, "2026-10-10T10:25:00Z"))
    conn.commit()
    conn.close()

    # First migration run: should insert everything
    stats1 = migrate_legacy(vectorstore_dir=legacy_dir, dry_run=False, database_url=db_context)
    assert stats1["users"]["read"] == 2
    assert stats1["users"]["inserted"] == 2
    assert stats1["users"]["skipped"] == 0

    assert stats1["documents"]["read"] == 3
    assert stats1["documents"]["inserted"] == 3
    assert stats1["documents"]["skipped"] == 0

    assert stats1["conversations"]["read"] == 2
    assert stats1["conversations"]["inserted"] == 2
    assert stats1["conversations"]["skipped"] == 0

    assert stats1["messages"]["read"] == 3
    assert stats1["messages"]["inserted"] == 3
    assert stats1["messages"]["skipped"] == 0

    assert stats1["benchmark_runs"]["read"] == 1
    assert stats1["benchmark_runs"]["inserted"] == 1
    assert stats1["benchmark_runs"]["skipped"] == 0

    # Second migration run: should skip everything (idempotent)
    stats2 = migrate_legacy(vectorstore_dir=legacy_dir, dry_run=False, database_url=db_context)
    assert stats2["users"]["read"] == 2
    assert stats2["users"]["inserted"] == 0
    assert stats2["users"]["skipped"] == 2

    assert stats2["documents"]["read"] == 3
    assert stats2["documents"]["inserted"] == 0
    assert stats2["documents"]["skipped"] == 3

    assert stats2["conversations"]["read"] == 2
    assert stats2["conversations"]["inserted"] == 0
    assert stats2["conversations"]["skipped"] == 2

    assert stats2["messages"]["read"] == 3
    assert stats2["messages"]["inserted"] == 0
    assert stats2["messages"]["skipped"] == 3

    assert stats2["benchmark_runs"]["read"] == 1
    assert stats2["benchmark_runs"]["inserted"] == 0
    assert stats2["benchmark_runs"]["skipped"] == 1


# ─── 5. General Store Lifecycle ───────────────────────────────────────────────

def test_store_lifecycle_and_analytics(db_context):
    # User lifecycle
    uname = f"life_{uuid.uuid4().hex[:6]}"
    u = register_user(uname, "password123", "life@example.com")
    assert u["username"] == uname
    assert username_exists(uname) is True

    auth = authenticate_user(uname, "password123")
    assert auth is not None
    assert auth["user_id"] == u["user_id"]

    by_id = get_user_by_id(u["user_id"])
    assert by_id is not None
    assert by_id["username"] == uname

    # Conversation lifecycle
    conv_id = create_conversation(u["user_id"], "Title 1")
    rename_conversation(conv_id, u["user_id"], "New Title 1")

    add_message(conv_id, "user", "What is the capital of France?")
    add_message(
        conv_id,
        "assistant",
        "Paris",
        sources=[{"file": "world.pdf", "page": 1}],
        provider="groq",
        latency_seconds=0.45,
        prompt_tokens=15,
        completion_tokens=5,
    )

    conv_list = list_conversations(u["user_id"])
    assert len(conv_list) == 1
    assert conv_list[0]["title"] == "New Title 1"
    assert conv_list[0]["message_count"] == 2

    analytics = get_analytics_summary(u["user_id"])
    assert analytics["total_conversations"] == 1
    assert analytics["total_answers"] == 1
    assert analytics["total_tokens"] == 20
    assert analytics["provider_split"]["online"] == 1
    assert len(analytics["top_questions"]) == 1
    assert analytics["top_questions"][0]["question"] == "What is the capital of France?"
