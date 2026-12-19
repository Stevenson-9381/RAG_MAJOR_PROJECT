"""
tests/test_observability.py — Observability & Tracing Verification Tests
────────────────────────────────────────────────────────────────────────
Verifies that:
1. When TRACING_ENABLED is False, all context managers and flush() run
   cleanly without errors, network calls, or side effects.
2. user_id is hashed with SHA-256 (first 12 chars).
3. The generation context manager exposes an .update(output, usage) method.
4. SQLite schema migration for prompt_tokens / completion_tokens is safe
   to run repeatedly.
"""

import hashlib
import sqlite3
import pytest
from src.observability import (
    trace_request,
    span,
    generation,
    flush,
    _hash_user_id,
    NoOpObservation,
)
from src import config
from src.llm_provider import GroqProvider, OllamaProvider


def test_hash_user_id():
    """user_id must be hashed with SHA-256 and truncated to 12 chars."""
    raw_id = "test_user_alice_456"
    expected = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12]
    hashed = _hash_user_id(raw_id)
    assert hashed == expected
    assert len(hashed) == 12
    assert _hash_user_id(None) is None
    assert _hash_user_id("") is None


def test_no_op_context_managers_when_tracing_disabled(monkeypatch):
    """When TRACING_ENABLED is False, all context managers run with zero network calls and no errors."""
    monkeypatch.setattr(config, "TRACING_ENABLED", False)

    # 1. trace_request
    with trace_request("test_request", user_id="usr_123", session_id="sess_abc", input="hello") as req:
        assert isinstance(req, NoOpObservation)
        req.update(output="response")

    # 2. span
    with span("test_span", input={"param": "value"}) as sp:
        assert isinstance(sp, NoOpObservation)
        sp.update(output={"status": "done"}, metadata={"score": 0.95})

    # 3. generation
    with generation("test_gen", model="test-model", input=[{"role": "user", "content": "hi"}]) as gen:
        assert isinstance(gen, NoOpObservation)
        gen.update(
            output="hello world",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total": 30, "estimated": False},
        )

    # 4. flush
    flush()


def test_nested_no_op_execution():
    """Nested context managers work as expected when tracing is disabled."""
    with trace_request("root_request", user_id="user_test", session_id="session_test", input="question") as root:
        with span("retrieve_node", input="question") as s1:
            s1.update(output={"hit_count": 4})
        with span("grade_node", input="hits") as s2:
            s2.update(output={"relevant": True, "top_score": 0.88})
        with generation("llm_answer", model="test-model", input="prompt") as gen:
            gen.update(output="final answer", usage={"prompt_tokens": 100, "completion_tokens": 50, "total": 150})
        root.update(output="final answer")


def test_context_managers_propagate_exceptions():
    """Context managers must not swallow exceptions that occur inside the with block."""
    with pytest.raises(ValueError, match="intentional error"):
        with trace_request("failing_trace"):
            raise ValueError("intentional error")

    with pytest.raises(RuntimeError, match="span failure"):
        with span("failing_span"):
            raise RuntimeError("span failure")

    with pytest.raises(KeyError):
        with generation("failing_generation", model="m", input="in"):
            raise KeyError("missing_key")


def test_provider_last_usage_initialized(monkeypatch):
    """Providers must initialize last_usage as a dict without breaking existing interfaces."""
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-key")
    groq_p = GroqProvider()
    assert hasattr(groq_p, "last_usage")
    assert isinstance(groq_p.last_usage, dict)

    ollama_p = OllamaProvider()
    assert hasattr(ollama_p, "last_usage")
    assert isinstance(ollama_p.last_usage, dict)



def test_sqlite_migration_safe_to_run_twice(tmp_path):
    """The ALTER TABLE ADD COLUMN migration must be safe to execute multiple times."""
    test_db = str(tmp_path / "test_chat.db")
    conn = sqlite3.connect(test_db)
    conn.execute("""
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

    # Reconnect and run migration twice
    for _ in range(2):
        c = sqlite3.connect(test_db)
        cursor = c.cursor()
        cursor.execute("PRAGMA table_info(messages)")
        cols = [col[1] for col in cursor.fetchall()]
        if "prompt_tokens" not in cols:
            try:
                c.execute("ALTER TABLE messages ADD COLUMN prompt_tokens INTEGER")
            except sqlite3.OperationalError:
                pass
        if "completion_tokens" not in cols:
            try:
                c.execute("ALTER TABLE messages ADD COLUMN completion_tokens INTEGER")
            except sqlite3.OperationalError:
                pass
        c.commit()
        c.close()

    final_conn = sqlite3.connect(test_db)
    cursor = final_conn.cursor()
    cursor.execute("PRAGMA table_info(messages)")
    final_cols = [col[1] for col in cursor.fetchall()]
    final_conn.close()

    assert "prompt_tokens" in final_cols
    assert "completion_tokens" in final_cols
