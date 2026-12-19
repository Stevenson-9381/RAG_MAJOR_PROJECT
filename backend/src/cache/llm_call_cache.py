"""
src/cache/llm_call_cache.py — On-Disk SQLite Cache for LLM Calls & Call Budget Counter
─────────────────────────────────────────────────────────────────────────────────────
Caches every non-streaming LLM call (chat and generate_structured) by
(model, sha256(messages + schema)) in vectorstore/llm_call_cache.db (WAL mode).
Also tracks per-query network LLM calls vs cache hits.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional

_DB_PATH = Path(os.getenv("LLM_CALL_CACHE_DB", "vectorstore/llm_call_cache.db"))
_LOCK = threading.Lock()
_INITIALIZED = False

_CALL_STATS: ContextVar[Optional[Dict[str, int]]] = ContextVar("_CALL_STATS", default=None)


def reset_call_counter() -> Dict[str, int]:
    stats = {"network_calls": 0, "cache_hits": 0}
    _CALL_STATS.set(stats)
    return stats


def record_llm_call(cache_hit: bool) -> None:
    stats = _CALL_STATS.get()
    if stats is None:
        return
    if cache_hit:
        stats["cache_hits"] += 1
    else:
        stats["network_calls"] += 1


def get_call_counts() -> Dict[str, int]:
    stats = _CALL_STATS.get()
    return dict(stats) if stats is not None else {"network_calls": 0, "cache_hits": 0}


def _ensure_db() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    with _LOCK:
        if _INITIALIZED:
            return
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(_DB_PATH), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_call_cache (
                    model TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (model, prompt_hash)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()
        _INITIALIZED = True


def compute_prompt_hash(messages: List[Dict[str, Any]], schema_name: str = "") -> str:
    payload = json.dumps({"messages": messages, "schema": schema_name}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_response(model: str, prompt_hash: str) -> Optional[str]:
    _ensure_db()
    with _LOCK:
        conn = sqlite3.connect(str(_DB_PATH), timeout=30.0)
        try:
            row = conn.execute(
                "SELECT response_text FROM llm_call_cache WHERE model = ? AND prompt_hash = ?",
                (model, prompt_hash),
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()


def put_cached_response(model: str, prompt_hash: str, response_text: str) -> None:
    if not response_text:
        return
    _ensure_db()
    with _LOCK:
        conn = sqlite3.connect(str(_DB_PATH), timeout=30.0)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_call_cache (model, prompt_hash, response_text, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (model, prompt_hash, response_text, time.time()),
            )
            conn.commit()
        finally:
            conn.close()
