"""
src/cache/answer_cache.py — Persistent Answer Cache (SQLAlchemy Core)
─────────────────────────────────────────────────────────────────────
Caches grounded assistant answers to make repeated questions instant and zero-cost.
Keys are cryptographically hashed canonical representations of:
  user_id, normalized_question, library_version, provider+model,
  PROMPT_VERSION, FINAL_CONTEXT_K, RERANK_MIN_SCORE, PII_MASKING,
  INJECTION_DEFENSE_ENABLED, and CHUNKING_STRATEGY (if configured).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy import select, update, insert, delete, func

from src import config
from src.config import (
    ANSWER_CACHE_ENABLED,
    ANSWER_CACHE_TTL_HOURS,
    ANSWER_CACHE_MAX_PER_USER,
    PROMPT_VERSION,
    FINAL_CONTEXT_K,
    RERANK_MIN_SCORE,
    PII_MASKING,
    INJECTION_DEFENSE_ENABLED,
)
from src.db.engine import transaction, get_connection
from src.db.schema import answer_cache
from src.db.user_state import get_library_version
from src.logger import get_logger

logger = get_logger("ANSWER_CACHE")


@dataclass
class CachedAnswer:
    answer: str
    sources: List[Dict[str, Any]]
    provider: str
    model: Optional[str]
    key: str

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)


def normalize_question(question: str) -> str:
    """
    Normalize question text:
    1. Lowercase
    2. Collapse multiple whitespace characters into single space
    3. Strip trailing punctuation: ?, !, .
    """
    if not question:
        return ""
    q = question.lower().strip()
    # Collapse multiple whitespaces
    q = " ".join(q.split())
    # Remove trailing punctuation '?!.'
    q = q.rstrip("?!.")
    return q


def compute_cache_key(
    user_id: str,
    normalized_question: str,
    library_version: int,
    provider_and_model: str,
) -> str:
    """
    Compute deterministic SHA-256 cache key over canonical JSON representation
    of all configuration and context variables that affect the answer.
    """
    payload: Dict[str, Any] = {
        "user_id": user_id,
        "question": normalized_question,
        "library_version": library_version,
        "provider_model": provider_and_model,
        "prompt_version": PROMPT_VERSION,
        "final_context_k": FINAL_CONTEXT_K,
        "rerank_min_score": RERANK_MIN_SCORE,
        "pii_masking": PII_MASKING,
        "injection_defense_enabled": INJECTION_DEFENSE_ENABLED,
    }

    chunking_strategy = getattr(config, "CHUNKING_STRATEGY", None) or os.getenv("CHUNKING_STRATEGY")
    if chunking_strategy is not None:
        payload["chunking_strategy"] = chunking_strategy

    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def is_cachable_flow(
    history_len: int,
    show_thinking: bool,
    flow: str = "search",
    output_guard_flagged: bool = False,
    action: Optional[str] = None,
    output_flagged: Optional[bool] = None,
) -> bool:
    """
    Cache ONLY when ALL are true:
      1. Conversation has no earlier messages (history_len == 0)
      2. show_thinking is false
      3. Normal search+answer flow (not list, summarize, delete, or approval)
      4. Answer was not flagged by the output guard.
    (Refusals may be cached).
    """
    target_flow = action or flow
    flagged = output_flagged if output_flagged is not None else output_guard_flagged
    if history_len > 0:
        return False
    if show_thinking:
        return False
    disallowed = ("list", "summarize", "delete", "approval")
    if any(d in target_flow.lower() for d in disallowed):
        return False
    if flagged:
        return False
    return True


def get(
    user_id: str,
    question: str,
    provider: str = "groq",
    model: Optional[str] = None,
    provider_name: Optional[str] = None,
) -> Optional[CachedAnswer]:
    """
    Retrieve cached answer for user and question.
    Returns None if cache is disabled, not found, or expired.
    Deletes expired entries on lookup.
    Increments hits counter on hit.
    """
    if not ANSWER_CACHE_ENABLED:
        return None

    actual_provider = provider_name or provider or "groq"
    if not isinstance(actual_provider, str):
        actual_provider = str(actual_provider)
    model_str = model if isinstance(model, str) else None
    norm_q = normalize_question(question)
    if not norm_q:
        return None

    lib_version = get_library_version(user_id)
    provider_model = f"{actual_provider}:{model_str or ''}"
    cache_key = compute_cache_key(user_id, norm_q, lib_version, provider_model)

    now = datetime.now(timezone.utc)

    with transaction() as conn:
        row = conn.execute(
            select(
                answer_cache.c.key,
                answer_cache.c.answer,
                answer_cache.c.sources_json,
                answer_cache.c.provider,
                answer_cache.c.model,
                answer_cache.c.expires_at,
                answer_cache.c.hits,
            ).where(
                answer_cache.c.key == cache_key,
                answer_cache.c.user_id == user_id,
            )
        ).mappings().first()

        if not row:
            return None

        # Check expiration
        try:
            expires_at = datetime.fromisoformat(row["expires_at"])
            # Handle naive datetime strings
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
        except Exception:
            expires_at = now - timedelta(seconds=1)

        if expires_at <= now:
            logger.info(f"Cache entry '{cache_key[:12]}' expired. Deleting.")
            conn.execute(
                delete(answer_cache).where(answer_cache.c.key == cache_key)
            )
            return None

        # Cache hit: increment hits
        new_hits = (row["hits"] or 0) + 1
        conn.execute(
            update(answer_cache)
            .where(answer_cache.c.key == cache_key)
            .values(hits=new_hits)
        )

        sources = []
        if row["sources_json"]:
            try:
                sources = json.loads(row["sources_json"])
            except Exception:
                sources = []

        logger.info(f"Answer cache HIT for user '{user_id[:8]}' (hits={new_hits}): '{norm_q[:50]}'")
        return CachedAnswer(
            answer=row["answer"],
            sources=sources,
            provider=row["provider"],
            model=row["model"],
            key=row["key"],
        )


def put(
    user_id: str,
    question: str,
    answer: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    provider: str = "groq",
    model: Optional[str] = None,
    ttl_hours: Optional[float] = None,
) -> Optional[str]:
    """
    Store an answer in the answer_cache.
    Enforces per-user capacity by evicting oldest entries exceeding ANSWER_CACHE_MAX_PER_USER.
    """
    if not ANSWER_CACHE_ENABLED:
        return None

    norm_q = normalize_question(question)
    if not norm_q or not answer:
        return None

    provider_str = provider if isinstance(provider, str) else str(provider)
    model_str = model if isinstance(model, str) else None

    lib_version = get_library_version(user_id)
    provider_model = f"{provider_str}:{model_str or ''}"
    cache_key = compute_cache_key(user_id, norm_q, lib_version, provider_model)

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    ttl = ttl_hours if ttl_hours is not None else ANSWER_CACHE_TTL_HOURS
    expires_at = (now + timedelta(hours=ttl)).isoformat()
    sources_json = json.dumps(sources) if sources else None

    with transaction() as conn:
        existing = conn.execute(
            select(answer_cache.c.key).where(answer_cache.c.key == cache_key)
        ).first()

        if existing:
            conn.execute(
                update(answer_cache)
                .where(answer_cache.c.key == cache_key)
                .values(
                    answer=answer,
                    sources_json=sources_json,
                    provider=provider_str,
                    model=model_str,
                    created_at=now_iso,
                    expires_at=expires_at,
                )
            )
        else:
            conn.execute(
                insert(answer_cache).values(
                    key=cache_key,
                    user_id=user_id,
                    answer=answer,
                    sources_json=sources_json,
                    provider=provider_str,
                    model=model_str,
                    created_at=now_iso,
                    expires_at=expires_at,
                    hits=0,
                )
            )

        # Enforce ANSWER_CACHE_MAX_PER_USER
        user_rows = conn.execute(
            select(answer_cache.c.key)
            .where(answer_cache.c.user_id == user_id)
            .order_by(answer_cache.c.created_at.asc())
        ).fetchall()

        if len(user_rows) > ANSWER_CACHE_MAX_PER_USER:
            excess = len(user_rows) - ANSWER_CACHE_MAX_PER_USER
            evict_keys = [r[0] for r in user_rows[:excess]]
            conn.execute(
                delete(answer_cache).where(answer_cache.c.key.in_(evict_keys))
            )
            logger.info(f"Evicted {excess} oldest answer cache entries for user '{user_id[:8]}'")

    logger.info(f"Answer cached for user '{user_id[:8]}' (key={cache_key[:12]}): '{norm_q[:50]}'")
    return cache_key


# Aliases for convenience
get_cached_answer = get
put_cached_answer = put

