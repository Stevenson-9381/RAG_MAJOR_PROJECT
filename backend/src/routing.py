"""
src/routing.py — Model Routing (Fast vs Main Model Decision)
─────────────────────────────────────────────────────────────
Pure function routing simple single-document questions to a smaller/faster
production model on Groq when safe, saving latency and cost.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional

from src.config import (
    ROUTING_ENABLED,
    GROQ_MODEL_FAST,
    ROUTE_MAX_QUESTION_WORDS,
    ROUTE_MIN_TOP_SCORE,
)
from src.logger import get_logger

logger = get_logger("ROUTING")

# Disqualified words/phrases indicating complex reasoning, synthesis, or comparison
DISQUALIFIED_WORDS: tuple[str, ...] = (
    "compare",
    "difference",
    "between",
    "summarize",
    "why",
    "explain",
    "list all",
    "all of",
    "versus",
)

FORBIDDEN_FAST_WORDS = DISQUALIFIED_WORDS



def _extract_source_filename(hit: Any) -> Optional[str]:
    """Helper to extract filename from a hit (LangChain Document, Hit dataclass, or dict)."""
    meta = getattr(hit, "metadata", None)
    if meta and isinstance(meta, dict):
        return meta.get("source") or meta.get("filename")
    if isinstance(hit, dict):
        meta = hit.get("metadata")
        if isinstance(meta, dict):
            return meta.get("source") or meta.get("filename")
        return hit.get("filename") or hit.get("file")
    return getattr(hit, "filename", None)


def _extract_score(hit: Any) -> Optional[float]:
    """Helper to extract relevance/rerank score from a hit."""
    meta = getattr(hit, "metadata", None)
    if meta and isinstance(meta, dict) and "relevance_score" in meta:
        try:
            return float(meta["relevance_score"])
        except (ValueError, TypeError):
            pass
    if isinstance(hit, dict):
        meta = hit.get("metadata")
        if isinstance(meta, dict) and "relevance_score" in meta:
            try:
                return float(meta["relevance_score"])
            except (ValueError, TypeError):
                pass
        if "score" in hit:
            try:
                return float(hit["score"])
            except (ValueError, TypeError):
                pass
    if hasattr(hit, "score"):
        try:
            return float(hit.score)
        except (ValueError, TypeError):
            pass
    return None


def choose_model(
    provider_name: str,
    question: str,
    hits: List[Any],
    history_len: int,
) -> str:
    """
    Pure function deciding model tier: 'fast' | 'main'.

    'fast' only if ALL of the following are true:
      1. ROUTING_ENABLED is True
      2. provider is Groq ('groq' in provider_name.lower())
      3. GROQ_MODEL_FAST is set (non-empty string)
      4. history is empty (history_len == 0)
      5. word count <= ROUTE_MAX_QUESTION_WORDS
      6. top rerank score >= ROUTE_MIN_TOP_SCORE
      7. exactly one distinct source file in the top 4 hits
      8. question contains none of the DISQUALIFIED_WORDS

    Otherwise returns 'main'.
    """
    # 1. Routing enabled
    if not ROUTING_ENABLED:
        return "main"

    # 2. Provider is Groq
    if "groq" not in (provider_name or "").lower():
        return "main"

    # 3. GROQ_MODEL_FAST is set
    if not GROQ_MODEL_FAST or not GROQ_MODEL_FAST.strip():
        return "main"

    # 4. History empty
    if history_len > 0:
        return "main"

    # 5. Word count <= ROUTE_MAX_QUESTION_WORDS
    words = [w for w in (question or "").split() if w.strip()]
    if len(words) > ROUTE_MAX_QUESTION_WORDS:
        return "main"

    # 6. Top rerank score >= ROUTE_MIN_TOP_SCORE
    if not hits:
        return "main"
    top_score = _extract_score(hits[0])
    if top_score is None or top_score < ROUTE_MIN_TOP_SCORE:
        return "main"

    # 7. Exactly one distinct source file in the top 4 hits
    top_4 = hits[:4]
    distinct_files = set()
    for h in top_4:
        fn = _extract_source_filename(h)
        if fn:
            distinct_files.add(fn)
    if len(distinct_files) != 1:
        return "main"

    # 8. Contains none of the disqualified words
    q_lower = question.lower()
    for dq in DISQUALIFIED_WORDS:
        if dq in q_lower:
            return "main"

    logger.info(f"Question routed to 'fast' model: '{question[:50]}'")
    return "fast"
