"""
src/analytics.py — Usage Analytics & Insights (SQLAlchemy Core)
──────────────────────────────────────────────────────────────
Dialect-neutral analytics queries across SQLite and PostgreSQL.
Aggregations and timeline formatting are computed in Python for maximum portability.
"""

import json
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any

from sqlalchemy import select, func, case
from src.db.engine import get_connection
from src.db.schema import conversations, messages


def get_top_questions(user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Find the most frequently asked questions for this user.
    Groups user messages by clean text (lowercase, stripped) in Python.
    """
    stmt = (
        select(messages.c.content, messages.c.created_at)
        .join(conversations, messages.c.conversation_id == conversations.c.id)
        .where(
            conversations.c.user_id == user_id,
            messages.c.role == "user",
        )
    )

    with get_connection() as conn:
        rows = conn.execute(stmt).fetchall()

    grouped: Dict[str, Dict[str, Any]] = {}
    for content, created_at in rows:
        key = content.strip().lower()
        if not key:
            continue
        if key not in grouped:
            grouped[key] = {
                "question": content,
                "count": 0,
                "latest_created_at": created_at,
            }
        grouped[key]["count"] += 1
        if created_at > grouped[key]["latest_created_at"]:
            grouped[key]["latest_created_at"] = created_at
            grouped[key]["question"] = content

    sorted_questions = sorted(
        grouped.values(),
        key=lambda x: (x["count"], x["latest_created_at"]),
        reverse=True,
    )[:limit]

    return [
        {
            "question": q["question"],
            "count": q["count"],
        }
        for q in sorted_questions
    ]


def get_most_cited_documents(user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Aggregate document citations from assistant response metadata.
    Reads sources_json from assistant messages owned by user_id in Python.
    """
    stmt = (
        select(messages.c.sources_json)
        .join(conversations, messages.c.conversation_id == conversations.c.id)
        .where(
            conversations.c.user_id == user_id,
            messages.c.role == "assistant",
            messages.c.sources_json.isnot(None),
        )
    )

    with get_connection() as conn:
        rows = conn.execute(stmt).fetchall()

    doc_stats: Dict[str, Dict[str, Any]] = {}

    for (sources_json,) in rows:
        try:
            sources = json.loads(sources_json) if sources_json else []
            if not isinstance(sources, list):
                continue
            for src in sources:
                filename = src.get("file", "unknown")
                page = src.get("page", 1)

                if filename not in doc_stats:
                    doc_stats[filename] = {"citations": 0, "pages": set()}

                doc_stats[filename]["citations"] += 1
                doc_stats[filename]["pages"].add(page)
        except Exception:
            continue

    sorted_docs = sorted(
        doc_stats.items(),
        key=lambda x: x[1]["citations"],
        reverse=True,
    )[:limit]

    return [
        {
            "document": filename,
            "citations": stats["citations"],
            "unique_pages_cited": len(stats["pages"]),
        }
        for filename, stats in sorted_docs
    ]


def get_usage_over_time(user_id: str, days: int = 30) -> List[Dict[str, Any]]:
    """
    Get daily message activity count for the last N days.
    Dialect-neutral: fetches created_at strings and aggregates daily bins in Python.
    """
    stmt = (
        select(messages.c.created_at)
        .join(conversations, messages.c.conversation_id == conversations.c.id)
        .where(
            conversations.c.user_id == user_id,
            messages.c.role == "user",
        )
    )

    with get_connection() as conn:
        rows = conn.execute(stmt).fetchall()

    activity_map: Dict[str, int] = defaultdict(int)
    for (created_at,) in rows:
        if created_at and len(created_at) >= 10:
            date_str = created_at[:10]
            activity_map[date_str] += 1

    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days - 1)

    timeline = []
    curr = start_date
    while curr <= end_date:
        d_str = curr.strftime("%Y-%m-%d")
        timeline.append({
            "date": d_str,
            "questions": activity_map.get(d_str, 0),
        })
        curr += timedelta(days=1)

    return timeline


def get_provider_split(user_id: str) -> Dict[str, Any]:
    """
    Count messages answered by offline (Ollama) vs online (Groq) LLM providers.
    """
    stmt = (
        select(messages.c.llm_provider_used)
        .join(conversations, messages.c.conversation_id == conversations.c.id)
        .where(
            conversations.c.user_id == user_id,
            messages.c.role == "assistant",
        )
    )

    with get_connection() as conn:
        rows = conn.execute(stmt).fetchall()

    split = {"ollama": 0, "groq": 0, "other": 0}
    total = len(rows)

    for (provider_raw,) in rows:
        provider = (provider_raw or "other").lower()
        if "ollama" in provider:
            split["ollama"] += 1
        elif "groq" in provider:
            split["groq"] += 1
        else:
            split["other"] += 1

    return {
        "offline": split["ollama"],
        "online": split["groq"],
        "other": split["other"],
        "total": total,
    }


def get_analytics_summary(user_id: str) -> Dict[str, Any]:
    """
    Get full analytics summary payload for GET /analytics/summary.
    """
    with get_connection() as conn:
        conv_count = conn.execute(
            select(func.count(conversations.c.id)).where(conversations.c.user_id == user_id)
        ).scalar() or 0

        stats_stmt = (
            select(
                func.count(messages.c.id).label("total_messages"),
                func.avg(messages.c.latency_seconds).label("avg_latency"),
                func.sum(messages.c.prompt_tokens).label("total_prompt_tokens"),
                func.sum(messages.c.completion_tokens).label("total_completion_tokens"),
                func.sum(
                    case((messages.c.cached.is_(True), 1), else_=0)
                ).label("cached_messages"),
            )
            .join(conversations, messages.c.conversation_id == conversations.c.id)
            .where(
                conversations.c.user_id == user_id,
                messages.c.role == "assistant",
            )
        )
        stats = conn.execute(stats_stmt).mappings().first()

    total_answers = (stats["total_messages"] if stats else 0) or 0
    avg_latency = round(stats["avg_latency"], 2) if stats and stats["avg_latency"] else 0.0
    total_prompt = int(stats["total_prompt_tokens"]) if stats and stats["total_prompt_tokens"] is not None else 0
    total_completion = int(stats["total_completion_tokens"]) if stats and stats["total_completion_tokens"] is not None else 0
    total_tokens = total_prompt + total_completion
    cached_answers = int(stats["cached_messages"]) if stats and stats["cached_messages"] is not None else 0
    cache_hit_rate = round((cached_answers / total_answers) * 100, 1) if total_answers > 0 else 0.0
    llm_calls_saved = cached_answers

    return {
        "total_conversations": conv_count,
        "total_answers": total_answers,
        "avg_latency_seconds": avg_latency,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_tokens,
        "cache_hit_rate": cache_hit_rate,
        "llm_calls_saved": llm_calls_saved,
        "top_questions": get_top_questions(user_id, limit=10),
        "most_cited_documents": get_most_cited_documents(user_id, limit=10),
        "usage_over_time": get_usage_over_time(user_id, days=14),
        "provider_split": get_provider_split(user_id),
    }
