"""
src/followup_rewriter.py — Fast Follow-Up Query Rewriter (300ms Hard Timeout)
───────────────────────────────────────────────────────────────────────────────
Rewrites a follow-up question into a standalone search query using up to the
last 3 turns from session_store. Skips rewriting on the first turn in a new
session, and falls back to the original question on timeout or error.
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Dict, List

from src.config import GROQ_MODEL_FAST
from src.logger import log_event


REWRITE_TIMEOUT_MS = 300


def _call_rewrite_model(prompt: str, provider: Any) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's follow-up question into a concise, standalone search query "
                "using the prior conversation turns. Output ONLY the rewritten query, nothing else."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    kwargs: Dict[str, Any] = {"stream": False}
    if getattr(provider, "name", None) == "groq" and GROQ_MODEL_FAST:
        kwargs["model"] = GROQ_MODEL_FAST
        kwargs["reasoning_effort"] = "low"
    try:
        res = provider.chat(messages, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        try:
            res = provider.chat(messages, **kwargs)
        except TypeError:
            kwargs.pop("model", None)
            res = provider.chat(messages, **kwargs)
    text = res[0] if isinstance(res, tuple) else str(res)
    return text.strip().strip('"').strip("'")


def rewrite_followup(
    question: str,
    turns: List[Dict[str, str]],
    provider: Any = None,
    timeout_ms: int = REWRITE_TIMEOUT_MS,
) -> Dict[str, Any]:
    """
    Rewrite `question` into a standalone query when `turns` is non-empty.

    First question in a new session (`not turns`) skips the rewriter entirely.
    Hard timeout defaults to 300ms; on timeout or failure, returns the original
    question with `rewrite=False`.
    """
    if not turns:
        return {
            "search_query": question,
            "rewrite": False,
            "latency_ms": 0.0,
            "timed_out": False,
        }

    if provider is None:
        return {
            "search_query": question,
            "rewrite": False,
            "latency_ms": 0.0,
            "timed_out": False,
        }

    history_lines = []
    for idx, t in enumerate(turns[-3:], 1):
        q_prev = t.get("rewritten_question") or t.get("question", "")
        a_prev = (t.get("answer_summary") or "")[:180]
        history_lines.append(f"Turn {idx} Q: {q_prev}\nTurn {idx} A: {a_prev}")
    prompt = "\n".join(history_lines) + f"\n\nFollow-up question: {question}\nStandalone query:"

    t0 = time.perf_counter()
    timed_out = False
    rewritten = ""
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_call_rewrite_model, prompt, provider)
    try:
        rewritten = future.result(timeout=timeout_ms / 1000.0)
    except concurrent.futures.TimeoutError:
        timed_out = True
    except Exception:
        rewritten = ""
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if timed_out or not rewritten:
        log_event(
            "REWRITE",
            "followup_rewrite",
            latency_ms=latency_ms,
            rewrite=False,
            timed_out=timed_out,
        )
        return {
            "search_query": question,
            "rewrite": False,
            "latency_ms": latency_ms,
            "timed_out": timed_out,
        }

    did_rewrite = rewritten.strip().lower() != question.strip().lower()
    log_event(
        "REWRITE",
        "followup_rewrite",
        latency_ms=latency_ms,
        rewrite=did_rewrite,
        timed_out=False,
    )
    return {
        "search_query": rewritten,
        "rewrite": did_rewrite,
        "latency_ms": latency_ms,
        "timed_out": False,
    }
