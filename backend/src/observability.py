"""
src/observability.py — Centralized Observability & Tracing via Langfuse
────────────────────────────────────────────────────────────────────────
Provides a clean abstraction for request-level tracing, spans for pipeline
nodes, and generation tracking for LLM calls with latency and token usage.

RULES:
  - This is the ONLY file in the entire repository that imports langfuse.
  - When TRACING_ENABLED is False (or keys are missing), all context managers
    and flush() are strict no-ops with zero network calls and zero overhead.
  - user_id is hashed with SHA-256 (first 12 chars) before sending to Langfuse.
  - Never log or print Langfuse keys.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from src.config import (
    LANGFUSE_HOST,
    LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY,
    TRACING_ENABLED,
)
from src.logger import get_logger

logger = get_logger("OBSERVABILITY")

_client = None

if TRACING_ENABLED:
    try:
        from langfuse import Langfuse
        _client = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
        logger.info(f"Langfuse tracing enabled (host={LANGFUSE_HOST})")
    except Exception as e:
        logger.warning(f"Failed to initialize Langfuse client ({e}); falling back to no-op tracing.")
        _client = None


def _hash_user_id(user_id: Optional[str]) -> Optional[str]:
    """Hash user_id using SHA-256 and return first 12 characters."""
    if not user_id:
        return None
    return hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:12]


# ─── Wrappers ─────────────────────────────────────────────────────────────────

class NoOpObservation:
    """No-op observation wrapper returned when tracing is disabled."""
    def update(
        self,
        output: Any = None,
        usage: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        pass


class ObservationWrapper:
    """Wrapper around Langfuse observation / span / generation."""
    def __init__(self, raw_obs: Any = None):
        self._raw = raw_obs

    def update(
        self,
        output: Any = None,
        usage: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        if self._raw is None:
            return

        usage_details = None
        if usage:
            usage_details = {
                "input": usage.get("prompt_tokens", usage.get("input", 0)),
                "output": usage.get("completion_tokens", usage.get("output", 0)),
                "total": usage.get("total", usage.get("total_tokens", 0)),
            }
            if "prompt_tokens" in usage:
                usage_details["prompt_tokens"] = usage["prompt_tokens"]
            if "completion_tokens" in usage:
                usage_details["completion_tokens"] = usage["completion_tokens"]

        meta = dict(metadata) if metadata else {}
        if usage and usage.get("estimated"):
            meta["estimated_usage"] = True

        try:
            update_kwargs: Dict[str, Any] = {}
            if output is not None:
                update_kwargs["output"] = output
            if usage_details is not None:
                update_kwargs["usage_details"] = usage_details
            if meta:
                update_kwargs["metadata"] = meta
            update_kwargs.update(kwargs)

            self._raw.update(**update_kwargs)
        except Exception as e:
            logger.debug(f"Observation update failed: {e}")


# ─── Context Managers ────────────────────────────────────────────────────────

@contextmanager
def trace_request(
    name: str,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    input: Any = None,
) -> Generator[ObservationWrapper | NoOpObservation, None, None]:
    """
    Context manager for a top-level request trace.
    Propagates hashed user_id and session_id (conversation_id) to all child spans.
    """
    if not (TRACING_ENABLED and _client):
        yield NoOpObservation()
        return

    hashed_user = _hash_user_id(user_id)
    try:
        from langfuse import propagate_attributes

        with propagate_attributes(
            user_id=hashed_user,
            session_id=str(session_id) if session_id else None,
            trace_name=name,
        ):
            with _client.start_as_current_observation(
                name=name,
                as_type="span",
                input=input,
            ) as obs:
                yield ObservationWrapper(obs)
    except Exception as e:
        logger.debug(f"Error in trace_request ({name}): {e}")
        yield NoOpObservation()


@contextmanager
def span(
    name: str,
    input: Any = None,
) -> Generator[ObservationWrapper | NoOpObservation, None, None]:
    """
    Context manager for an execution span (e.g. an agent node or retrieval step).
    """
    if not (TRACING_ENABLED and _client):
        yield NoOpObservation()
        return

    try:
        with _client.start_as_current_observation(
            name=name,
            as_type="span",
            input=input,
        ) as obs:
            yield ObservationWrapper(obs)
    except Exception as e:
        logger.debug(f"Error in span ({name}): {e}")
        yield NoOpObservation()


@contextmanager
def generation(
    name: str,
    model: str,
    input: Any,
) -> Generator[ObservationWrapper | NoOpObservation, None, None]:
    """
    Context manager for an LLM generation call with an .update(output, usage) method.
    """
    if not (TRACING_ENABLED and _client):
        yield NoOpObservation()
        return

    try:
        with _client.start_as_current_observation(
            name=name,
            as_type="generation",
            model=model,
            input=input,
        ) as obs:
            yield ObservationWrapper(obs)
    except Exception as e:
        logger.debug(f"Error in generation ({name}): {e}")
        yield NoOpObservation()


# ─── Flush ───────────────────────────────────────────────────────────────────

def flush() -> None:
    """Flush pending observations to Langfuse. Safe no-op when tracing is disabled."""
    if TRACING_ENABLED and _client:
        try:
            _client.flush()
        except Exception as e:
            logger.debug(f"Error flushing Langfuse client: {e}")
