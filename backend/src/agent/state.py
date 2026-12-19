"""
src/agent/state.py — LangGraph Agent State Definition
─────────────────────────────────────────────────────
TypedDict representing the shared graph state across all agent nodes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict):
    user_id: str
    question: str
    history: List[Dict[str, Any]]
    llm_mode: Optional[str]
    action: str
    action_args: Dict[str, Any]
    rewritten_queries: List[str]
    hits: List[Any]
    sources: List[Dict[str, Any]]
    answer: str
    rewrites_used: int
    relevant: bool
    verification: Dict[str, Any]
    error: Optional[str]
    warnings: List[str]
    model_used: Optional[str]
    refusal_reason: Optional[str]
    debug: Optional[Dict[str, Any]]

