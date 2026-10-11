"""
src/agent/runner.py — Agent Execution Interface
────────────────────────────────────────────────
Invokes the compiled agent graph with state management and error handling.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from src.agent.graph import agent_graph
from src.agent.state import AgentState
from src.logger import get_logger

logger = get_logger("AGENT_RUNNER")


def run_agent(
    user_id: str,
    question: str,
    history: List[Dict[str, Any]],
    llm_mode: Optional[str] = "auto",
    emit: Callable[[Dict[str, Any]], None] = lambda x: None,
    provider: Optional[Any] = None,
) -> AgentState:
    """
    Run the LangGraph agent for a user question.

    Configures recursion_limit=12 and passes emit callback through config.
    On exception, emits an error event and raises so the caller can fall
    back to the legacy pipeline.
    """
    initial_state: AgentState = {
        "user_id": user_id,
        "question": question,
        "history": list(history) if history else [],
        "llm_mode": llm_mode,
        "action": "search_docs",
        "action_args": {},
        "rewritten_queries": [],
        "hits": [],
        "sources": [],
        "answer": "",
        "rewrites_used": 0,
        "relevant": False,
        "verification": {},
        "error": None,
    }

    config = {
        "recursion_limit": 12,
        "configurable": {
            "emit": emit,
            "provider": provider,
        },
    }

    try:
        final_state: AgentState = agent_graph.invoke(initial_state, config=config)
        return final_state
    except Exception as e:
        logger.warning(f"Error during agent graph execution: {e}")
        emit({"type": "step", "node": "agent", "status": "error", "detail": str(e)})
        raise
