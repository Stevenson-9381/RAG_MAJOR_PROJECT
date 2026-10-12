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
    conversation_id: Optional[str] = None,
    llm_mode: Optional[str] = "auto",
    emit: Callable[[Dict[str, Any]], None] = lambda x: None,
    provider: Optional[Any] = None,
) -> AgentState:
    """
    Run the LangGraph agent for a user question.

    Configures recursion_limit=12 and thread_id=f"{user_id}:{conversation_id}".
    Detects graph interrupts (e.g. human-in-the-loop approvals) and emits
    'approval_required' events to the stream.
    """
    thread_id = f"{user_id}:{conversation_id}" if conversation_id else f"{user_id}:default"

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
        "warnings": [],
    }

    config = {
        "recursion_limit": 12,
        "configurable": {
            "thread_id": thread_id,
            "emit": emit,
            "provider": provider,
        },
    }

    try:
        final_state: AgentState = agent_graph.invoke(initial_state, config=config)

        # Step 6: Check if graph paused on interrupt
        graph_state = agent_graph.get_state(config)
        if graph_state and graph_state.tasks:
            for task in graph_state.tasks:
                if task.interrupts:
                    pending_val = task.interrupts[0].value
                    if isinstance(pending_val, dict):
                        emit({
                            "type": "approval_required",
                            "thread_id": thread_id,
                            "action": pending_val.get("action"),
                            "filename": pending_val.get("filename"),
                            "message": pending_val.get("message"),
                        })
                    final_state["paused"] = True
                    break

        return final_state
    except Exception as e:
        logger.warning(f"Error during agent graph execution: {e}")
        emit({"type": "step", "node": "agent", "status": "error", "detail": str(e)})
        raise

