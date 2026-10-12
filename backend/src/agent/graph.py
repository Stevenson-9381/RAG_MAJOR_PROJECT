"""
src/agent/graph.py — LangGraph Workflow Definition
──────────────────────────────────────────────────
Compiles the StateGraph controlling the routing, retrieval, grading,
query rewriting, answer streaming, and self-check verification.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agent.checkpointer import get_checkpointer
from src.agent.nodes import (
    answer_node,
    confirm_delete_node,
    direct_reply_node,
    grade_documents_node,
    list_docs_node,
    refuse_node,
    retrieve_node,
    rewrite_query_node,
    router_node,
    self_check_node,
    summarize_node,
)
from src.agent.state import AgentState


def route_action(state: AgentState) -> str:
    """Route from router node to target branch based on chosen action."""
    action = state.get("action", "search_docs")
    if action in ("search_docs", "list_docs", "summarize_doc", "direct_reply", "delete_document"):
        return action
    return "search_docs"


def route_grade(state: AgentState) -> str:
    """Route from grade_documents to answer_node, rewrite_query, or refuse."""
    if state.get("relevant", False):
        return "answer_node"
    if state.get("rewrites_used", 0) < 1:
        return "rewrite_query"
    return "refuse"


def build_agent_graph(checkpointer=None):
    """Build and compile the document agent StateGraph with checkpointer persistence."""
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("router", router_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("answer_node", answer_node)
    builder.add_node("self_check", self_check_node)
    builder.add_node("refuse", refuse_node)
    builder.add_node("list_docs_node", list_docs_node)
    builder.add_node("summarize_node", summarize_node)
    builder.add_node("direct_reply_node", direct_reply_node)
    builder.add_node("confirm_delete", confirm_delete_node)

    # START -> router
    builder.add_edge(START, "router")

    # router -> (conditional on state.action)
    builder.add_conditional_edges(
        "router",
        route_action,
        {
            "search_docs": "retrieve",
            "list_docs": "list_docs_node",
            "summarize_doc": "summarize_node",
            "direct_reply": "direct_reply_node",
            "delete_document": "confirm_delete",
        },
    )

    # retrieve -> grade_documents
    builder.add_edge("retrieve", "grade_documents")

    # grade_documents -> (conditional)
    builder.add_conditional_edges(
        "grade_documents",
        route_grade,
        {
            "answer_node": "answer_node",
            "rewrite_query": "rewrite_query",
            "refuse": "refuse",
        },
    )

    # rewrite_query -> retrieve
    builder.add_edge("rewrite_query", "retrieve")

    # answer_node -> self_check -> END
    builder.add_edge("answer_node", "self_check")
    builder.add_edge("self_check", END)

    # Leaf nodes -> END
    builder.add_edge("refuse", END)
    builder.add_edge("list_docs_node", END)
    builder.add_edge("summarize_node", END)
    builder.add_edge("direct_reply_node", END)
    builder.add_edge("confirm_delete", END)

    cp = checkpointer if checkpointer is not None else get_checkpointer()
    return builder.compile(checkpointer=cp)


# Compile once at import with active checkpointer
agent_graph = build_agent_graph()

