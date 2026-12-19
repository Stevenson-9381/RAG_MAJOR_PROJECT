"""
tests/test_agent_graph.py — Tests for LangGraph Agent
────────────────────────────────────────────────────
Verifies:
(a) greeting -> direct_reply, no retrieval call
(b) low score twice -> refuse and rewrite_query ran exactly once
(c) good score -> answer, self_check runs
(d) list request -> no LLM answer call
(e) router failure -> falls back to search_docs
(f) exception in graph -> falls back to old pipeline
"""

import json
from unittest.mock import patch
from langchain.schema import Document
from pydantic import BaseModel
from fastapi.testclient import TestClient

from src.llm_provider import LLMProvider
from src.agent.runner import run_agent
from src.agent.prompts import REFUSAL_TEXT
from src.tools.schemas import ListDocsOutput, DocInfo
from api import app, get_current_user


class MockProvider(LLMProvider):
    """Configurable mock LLM provider for agent graph tests."""

    def __init__(self, structured_responses=None, chat_responses=None):
        self.structured_responses = list(structured_responses or [])
        self.chat_responses = list(chat_responses or [])
        self.chat_calls: list[list[dict]] = []
        self.structured_calls: list[tuple[list[dict], type[BaseModel]]] = []

    @property
    def name(self) -> str:
        return "mock_provider"

    def chat(self, messages: list[dict], stream: bool = True, yield_reasoning: bool = False):
        self.chat_calls.append([dict(m) for m in messages])
        if self.chat_responses:
            item = self.chat_responses.pop(0)
            if isinstance(item, Exception):
                raise item
            if stream:
                return [item]
            return item
        default_resp = "Mock generated answer"
        return [default_resp] if stream else default_resp

    def _call_structured_raw(self, messages: list[dict], schema: type[BaseModel]) -> str:
        self.structured_calls.append(([dict(m) for m in messages], schema))
        if self.structured_responses:
            item = self.structured_responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        # Default fallbacks by schema
        if schema.__name__ == "RouterDecision":
            return json.dumps({"action": "search_docs", "filename": None, "reason": "default"})
        elif schema.__name__ == "RelevanceGrade":
            return json.dumps({"relevant": True})
        elif schema.__name__ == "Verification":
            return json.dumps({"grounded": True, "unsupported_claims": []})
        return "{}"


def test_greeting_routes_to_direct_reply_no_retrieval():
    """(a) greeting -> direct_reply, no retrieval call."""
    events = []
    provider = MockProvider(
        structured_responses=[
            json.dumps({"action": "direct_reply", "filename": None, "reason": "User said hello"}),
        ],
        chat_responses=["Hello! How can I assist you with your documents?"],
    )

    with patch("src.agent.nodes.retrieve_and_rerank") as mock_retrieve:
        final_state = run_agent(
            user_id="test_user",
            question="hello there",
            history=[],
            emit=events.append,
            provider=provider,
        )

        assert final_state["action"] == "direct_reply"
        assert "Hello!" in final_state["answer"]
        assert mock_retrieve.call_count == 0

        # Verify step events
        step_nodes = [e["node"] for e in events if e.get("type") == "step" and e.get("status") == "start"]
        assert "router" in step_nodes
        assert "direct_reply_node" in step_nodes
        assert "retrieve" not in step_nodes


def test_low_score_twice_refuses_rewrite_query_once(monkeypatch):
    """(b) low score twice -> refuse and rewrite_query ran exactly once."""
    events = []
    # Pin RERANK_MIN_SCORE to 0.5 so 0.2 is below threshold
    monkeypatch.setattr("src.agent.nodes.RERANK_MIN_SCORE", 0.5)
    low_hit = Document(page_content="irrelevant content", metadata={"source": "doc.pdf", "page": 0, "relevance_score": 0.2})

    provider = MockProvider(
        structured_responses=[
            json.dumps({"action": "search_docs", "filename": None, "reason": "document search"}),
        ]
    )

    with patch("src.agent.nodes.retrieve_and_rerank", return_value=[low_hit]) as mock_retrieve, \
         patch("src.agent.nodes.rewrite_query", return_value=["rewritten question"]) as mock_rewrite:

        final_state = run_agent(
            user_id="test_user",
            question="What is the capital of Brazil?",
            history=[],
            emit=events.append,
            provider=provider,
        )

        assert final_state["answer"] == REFUSAL_TEXT
        assert final_state["rewrites_used"] == 1
        assert mock_rewrite.call_count == 1
        assert mock_retrieve.call_count == 2  # initial + 1 after rewrite

        step_nodes = [e["node"] for e in events if e.get("type") == "step" and e.get("status") == "start"]
        assert step_nodes.count("rewrite_query") == 1
        assert "refuse" in step_nodes


def test_good_score_answers_and_runs_self_check():
    """(c) good score -> answer, self_check runs."""
    events = []
    good_hit = Document(page_content="Paris is the capital of France.", metadata={"source": "france.pdf", "page": 0, "relevance_score": 0.95})

    provider = MockProvider(
        structured_responses=[
            json.dumps({"action": "search_docs", "filename": None, "reason": "search"}),
            json.dumps({"grounded": True, "unsupported_claims": []}),  # self_check
        ],
        chat_responses=["Paris is the capital of France [Source 1]."],
    )

    with patch("src.agent.nodes.retrieve_and_rerank", return_value=[good_hit]):
        final_state = run_agent(
            user_id="test_user",
            question="What is the capital of France?",
            history=[],
            emit=events.append,
            provider=provider,
        )

        assert "Paris" in final_state["answer"]
        assert final_state["verification"]["grounded"] is True
        assert len(final_state["sources"]) == 1

        step_nodes = [e["node"] for e in events if e.get("type") == "step" and e.get("status") == "start"]
        assert "router" in step_nodes
        assert "retrieve" in step_nodes
        assert "grade_documents" in step_nodes
        assert "answer" in step_nodes
        assert "self_check" in step_nodes

        verification_events = [e for e in events if e.get("type") == "verification"]
        assert len(verification_events) == 1
        assert verification_events[0]["grounded"] is True


def test_list_request_no_llm_answer_call():
    """(d) list request -> no LLM answer call."""
    events = []
    provider = MockProvider(
        structured_responses=[
            json.dumps({"action": "list_docs", "filename": None, "reason": "list request"}),
        ]
    )

    mock_docs_out = ListDocsOutput(
        documents=[
            DocInfo(filename="doc1.pdf", pages=5, chunks=10, size_kb=120.0, uploaded_at="2026-10-10"),
            DocInfo(filename="doc2.pdf", pages=2, chunks=4, size_kb=50.0, uploaded_at="2026-10-10"),
        ],
        total=2,
    )

    with patch("src.agent.nodes.list_docs", return_value=mock_docs_out):
        final_state = run_agent(
            user_id="test_user",
            question="What documents do I have?",
            history=[],
            emit=events.append,
            provider=provider,
        )

        # Provider chat must NOT be called for answer generation
        assert len(provider.chat_calls) == 0
        assert "doc1.pdf" in final_state["answer"]
        assert "doc2.pdf" in final_state["answer"]

        step_nodes = [e["node"] for e in events if e.get("type") == "step" and e.get("status") == "start"]
        assert "list_docs_node" in step_nodes


def test_router_failure_falls_back_to_search_docs():
    """(e) router failure -> falls back to search_docs."""
    events = []
    good_hit = Document(page_content="Doc content", metadata={"source": "sample.pdf", "page": 0, "relevance_score": 0.88})

    provider = MockProvider(
        structured_responses=[
            RuntimeError("Router LLM failed to produce valid JSON"),
            json.dumps({"grounded": True, "unsupported_claims": []}),  # self_check
        ],
        chat_responses=["Fallback answer based on search."],
    )

    with patch("src.agent.nodes.retrieve_and_rerank", return_value=[good_hit]):
        final_state = run_agent(
            user_id="test_user",
            question="Any query where router fails",
            history=[],
            emit=events.append,
            provider=provider,
        )

        # Router defaults to search_docs
        assert final_state["action"] == "search_docs"
        assert "Fallback answer" in final_state["answer"]


def test_exception_in_graph_falls_back_to_old_pipeline():
    """(f) exception in graph -> falls back to old pipeline in api.py."""
    fake_user = {"user_id": "test_user_agent", "username": "testuser"}
    app.dependency_overrides[get_current_user] = lambda: fake_user

    good_hit = Document(page_content="Legacy context", metadata={"source": "legacy.pdf", "page": 0, "relevance_score": 0.9})
    mock_prov = MockProvider(chat_responses=["Legacy pipeline response [Source: legacy.pdf, Page: 1]."])

    client = TestClient(app)

    try:
        with patch("api.get_provider", return_value=mock_prov), \
             patch("api.retrieve_and_rerank", return_value=[good_hit]), \
             patch("api.run_agent", side_effect=RuntimeError("Graph crashed")):

            # Non-streaming /chat endpoint with use_agent=True
            resp = client.post(
                "/chat",
                json={"question": "Test question", "use_agent": True},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["answer"] == "Legacy pipeline response [Source: legacy.pdf, Page: 1]."

            # Streaming /stream endpoint with use_agent=True
            stream_resp = client.post(
                "/stream",
                json={"question": "Test stream question", "use_agent": True},
            )
            assert stream_resp.status_code == 200
            stream_text = stream_resp.text
            assert "agent_fallback" in stream_text
            assert "[DONE]" in stream_text
    finally:
        app.dependency_overrides.clear()

    app.dependency_overrides.clear()
