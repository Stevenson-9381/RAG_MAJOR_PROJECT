"""
tests/test_relevance_gate.py — Relevance Gate Unit Tests
────────────────────────────────────────────────────────
Verifies that:
  1. Low relevance score below RERANK_MIN_SCORE short-circuits the pipeline
     and returns the refusal response without calling the LLM.
  2. High relevance score passes through to the LLM.
"""

from unittest.mock import MagicMock, patch
import pytest
from starlette.testclient import TestClient
from langchain.schema import Document

from api import app, get_current_user


@pytest.fixture
def auth_client():
    """Test client with authenticated user dependency override."""
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "gate_test_user_id",
        "username": "gate_test_user",
    }
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


def test_relevance_gate_blocks_low_score_without_llm_call(auth_client, monkeypatch):
    """When top-1 score is below RERANK_MIN_SCORE, LLM must not be called."""
    monkeypatch.setattr("api.RELEVANCE_GATE_ENABLED", True)
    monkeypatch.setattr("api.RERANK_MIN_SCORE", 0.45)
    monkeypatch.setattr("api.ANSWER_CACHE_ENABLED", False)

    low_score_doc = Document(
        page_content="Unrelated text about irrelevant topics.",
        metadata={"source": "unrelated.txt", "page": 0, "relevance_score": -2.5},
    )

    with patch("api.retrieve_and_rerank", return_value=[low_score_doc]), \
         patch("api.get_provider") as mock_get_provider:
        mock_provider = MagicMock()
        mock_provider.name = "mock_provider"
        mock_get_provider.return_value = mock_provider

        # Test non-streaming /chat endpoint
        response = auth_client.post("/chat", json={"question": "What is the capital of Brazil?"})
        assert response.status_code == 200
        data = response.json()

        assert data["answer"] == "I don't know — this isn't covered in the uploaded documents."
        assert data["sources"] == []
        assert data["provider"] == "gate"
        assert not mock_provider.chat.called

        # Test streaming /stream endpoint
        stream_resp = auth_client.post("/stream", json={"question": "What is the capital of Brazil?"})
        assert stream_resp.status_code == 200
        body = stream_resp.text

        assert "I don't know — this isn't covered in the uploaded documents." in body
        assert '"provider": "gate"' in body or '"provider":"gate"' in body
        assert not mock_provider.chat.called


def test_relevance_gate_allows_high_score_to_call_llm(auth_client, monkeypatch):
    """When top-1 score is above RERANK_MIN_SCORE, LLM is called."""
    monkeypatch.setattr("api.RELEVANCE_GATE_ENABLED", True)
    monkeypatch.setattr("api.RERANK_MIN_SCORE", 0.45)
    monkeypatch.setattr("api.ANSWER_CACHE_ENABLED", False)

    high_score_doc = Document(
        page_content="CloudCorp provides $1,500 equipment stipend for new hires.",
        metadata={"source": "handbook.docx", "page": 3, "relevance_score": 4.8},
    )

    with patch("api.retrieve_and_rerank", return_value=[high_score_doc]), \
         patch("api.get_provider") as mock_get_provider:
        mock_provider = MagicMock()
        mock_provider.name = "mock_provider"
        mock_provider.chat.return_value = "The equipment stipend is $1,500 [Source: handbook.docx, Page: 4]."
        mock_get_provider.return_value = mock_provider

        response = auth_client.post("/chat", json={"question": "What is the equipment stipend?"})
        assert response.status_code == 200
        data = response.json()

        assert data["answer"] == "The equipment stipend is $1,500 [Source: handbook.docx, Page: 4]."
        assert len(data["sources"]) == 1
        assert data["provider"] == "mock_provider"
        assert mock_provider.chat.called
