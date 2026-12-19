"""
tests/test_hitl.py — Tests for Human-In-The-Loop Document Deletion & Checkpointer
─────────────────────────────────────────────────────────────────────────────────
Verifies:
(a) delete request -> graph pauses (no deletion yet, approval_required emitted)
(b) resume approved -> document removed from library AND from retrieval
(c) resume rejected -> document still present in library AND retrieval
(d) another user's /agent/approve returns 404
(e) unknown filename -> no interrupt, lists valid library files
"""

import os
import sys
import json
import time
import shutil
import tempfile
import pytest
from pydantic import BaseModel
from unittest.mock import patch
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.llm_provider import LLMProvider
from src.agent.runner import run_agent
from src.ingest import run_ingestion, get_user_index_path, get_embedding_model
from src.document_store import get_all_documents
from src.conversation_store import create_conversation
from langchain_community.vectorstores import FAISS
from api import app, get_current_user


class MockRouterDeleteProvider(LLMProvider):
    """Mock LLM Provider that forces router to choose delete_document."""

    def __init__(self, filename: str):
        self.target_filename = filename

    @property
    def name(self) -> str:
        return "mock_delete_router"

    def chat(self, messages: list[dict], stream: bool = True, yield_reasoning: bool = False):
        resp = "Mock chat response"
        return [resp] if stream else resp

    def _call_structured_raw(self, messages: list[dict], schema: type[BaseModel]) -> str:
        if schema.__name__ == "RouterDecision":
            return json.dumps({
                "action": "delete_document",
                "filename": self.target_filename,
                "reason": f"User explicitly asked to delete {self.target_filename}",
            })
        return "{}"


@pytest.fixture(autouse=True)
def ensure_memory_checkpointer(monkeypatch):
    """Ensure AGENT_CHECKPOINTER is 'memory' for tests."""
    monkeypatch.setenv("AGENT_CHECKPOINTER", "memory")
    import src.config as cfg
    monkeypatch.setattr(cfg, "AGENT_CHECKPOINTER", "memory")


def create_test_file(filename: str, content: str = "Test document content for retrieval and deletion.") -> str:
    tmp = tempfile.NamedTemporaryFile("w", suffix=os.path.splitext(filename)[1], delete=False, encoding="utf-8")
    tmp.write(content)
    tmp.close()
    return tmp.name


def test_delete_request_pauses_graph_and_resume_approved():
    """
    (a) delete request -> graph pauses (no deletion yet)
    (b) resume approved -> document removed from library AND retrieval
    """
    user_id = f"test_user_hitl_{int(time.time() * 1000)}"
    conv_id = create_conversation(user_id)
    filename = "doc_to_delete.txt"
    tmp_path = create_test_file(filename, "Important information inside doc_to_delete.")

    try:
        # Ingest document
        ingest_res = run_ingestion(tmp_path, user_id=user_id, original_filename=filename)
        assert ingest_res["status"] == "success"

        # Verify initial presence in docstore and FAISS
        docs_before = get_all_documents(user_id)
        assert any(d["filename"] == filename for d in docs_before)

        idx_path = get_user_index_path(user_id)
        vs = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
        sources_before = [d.metadata.get("source") for d in vs.docstore._dict.values()]
        assert filename in sources_before

        # Step 1: Run agent with delete request
        provider = MockRouterDeleteProvider(filename=filename)
        events = []
        final_state = run_agent(
            user_id=user_id,
            conversation_id=conv_id,
            question=f"Please delete {filename}",
            history=[],
            emit=events.append,
            provider=provider,
        )

        # Graph must pause
        assert final_state.get("paused") is True
        approval_events = [e for e in events if e.get("type") == "approval_required"]
        assert len(approval_events) == 1
        assert approval_events[0]["action"] == "delete_document"
        assert approval_events[0]["filename"] == filename
        assert f"Delete {filename}? This cannot be undone." in approval_events[0]["message"]

        # CRITICAL CHECK: Before resume, document must STILL exist in library and FAISS!
        docs_paused = get_all_documents(user_id)
        assert any(d["filename"] == filename for d in docs_paused)
        vs_paused = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
        sources_paused = [d.metadata.get("source") for d in vs_paused.docstore._dict.values()]
        assert filename in sources_paused

        # Step 2: Resume via /agent/approve endpoint with approved=True
        app.dependency_overrides[get_current_user] = lambda: {"user_id": user_id, "username": "testuser"}
        client = TestClient(app)

        with patch("api.get_provider", return_value=provider):
            resp = client.post("/agent/approve", json={"conversation_id": conv_id, "approved": True})
        assert resp.status_code == 200
        stream_text = resp.text
        assert f"Deleted {filename}." in stream_text

        # Verify document is removed from docstore
        docs_after = get_all_documents(user_id)
        assert not any(d["filename"] == filename for d in docs_after)

        # Verify document is removed from FAISS retrieval
        if os.path.exists(idx_path):
            vs_after = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
            sources_after = [d.metadata.get("source") for d in vs_after.docstore._dict.values()]
            assert filename not in sources_after

    finally:
        app.dependency_overrides.clear()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        shutil.rmtree(f"vectorstore/{user_id}", ignore_errors=True)


def test_delete_request_resume_rejected_preserves_document():
    """(c) resume rejected -> document still present in library AND retrieval."""
    user_id = f"test_user_hitl_reject_{int(time.time() * 1000)}"
    conv_id = create_conversation(user_id)
    filename = "preserve_me.txt"
    tmp_path = create_test_file(filename, "Content that must NOT be deleted.")

    try:
        run_ingestion(tmp_path, user_id=user_id, original_filename=filename)

        provider = MockRouterDeleteProvider(filename=filename)
        events = []
        final_state = run_agent(
            user_id=user_id,
            conversation_id=conv_id,
            question=f"delete {filename}",
            history=[],
            emit=events.append,
            provider=provider,
        )
        assert final_state.get("paused") is True

        # Resume with approved=False
        app.dependency_overrides[get_current_user] = lambda: {"user_id": user_id, "username": "testuser"}
        client = TestClient(app)

        with patch("api.get_provider", return_value=provider):
            resp = client.post("/agent/approve", json={"conversation_id": conv_id, "approved": False})
        assert resp.status_code == 200
        assert "Okay, nothing was deleted." in resp.text

        # Document MUST still be present in library and FAISS
        docs = get_all_documents(user_id)
        assert any(d["filename"] == filename for d in docs)

        idx_path = get_user_index_path(user_id)
        vs = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
        sources = [d.metadata.get("source") for d in vs.docstore._dict.values()]
        assert filename in sources

    finally:
        app.dependency_overrides.clear()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        shutil.rmtree(f"vectorstore/{user_id}", ignore_errors=True)


def test_another_user_agent_approve_returns_404():
    """(d) another user's /agent/approve returns 404 (thread_id isolation)."""
    user_a = f"user_a_{int(time.time() * 1000)}"
    user_b = f"user_b_{int(time.time() * 1000)}"
    conv_id = create_conversation(user_a)
    filename = "user_a_file.txt"
    tmp_path = create_test_file(filename, "User A private content.")

    try:
        run_ingestion(tmp_path, user_id=user_a, original_filename=filename)

        # User A triggers delete request
        provider = MockRouterDeleteProvider(filename=filename)
        events = []
        final_state = run_agent(
            user_id=user_a,
            conversation_id=conv_id,
            question=f"delete {filename}",
            history=[],
            emit=events.append,
            provider=provider,
        )
        assert final_state.get("paused") is True

        # User B attempts to approve User A's pending action
        app.dependency_overrides[get_current_user] = lambda: {"user_id": user_b, "username": "user_b"}
        client = TestClient(app)

        resp = client.post("/agent/approve", json={"conversation_id": conv_id, "approved": True})
        assert resp.status_code == 404
        assert "No pending approval found" in resp.json()["detail"]

    finally:
        app.dependency_overrides.clear()
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        shutil.rmtree(f"vectorstore/{user_a}", ignore_errors=True)
        shutil.rmtree(f"vectorstore/{user_b}", ignore_errors=True)


def test_unknown_filename_no_interrupt():
    """(e) unknown filename -> no interrupt, returns message with available library files."""
    user_id = f"user_unknown_{int(time.time() * 1000)}"
    conv_id = create_conversation(user_id)
    existing_file = "valid_doc.txt"
    unknown_file = "nonexistent_doc.txt"
    tmp_path = create_test_file(existing_file, "Valid document.")

    try:
        run_ingestion(tmp_path, user_id=user_id, original_filename=existing_file)

        provider = MockRouterDeleteProvider(filename=unknown_file)
        events = []
        final_state = run_agent(
            user_id=user_id,
            conversation_id=conv_id,
            question=f"delete {unknown_file}",
            history=[],
            emit=events.append,
            provider=provider,
        )

        # Graph should NOT pause
        assert final_state.get("paused") is not True
        approval_events = [e for e in events if e.get("type") == "approval_required"]
        assert len(approval_events) == 0

        # Answer should mention unknown file and list existing file
        assert unknown_file in final_state["answer"]
        assert existing_file in final_state["answer"]

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        shutil.rmtree(f"vectorstore/{user_id}", ignore_errors=True)
