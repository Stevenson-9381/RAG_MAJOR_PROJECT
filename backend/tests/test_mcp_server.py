"""
tests/test_mcp_server.py — Comprehensive Unit & Integration Tests for MCP Server
────────────────────────────────────────────────────────────────────────────────
Covers:
(a) server refuses to start with an invalid or expired token
(b) tool functions called directly for a temp user: search, list, get_document
(c) user A's token cannot read user B's document (multi-tenant boundary)
(d) a filename with "../" or path traversal is rejected
(e) audit log line is written and contains no document text
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

import pytest

from mcp.server.mcpserver.exceptions import ToolError
from mcp_server import (
    AUDIT_LOG_PATH,
    get_document,
    list_documents,
    search_documents,
    validate_token,
)
from src.auth import create_access_token
from src.ingest import run_ingestion
from src.retriever import invalidate_user_cache
from src.user_store import register_user


@pytest.fixture(scope="module")
def setup_mcp_users():
    """Register temporary users A and B, ingest test documents, and generate JWTs."""
    user_a_name = f"mcp_user_a_{uuid.uuid4().hex[:6]}"
    user_b_name = f"mcp_user_b_{uuid.uuid4().hex[:6]}"

    user_a_rec = register_user(user_a_name, "password1234")
    user_b_rec = register_user(user_b_name, "password1234")

    user_a_id = user_a_rec["user_id"]
    user_b_id = user_b_rec["user_id"]

    token_a = create_access_token({"sub": user_a_id, "username": user_a_name})
    token_b = create_access_token({"sub": user_b_id, "username": user_b_name})

    secret_content = "TOP_SECRET_USER_B_DATA: Quantum neural pathways in distributed microkernels."

    # Create temporary doc files
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fa:
        fa.write("DocMind is a high performance production RAG platform with isolated vector indexes.")
        doc_a_path = fa.name

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fb:
        fb.write(secret_content)
        doc_b_path = fb.name

    try:
        run_ingestion(doc_a_path, user_id=user_a_id, original_filename="docmind_overview.txt")
        run_ingestion(doc_b_path, user_id=user_b_id, original_filename="classified_doc_b.txt")

        yield {
            "user_a_id": user_a_id,
            "user_b_id": user_b_id,
            "token_a": token_a,
            "token_b": token_b,
            "secret_content": secret_content,
        }
    finally:
        for p in (doc_a_path, doc_b_path):
            if os.path.exists(p):
                os.unlink(p)
        for uid in (user_a_id, user_b_id):
            invalidate_user_cache(uid)
            udir = os.path.join("vectorstore", uid)
            if os.path.exists(udir):
                shutil.rmtree(udir, ignore_errors=True)


# (a) server refuses to start with an invalid token
def test_server_refuses_to_start_with_invalid_token():
    """Server validation raises ValueError and subprocess exits with non-zero code on invalid token."""
    # 1. Direct validation failure
    with pytest.raises(ValueError, match="invalid or expired"):
        validate_token("invalid.jwt.token.string")

    with pytest.raises(ValueError, match="missing or empty"):
        validate_token("")

    # 2. Subprocess startup failure
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    server_script = os.path.join(backend_dir, "mcp_server.py")

    env = os.environ.copy()
    env["DOCMIND_API_TOKEN"] = "completely_bogus_token"

    proc = subprocess.run(
        [sys.executable, server_script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert proc.returncode != 0
    assert "MCP Server startup refused" in proc.stderr


# (b) call the tool functions directly for a temp user: search, list, get_document
def test_call_tool_functions_directly_for_temp_user(setup_mcp_users, monkeypatch):
    """Direct invocation of search_documents, list_documents, and get_document returns valid dicts."""
    token_a = setup_mcp_users["token_a"]
    monkeypatch.setenv("DOCMIND_API_TOKEN", token_a)

    # 1. list_documents
    list_res = list_documents()
    assert isinstance(list_res, dict)
    assert "documents" in list_res
    assert list_res["total"] >= 1
    filenames = [d["filename"] for d in list_res["documents"]]
    assert "docmind_overview.txt" in filenames

    # 2. search_documents
    search_res = search_documents(query="DocMind isolated vector indexes", top_k=2)
    assert isinstance(search_res, dict)
    assert "hits" in search_res
    assert isinstance(search_res["hits"], list)

    # 3. get_document
    get_res = get_document(filename="docmind_overview.txt")
    assert isinstance(get_res, dict)
    assert get_res["filename"] == "docmind_overview.txt"
    assert "DocMind is a high performance production RAG platform" in get_res["text"]


# (c) user A's token cannot read user B's document
def test_user_a_token_cannot_read_user_b_document(setup_mcp_users, monkeypatch):
    """User A cannot access User B's documents via get_document."""
    token_a = setup_mcp_users["token_a"]
    monkeypatch.setenv("DOCMIND_API_TOKEN", token_a)

    with pytest.raises(ToolError, match="Document not found: classified_doc_b.txt"):
        get_document(filename="classified_doc_b.txt")


# (d) a filename with "../" is rejected
def test_filename_traversal_rejected(setup_mcp_users, monkeypatch):
    """Path traversal in filename is caught by validation and raises ToolError."""
    token_a = setup_mcp_users["token_a"]
    monkeypatch.setenv("DOCMIND_API_TOKEN", token_a)

    with pytest.raises(ToolError, match="Validation error"):
        get_document(filename="../secret_file.txt")

    with pytest.raises(ToolError, match="Validation error"):
        get_document(filename="subdir/secret_file.txt")


# (e) audit log line is written and contains no document text
def test_audit_log_written_and_contains_no_document_text(setup_mcp_users, monkeypatch):
    """Verify audit log entries are appended and do not contain document text."""
    token_a = setup_mcp_users["token_a"]
    monkeypatch.setenv("DOCMIND_API_TOKEN", token_a)

    # Perform a search and a get_document call
    get_document(filename="docmind_overview.txt")

    assert os.path.exists(AUDIT_LOG_PATH), f"Audit log file not found at {AUDIT_LOG_PATH}"

    with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) > 0, "Audit log has no entries"

    last_entry = json.loads(lines[-1])
    required_keys = {
        "timestamp",
        "hashed_user_id",
        "tool_name",
        "arguments",
        "result_count",
        "latency_ms",
        "status",
    }
    assert required_keys.issubset(last_entry.keys())
    assert last_entry["tool_name"] == "get_document"

    # Confirm sensitive document text does not leak into any audit log entry
    secret_text = setup_mcp_users["secret_content"]
    overview_text = "DocMind is a high performance production RAG platform"

    for line in lines:
        entry = json.loads(line)
        line_str = json.dumps(entry)
        assert secret_text not in line_str
        assert overview_text not in line_str
