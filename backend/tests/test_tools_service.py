"""
tests/test_tools_service.py — Tests for Reusable Tools Layer
─────────────────────────────────────────────────────────────
Verifies:
- search returns hits
- relevance gate blocks unrelated queries
- list_docs shows both documents
- get_document returns text and handles truncation
- unknown filename raises DocumentNotFound
- filename '../x' and bad filenames are rejected by validator
- multi-tenant isolation: user B cannot see user A's documents
- summarize_doc works with mocked LLM provider
"""

import os
import shutil
import tempfile
import uuid
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from src.ingest import run_ingestion
from src.retriever import invalidate_user_cache
from src.tools.schemas import (
    DocInfo,
    GetDocumentInput,
    GetDocumentOutput,
    ListDocsOutput,
    SearchHit,
    SearchInput,
    SearchOutput,
    SummarizeInput,
    SummarizeOutput,
)
from src.tools.service import (
    DocumentNotFound,
    EmptyLibrary,
    get_document,
    list_docs,
    search_docs,
    summarize_doc,
)


@pytest.fixture(scope="module")
def seeded_users():
    """Create temporary users A and B with test documents."""
    user_a = f"test_tools_user_a_{uuid.uuid4().hex[:8]}"
    user_b = f"test_tools_user_b_{uuid.uuid4().hex[:8]}"

    # Prepare temporary files
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f1:
        f1.write(
            "Artificial intelligence and deep machine learning algorithms are revolutionizing "
            "clinical healthcare diagnostics, robotic surgery, and patient outcome predictions."
        )
        f1_path = f1.name

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f2:
        f2.write(
            "Quantum computing architectures leverage superposition and entanglement of superconducting "
            "qubits to solve intractable computational cryptography problems."
        )
        f2_path = f2.name

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f3:
        f3.write(
            "Marine biology investigations reveal bioluminescent deep sea organisms thriving near "
            "hydrothermal vents in the Mariana Trench."
        )
        f3_path = f3.name

    try:
        # Ingest two documents for User A
        run_ingestion(f1_path, user_id=user_a, original_filename="doc_alpha.txt")
        run_ingestion(f2_path, user_id=user_a, original_filename="doc_beta.txt")

        # Ingest one document for User B
        run_ingestion(f3_path, user_id=user_b, original_filename="doc_gamma.txt")

        yield {"user_a": user_a, "user_b": user_b}

    finally:
        # Cleanup temp source files
        for p in (f1_path, f2_path, f3_path):
            if os.path.exists(p):
                os.unlink(p)

        # Cleanup user vectorstores
        for u in (user_a, user_b):
            invalidate_user_cache(u)
            user_dir = os.path.join("vectorstore", u)
            if os.path.exists(user_dir):
                shutil.rmtree(user_dir, ignore_errors=True)


def test_filename_validator_rejects_invalid_names():
    """Validator must reject '/', '\\', '..', and empty strings across models."""
    invalid_filenames = [
        "../x",
        "../../secret.txt",
        "sub/file.txt",
        "sub\\file.txt",
        "/etc/passwd",
        "C:\\Windows\\system32",
        "",
        "   ",
    ]

    for bad in invalid_filenames:
        with pytest.raises(ValidationError):
            GetDocumentInput(filename=bad)

        with pytest.raises(ValidationError):
            SummarizeInput(filename=bad)

        with pytest.raises(ValidationError):
            SearchHit(filename=bad, page=0, score=0.9, text="sample", chunk_index=1)

        with pytest.raises(ValidationError):
            DocInfo(filename=bad, pages=1, chunks=1, size_kb=1.0, uploaded_at="2026-01-01")


def test_search_docs_returns_hits(seeded_users):
    """search_docs must return hits for relevant queries."""
    user_a = seeded_users["user_a"]
    inp = SearchInput(query="healthcare artificial intelligence diagnostics", top_k=2)
    output = search_docs(user_a, inp)

    assert isinstance(output, SearchOutput)
    assert output.blocked_by_gate is False
    assert len(output.hits) > 0
    top_hit = output.hits[0]
    assert top_hit.filename == "doc_alpha.txt"
    assert "healthcare" in top_hit.text.lower()
    assert isinstance(top_hit.score, float)
    assert isinstance(top_hit.page, int)
    assert isinstance(top_hit.chunk_index, int)


def test_search_docs_relevance_gate_blocks_unrelated_query(seeded_users, monkeypatch):
    """Relevance gate blocks query when top candidate score < RERANK_MIN_SCORE."""
    user_a = seeded_users["user_a"]

    # Set threshold higher than reranker output to simulate gate blockage
    monkeypatch.setattr("src.tools.service.RERANK_MIN_SCORE", 5.0)

    inp = SearchInput(query="baking chocolate chip cookies in Paris", top_k=4)
    output = search_docs(user_a, inp)

    assert isinstance(output, SearchOutput)
    assert output.blocked_by_gate is True
    assert output.hits == []


def test_list_docs_shows_both(seeded_users):
    """list_docs must show both registered documents for User A."""
    user_a = seeded_users["user_a"]
    output = list_docs(user_a)

    assert isinstance(output, ListDocsOutput)
    assert output.total == 2
    filenames = {d.filename for d in output.documents}
    assert filenames == {"doc_alpha.txt", "doc_beta.txt"}

    for doc in output.documents:
        assert doc.pages >= 1
        assert doc.chunks >= 1
        assert doc.size_kb >= 0.0
        assert doc.uploaded_at


def test_get_document_returns_text_and_handles_truncation(seeded_users):
    """get_document returns joined chunk text and respects max_chars."""
    user_a = seeded_users["user_a"]

    # 1. Full text retrieval
    inp = GetDocumentInput(filename="doc_alpha.txt", max_chars=6000)
    output = get_document(user_a, inp)

    assert isinstance(output, GetDocumentOutput)
    assert output.filename == "doc_alpha.txt"
    assert "healthcare" in output.text
    assert output.truncated is False

    # 2. Truncated retrieval
    inp_short = GetDocumentInput(filename="doc_alpha.txt", max_chars=20)
    output_short = get_document(user_a, inp_short)
    assert len(output_short.text) <= 20
    assert output_short.truncated is True

    # 3. Specific page retrieval
    inp_page = GetDocumentInput(filename="doc_alpha.txt", page=0)
    output_page = get_document(user_a, inp_page)
    assert output_page.page == 0
    assert "healthcare" in output_page.text


def test_get_document_unknown_filename_raises_document_not_found(seeded_users):
    """Requesting an unknown document raises DocumentNotFound."""
    user_a = seeded_users["user_a"]
    inp = GetDocumentInput(filename="nonexistent_doc.txt")

    with pytest.raises(DocumentNotFound):
        get_document(user_a, inp)


def test_user_b_cannot_see_user_a_documents(seeded_users):
    """Multi-tenant isolation: User B cannot list, retrieve, or search User A's docs."""
    user_a = seeded_users["user_a"]
    user_b = seeded_users["user_b"]

    # 1. list_docs isolation
    b_docs = list_docs(user_b)
    b_filenames = {d.filename for d in b_docs.documents}
    assert "doc_alpha.txt" not in b_filenames
    assert "doc_beta.txt" not in b_filenames
    assert "doc_gamma.txt" in b_filenames

    # 2. get_document isolation
    with pytest.raises(DocumentNotFound):
        get_document(user_b, GetDocumentInput(filename="doc_alpha.txt"))

    # 3. search_docs isolation
    b_search = search_docs(user_b, SearchInput(query="healthcare diagnostics", top_k=5))
    hit_files = {h.filename for h in b_search.hits}
    assert "doc_alpha.txt" not in hit_files
    assert "doc_beta.txt" not in hit_files


def test_summarize_doc_with_mocked_llm(seeded_users):
    """summarize_doc performs hierarchical summarization and uses mocked LLM."""
    user_a = seeded_users["user_a"]

    mock_provider = MagicMock()
    mock_provider.name = "mock_groq_provider"
    mock_provider.chat.side_effect = [
        "Partial summary: AI algorithms improve healthcare diagnostics.",
        "Final summary: Machine learning and AI enhance medical treatment predictions.",
    ]

    with patch("src.tools.service.get_provider", return_value=mock_provider):
        inp = SummarizeInput(filename="doc_alpha.txt")
        result = summarize_doc(user_a, inp)

        assert isinstance(result, SummarizeOutput)
        assert result.filename == "doc_alpha.txt"
        assert result.summary == "Final summary: Machine learning and AI enhance medical treatment predictions."
        assert result.chunks_used >= 1
        assert mock_provider.chat.call_count >= 1
