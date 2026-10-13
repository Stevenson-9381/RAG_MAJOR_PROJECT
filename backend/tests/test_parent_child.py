"""
tests/test_parent_child.py — Unit Tests for Parent-Child Chunking & Retrieval
─────────────────────────────────────────────────────────────────────────────
Verifies the 5 requirements specified in Step 5:
1. No child is longer than CHILD_CHUNK_SIZE + overlap tolerance.
2. Two children of one parent produce ONE context entry.
3. Tabular files are untouched (parent_id = None, not split).
4. Deleting a document removes parents and children.
5. Context never exceeds MAX_CONTEXT_CHARS.
"""

import pytest
from langchain.schema import Document

from src.config import (
    CHILD_CHUNK_SIZE,
    CHILD_OVERLAP,
    PARENT_CHUNK_SIZE,
    PARENT_OVERLAP,
    MAX_CONTEXT_CHARS,
)
from src.ingest import chunk_documents
from src.retriever import map_children_to_parents
from src.vectorstores.pg import PgVectorStore
from src.vectorstores.base import Chunk
from src.db.engine import get_connection, transaction
from sqlalchemy import text


# ─── 1. Child Size Test ───────────────────────────────────────────────────────

def test_no_child_longer_than_child_chunk_size_plus_overlap_tolerance():
    """Verify that no child is longer than CHILD_CHUNK_SIZE + overlap tolerance."""
    long_narrative = (
        "Antigravity document retrieval architecture requires fine-grained chunks for high precision dense search. "
        "Each section explores multiple facets of engineering, distributed systems, vector indexing, and memory. "
        "When processing extensive technical documentation, paragraphs expand across thousands of characters. "
    ) * 20  # ~4000 characters

    doc = Document(
        page_content=long_narrative,
        metadata={"source": "tech_spec.pdf", "page": 1},
    )

    chunks = chunk_documents([doc], strategy="parent_child")
    assert len(chunks) > 0

    max_allowed = CHILD_CHUNK_SIZE + CHILD_OVERLAP  # 400 + 50 = 450
    for c in chunks:
        assert len(c.page_content) <= max_allowed, (
            f"Child chunk length {len(c.page_content)} exceeded tolerance {max_allowed}"
        )
        assert c.metadata.get("parent_content") is not None
        assert c.metadata.get("parent_index") is not None


# ─── 2. Deduplication Test ───────────────────────────────────────────────────

def test_two_children_of_one_parent_produce_one_context_entry(monkeypatch):
    """Verify that two children of the same parent produce ONE context entry with the best child score and preview."""
    fake_user = "user_dedup_test"
    parent_id = 999
    parent_content = "This is the full parent section text describing systemic risk in financial institutions."

    # Mock get_parents_by_ids on PgVectorStore
    monkeypatch.setattr(
        PgVectorStore,
        "get_parents_by_ids",
        lambda self, uid, pids: {
            parent_id: {
                "id": parent_id,
                "filename": "risk_report.pdf",
                "page": 2,
                "parent_index": 1,
                "content": parent_content,
            }
        },
    )

    child_1 = Document(
        page_content="Systemic risk in financial institutions child 1.",
        metadata={"source": "risk_report.pdf", "page": 2, "parent_id": parent_id},
    )
    child_2 = Document(
        page_content="Systemic risk in financial institutions child 2.",
        metadata={"source": "risk_report.pdf", "page": 2, "parent_id": parent_id},
    )

    ranked_children = [
        (child_1, 0.88),  # Best score
        (child_2, 0.65),  # Lower score
    ]

    context_entries = map_children_to_parents(
        ranked_children,
        user_id=fake_user,
        max_context_chars=MAX_CONTEXT_CHARS,
    )

    assert len(context_entries) == 1, f"Expected exactly 1 context entry, got {len(context_entries)}"
    entry = context_entries[0]
    assert entry.page_content == parent_content
    assert entry.metadata["source"] == "risk_report.pdf"
    assert entry.metadata["page"] == 2
    assert entry.metadata["relevance_score"] == 0.88
    assert entry.metadata["preview"] == child_1.page_content


# ─── 3. Tabular Files Untouched Test ──────────────────────────────────────────

def test_tabular_files_are_untouched():
    """Verify that tabular chunks are untouched: parent_id = None, not split, map to themselves."""
    tabular_content = "[CSV Data | Rows 1-50 of 200]\nColumns: id | name | revenue\nRow 1: 1 | Acme | 500000"
    tab_doc = Document(
        page_content=tabular_content,
        metadata={"source": "data.csv", "page": 0, "is_tabular": True},
    )

    # Ingestion check
    chunks = chunk_documents([tab_doc], strategy="parent_child")
    assert len(chunks) == 1
    assert chunks[0].page_content == tabular_content
    assert chunks[0].metadata.get("parent_id") is None
    assert chunks[0].metadata.get("is_tabular") is True

    # Retrieval mapping check: maps to itself
    ranked_tabular = [(chunks[0], 0.92)]
    context_entries = map_children_to_parents(ranked_tabular, user_id="tab_user")
    assert len(context_entries) == 1
    assert context_entries[0].page_content == tabular_content
    assert context_entries[0].metadata["source"] == "data.csv"
    assert context_entries[0].metadata["relevance_score"] == 0.92


# ─── 4. Document Deletion Removes Parents and Children Test ───────────────────

def test_deleting_a_document_removes_parents_and_children():
    """Verify that deleting a document removes both parents and children records."""
    store = PgVectorStore()
    user_id = "test_cleanup_user"
    filename = "doc_to_delete.txt"

    # Ensure table exists in SQLite for testing if not on Postgres
    with transaction(store.engine) as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                embedding BLOB,
                parent_id INTEGER REFERENCES parents(id) ON DELETE CASCADE,
                UNIQUE(user_id, filename, chunk_index)
            )
        """))

    # Insert parent
    parent_map = store.add_parents(
        user_id,
        [
            {
                "filename": filename,
                "page": 0,
                "parent_index": 1,
                "content": "Parent content to be deleted.",
            }
        ],
    )
    assert (filename, 1) in parent_map
    pid = parent_map[(filename, 1)]

    # Insert child chunk with parent_id
    child_chunk = Chunk(
        content="Child content to be deleted.",
        filename=filename,
        page=0,
        chunk_index=1,
        metadata={"source": filename, "parent_id": pid},
        embedding=None,
        parent_id=pid,
    )
    store.add_chunks(user_id, [child_chunk])

    # Verify rows exist
    with get_connection(store.engine) as conn:
        p_count = conn.execute(
            text("SELECT COUNT(*) FROM parents WHERE user_id = :uid AND filename = :fn"),
            {"uid": user_id, "fn": filename},
        ).scalar()
        c_count = conn.execute(
            text("SELECT COUNT(*) FROM chunks WHERE user_id = :uid AND filename = :fn"),
            {"uid": user_id, "fn": filename},
        ).scalar()
    assert p_count == 1
    assert c_count == 1

    # Delete document
    store.delete_document(user_id, filename)

    # Verify both parents and children are gone
    with get_connection(store.engine) as conn:
        p_count_after = conn.execute(
            text("SELECT COUNT(*) FROM parents WHERE user_id = :uid AND filename = :fn"),
            {"uid": user_id, "fn": filename},
        ).scalar()
        c_count_after = conn.execute(
            text("SELECT COUNT(*) FROM chunks WHERE user_id = :uid AND filename = :fn"),
            {"uid": user_id, "fn": filename},
        ).scalar()

    assert p_count_after == 0
    assert c_count_after == 0


# ─── 5. Context Never Exceeds MAX_CONTEXT_CHARS Test ─────────────────────────

def test_context_never_exceeds_max_context_chars(monkeypatch):
    """Verify that context assembled from mapped parents never exceeds MAX_CONTEXT_CHARS."""
    user_id = "test_max_chars_user"
    # Create 5 parents of 2000 characters each -> 10,000 characters (exceeds MAX_CONTEXT_CHARS = 6000)
    parents_db = {}
    ranked_children = []

    for i in range(1, 6):
        pid = 100 + i
        text_block = f"Parent {i} content block: " + ("abcdefghij" * 190)  # ~1925 chars
        parents_db[pid] = {
            "id": pid,
            "filename": f"doc_{i}.pdf",
            "page": i,
            "parent_index": 1,
            "content": text_block,
        }
        child_doc = Document(
            page_content=f"Child {i}",
            metadata={"source": f"doc_{i}.pdf", "page": i, "parent_id": pid},
        )
        ranked_children.append((child_doc, 1.0 - i * 0.1))

    monkeypatch.setattr(
        PgVectorStore,
        "get_parents_by_ids",
        lambda self, uid, pids: {pid: parents_db[pid] for pid in pids if pid in parents_db},
    )

    context_docs = map_children_to_parents(
        ranked_children,
        user_id=user_id,
        max_context_chars=MAX_CONTEXT_CHARS,
    )

    total_chars = sum(len(d.page_content) for d in context_docs)
    assert total_chars <= MAX_CONTEXT_CHARS, (
        f"Total context characters {total_chars} exceeded MAX_CONTEXT_CHARS {MAX_CONTEXT_CHARS}"
    )
    assert len(context_docs) >= 3  # Multiple parents included up to limit
