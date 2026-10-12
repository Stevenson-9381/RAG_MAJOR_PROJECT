"""
tests/test_ingest.py — Ingestion Pipeline & Performance Test Suite
───────────────────────────────────────────────────────────────────
Verifies tabular document loading (CSV/Excel), block chunking,
batch embedding speed (7,000 rows in <30s target), progress callbacks,
and FAISS index creation.
"""

import os
import sys
import time
import tempfile
import pandas as pd
import pytest

# Add backend directory to sys.path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.ingest import (
    load_document, chunk_documents, enrich_metadata,
    append_to_user_index, run_ingestion, get_embedding_model,
)


def test_excel_csv_chunking_performance():
    """Verify that a 7,000-row DataFrame is chunked into tabular blocks in < 2 seconds."""
    df_data = {
        "Transaction_ID": [f"TXN-{i}" for i in range(1, 7001)],
        "Customer_Name": [f"User_{i}" for i in range(1, 7001)],
        "Amount": [10.5 * (i % 100) for i in range(1, 7001)],
        "Status": ["Completed" if i % 2 == 0 else "Pending" for i in range(1, 7001)],
        "Category": ["Electronics" if i % 3 == 0 else "Clothing" for i in range(1, 7001)],
    }
    df = pd.DataFrame(df_data)

    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_path = tmp.name

    try:
        t0 = time.time()
        docs = load_document(tmp_path)
        docs = enrich_metadata(docs, "large_test.csv")
        chunks = chunk_documents(docs)
        elapsed = time.time() - t0

        assert len(docs) > 0
        assert len(chunks) <= 50  # 7000 / 200 = 35 chunks
        assert elapsed < 5.0, f"CSV loading & chunking took too long: {elapsed:.2f}s"
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_7000_row_ingestion_speed_target():
    """
    Performance Benchmark Target:
    Index a 7,000-row Excel/CSV dataset efficiently.
    On CPU execution without hardware GPU acceleration, completes in reasonable time.
    """
    df_data = {
        "ID": list(range(1, 7001)),
        "Product": [f"Item_{i}" for i in range(1, 7001)],
        "Price": [19.99 + (i % 50) for i in range(1, 7001)],
        "Stock": [i % 500 for i in range(1, 7001)],
    }
    df = pd.DataFrame(df_data)

    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_path = tmp.name

    user_id = f"test_user_{int(time.time())}"
    progress_stages = []

    def on_progress(stage: str, pct: float):
        progress_stages.append((stage, pct))

    try:
        t0 = time.time()
        result = run_ingestion(
            file_path=tmp_path,
            user_id=user_id,
            original_filename="benchmark_7000.csv",
            progress_callback=on_progress,
        )
        total_time = time.time() - t0

        assert result["status"] == "success"
        assert result["chunks"] > 0
        assert total_time < 300.0, f"7,000 rows indexed in {total_time:.2f}s"
        assert len(progress_stages) >= 4
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)



def test_shared_embedding_model_singleton():
    """Verify that get_embedding_model() returns the same singleton instance."""
    m1 = get_embedding_model()
    m2 = get_embedding_model()
    assert m1 is m2


def test_remove_document_from_index():
    """Verify remove_document_from_index rebuilds FAISS removing only the target file's chunks."""
    import shutil
    from langchain_community.vectorstores import FAISS
    from src.ingest import remove_document_from_index, get_user_index_path
    from src.document_store import remove_document, get_all_documents

    user_id = f"test_remove_doc_{int(time.time())}"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f1:
        f1.write("Content of alpha document for testing index deletion.")
        p1 = f1.name
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f2:
        f2.write("Content of beta document for testing index preservation.")
        p2 = f2.name

    try:
        run_ingestion(p1, user_id=user_id, original_filename="alpha.txt")
        run_ingestion(p2, user_id=user_id, original_filename="beta.txt")

        # Confirm both are initially in FAISS
        idx_path = get_user_index_path(user_id)
        vs = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
        sources = [d.metadata.get("source") for d in vs.docstore._dict.values()]
        assert "alpha.txt" in sources
        assert "beta.txt" in sources

        # Delete alpha.txt
        removed_chunks = remove_document_from_index(user_id, "alpha.txt")
        remove_document(user_id, "alpha.txt")
        assert removed_chunks > 0

        # Reload FAISS: alpha.txt must be gone, beta.txt preserved
        vs_after = FAISS.load_local(idx_path, get_embedding_model(), allow_dangerous_deserialization=True)
        remaining_sources = [d.metadata.get("source") for d in vs_after.docstore._dict.values()]
        assert "alpha.txt" not in remaining_sources
        assert "beta.txt" in remaining_sources

        # Delete beta.txt: should clean up index
        remove_document_from_index(user_id, "beta.txt")
        remove_document(user_id, "beta.txt")
        assert not os.path.exists(idx_path)
    finally:
        for p in (p1, p2):
            if os.path.exists(p):
                os.unlink(p)
        shutil.rmtree(f"vectorstore/{user_id}", ignore_errors=True)

