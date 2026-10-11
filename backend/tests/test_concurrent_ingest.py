"""
tests/test_concurrent_ingest.py — Concurrency Test for Ingestion Pipeline
──────────────────────────────────────────────────────────────────────────
Verifies that two simultaneous uploads for the same user do not clobber
each other's FAISS vector index chunks.
"""

import os
import shutil
import tempfile
import threading
import uuid
import pytest
from langchain_community.vectorstores import FAISS

from src.ingest import run_ingestion, get_user_index_path, get_embedding_model


def test_concurrent_ingestion_preserves_both_files():
    """Two concurrent ingestion threads for the same user must preserve all chunks in FAISS."""
    user_id = f"test_concurrent_user_{uuid.uuid4().hex[:10]}"
    get_embedding_model()

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f1:
        f1.write("This is document Alpha containing unique information about space exploration and NASA rovers.\n" * 5)
        path1 = f1.name

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f2:
        f2.write("This is document Beta containing unique information about deep ocean trenches and marine biology.\n" * 5)
        path2 = f2.name

    try:
        errors = []
        barrier = threading.Barrier(2)

        def ingest_file(file_path, original_filename):
            try:
                barrier.wait(timeout=10)
                run_ingestion(
                    file_path=file_path,
                    user_id=user_id,
                    original_filename=original_filename,
                )
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=ingest_file, args=(path1, "doc_alpha.txt"))
        t2 = threading.Thread(target=ingest_file, args=(path2, "doc_beta.txt"))

        t1.start()
        t2.start()

        t1.join(timeout=60)
        t2.join(timeout=60)

        assert not errors, f"Ingestion threads encountered errors: {errors}"

        # Verify the user's FAISS index contains chunks from BOTH files
        index_path = get_user_index_path(user_id)
        embedding_model = get_embedding_model()
        vs = FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)

        docs = list(vs.docstore._dict.values())
        sources = {d.metadata.get("source") for d in docs}

        assert "doc_alpha.txt" in sources, f"doc_alpha.txt chunks missing from FAISS index. Sources found: {sources}"
        assert "doc_beta.txt" in sources, f"doc_beta.txt chunks missing from FAISS index. Sources found: {sources}"
        assert len(docs) >= 2, f"Expected at least 2 chunks, got {len(docs)}"
    finally:
        for p in (path1, path2):
            if os.path.exists(p):
                os.unlink(p)
        user_dir = f"vectorstore/{user_id}"
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir, ignore_errors=True)
