"""
tests/test_embedding_cache.py — Test embedding cache reuse, hit-rates, and vector consistency
"""

import os
import sys
import tempfile
import numpy as np
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.ingest import (
    append_to_user_index, get_embedding_model, _hash_text,
    _get_cache_conn, load_document, chunk_documents, enrich_metadata,
)
from src.config import EMBEDDING_MODEL


def test_embedding_cache_reuse_and_vector_consistency(caplog):
    """
    Ingest the same file twice:
    - First run: cold cache (misses).
    - Second run: 100% cache hits.
    - Vectors from both runs match within small numerical tolerance.
    """
    # Create sample document text
    sample_content = (
        "CloudCorp remote work policy requires employees to maintain safe home offices. "
        "Each employee receives a $1,500 equipment stipend upon joining the company. "
        "Standard vacation allowance is 25 days per calendar year with full pay."
    )
    
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(sample_content)
        tmp_path = f.name

    try:
        docs = load_document(tmp_path)
        docs = enrich_metadata(docs, "sample_test_doc.txt")
        chunks = chunk_documents(docs)
        assert len(chunks) > 0, "Should generate at least one chunk"

        model = get_embedding_model()
        from sqlalchemy import select, delete
        from src.db.engine import transaction, get_connection
        from src.db.schema import embedding_cache

        # Clean cache entries for these chunks if previously cached
        text_hashes = [_hash_text(c.page_content, getattr(model, "model_name", EMBEDDING_MODEL)) for c in chunks]
        with transaction() as db_conn:
            for h in text_hashes:
                db_conn.execute(delete(embedding_cache).where(embedding_cache.c.hash == h))

        # Run 1: Cold ingestion
        user_1 = "test_cache_user_1"
        append_to_user_index(user_1, chunks, model)

        # Retrieve vectors from cache after Run 1
        vectors_run_1 = []
        with get_connection() as db_conn:
            for h in text_hashes:
                row = db_conn.execute(
                    select(embedding_cache.c.embedding).where(embedding_cache.c.hash == h)
                ).first()
                assert row is not None, f"Hash {h} should be saved in cache"
                vectors_run_1.append(np.frombuffer(bytes(row[0]), dtype=np.float32).tolist())

        # Run 2: Warm ingestion with same chunks
        user_2 = "test_cache_user_2"
        with caplog.at_level("INFO"):
            append_to_user_index(user_2, chunks, model)

        # Check logs for 100% hit rate
        expected_log = f"Embedding cache: {len(chunks)} hits, 0 misses (100.0% hit rate)"
        hit_logged = any(expected_log in record.message for record in caplog.records)
        assert hit_logged, f"Expected 100% cache hits logged, got logs: {[r.message for r in caplog.records]}"

        # Retrieve vectors from cache after Run 2
        vectors_run_2 = []
        with get_connection() as db_conn:
            for h in text_hashes:
                row = db_conn.execute(
                    select(embedding_cache.c.embedding).where(embedding_cache.c.hash == h)
                ).first()
                assert row is not None
                vectors_run_2.append(np.frombuffer(bytes(row[0]), dtype=np.float32).tolist())

        # Compare vectors with small numerical tolerance
        for v1, v2 in zip(vectors_run_1, vectors_run_2):
            assert np.allclose(np.array(v1), np.array(v2), atol=1e-5), "Vectors from cache must match original vectors"

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def test_embedding_cache_keyed_by_model():
    """Verify that hashes for the same text differ when keyed by different model names."""
    text = "Artificial Intelligence and Retrieval-Augmented Generation."
    hash_model_a = _hash_text(text, "model-a")
    hash_model_b = _hash_text(text, "model-b")
    assert hash_model_a != hash_model_b, "Hashes must differ across different embedding models"
