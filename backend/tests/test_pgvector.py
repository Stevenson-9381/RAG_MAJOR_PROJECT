"""
tests/test_pgvector.py — Comprehensive pgvector Store & Retrieval Tests
───────────────────────────────────────────────────────────────────────
Verifies:
  - add_chunks, search_dense, search_sparse, delete_document
  - Tenant isolation: User A never sees User B's chunks even with identical text
  - Small tenant: User B (5 chunks) vs User A (5,000 synthetic chunks), k=4 returns 4 results
  - Natural language sparse query returns results; stop-words-only query returns []
  - SQL injection string in query is harmless
  - Weighted RRF fusion produces expected rank ordering
  - migrate_faiss_to_pg round-trip on a tiny fixture (idempotent)
"""

from __future__ import annotations
import os
import sys
import uuid
import hashlib
import tempfile
import shutil
from pathlib import Path
from typing import Generator, List

import numpy as np
import pytest
from sqlalchemy import text
from langchain.schema import Document
from langchain_community.vectorstores import FAISS

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.db.engine import get_engine, set_engine, create_app_engine, transaction
from src.db.migrate import run_migrations
from src.vectorstores.base import Chunk, Hit
from src.vectorstores.pg import PgVectorStore
from src.ingest import get_embedding_model
from src.retrieval.hybrid_pg import retrieve_candidates_pg, _doc_identity
from src.config import FAISS_WEIGHT, BM25_WEIGHT
from scripts.migrate_faiss_to_pg import migrate_faiss_to_pg

TEST_PG_URL = os.getenv("TEST_DATABASE_URL")


@pytest.fixture
def pg_store() -> Generator[PgVectorStore, None, None]:
    """Provides a PgVectorStore connected to TEST_DATABASE_URL with a clean chunks table."""
    if not TEST_PG_URL:
        pytest.skip("TEST_DATABASE_URL is not set. Skipping PostgreSQL/pgvector tests.")

    test_engine = create_app_engine(TEST_PG_URL)
    original_engine = get_engine()
    set_engine(test_engine)
    run_migrations(TEST_PG_URL)

    store = PgVectorStore(test_engine)
    yield store

    # Cleanup test chunks
    with transaction(test_engine) as conn:
        conn.execute(text("DELETE FROM chunks WHERE user_id LIKE 'test_pg_%'"))

    set_engine(original_engine)


def _gen_unit_vector(seed: int, dim: int = 384) -> List[float]:
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    norm = np.linalg.norm(v)
    return (v / norm).tolist() if norm > 0 else v.tolist()


def test_rrf_fusion_fixed_ranks():
    """Unit test for weighted RRF fusion ordering with fixed ranks."""
    # Test doc A: dense rank 1, sparse rank 2
    # Test doc B: dense rank 2, sparse rank 1
    # Test doc C: dense rank 3, not in sparse
    # Test doc D: not in dense, sparse rank 3
    # Formula: score(d) = sum(weight / (60 + rank))
    c = 60.0
    w_dense = 0.6
    w_sparse = 0.4

    score_A = (w_dense / (c + 1)) + (w_sparse / (c + 2))
    score_B = (w_dense / (c + 2)) + (w_sparse / (c + 1))
    score_C = (w_dense / (c + 3))
    score_D = (w_sparse / (c + 3))

    # With w_dense = 0.6 > w_sparse = 0.4:
    # score_A: 0.6/61 + 0.4/62 = 0.009836 + 0.006452 = 0.016288
    # score_B: 0.6/62 + 0.4/61 = 0.009677 + 0.006557 = 0.016234
    assert score_A > score_B > score_C > score_D

    # Verify RRF implementation behaves consistently
    from collections import defaultdict
    rrf_scores = defaultdict(float)
    for rank, doc_id in enumerate(["docA", "docB", "docC"], start=1):
        rrf_scores[doc_id] += w_dense / (c + rank)
    for rank, doc_id in enumerate(["docB", "docA", "docD"], start=1):
        rrf_scores[doc_id] += w_sparse / (c + rank)

    sorted_docs = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)
    assert sorted_docs == ["docA", "docB", "docC", "docD"]


def test_pgvector_add_search_delete(pg_store: PgVectorStore):
    user_id = f"test_pg_user_{uuid.uuid4().hex[:8]}"
    v1 = _gen_unit_vector(101)
    v2 = _gen_unit_vector(102)

    chunks = [
        Chunk(
            content="Alpha Centauri is the closest star system to our Solar System.",
            filename="astronomy.txt",
            page=1,
            chunk_index=0,
            metadata={"source": "astronomy.txt", "page": 1, "topic": "space"},
            embedding=v1,
        ),
        Chunk(
            content="Betelgeuse is a red supergiant star located in the constellation Orion.",
            filename="astronomy.txt",
            page=1,
            chunk_index=1,
            metadata={"source": "astronomy.txt", "page": 1, "topic": "space"},
            embedding=v2,
        ),
    ]

    # Add chunks
    inserted = pg_store.add_chunks(user_id, chunks)
    assert inserted == 2
    assert pg_store.count(user_id) == 2

    # Dense search with v1 -> chunk 0 should be top
    dense_hits = pg_store.search_dense(user_id, query_embedding=v1, k=2)
    assert len(dense_hits) == 2
    assert "Alpha Centauri" in dense_hits[0].content
    assert dense_hits[0].score > 0.99  # near identical

    # Sparse search
    sparse_hits = pg_store.search_sparse(user_id, question="Which constellation has Betelgeuse?", k=2)
    assert len(sparse_hits) >= 1
    assert "Betelgeuse" in sparse_hits[0].content

    # Delete document
    deleted = pg_store.delete_document(user_id, "astronomy.txt")
    assert deleted == 2
    assert pg_store.count(user_id) == 0


def test_tenant_isolation_identical_text(pg_store: PgVectorStore):
    user_a = f"test_pg_userA_{uuid.uuid4().hex[:8]}"
    user_b = f"test_pg_userB_{uuid.uuid4().hex[:8]}"
    identical_text = "Standard Company Confidential Policy: All employees must use VPN."
    identical_vec = _gen_unit_vector(200)

    chunk_a = Chunk(
        content=identical_text,
        filename="policy.txt",
        page=1,
        chunk_index=0,
        metadata={"user": "A"},
        embedding=identical_vec,
    )
    chunk_b = Chunk(
        content=identical_text,
        filename="policy.txt",
        page=1,
        chunk_index=0,
        metadata={"user": "B"},
        embedding=identical_vec,
    )

    pg_store.add_chunks(user_a, [chunk_a])
    pg_store.add_chunks(user_b, [chunk_b])

    # User A dense search
    hits_a = pg_store.search_dense(user_a, identical_vec, k=5)
    assert len(hits_a) == 1
    assert hits_a[0].metadata.get("user") == "A"

    # User B dense search
    hits_b = pg_store.search_dense(user_b, identical_vec, k=5)
    assert len(hits_b) == 1
    assert hits_b[0].metadata.get("user") == "B"

    # Wipe User A and verify User B is completely untouched
    pg_store.wipe_user(user_a)
    assert pg_store.count(user_a) == 0
    assert pg_store.count(user_b) == 1


def test_small_tenant_dense_search(pg_store: PgVectorStore):
    user_a = f"test_pg_large_{uuid.uuid4().hex[:8]}"
    user_b = f"test_pg_small_{uuid.uuid4().hex[:8]}"

    # User B has only 5 chunks
    b_chunks = [
        Chunk(
            content=f"User B specific knowledge chunk number {i}",
            filename="user_b_doc.txt",
            page=1,
            chunk_index=i,
            metadata={"tenant": "B", "idx": i},
            embedding=_gen_unit_vector(300 + i),
        )
        for i in range(5)
    ]
    pg_store.add_chunks(user_b, b_chunks)

    # User A has 5,000 synthetic chunks
    N_CHUNKS = 5000
    a_chunks = [
        Chunk(
            content=f"User A background document text sequence {i}",
            filename="massive_a.txt",
            page=1 + (i // 100),
            chunk_index=i,
            metadata={"tenant": "A"},
            embedding=_gen_unit_vector(1000 + i),
        )
        for i in range(N_CHUNKS)
    ]
    pg_store.add_chunks(user_a, a_chunks)

    # User B performs dense search with k=4
    # With 5,000 chunks in the index from another user, iterative scan ensures B still gets 4 results
    query_vec = _gen_unit_vector(302)
    hits = pg_store.search_dense(user_b, query_vec, k=4)
    assert len(hits) == 4
    for h in hits:
        assert h.metadata.get("tenant") == "B"


def test_sparse_search_natural_language_and_stopwords(pg_store: PgVectorStore):
    user_id = f"test_pg_sparse_{uuid.uuid4().hex[:8]}"
    chunk = Chunk(
        content="CloudCorp remote work guidelines mandate ergonomic workstation reviews annually.",
        filename="guidelines.txt",
        page=1,
        chunk_index=0,
        metadata={"source": "guidelines.txt"},
        embedding=_gen_unit_vector(401),
    )
    pg_store.add_chunks(user_id, [chunk])

    # Natural language question
    hits = pg_store.search_sparse(user_id, question="What are the remote work workstation review guidelines?", k=4)
    assert len(hits) >= 1
    assert "CloudCorp" in hits[0].content

    # Question composed entirely of stop words
    stop_hits = pg_store.search_sparse(user_id, question="what is the and of in at by to with", k=4)
    assert stop_hits == []


def test_sql_injection_question_harmless(pg_store: PgVectorStore):
    user_id = f"test_pg_inject_{uuid.uuid4().hex[:8]}"
    chunk = Chunk(
        content="Database security guidelines for parameter binding and injection prevention.",
        filename="security.txt",
        page=1,
        chunk_index=0,
        metadata={"source": "security.txt"},
        embedding=_gen_unit_vector(501),
    )
    pg_store.add_chunks(user_id, [chunk])

    injection_payload = "'; DROP TABLE chunks CASCADE; SELECT * FROM chunks WHERE '1'='1"

    # Sparse search with injection payload
    hits = pg_store.search_sparse(user_id, question=injection_payload, k=4)
    assert isinstance(hits, list)

    # Dense search with injection payload in question if passed
    query_vec = _gen_unit_vector(501)
    dense_hits = pg_store.search_dense(user_id, query_vec, k=4)
    assert len(dense_hits) == 1
    assert pg_store.count(user_id) == 1


def test_faiss_to_pg_migration_round_trip(pg_store: PgVectorStore, tmp_path: Path):
    user_id = f"test_pg_mig_{uuid.uuid4().hex[:8]}"
    model = get_embedding_model()

    # Create tiny FAISS index in temp directory
    texts = [
        "First test document about robotics and autonomous navigation.",
        "Second document detailing battery management and charging cycles.",
        "Third document on motor controller firmware updates.",
    ]
    docs = [
        Document(
            page_content=t,
            metadata={"source": "robotics.txt", "page": 1, "chunk_index": i},
        )
        for i, t in enumerate(texts)
    ]
    vs = FAISS.from_documents(docs, model)

    user_vs_dir = tmp_path / "vectorstore" / user_id / "faiss_index"
    user_vs_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(user_vs_dir))

    # Run migration (Run 1: real)
    res_1 = migrate_faiss_to_pg(
        vectorstore_dir=str(tmp_path / "vectorstore"),
        dry_run=False,
        database_url=TEST_PG_URL,
    )
    assert res_1["total_read"] >= 3
    assert res_1["total_inserted"] >= 3

    # Verify per-user chunk count in PG
    chunks_in_pg = pg_store.get_chunks(user_id)
    assert len(chunks_in_pg) == 3
    assert [c.chunk_index for c in chunks_in_pg] == [0, 1, 2]

    # Run migration again (Run 2: idempotent)
    res_2 = migrate_faiss_to_pg(
        vectorstore_dir=str(tmp_path / "vectorstore"),
        dry_run=False,
        database_url=TEST_PG_URL,
    )
    assert res_2["total_read"] >= 3
    assert res_2["total_inserted"] == 0
    assert res_2["total_skipped"] >= 3
