"""
src/retrieval/hybrid_pg.py — PostgreSQL pgvector Hybrid Retrieval with Weighted RRF
───────────────────────────────────────────────────────────────────────────────────
Performs dense vector search + sparse keyword search via PgVectorStore,
and fuses the candidate lists using weighted Reciprocal Rank Fusion (RRF)
matching LangChain EnsembleRetriever:
  score(d) = sum(weight / (60 + rank))
  dense weight = FAISS_WEIGHT, sparse weight = BM25_WEIGHT
  identity = SHA-256(content)
"""

from __future__ import annotations
import hashlib
from collections import defaultdict
from typing import Dict, List, Optional

from langchain.schema import Document

from src.config import (
    RETRIEVAL_CANDIDATES,
    FAISS_WEIGHT,
    BM25_WEIGHT,
)
from src.ingest import get_embedding_model
from src.vectorstores import get_vector_store
from src.logger import get_logger

logger = get_logger("HYBRID_PG")


def _doc_identity(content: str) -> str:
    """Compute SHA-256 identity hash for document content."""
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


def retrieve_candidates_pg(
    query: str,
    user_id: str,
    k: int = RETRIEVAL_CANDIDATES,
) -> List[Document]:
    """
    Execute dense + sparse searches on PgVectorStore and fuse via weighted RRF.
    Returns LangChain Document objects with standard metadata.
    """
    store = get_vector_store("pgvector")

    # 1. Embed query for dense search
    model = get_embedding_model()
    if hasattr(model, "client") and hasattr(model.client, "encode"):
        query_vec = model.client.encode([query], normalize_embeddings=True)[0].tolist()
    else:
        query_vec = model.embed_query(query)

    # 2. Retrieve dense top k
    dense_hits = store.search_dense(user_id=user_id, query_embedding=query_vec, k=k)

    # 3. Retrieve sparse top k
    sparse_hits = store.search_sparse(user_id=user_id, question=query, k=k)

    logger.info(
        f"pgvector query '{query[:40]}': {len(dense_hits)} dense hits, {len(sparse_hits)} sparse hits"
    )

    if not dense_hits and not sparse_hits:
        return []

    # Convert hits to LangChain Documents
    def hit_to_doc(h) -> Document:
        meta = dict(h.metadata or {})
        meta["source"] = h.filename
        meta["page"] = h.page
        meta["chunk_index"] = h.chunk_index
        return Document(page_content=h.content, metadata=meta)

    dense_docs = [hit_to_doc(h) for h in dense_hits]
    sparse_docs = [hit_to_doc(h) for h in sparse_hits]

    # 4. Weighted Reciprocal Rank Fusion (c = 60)
    rrf_scores: Dict[str, float] = defaultdict(float)
    doc_map: Dict[str, Document] = {}

    for doc_list, weight in ((dense_docs, FAISS_WEIGHT), (sparse_docs, BM25_WEIGHT)):
        for rank, doc in enumerate(doc_list, start=1):
            doc_id = _doc_identity(doc.page_content)
            rrf_scores[doc_id] += weight / (60.0 + rank)
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

    # Sort documents by accumulated RRF score descending
    sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda did: rrf_scores[did], reverse=True)
    fused_docs = [doc_map[did] for did in sorted_doc_ids]

    logger.info(f"pgvector hybrid fusion: {len(fused_docs)} candidates generated")
    return fused_docs
