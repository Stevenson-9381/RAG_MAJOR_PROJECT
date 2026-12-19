"""
src/retriever.py — Per-User Hybrid Retrieval + Re-ranking + Multi-Query
─────────────────────────────────────────────────────────────────────────
Combines dense FAISS vector search and sparse BM25 keyword matching,
uses SHA-256 candidate deduplication, CrossEncoder re-ranking, and
integrates structured logging with process-wide embedding singletons.
"""

from __future__ import annotations
import os
import time
import hashlib
from typing import List, Dict, Tuple, Optional, Any

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import RetrievalQA
from langchain.schema import Document

from src.llm import get_llm, get_prompt_template
from src.ingest import get_user_index_path, get_embedding_model
from src.config import (
    RERANKER_MODEL,
    RETRIEVAL_K, RETRIEVAL_CANDIDATES, FINAL_CONTEXT_K,
    BM25_WEIGHT, FAISS_WEIGHT, RERANKING_ENABLED,
)
from src.logger import get_logger
from src.observability import span
from src.text_norm import normalize_numbers_and_units


logger = get_logger("RETRIEVER")

_cross_encoder_cache = None
_retriever_cache: Dict[str, EnsembleRetriever] = {}


def invalidate_user_cache(user_id: str) -> None:
    """Remove user's cached retriever after document modifications."""
    if user_id in _retriever_cache:
        del _retriever_cache[user_id]
        logger.info(f"Cache invalidated for user '{user_id[:8]}'")


def _get_embedding_model() -> HuggingFaceEmbeddings:
    """Delegate to process-wide singleton embedding model in ingest.py."""
    return get_embedding_model()


def _get_cross_encoder():
    """Load CrossEncoder reranker model once and cache."""
    global _cross_encoder_cache
    if _cross_encoder_cache is None:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading CrossEncoder reranker model ({RERANKER_MODEL})...")
        _cross_encoder_cache = CrossEncoder(RERANKER_MODEL)
        logger.info("CrossEncoder reranker model ready.")
    return _cross_encoder_cache


def _check_user_index(user_id: str) -> None:
    """Ensure user's FAISS index exists before retrieving."""
    index_path = get_user_index_path(user_id)
    if not os.path.exists(os.path.join(index_path, "index.faiss")):
        raise FileNotFoundError(
            "You haven't uploaded any documents yet. "
            "Upload a document first to ask questions."
        )


def get_hybrid_retriever(user_id: str) -> EnsembleRetriever:
    """Return cached or newly built BM25 + FAISS EnsembleRetriever for user."""
    _check_user_index(user_id)

    if user_id in _retriever_cache:
        return _retriever_cache[user_id]

    k = RETRIEVAL_CANDIDATES if RERANKING_ENABLED else RETRIEVAL_K
    logger.info(f"Building hybrid retriever for user '{user_id[:8]}' (k={k}, reranking={'ON' if RERANKING_ENABLED else 'OFF'})")

    embedding_model = _get_embedding_model()
    index_path = get_user_index_path(user_id)

    vectorstore = FAISS.load_local(
        index_path, embedding_model,
        allow_dangerous_deserialization=True,
    )

    all_docs = list(vectorstore.docstore._dict.values())
    if not all_docs:
        raise ValueError("Document index is empty. Please re-upload your documents.")

    bm25 = BM25Retriever.from_documents(
        all_docs,
        preprocess_func=lambda text: normalize_numbers_and_units(text).lower().split(),
    )
    bm25.k = k

    faiss_ret = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    ensemble = EnsembleRetriever(
        retrievers=[bm25, faiss_ret],
        weights=[BM25_WEIGHT, FAISS_WEIGHT],
    )

    _retriever_cache[user_id] = ensemble
    logger.info(f"Hybrid retriever built and cached for user '{user_id[:8]}'")
    return ensemble


def expand_neighbor_chunks(docs: List[Document], user_id: str) -> List[Document]:
    """
    Append +/-1 neighboring chunks of the top-ranked hit (same source file)
    so facts split across chunk boundaries are kept intact in context assembly.
    """
    if not docs:
        return docs

    top = docs[0]
    top_meta = getattr(top, "metadata", {}) or {}
    top_idx = top_meta.get("chunk_index")
    top_src = top_meta.get("source")
    if top_idx is None or not top_src:
        return docs

    try:
        idx_int = int(top_idx)
    except (ValueError, TypeError):
        return docs

    target_indices = {idx_int - 1, idx_int + 1}
    try:
        index_path = get_user_index_path(user_id)
        vs = FAISS.load_local(index_path, _get_embedding_model(), allow_dangerous_deserialization=True)
        all_docs = list(vs.docstore._dict.values())
    except Exception:
        return docs

    seen = {hashlib.sha256((d.page_content or "").strip().encode("utf-8")).hexdigest() for d in docs}
    expanded = list(docs)
    for cand in all_docs:
        cmeta = getattr(cand, "metadata", {}) or {}
        if cmeta.get("source") != top_src:
            continue
        try:
            c_idx = int(cmeta.get("chunk_index"))
        except (ValueError, TypeError):
            continue
        if c_idx in target_indices:
            h = hashlib.sha256((cand.page_content or "").strip().encode("utf-8")).hexdigest()
            if h not in seen:
                seen.add(h)
                expanded.append(cand)
    return expanded


def rerank(query: str, docs: List[Document]) -> List[Tuple[Document, float]]:
    """Re-rank candidate documents using CrossEncoder transformer."""
    if not docs:
        return []

    cross_encoder = _get_cross_encoder()
    pairs = [(query, doc.page_content) for doc in docs]

    t0 = time.time()
    scores = cross_encoder.predict(pairs)
    rerank_ms = (time.time() - t0) * 1000

    scored = list(zip(docs, [float(s) for s in scores]))
    scored.sort(key=lambda x: x[1], reverse=True)

    logger.info(f"CrossEncoder reranked {len(docs)} candidates in {rerank_ms:.1f}ms for query: '{query[:60]}'")

    result = scored[:FINAL_CONTEXT_K]
    for doc, score in result:
        doc.metadata["relevance_score"] = round(score, 4)

    return result


def retrieve_with_rewritten_queries(queries: List[str], user_id: str) -> List[Document]:
    """Fan-out multi-query retrieval with SHA-256 deduplication."""
    from src.config import VECTOR_BACKEND
    if VECTOR_BACKEND == "pgvector":
        from src.retrieval.hybrid_pg import retrieve_candidates_pg
        from src.vectorstores import get_vector_store
        if get_vector_store("pgvector").count(user_id) == 0:
            raise FileNotFoundError(
                "You haven't uploaded any documents yet. "
                "Upload a document first to ask questions."
            )
        invoke_fn = lambda q: retrieve_candidates_pg(q, user_id)
    else:
        retriever = get_hybrid_retriever(user_id)
        invoke_fn = retriever.invoke

    all_docs: List[Document] = []
    seen_hashes = set()

    for i, q in enumerate(queries):
        docs = invoke_fn(q)
        new_count = 0
        for doc in docs:
            doc_hash = hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()
            if doc_hash not in seen_hashes:
                seen_hashes.add(doc_hash)
                all_docs.append(doc)
                new_count += 1
        logger.info(f"Query {i+1}/{len(queries)}: '{q[:50]}' -> {len(docs)} docs ({new_count} unique)")

    logger.info(f"Multi-query total: {len(all_docs)} unique candidates from {len(queries)} queries")
    return all_docs


def retrieve_and_rerank(query: str, user_id: str, queries: Optional[List[str]] = None) -> List[Document]:
    """Full RAG retrieval pipeline: fetch candidates -> deduplicate -> rerank -> return top K."""
    with span("retrieval", input={"query": query, "queries": queries}) as ret_span:
        t0 = time.time()
        if queries and len(queries) > 1:
            docs = retrieve_with_rewritten_queries(queries, user_id)
        else:
            from src.config import VECTOR_BACKEND
            if VECTOR_BACKEND == "pgvector":
                from src.retrieval.hybrid_pg import retrieve_candidates_pg
                from src.vectorstores import get_vector_store
                if get_vector_store("pgvector").count(user_id) == 0:
                    raise FileNotFoundError(
                        "You haven't uploaded any documents yet. "
                        "Upload a document first to ask questions."
                    )
                docs = retrieve_candidates_pg(query, user_id)
            else:
                retriever = get_hybrid_retriever(user_id)
                docs = retriever.invoke(query)

            # Deduplicate single-query docs
            seen = set()
            deduped = []
            for d in docs:
                h = hashlib.sha256(d.page_content.strip().encode("utf-8")).hexdigest()
                if h not in seen:
                    seen.add(h)
                    deduped.append(d)
            docs = deduped

        candidate_count = len(docs)

        if not RERANKING_ENABLED:
            logger.info(f"Reranking disabled -- returning top {len(docs)} docs directly")
            final_docs = docs[:FINAL_CONTEXT_K]
            ret_span.update(
                output={"returned_count": len(final_docs), "candidate_count": candidate_count},
                metadata={"candidate_count": candidate_count, "rerank_latency_ms": 0.0},
            )
            return final_docs

def map_children_to_parents(
    ranked_children: List[Tuple[Document, float]],
    user_id: str,
    max_context_chars: int = 6000,
) -> List[Document]:
    """
    Map top-k ranked children back to their parents.
    - Tabular children map to themselves.
    - Narrative children map to their parent via parent_id.
    - Remove duplicate parents keeping rank order of best child.
    - Assign best child score and best child text preview.
    - Join parent texts until max_context_chars is reached.
    """
    if not ranked_children:
        return []

    from src.vectorstores import get_vector_store
    store = get_vector_store("pgvector")

    parent_ids = []
    for doc, _score in ranked_children:
        pid = doc.metadata.get("parent_id")
        if pid is not None:
            parent_ids.append(pid)

    parents_by_id = store.get_parents_by_ids(user_id, parent_ids) if parent_ids else {}

    seen_parents = set()
    parent_candidates = []

    for child_doc, score in ranked_children:
        pid = child_doc.metadata.get("parent_id")
        if pid is not None and pid in parents_by_id:
            parent_key = ("parent", pid)
            if parent_key in seen_parents:
                continue
            seen_parents.add(parent_key)
            p_data = parents_by_id[pid]
            parent_candidates.append({
                "content": p_data["content"],
                "source": p_data["filename"],
                "page": p_data["page"],
                "score": score,
                "preview": child_doc.page_content,
                "parent_id": pid,
            })
        else:
            # Tabular or child without stored parent
            tab_key = (
                "tabular",
                child_doc.metadata.get("source"),
                child_doc.metadata.get("page"),
                child_doc.metadata.get("chunk_index"),
                child_doc.page_content[:50],
            )
            if tab_key in seen_parents:
                continue
            seen_parents.add(tab_key)
            parent_candidates.append({
                "content": child_doc.page_content,
                "source": child_doc.metadata.get("source", "unknown"),
                "page": child_doc.metadata.get("page", 0),
                "score": score,
                "preview": child_doc.page_content,
                "parent_id": None,
            })

    # Join parent texts until max_context_chars
    final_docs: List[Document] = []
    total_chars = 0

    for pc in parent_candidates:
        content = pc["content"]
        content_len = len(content)
        if total_chars + content_len <= max_context_chars:
            text_to_use = content
            total_chars += content_len
        elif total_chars < max_context_chars:
            rem = max_context_chars - total_chars
            text_to_use = content[:rem]
            total_chars += len(text_to_use)
        else:
            break

        doc_meta = {
            "source": pc["source"],
            "page": pc["page"],
            "relevance_score": round(pc["score"], 4),
            "preview": pc["preview"][:300] + "..." if len(pc["preview"]) > 300 else pc["preview"],
            "parent_id": pc["parent_id"],
        }
        final_docs.append(Document(page_content=text_to_use, metadata=doc_meta))

    return final_docs


def retrieve_and_rerank(query: str, user_id: str, queries: Optional[List[str]] = None) -> List[Document]:
    """Full RAG retrieval pipeline: fetch candidates -> deduplicate -> rerank -> return top K."""
    with span("retrieval", input={"query": query, "queries": queries}) as ret_span:
        t0 = time.time()
        if queries and len(queries) > 1:
            docs = retrieve_with_rewritten_queries(queries, user_id)
        else:
            from src.config import VECTOR_BACKEND
            if VECTOR_BACKEND == "pgvector":
                from src.retrieval.hybrid_pg import retrieve_candidates_pg
                from src.vectorstores import get_vector_store
                if get_vector_store("pgvector").count(user_id) == 0:
                    raise FileNotFoundError(
                        "You haven't uploaded any documents yet. "
                        "Upload a document first to ask questions."
                    )
                docs = retrieve_candidates_pg(query, user_id)
            else:
                retriever = get_hybrid_retriever(user_id)
                docs = retriever.invoke(query)

            # Deduplicate single-query docs
            seen = set()
            deduped = []
            for d in docs:
                h = hashlib.sha256(d.page_content.strip().encode("utf-8")).hexdigest()
                if h not in seen:
                    seen.add(h)
                    deduped.append(d)
            docs = deduped

        candidate_count = len(docs)

        from src.config import CHUNKING_STRATEGY, MAX_CONTEXT_CHARS

        if not RERANKING_ENABLED:
            logger.info(f"Reranking disabled -- returning top {len(docs)} docs directly")
            final_docs = docs[:FINAL_CONTEXT_K]
            if CHUNKING_STRATEGY == "parent_child":
                final_docs = map_children_to_parents(
                    [(d, float(d.metadata.get("relevance_score", 0.0))) for d in final_docs],
                    user_id,
                    max_context_chars=MAX_CONTEXT_CHARS,
                )
            ret_span.update(
                output={"returned_count": len(final_docs), "candidate_count": candidate_count},
                metadata={"candidate_count": candidate_count, "rerank_latency_ms": 0.0},
            )
            return final_docs

        t_rerank = time.time()
        ranked = rerank(query, docs)
        rerank_ms = round((time.time() - t_rerank) * 1000, 1)
        elapsed = round((time.time() - t0) * 1000, 1)

        if CHUNKING_STRATEGY == "parent_child":
            final_docs = map_children_to_parents(ranked, user_id, max_context_chars=MAX_CONTEXT_CHARS)
            logger.info(f"Parent-child retrieval & reranking completed in {elapsed}ms: returning {len(final_docs)} parent docs")
            ret_span.update(
                output={"returned_count": len(final_docs), "candidate_count": candidate_count},
                metadata={"candidate_count": candidate_count, "rerank_latency_ms": rerank_ms},
            )
            return final_docs

        logger.info(f"Retrieval & reranking completed in {elapsed}ms: returning {len(ranked)} docs")

        ret_span.update(
            output={"returned_count": len(ranked), "candidate_count": candidate_count},
            metadata={"candidate_count": candidate_count, "rerank_latency_ms": rerank_ms},
        )
        return [doc for doc, _score in ranked]


def build_qa_chain(user_id: str) -> RetrievalQA:
    """Build legacy RetrievalQA chain for user index."""
    retriever = get_hybrid_retriever(user_id)
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": get_prompt_template()},
    )


def format_sources(docs: List[Document]) -> List[Dict[str, Any]]:
    """Format retrieved document chunks into clean source citation dictionaries."""
    sources = []
    seen = set()
    for doc in docs:
        key = hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        meta = doc.metadata
        preview_text = meta.get("preview")
        if not preview_text:
            preview_text = (
                doc.page_content[:300] + "..."
                if len(doc.page_content) > 300
                else doc.page_content
            )
        elif len(preview_text) > 300:
            preview_text = preview_text[:300] + "..."

        is_img_desc = meta.get("type") == "image_description"
        if is_img_desc:
            page_val = meta.get("page", 1)
            source_page = page_val if page_val > 0 else 1
        else:
            source_page = meta.get("page", 0) + 1

        source_dict = {
            "file": meta.get("source", "unknown"),
            "page": source_page,
            "total_pages": meta.get("total_pages", "?"),
            "chunk_index": meta.get("chunk_index", "?"),
            "upload_time": meta.get("upload_time", ""),
            "preview": preview_text,
        }
        if "type" in meta:
            source_dict["type"] = meta["type"]
        if "relevance_score" in meta:
            source_dict["relevance_score"] = meta["relevance_score"]
        sources.append(source_dict)
    return sources
