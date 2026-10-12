"""
src/tools/service.py — Pure Python Reusable Document Tool Layer
────────────────────────────────────────────────────────────────
Shared service layer for agent logic and MCP servers.
Functions take `user_id` as their first argument to guarantee security
and isolation boundaries.
"""

from __future__ import annotations

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS

from src import document_store
from src.config import RERANK_MIN_SCORE
from src.ingest import get_embedding_model, get_user_index_path
from src.llm_provider import get_provider
from src.logger import get_logger
from src.retriever import retrieve_and_rerank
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

logger = get_logger("TOOLS_SERVICE")


# ─── Typed Exceptions ─────────────────────────────────────────────────────────

class DocumentNotFound(Exception):
    """Raised when a requested document does not exist in the user's library."""
    pass


class EmptyLibrary(Exception):
    """Raised when an operation requires documents but the user's library is empty."""
    pass


# ─── Service Functions ───────────────────────────────────────────────────────

def search_docs(user_id: str, input_data: SearchInput) -> SearchOutput:
    """
    Search documents for a user using hybrid retrieval + reranking.
    Applies relevance gate (RERANK_MIN_SCORE): if top score < threshold,
    returns empty hits and blocked_by_gate=True.
    """
    index_path = get_user_index_path(user_id)
    if not os.path.exists(os.path.join(index_path, "index.faiss")):
        raise EmptyLibrary(f"User '{user_id}' has no indexed documents.")

    docs = retrieve_and_rerank(input_data.query, user_id)
    if not docs:
        return SearchOutput(hits=[], blocked_by_gate=False)

    # Check top candidate score against relevance gate
    top_score = docs[0].metadata.get("relevance_score") if docs else None
    if top_score is not None and top_score < RERANK_MIN_SCORE:
        logger.info(
            f"Gate blocked tool search query for user '{user_id[:8]}': "
            f"score={top_score} < min={RERANK_MIN_SCORE}"
        )
        return SearchOutput(hits=[], blocked_by_gate=True)

    hits: List[SearchHit] = []
    for doc in docs[:input_data.top_k]:
        meta = doc.metadata or {}
        try:
            page = int(meta.get("page", 0))
        except (ValueError, TypeError):
            page = 0
        try:
            chunk_idx = int(meta.get("chunk_index", 0))
        except (ValueError, TypeError):
            chunk_idx = 0
        try:
            score = float(meta.get("relevance_score", 0.0))
        except (ValueError, TypeError):
            score = 0.0

        hits.append(
            SearchHit(
                filename=meta.get("source", "unknown"),
                page=page,
                score=score,
                text=doc.page_content,
                chunk_index=chunk_idx,
            )
        )

    return SearchOutput(hits=hits, blocked_by_gate=False)


def list_docs(user_id: str) -> ListDocsOutput:
    """List all documents registered in this user's isolated library."""
    docs_data = document_store.get_all_documents(user_id)
    doc_infos = [
        DocInfo(
            filename=d["filename"],
            pages=int(d.get("pages", 0)),
            chunks=int(d.get("chunks", 0)),
            size_kb=float(d.get("size_kb", 0.0)),
            uploaded_at=str(d.get("uploaded_at", "")),
        )
        for d in docs_data
    ]
    return ListDocsOutput(documents=doc_infos, total=len(doc_infos))


def get_document(user_id: str, input_data: GetDocumentInput) -> GetDocumentOutput:
    """
    Retrieve document text from the user's FAISS docstore.
    Collects chunks matching filename (and page if given), sorts by
    (page, chunk_index), joins text, and cuts at max_chars.
    Raises DocumentNotFound if filename is not in user's library.
    """
    registered = document_store.get_all_documents(user_id)
    if not any(d.get("filename") == input_data.filename for d in registered):
        raise DocumentNotFound(
            f"Document '{input_data.filename}' not found in library for user '{user_id}'."
        )

    index_path = get_user_index_path(user_id)
    faiss_file = os.path.join(index_path, "index.faiss")
    if not os.path.exists(faiss_file):
        raise DocumentNotFound(
            f"Index for user '{user_id}' does not exist on disk."
        )

    embedding_model = get_embedding_model()
    vectorstore = FAISS.load_local(
        index_path,
        embedding_model,
        allow_dangerous_deserialization=True,
    )

    matching_chunks = []
    for doc in vectorstore.docstore._dict.values():
        meta = doc.metadata or {}
        if meta.get("source") == input_data.filename:
            if input_data.page is not None:
                if meta.get("page") == input_data.page:
                    matching_chunks.append(doc)
            else:
                matching_chunks.append(doc)

    if not matching_chunks:
        # Document was registered but no chunks found matching criteria
        if input_data.page is not None:
            # Page-specific chunk not found
            return GetDocumentOutput(
                filename=input_data.filename,
                page=input_data.page,
                text="",
                truncated=False,
            )
        raise DocumentNotFound(
            f"No chunks found for document '{input_data.filename}' in user's docstore."
        )

    def _sort_key(d):
        meta = d.metadata or {}
        try:
            p = int(meta.get("page", 0))
        except (ValueError, TypeError):
            p = 0
        try:
            c = int(meta.get("chunk_index", 0))
        except (ValueError, TypeError):
            c = 0
        return (p, c)

    matching_chunks.sort(key=_sort_key)

    full_text = "\n\n".join(c.page_content for c in matching_chunks)
    truncated = len(full_text) > input_data.max_chars
    text = full_text[:input_data.max_chars]

    return GetDocumentOutput(
        filename=input_data.filename,
        page=input_data.page,
        text=text,
        truncated=truncated,
    )


def summarize_doc(user_id: str, input_data: SummarizeInput) -> SummarizeOutput:
    """
    Summarize a document using hierarchical chunk summarization:
    1. Collect chunks (capped at 30, evenly sampled if more).
    2. Every 6 chunks -> partial summary.
    3. Combine partial summaries into a final summary of at most 150 words.
    Uses get_provider('auto') with temperature 0.2.
    """
    registered = document_store.get_all_documents(user_id)
    if not registered:
        raise EmptyLibrary(f"User '{user_id}' has no documents in their library.")

    if not any(d.get("filename") == input_data.filename for d in registered):
        raise DocumentNotFound(
            f"Document '{input_data.filename}' not found in library for user '{user_id}'."
        )

    index_path = get_user_index_path(user_id)
    faiss_file = os.path.join(index_path, "index.faiss")
    if not os.path.exists(faiss_file):
        raise DocumentNotFound(
            f"Index for user '{user_id}' does not exist on disk."
        )

    embedding_model = get_embedding_model()
    vectorstore = FAISS.load_local(
        index_path,
        embedding_model,
        allow_dangerous_deserialization=True,
    )

    chunks = [
        doc for doc in vectorstore.docstore._dict.values()
        if (doc.metadata or {}).get("source") == input_data.filename
    ]
    if not chunks:
        raise DocumentNotFound(
            f"No chunks found for document '{input_data.filename}'."
        )

    chunks.sort(key=lambda d: (
        int((d.metadata or {}).get("page", 0)),
        int((d.metadata or {}).get("chunk_index", 0))
    ))

    # Cap at 30 chunks, evenly sampled if more
    if len(chunks) > 30:
        n = len(chunks)
        step = (n - 1) / 29
        sampled_indices = [int(round(i * step)) for i in range(30)]
        chunks = [chunks[i] for i in sampled_indices]

    chunks_used = len(chunks)

    provider = get_provider("auto")
    if hasattr(provider, "_temperature"):
        provider._temperature = 0.2

    # Step (a): every 6 chunks -> one short partial summary
    chunk_groups = [chunks[i:i + 6] for i in range(0, len(chunks), 6)]
    partial_summaries: List[str] = []

    from src.guardrails.injection import build_context_block

    for group in chunk_groups:
        group_text = build_context_block(group)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a concise document summarizer. Summarize the following document excerpt briefly. "
                    "Use ONLY the provided document text."
                ),
            },
            {"role": "user", "content": f"Document excerpt:\n{group_text}\n\nShort summary:"},
        ]
        resp = provider.chat(messages, stream=False)
        if isinstance(resp, tuple):
            resp = resp[0]
        partial_summaries.append(str(resp).strip())

    # Step (b): combine the partial summaries into a final summary of at most 150 words
    combined_partials = "\n\n".join(partial_summaries)
    final_messages = [
        {
            "role": "system",
            "content": (
                "You are a concise document summarizer. Combine the following partial summaries into a final summary "
                "of at most 150 words. Use ONLY the provided text."
            ),
        },
        {"role": "user", "content": f"Partial summaries:\n{combined_partials}\n\nFinal summary (max 150 words):"},
    ]
    final_resp = provider.chat(final_messages, stream=False)
    if isinstance(final_resp, tuple):
        final_resp = final_resp[0]
    final_summary = str(final_resp).strip()

    return SummarizeOutput(
        filename=input_data.filename,
        summary=final_summary,
        chunks_used=chunks_used,
    )
