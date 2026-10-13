"""
src/vectorstores/faiss_adapter.py — FAISS Adapter Implementation
──────────────────────────────────────────────────────────────────
Wraps the existing file-based FAISS index and docstore functions under
the VectorStore protocol.
Dense and sparse searches raise NotImplementedError because the FAISS
path continues using the existing LangChain EnsembleRetriever directly.
"""

from __future__ import annotations
import os
import shutil
from typing import Any, Dict, List, Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from src.vectorstores.base import Chunk, Hit
from src.ingest import (
    get_user_index_path,
    get_embedding_model,
    append_to_user_index,
    remove_document_from_index,
)
from src.retriever import invalidate_user_cache
from src.logger import get_logger

logger = get_logger("FAISS_STORE")


class FaissStore:
    """FAISS file-based vector store adapter."""

    def add_chunks(self, user_id: str, chunks: List[Chunk]) -> int:
        if not chunks:
            return 0
        docs = [
            Document(
                page_content=c.content,
                metadata={
                    **c.metadata,
                    "source": c.filename,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                },
            )
            for c in chunks
        ]
        embedding_model = get_embedding_model()
        return append_to_user_index(user_id=user_id, chunks=docs, embedding_model=embedding_model)

    def delete_document(self, user_id: str, filename: str) -> int:
        return remove_document_from_index(user_id=user_id, filename=filename)

    def search_dense(self, user_id: str, query_embedding: List[float], k: int) -> List[Hit]:
        raise NotImplementedError("FAISS backend uses EnsembleRetriever directly for dense search.")

    def search_sparse(self, user_id: str, question: str, k: int) -> List[Hit]:
        raise NotImplementedError("FAISS backend uses EnsembleRetriever directly for sparse search.")

    def get_chunks(
        self,
        user_id: str,
        filename: Optional[str] = None,
        page: Optional[int] = None,
    ) -> List[Chunk]:
        index_path = get_user_index_path(user_id)
        faiss_file = os.path.join(index_path, "index.faiss")
        if not os.path.exists(faiss_file):
            return []

        embedding_model = get_embedding_model()
        vs = FAISS.load_local(
            index_path,
            embedding_model,
            allow_dangerous_deserialization=True,
        )

        matched: List[Chunk] = []
        for doc in vs.docstore._dict.values():
            meta = doc.metadata or {}
            source = meta.get("source", "")
            if filename is not None and source != filename:
                continue
            doc_page = meta.get("page", 0)
            if page is not None and doc_page != page:
                continue

            chunk_idx = meta.get("chunk_index", 0)
            matched.append(
                Chunk(
                    content=doc.page_content,
                    filename=source,
                    page=int(doc_page) if isinstance(doc_page, (int, str)) and str(doc_page).isdigit() else 0,
                    chunk_index=int(chunk_idx) if isinstance(chunk_idx, (int, str)) and str(chunk_idx).isdigit() else 0,
                    metadata=meta,
                )
            )

        matched.sort(key=lambda c: (c.page, c.chunk_index))
        return matched

    def count(self, user_id: str, filename: Optional[str] = None) -> int:
        chunks = self.get_chunks(user_id, filename=filename)
        return len(chunks)

    def wipe_user(self, user_id: str) -> None:
        invalidate_user_cache(user_id)
        from src.db import bump_library_version
        bump_library_version(user_id)
        index_dir = os.path.join("vectorstore", user_id)
        if os.path.exists(index_dir):
            shutil.rmtree(index_dir, ignore_errors=True)
            logger.info(f"Wiped FAISS vectorstore directory for user '{user_id[:8]}'")
