"""
src/vectorstores/base.py — VectorStore Protocol and Data Models
────────────────────────────────────────────────────────────────
Defines unified Chunk and Hit dataclasses, and the VectorStore Protocol
for both FAISS (local file-based) and pgvector (PostgreSQL).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@dataclass
class Chunk:
    content: str
    filename: str
    page: int
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    parent_id: Optional[int] = None


@dataclass
class Hit:
    content: str
    filename: str
    page: int
    chunk_index: int
    metadata: Dict[str, Any]
    score: float
    parent_id: Optional[int] = None


@runtime_checkable
class VectorStore(Protocol):
    """
    Unified vector store protocol.
    Every method requires user_id as its first argument to ensure strict tenant isolation.
    """

    def add_chunks(self, user_id: str, chunks: List[Chunk]) -> int:
        """Insert chunks for the given user. Returns number of inserted chunks."""
        ...

    def delete_document(self, user_id: str, filename: str) -> int:
        """Delete all chunks for a document belonging to user. Returns count of deleted chunks."""
        ...

    def search_dense(self, user_id: str, query_embedding: List[float], k: int) -> List[Hit]:
        """Perform dense vector similarity search."""
        ...

    def search_sparse(self, user_id: str, question: str, k: int) -> List[Hit]:
        """Perform sparse keyword/full-text search."""
        ...

    def get_chunks(
        self,
        user_id: str,
        filename: Optional[str] = None,
        page: Optional[int] = None,
    ) -> List[Chunk]:
        """Retrieve chunks for a user, optionally filtered by filename and page, ordered by (page, chunk_index)."""
        ...

    def count(self, user_id: str, filename: Optional[str] = None) -> int:
        """Count total chunks for a user, optionally filtered by filename."""
        ...

    def wipe_user(self, user_id: str) -> None:
        """Wipe all chunks/indices for a given user."""
        ...
