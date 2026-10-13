"""
src/vectorstores — Unified VectorStore package
──────────────────────────────────────────────
Provides Chunk, Hit, VectorStore Protocol, and get_vector_store factory.
"""

from typing import Optional
from src.vectorstores.base import Chunk, Hit, VectorStore
from src.vectorstores.faiss_adapter import FaissStore
from src.vectorstores.pg import PgVectorStore
from src.config import VECTOR_BACKEND

_store_cache = {}


def get_vector_store(backend: Optional[str] = None) -> VectorStore:
    """
    Factory returning singleton VectorStore implementation based on
    backend argument or VECTOR_BACKEND environment setting.
    """
    b = (backend or VECTOR_BACKEND).lower()
    if b not in _store_cache:
        if b == "pgvector":
            _store_cache[b] = PgVectorStore()
        elif b == "faiss":
            _store_cache[b] = FaissStore()
        else:
            raise ValueError(f"Unknown vector backend: '{b}'. Supported: 'faiss', 'pgvector'.")
    return _store_cache[b]


__all__ = ["Chunk", "Hit", "VectorStore", "FaissStore", "PgVectorStore", "get_vector_store"]
