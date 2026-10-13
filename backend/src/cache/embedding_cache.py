"""
src/cache/embedding_cache.py — Thread-safe LRU Query Embedding Cache
─────────────────────────────────────────────────────────────────────
Caches query embeddings (up to 512 entries) keyed by (EMBEDDING_MODEL, text).
Thread-safe for concurrent query executions across FAISS and pgvector backends.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, List, Optional, Tuple

from src.config import EMBEDDING_MODEL
from src.logger import get_logger

logger = get_logger("QUERY_EMBED_CACHE")


class QueryEmbeddingCache:
    """Thread-safe LRU cache for query embedding vectors."""

    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._cache: OrderedDict[Tuple[str, str], List[float]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, text: str, model_name: Optional[str] = None) -> Optional[List[float]]:
        m = model_name or EMBEDDING_MODEL
        key = (m, text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits += 1
                return list(self._cache[key])
            self.misses += 1
            return None

    def put(self, text: str, embedding: List[float], model_name: Optional[str] = None) -> None:
        m = model_name or EMBEDDING_MODEL
        key = (m, text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = list(embedding)
            else:
                if len(self._cache) >= self.maxsize:
                    self._cache.popitem(last=False)  # Evict least recently used
                self._cache[key] = list(embedding)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


_global_query_cache = QueryEmbeddingCache(maxsize=512)


def get_query_embedding_cache() -> QueryEmbeddingCache:
    """Return the global query embedding cache singleton."""
    return _global_query_cache


def embed_query_cached(text: str, embed_fn: Optional[Any] = None, model_name: Optional[str] = None) -> List[float]:
    """
    Embed query text using the thread-safe LRU cache.
    If cached, returns the vector immediately without model computation.
    Otherwise, delegates to embed_fn (or global embedding model) and caches the result.
    """
    m = model_name or EMBEDDING_MODEL
    cached_vec = _global_query_cache.get(text, model_name=m)
    if cached_vec is not None:
        return cached_vec

    if embed_fn is not None:
        vec = embed_fn(text)
    else:
        from src.ingest import get_embedding_model
        model = get_embedding_model()
        vec = model.embed_query(text)

    # Ensure python list of floats
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    else:
        vec = [float(x) for x in vec]

    _global_query_cache.put(text, vec, model_name=m)
    return vec


def clear_embedding_cache() -> None:
    """Clear all entries in the global query embedding cache."""
    _global_query_cache.clear()


def get_embedding_cache_info() -> dict:
    """Return cache statistics (size, hits, misses)."""
    return {
        "size": len(_global_query_cache),
        "hits": _global_query_cache.hits,
        "misses": _global_query_cache.misses,
    }

