"""
src/vectorstores/pg.py — PgVectorStore Implementation
─────────────────────────────────────────────────────
PostgreSQL storage for chunks and embeddings using pgvector.
Implements dense similarity search via HNSW cosine distance (<=>)
and sparse keyword search using tsvector / to_tsquery with ts_rank_cd.
"""

from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError

from src.vectorstores.base import Chunk, Hit
from src.db.engine import get_engine, transaction, get_connection
from src.db.schema import chunks as chunks_table
from src.config import FTS_CONFIG, HNSW_EF_SEARCH
from src.logger import get_logger

logger = get_logger("PGVECTOR_STORE")

ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", "than", "that",
    "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's", "these",
    "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've",
    "were", "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while",
    "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd",
    "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}


class PgVectorStore:
    """PostgreSQL pgvector chunk and vector store."""

    def __init__(self, engine=None):
        self._engine = engine
        self._cached_ext_version: Optional[Tuple[int, ...]] = None

    @property
    def engine(self):
        if self._engine is None:
            self._engine = get_engine()
        return self._engine

    def _get_vector_extension_version(self, conn) -> Tuple[int, ...]:
        if self._cached_ext_version is not None:
            return self._cached_ext_version
        try:
            res = conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar()
            if res:
                nums = tuple(int(p) for p in re.findall(r"\d+", str(res)))
                self._cached_ext_version = nums
                return nums
        except Exception:
            pass
        return (0, 0, 0)

    def add_parents(self, user_id: str, parents_data: List[Dict[str, Any]]) -> Dict[Tuple[str, int], int]:
        """
        Add parent records to the parents table.
        Returns a mapping of (filename, parent_index) -> parent_id.
        """
        if not parents_data:
            return {}

        mapping: Dict[Tuple[str, int], int] = {}
        with transaction(self.engine) as conn:
            for p in parents_data:
                stmt = text("""
                    INSERT INTO parents (user_id, filename, page, parent_index, content)
                    VALUES (:user_id, :filename, :page, :parent_index, :content)
                    ON CONFLICT (user_id, filename, parent_index)
                    DO UPDATE SET content = EXCLUDED.content
                """)
                conn.execute(stmt, {
                    "user_id": user_id,
                    "filename": p["filename"],
                    "page": int(p["page"]),
                    "parent_index": int(p["parent_index"]),
                    "content": p["content"],
                })

            filenames = list({p["filename"] for p in parents_data})
            for fn in filenames:
                sel = text("""
                    SELECT parent_index, id
                    FROM parents
                    WHERE user_id = :uid AND filename = :fn
                """)
                rows = conn.execute(sel, {"uid": user_id, "fn": fn}).fetchall()
                for r in rows:
                    mapping[(fn, int(r[0]))] = int(r[1])

        return mapping

    def get_parents_by_ids(self, user_id: str, parent_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Retrieve parents by IDs for user_id."""
        clean_ids = [int(pid) for pid in parent_ids if pid is not None]
        if not clean_ids:
            return {}

        id_str = ",".join(str(i) for i in set(clean_ids))
        sql = text(f"""
            SELECT id, filename, page, parent_index, content
            FROM parents
            WHERE user_id = :uid AND id IN ({id_str})
        """)

        with get_connection(self.engine) as conn:
            rows = conn.execute(sql, {"uid": user_id}).fetchall()

        return {
            int(r[0]): {
                "id": int(r[0]),
                "filename": str(r[1]),
                "page": int(r[2]),
                "parent_index": int(r[3]),
                "content": str(r[4]),
            }
            for r in rows
        }

    def add_chunks(self, user_id: str, chunks: List[Chunk]) -> int:
        """Add chunks in batches of 500 within one transaction. ON CONFLICT DO NOTHING."""
        if not chunks:
            return 0

        BATCH_SIZE = 500
        total_inserted = 0

        with transaction(self.engine) as conn:
            for i in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[i : i + BATCH_SIZE]
                values_list = []
                for c in batch:
                    pid = c.parent_id
                    if pid is None and c.metadata and "parent_id" in c.metadata:
                        pid = c.metadata["parent_id"]
                    values_list.append({
                        "user_id": user_id,
                        "filename": c.filename,
                        "page": c.page,
                        "chunk_index": c.chunk_index,
                        "content": c.content,
                        "metadata": c.metadata or {},
                        "embedding": c.embedding,
                        "parent_id": pid,
                    })

                stmt = pg_insert(chunks_table).values(values_list)
                stmt = stmt.on_conflict_do_nothing(
                    index_elements=["user_id", "filename", "chunk_index"]
                )
                res = conn.execute(stmt)
                total_inserted += res.rowcount if res.rowcount and res.rowcount > 0 else len(batch)

        return total_inserted

    def search_dense(self, user_id: str, query_embedding: List[float], k: int) -> List[Hit]:
        """
        score = 1 - (embedding <=> query) with WHERE user_id = :uid ORDER BY embedding <=> query LIMIT k.
        Runs SET LOCAL hnsw.ef_search and iterative_scan if version >= 0.8.0.
        """
        if not query_embedding or k <= 0:
            return []

        vec_str = f"[{','.join(str(float(x)) for x in query_embedding)}]"

        with transaction(self.engine) as conn:
            # Set search parameters locally for this transaction
            conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(HNSW_EF_SEARCH)}"))
            ver = self._get_vector_extension_version(conn)
            if ver >= (0, 8, 0):
                conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))

            sql = text("""
                SELECT content, filename, page, chunk_index, metadata,
                       1 - (embedding <=> CAST(:query AS vector)) AS score,
                       parent_id
                FROM chunks
                WHERE user_id = :uid AND embedding IS NOT NULL
                ORDER BY embedding <=> CAST(:query AS vector)
                LIMIT :k
            """)

            rows = conn.execute(sql, {"uid": user_id, "query": vec_str, "k": k}).fetchall()

        hits = []
        for r in rows:
            meta = r[4]
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            hits.append(
                Hit(
                    content=r[0],
                    filename=r[1],
                    page=int(r[2]),
                    chunk_index=int(r[3]),
                    metadata=meta if isinstance(meta, dict) else {},
                    score=float(r[5]) if r[5] is not None else 0.0,
                    parent_id=int(r[6]) if r[6] is not None else None,
                )
            )
        return hits

    def search_sparse(self, user_id: str, question: str, k: int) -> List[Hit]:
        """
        Sparse full-text search:
        Extracts tokens, joins with ' | ' (OR), passes as bound parameter to to_tsquery,
        ranks with ts_rank_cd(tsv, query) where tsv @@ query AND user_id = :uid.
        """
        if not question or k <= 0:
            return []

        tokens = re.findall(r"\w+", question.lower())[:30]
        if not tokens:
            return []

        # Filter stopwords
        meaningful_tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]
        if not meaningful_tokens:
            return []

        tsquery_str = " | ".join(meaningful_tokens)

        sql = text(f"""
            SELECT content, filename, page, chunk_index, metadata,
                   ts_rank_cd(tsv, to_tsquery('{FTS_CONFIG}', :q)) AS score,
                   parent_id
            FROM chunks
            WHERE user_id = :uid AND tsv @@ to_tsquery('{FTS_CONFIG}', :q)
            ORDER BY score DESC
            LIMIT :k
        """)

        try:
            with get_connection(self.engine) as conn:
                rows = conn.execute(sql, {"uid": user_id, "q": tsquery_str, "k": k}).fetchall()
        except DBAPIError as e:
            logger.warning(f"Sparse search error for query '{question[:50]}': {e}")
            return []

        hits = []
        for r in rows:
            meta = r[4]
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            hits.append(
                Hit(
                    content=r[0],
                    filename=r[1],
                    page=int(r[2]),
                    chunk_index=int(r[3]),
                    metadata=meta if isinstance(meta, dict) else {},
                    score=float(r[5]) if r[5] is not None else 0.0,
                    parent_id=int(r[6]) if r[6] is not None else None,
                )
            )
        return hits

    def delete_document(self, user_id: str, filename: str) -> int:
        """Delete all chunks and parents for filename belonging to user_id."""
        with transaction(self.engine) as conn:
            stmt_chunks = text("DELETE FROM chunks WHERE user_id = :uid AND filename = :fn")
            res_chunks = conn.execute(stmt_chunks, {"uid": user_id, "fn": filename})
            stmt_parents = text("DELETE FROM parents WHERE user_id = :uid AND filename = :fn")
            conn.execute(stmt_parents, {"uid": user_id, "fn": filename})
            return res_chunks.rowcount if res_chunks.rowcount and res_chunks.rowcount > 0 else 0

    def get_chunks(
        self,
        user_id: str,
        filename: Optional[str] = None,
        page: Optional[int] = None,
    ) -> List[Chunk]:
        """Retrieve chunks filtered by user_id and optional filename / page, ordered by (page, chunk_index)."""
        clauses = ["user_id = :uid"]
        params: Dict[str, Any] = {"uid": user_id}

        if filename is not None:
            clauses.append("filename = :fn")
            params["fn"] = filename
        if page is not None:
            clauses.append("page = :page")
            params["page"] = page

        where_sql = " AND ".join(clauses)
        sql = text(f"""
            SELECT content, filename, page, chunk_index, metadata, parent_id
            FROM chunks
            WHERE {where_sql}
            ORDER BY page ASC, chunk_index ASC
        """)

        with get_connection(self.engine) as conn:
            rows = conn.execute(sql, params).fetchall()

        chunks: List[Chunk] = []
        for r in rows:
            meta = r[4]
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            chunks.append(
                Chunk(
                    content=r[0],
                    filename=r[1],
                    page=int(r[2]),
                    chunk_index=int(r[3]),
                    metadata=meta if isinstance(meta, dict) else {},
                    parent_id=int(r[5]) if r[5] is not None else None,
                )
            )
        return chunks

    def count(self, user_id: str, filename: Optional[str] = None) -> int:
        """Count chunks for user_id, optionally filtered by filename."""
        clauses = ["user_id = :uid"]
        params: Dict[str, Any] = {"uid": user_id}

        if filename is not None:
            clauses.append("filename = :fn")
            params["fn"] = filename

        where_sql = " AND ".join(clauses)
        sql = text(f"SELECT COUNT(*) FROM chunks WHERE {where_sql}")

        with get_connection(self.engine) as conn:
            return int(conn.execute(sql, params).scalar() or 0)

    def wipe_user(self, user_id: str) -> None:
        """Wipe all chunks and parents for a given user_id."""
        with transaction(self.engine) as conn:
            conn.execute(text("DELETE FROM chunks WHERE user_id = :uid"), {"uid": user_id})
            conn.execute(text("DELETE FROM parents WHERE user_id = :uid"), {"uid": user_id})
        from src.db import bump_library_version
        bump_library_version(user_id)
        logger.info(f"Wiped pgvector chunks for user '{user_id[:8]}'")
