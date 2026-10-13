#!/usr/bin/env python3
"""
scripts/migrate_faiss_to_pg.py — Migrate FAISS Indices to pgvector Chunks Table
─────────────────────────────────────────────────────────────────────────────
Walks user folders in vectorstore, loads each FAISS index, extracts chunks
and vector embeddings (via index.reconstruct or embedding cache fallback),
and inserts them into the pgvector chunks table.

Idempotent: Uses ON CONFLICT DO NOTHING on (user_id, filename, chunk_index).
Safe: Never deletes or modifies the source FAISS files.
"""

from __future__ import annotations
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional

# Ensure backend directory is in sys.path
backend_dir = Path(__file__).resolve().parent
if (backend_dir / "src").exists():
    sys.path.insert(0, str(backend_dir))
elif (backend_dir.parent / "backend" / "src").exists():
    sys.path.insert(0, str(backend_dir.parent / "backend"))
elif (backend_dir / "backend" / "src").exists():
    sys.path.insert(0, str(backend_dir / "backend"))

from langchain_community.vectorstores import FAISS
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config import DATABASE_URL, EMBEDDING_MODEL
from src.db.engine import get_engine, transaction
from src.db.schema import chunks as chunks_table
from src.ingest import get_embedding_model, _hash_text
from src.db.schema import embedding_cache
import numpy as np


def migrate_faiss_to_pg(
    vectorstore_dir: str = "vectorstore",
    dry_run: bool = False,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    db_url = database_url or DATABASE_URL
    if not (db_url.startswith("postgresql://") or db_url.startswith("postgresql+psycopg://")):
        raise ValueError(
            f"migrate_faiss_to_pg requires a PostgreSQL DATABASE_URL, got: {db_url}"
        )

    engine = get_engine(db_url)
    model = get_embedding_model()

    vs_path = Path(vectorstore_dir)
    if not vs_path.exists():
        print(f"[MIGRATE] Vectorstore directory '{vectorstore_dir}' not found.")
        return {"users": 0, "total_read": 0, "total_inserted": 0, "total_skipped": 0}

    # Find all user directories containing faiss_index
    user_dirs = []
    for item in sorted(vs_path.iterdir()):
        if item.is_dir() and not item.name.startswith("."):
            idx_file = item / "faiss_index" / "index.faiss"
            if not idx_file.exists():
                idx_file = item / "index.faiss"
            if idx_file.exists():
                user_dirs.append((item.name, idx_file.parent))

    print(f"[MIGRATE] Found {len(user_dirs)} user FAISS indices in '{vectorstore_dir}'.")
    if dry_run:
        print("[MIGRATE] Running in DRY-RUN mode. No rows will be written to the database.\n")

    total_read = 0
    total_inserted = 0
    total_skipped = 0
    per_user_summary = {}

    for user_id, idx_folder in user_dirs:
        print(f"\nProcessing user '{user_id}' from {idx_folder}...")
        try:
            vs = FAISS.load_local(
                str(idx_folder),
                model,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            print(f"  [ERROR] Failed to load FAISS index for {user_id}: {e}")
            continue

        index = vs.index
        docstore = vs.docstore
        index_to_id = getattr(vs, "index_to_docstore_id", {})

        user_read = 0
        user_inserted = 0
        user_skipped = 0
        chunks_to_insert = []

        for i, doc_id in sorted(index_to_id.items(), key=lambda x: int(x[0])):
            user_read += 1
            doc = docstore.search(doc_id)
            if not doc:
                continue

            # Extract embedding vector
            vec: Optional[List[float]] = None
            try:
                vec = index.reconstruct(int(i)).tolist()
            except Exception:
                # Reconstruct fallback: check embedding cache or embed
                text_hash = _hash_text(doc.page_content, getattr(model, "model_name", EMBEDDING_MODEL))
                with engine.connect() as conn:
                    row = conn.execute(
                        text("SELECT embedding FROM embedding_cache WHERE hash = :h"),
                        {"h": text_hash},
                    ).first()
                    if row and row[0]:
                        vec = np.frombuffer(bytes(row[0]), dtype=np.float32).tolist()
                if vec is None:
                    vec = model.embed_query(doc.page_content)

            meta = dict(doc.metadata or {})
            filename = str(meta.get("source", "unknown"))
            raw_page = meta.get("page", 0)
            try:
                page = int(raw_page)
            except (ValueError, TypeError):
                page = 0
            raw_chunk = meta.get("chunk_index", int(i))
            try:
                chunk_index = int(raw_chunk)
            except (ValueError, TypeError):
                chunk_index = int(i)

            chunks_to_insert.append({
                "user_id": user_id,
                "filename": filename,
                "page": page,
                "chunk_index": chunk_index,
                "content": doc.page_content,
                "metadata": meta,
                "embedding": vec,
            })

        total_read += user_read

        # Check existing chunks in database for idempotency count
        with engine.connect() as conn:
            existing_rows = conn.execute(
                text("SELECT filename, chunk_index FROM chunks WHERE user_id = :uid"),
                {"uid": user_id},
            ).fetchall()
            existing_keys = {(r[0], int(r[1])) for r in existing_rows}

        new_chunks = [
            c for c in chunks_to_insert
            if (c["filename"], c["chunk_index"]) not in existing_keys
        ]
        user_skipped = len(chunks_to_insert) - len(new_chunks)
        user_inserted = len(new_chunks)

        if not dry_run and new_chunks:
            BATCH_SIZE = 500
            with transaction(engine) as conn:
                for b_start in range(0, len(new_chunks), BATCH_SIZE):
                    batch = new_chunks[b_start : b_start + BATCH_SIZE]
                    stmt = pg_insert(chunks_table).values(batch)
                    stmt = stmt.on_conflict_do_nothing(
                        index_elements=["user_id", "filename", "chunk_index"]
                    )
                    conn.execute(stmt)

        total_inserted += user_inserted if not dry_run else 0
        total_skipped += user_skipped if not dry_run else len(chunks_to_insert)

        # Verify count in database
        final_db_count = len(existing_keys) + (user_inserted if not dry_run else 0)
        per_user_summary[user_id] = {
            "read": user_read,
            "inserted": user_inserted if not dry_run else 0,
            "skipped": user_skipped if not dry_run else user_read,
            "total_in_pg": final_db_count,
        }
        print(f"  -> Read: {user_read}, Inserted: {user_inserted if not dry_run else 0}, "
              f"Skipped: {user_skipped if not dry_run else user_read}, Total in PG: {final_db_count}")

    print("\n" + "="*70)
    print("  FAISS TO PGVECTOR MIGRATION SUMMARY")
    print("="*70)
    print(f"Total FAISS chunks read:     {total_read}")
    print(f"Total chunks inserted to PG: {total_inserted}")
    print(f"Total chunks skipped:        {total_skipped}")
    print("="*70)

    return {
        "users": len(user_dirs),
        "total_read": total_read,
        "total_inserted": total_inserted,
        "total_skipped": total_skipped,
        "per_user": per_user_summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Migrate FAISS indices to pgvector chunks table.")
    parser.add_argument("--vectorstore-dir", type=str, default="vectorstore", help="Path to vectorstore directory")
    parser.add_argument("--dry-run", action="store_true", help="Inspect without modifying database")
    parser.add_argument("--database-url", type=str, default=None, help="PostgreSQL connection URL")
    args = parser.parse_args()

    migrate_faiss_to_pg(
        vectorstore_dir=args.vectorstore_dir,
        dry_run=args.dry_run,
        database_url=args.database_url,
    )


if __name__ == "__main__":
    main()
