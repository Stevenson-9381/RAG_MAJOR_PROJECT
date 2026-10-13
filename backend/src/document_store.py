"""
src/document_store.py — Per-User Document Registry (SQLAlchemy Core)
────────────────────────────────────────────────────────────────────
Manages document metadata per user in unified database layer.
"""

import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any

from sqlalchemy import select, update, delete, func
from src.db.engine import transaction, get_connection
from src.db.schema import documents


def register_document(
    user_id: str,
    filename: str,
    pages: int,
    chunks: int,
    size_kb: float = 0.0,
    images_described: int = 0,
) -> None:
    """Add or update a document entry in this user's registry."""
    now_iso = datetime.now(timezone.utc).isoformat()
    rounded_size = round(size_kb, 1)

    with transaction() as conn:
        existing = conn.execute(
            select(documents.c.id).where(
                documents.c.user_id == user_id,
                documents.c.filename == filename,
            )
        ).first()

        if existing:
            conn.execute(
                update(documents)
                .where(
                    documents.c.user_id == user_id,
                    documents.c.filename == filename,
                )
                .values(
                    uploaded_at=now_iso,
                    pages=pages,
                    chunks=chunks,
                    size_kb=rounded_size,
                    images_described=images_described,
                )
            )
            print(f"[DOCSTORE] User '{user_id[:8]}': updated '{filename}'")
        else:
            conn.execute(
                documents.insert().values(
                    id=str(uuid.uuid4()),
                    user_id=user_id,
                    filename=filename,
                    uploaded_at=now_iso,
                    pages=pages,
                    chunks=chunks,
                    size_kb=rounded_size,
                    images_described=images_described,
                )
            )
            print(f"[DOCSTORE] User '{user_id[:8]}': registered '{filename}'")


def get_all_documents(user_id: str) -> List[Dict[str, Any]]:
    """Return all documents for this user."""
    with get_connection() as conn:
        rows = conn.execute(
            select(
                documents.c.filename,
                documents.c.uploaded_at,
                documents.c.pages,
                documents.c.chunks,
                documents.c.size_kb,
                documents.c.images_described,
            )
            .where(documents.c.user_id == user_id)
            .order_by(documents.c.uploaded_at.asc())
        ).mappings().fetchall()

    return [
        {
            "filename": row["filename"],
            "uploaded_at": row["uploaded_at"],
            "pages": row["pages"],
            "chunks": row["chunks"],
            "size_kb": row["size_kb"],
            "images_described": row.get("images_described", 0) or 0,
        }
        for row in rows
    ]


def is_duplicate(user_id: str, filename: str) -> bool:
    """Check if this user already has a document with this filename."""
    with get_connection() as conn:
        row = conn.execute(
            select(documents.c.id).where(
                documents.c.user_id == user_id,
                documents.c.filename == filename,
            )
        ).first()
    return row is not None


def remove_document(user_id: str, filename: str) -> bool:
    """Remove a document from this user's registry."""
    with transaction() as conn:
        result = conn.execute(
            delete(documents).where(
                documents.c.user_id == user_id,
                documents.c.filename == filename,
            )
        )
    removed = (result.rowcount or 0) > 0
    if removed:
        print(f"[DOCSTORE] User '{user_id[:8]}': removed '{filename}'")
    return removed


def get_document_stats(user_id: str) -> dict:
    """Return summary statistics for this user's document library."""
    docs = get_all_documents(user_id)
    return {
        "total_documents": len(docs),
        "total_pages": sum(d.get("pages", 0) for d in docs),
        "total_chunks": sum(d.get("chunks", 0) for d in docs),
        "documents": docs,
    }
