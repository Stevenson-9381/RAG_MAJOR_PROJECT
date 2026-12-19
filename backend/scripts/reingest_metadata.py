"""
scripts/reingest_metadata.py — Backfill citation metadata on existing FAISS indexes
without dropping user data.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from langchain_community.vectorstores import FAISS
from src.ingest import get_embedding_model, _extract_heading_path


def backfill_user_index(user_dir: Path, embeddings) -> int:
    index_dir = user_dir / "faiss_index"
    if not (index_dir / "index.faiss").exists():
        return 0
    vs = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
    updated = 0
    source_counts = {}
    for doc in vs.docstore._dict.values():
        meta = doc.metadata
        src = str(meta.get("source", "unknown"))
        source_counts[src] = source_counts.get(src, 0) + 1
        c_idx = int(meta.get("chunk_index") or source_counts[src])
        page_0 = int(meta.get("page", 0) or 0)
        page_number = int(meta.get("page_number") or (page_0 + 1))
        char_start = int(meta.get("char_start", meta.get("start_index", 0)) or 0)
        char_end = int(meta.get("char_end") or (char_start + len(doc.page_content)))
        meta.setdefault("doc_id", src)
        meta.setdefault("page_number", page_number)
        meta.setdefault("char_start", char_start)
        meta.setdefault("char_end", char_end)
        meta.setdefault("chunk_id", f"{src}:p{page_number}:c{c_idx}")
        if "heading_path" not in meta:
            meta["heading_path"] = _extract_heading_path(doc.page_content)
        updated += 1
    vs.save_local(str(index_dir))
    return updated


def main() -> None:
    embeddings = get_embedding_model()
    vs_root = BACKEND_DIR / "vectorstore"
    total = 0
    for child in sorted(vs_root.iterdir()):
        if child.is_dir() and (child / "faiss_index" / "index.faiss").exists():
            n = backfill_user_index(child, embeddings)
            print(f"[REINGEST] {child.name}: updated {n} chunks")
            total += n
    print(f"[REINGEST] Done. Total chunks updated: {total}")


if __name__ == "__main__":
    main()
