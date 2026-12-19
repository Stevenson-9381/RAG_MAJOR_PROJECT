"""
src/ingest.py — High-Performance Per-User Ingestion Pipeline
────────────────────────────────────────────────────────────────────
Optimized for ultra-fast document reading, tabular chunking (Excel/CSV),
batched PyTorch embedding generation, embedding caching, incremental
FAISS indexing, and real-time SSE progress reporting.

Supports: .pdf, .docx, .pptx, .txt, .csv, .xlsx, .xls
"""

import os
import re
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import sys
if sys.platform == "win32":
    try:
        from pathlib import Path
        _torch_lib = Path(sys.executable).parent.parent / "Lib" / "site-packages" / "torch" / "lib"
        if _torch_lib.exists():
            os.add_dll_directory(str(_torch_lib))
    except Exception:
        pass

# Early PyTorch initialization on the main thread (Windows DLL loader requirement)
try:
    import torch  # noqa: F401
except (ImportError, OSError):
    pass

import time
import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, List, Dict, Any

from filelock import FileLock
import numpy as np
import pandas as pd
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from sqlalchemy import select
from src.db.engine import transaction, get_connection, get_engine
from src.db.schema import embedding_cache

from src.document_store import register_document
from src.config import (
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    EMBEDDING_BATCH_SIZE, TABULAR_ROWS_PER_CHUNK,
    CHUNKING_STRATEGY, PARENT_CHUNK_SIZE, PARENT_OVERLAP,
    CHILD_CHUNK_SIZE, CHILD_OVERLAP,
)
from src.logger import get_logger, log_event

logger = get_logger("INGEST")

BASE_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".csv", ".xlsx", ".xls"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

class _AllowedExtensionsSet(set):
    def __contains__(self, item):
        from src.config import MULTIMODAL_ENABLED
        if MULTIMODAL_ENABLED:
            return item in BASE_ALLOWED_EXTENSIONS or item in IMAGE_EXTENSIONS
        return item in BASE_ALLOWED_EXTENSIONS

    def __iter__(self):
        from src.config import MULTIMODAL_ENABLED
        if MULTIMODAL_ENABLED:
            return iter(BASE_ALLOWED_EXTENSIONS | IMAGE_EXTENSIONS)
        return iter(BASE_ALLOWED_EXTENSIONS)

    def __len__(self):
        from src.config import MULTIMODAL_ENABLED
        if MULTIMODAL_ENABLED:
            return len(BASE_ALLOWED_EXTENSIONS | IMAGE_EXTENSIONS)
        return len(BASE_ALLOWED_EXTENSIONS)

ALLOWED_EXTENSIONS = _AllowedExtensionsSet(BASE_ALLOWED_EXTENSIONS)

# Process-level singleton embedding model cache
_shared_embedding_model: Optional[HuggingFaceEmbeddings] = None
_embedding_model_lock = threading.Lock()

def get_user_index_path(user_id: str) -> str:
    """Return the FAISS index path for a specific user."""
    return f"vectorstore/{user_id}/faiss_index"


def get_user_lock(user_id: str) -> FileLock:
    """
    Return a FileLock for the user's vectorstore directory at vectorstore/{user_id}/.index.lock.
    Creates the user folder first if it does not exist (timeout 120 seconds).
    """
    user_dir = f"vectorstore/{user_id}"
    os.makedirs(user_dir, exist_ok=True)
    lock_path = os.path.join(user_dir, ".index.lock")
    return FileLock(lock_path, timeout=120)


def _get_cache_conn():
    """Compatibility helper returning a raw DBAPI connection from the SQLAlchemy engine."""
    return get_engine().raw_connection()


def _hash_text(text: str, model_name: Optional[str] = None) -> str:
    """Generate SHA-256 hash for chunk text keyed by EMBEDDING_MODEL."""
    m = model_name or EMBEDDING_MODEL
    key = f"{m}|{text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CachedHuggingFaceEmbeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        from src.cache.embedding_cache import embed_query_cached
        return embed_query_cached(text, embed_fn=super().embed_query, model_name=self.model_name)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Get or initialize process-wide singleton embedding model.
    Loaded once on app startup or first use.
    """
    global _shared_embedding_model
    if _shared_embedding_model is None:
        with _embedding_model_lock:
            if _shared_embedding_model is None:
                logger.info(f"[INGEST] Initializing shared embedding model ({EMBEDDING_MODEL})...")
                # Configure PyTorch CPU thread optimization
                try:
                    import torch
                    threads = max(1, os.cpu_count() or 4)
                    torch.set_num_threads(threads)
                except Exception:
                    pass

                base_model = CachedHuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True, "batch_size": EMBEDDING_BATCH_SIZE},
                )
                _shared_embedding_model = base_model
                logger.info("[INGEST] Shared embedding model loaded successfully.")
    return _shared_embedding_model


# ─── Per-format loaders ──────────────────────────────────────────────────────

OCR_TEXT_THRESHOLD = int(os.getenv("OCR_TEXT_THRESHOLD", 20))


def _ocr_page(file_path: str, page_num: int) -> Optional[str]:
    """Render PDF page to image and OCR with Tesseract."""
    try:
        import pytesseract
        from PIL import Image
        import fitz
    except ImportError:
        return None

    try:
        pdf_doc = fitz.open(file_path)
        page = pdf_doc[page_num]
        zoom = 300 / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img)
        pdf_doc.close()
        return text.strip()
    except Exception as e:
        logger.warning(f"OCR failed for page {page_num + 1}: {e}")
        return None


def _load_pdf(file_path: str) -> List[Document]:
    """Load PDF using PyMuPDFLoader with OCR fallback."""
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()
    ocr_count = 0
    tesseract_avail = True

    for i, doc in enumerate(docs):
        text_len = len(doc.page_content.strip())
        if text_len < OCR_TEXT_THRESHOLD and tesseract_avail:
            ocr_text = _ocr_page(file_path, i)
            if ocr_text is None:
                tesseract_avail = False
                continue
            if len(ocr_text) > text_len:
                doc.page_content = ocr_text
                doc.metadata["ocr"] = True
                ocr_count += 1

    logger.info(f"Loaded PDF: {len(docs)} pages ({ocr_count} OCR'd)")
    return docs


def _load_docx(file_path: str) -> List[Document]:
    """Load .docx file."""
    from langchain_community.document_loaders import Docx2txtLoader
    loader = Docx2txtLoader(file_path)
    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("page", 0)
    logger.info(f"Loaded DOCX: 1 section ({len(docs[0].page_content)} chars)")
    return docs


def _load_pptx(file_path: str) -> List[Document]:
    """Load .pptx file."""
    from pptx import Presentation
    prs = Presentation(file_path)
    docs = []
    for slide_idx, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    t = paragraph.text.strip()
                    if t:
                        texts.append(t)
        content = "\n".join(texts)
        if content:
            docs.append(Document(page_content=content, metadata={"page": slide_idx}))
    logger.info(f"Loaded PPTX: {len(docs)} slides")
    return docs


def _load_txt(file_path: str) -> List[Document]:
    """Load plain text file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="latin-1") as f:
            content = f.read()
    docs = [Document(page_content=content, metadata={"page": 0})]
    logger.info(f"Loaded TXT: 1 document ({len(content)} chars)")
    return docs


def _load_excel_or_csv(file_path: str) -> List[Document]:
    """
    High-Performance Tabular Loader for Excel (.xlsx, .xls) and CSV (.csv).
    
    Reads data into Pandas, groups rows into block chunks (e.g. 50 rows),
    and builds clean formatted tabular string representations with headers.
    
    This turns 7,000 to 100,000 rows into 100-500 rich, structured context chunks,
    achieving a 10x-50x ingestion speedup over single-row parsing!
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    t0 = time.time()

    if ext in (".xlsx", ".xls"):
        excel_file = pd.ExcelFile(file_path)
        sheet_docs = []
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(excel_file, sheet_name=sheet_name)
            if df.empty:
                continue
            sheet_docs.extend(_tabular_df_to_documents(df, source_label=f"Sheet: {sheet_name}"))
        elapsed = time.time() - t0
        logger.info(f"Loaded Excel '{path.name}': {len(sheet_docs)} block chunks created in {elapsed:.2f}s")
        return sheet_docs
    else:
        # CSV file
        try:
            df = pd.read_csv(file_path, encoding="utf-8")
        except (UnicodeDecodeError, pd.errors.ParserError):
            df = pd.read_csv(file_path, encoding="latin-1")
        
        docs = _tabular_df_to_documents(df, source_label="CSV Data")
        elapsed = time.time() - t0
        logger.info(f"Loaded CSV '{path.name}': {len(df)} rows -> {len(docs)} block chunks in {elapsed:.2f}s")
        return docs


def _tabular_df_to_documents(df: pd.DataFrame, source_label: str) -> List[Document]:
    """Convert pandas DataFrame rows into grouped tabular context Documents."""
    if df.empty:
        return []

    columns = [str(c).strip() for c in df.columns]
    header_str = " | ".join(columns)
    total_rows = len(df)
    block_size = TABULAR_ROWS_PER_CHUNK
    docs = []

    for start_idx in range(0, total_rows, block_size):
        end_idx = min(start_idx + block_size, total_rows)
        block_df = df.iloc[start_idx:end_idx]

        row_lines = []
        for row_num, (_, row) in enumerate(block_df.iterrows(), start=start_idx + 1):
            val_strs = [str(val) if pd.notna(val) else "" for val in row.values]
            row_lines.append(f"Row {row_num}: " + " | ".join(f"{col}: {val}" for col, val in zip(columns, val_strs)))

        chunk_text = f"[{source_label} | Rows {start_idx+1}-{end_idx} of {total_rows}]\n"
        chunk_text += f"Columns: {header_str}\n" + "─"*50 + "\n" + "\n".join(row_lines)

        docs.append(
            Document(
                page_content=chunk_text,
                metadata={
                    "page": start_idx // block_size,
                    "row_start": start_idx + 1,
                    "row_end": end_idx,
                    "is_tabular": True,
                },
            )
        )

    return docs


def _load_image_file(file_path: str) -> List[Document]:
    """Load standalone image file (.png, .jpg, .jpeg) as a placeholder document."""
    return [Document(page_content="", metadata={"page": 1, "is_image_file": True})]


# ─── Dispatcher ───────────────────────────────────────────────────────────────

_LOADERS = {
    ".pdf":  _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".txt":  _load_txt,
    ".csv":  _load_excel_or_csv,
    ".xlsx": _load_excel_or_csv,
    ".xls":  _load_excel_or_csv,
    ".png":  _load_image_file,
    ".jpg":  _load_image_file,
    ".jpeg": _load_image_file,
}


def load_document(file_path: str) -> List[Document]:
    """Load document dispatching to format loader."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type: '{ext}'. Supported: {supported}")

    loader_fn = _LOADERS.get(ext)
    if loader_fn is None:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type: '{ext}'. Supported: {supported}")

    return loader_fn(str(path))


def enrich_metadata(documents: List[Document], original_filename: str) -> List[Document]:
    """Attach clean metadata to documents."""
    upload_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    total_pages = len(documents)
    for doc in documents:
        doc.metadata["source"] = original_filename
        doc.metadata["upload_time"] = upload_time
        doc.metadata["total_pages"] = total_pages
    return documents


def _extract_heading_path(text: str) -> Optional[str]:
    """Extract first Markdown or Section heading from chunk text, or None."""
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip() or None
        if re.match(r"^(?:Section\s+\d+|Chapter\s+\d+|\d+\.\s+[A-Z])", s):
            return s[:120]
    return None


def chunk_documents(documents: List[Document], strategy: Optional[str] = None) -> List[Document]:
    """
    Split non-tabular, non-image documents into chunks according to active CHUNKING_STRATEGY.
    Tabular documents and image descriptions pass through untouched (parent_id=None).
    """
    active_strategy = strategy or CHUNKING_STRATEGY
    image_docs = [d for d in documents if d.metadata.get("type") == "image_description"]
    tabular_docs = [d for d in documents if d.metadata.get("is_tabular", False) and d.metadata.get("type") != "image_description"]
    narrative_docs = [
        d for d in documents
        if not d.metadata.get("is_tabular", False)
        and d.metadata.get("type") != "image_description"
        and not d.metadata.get("is_image_file", False)
        and d.page_content.strip()
    ]

    chunks: List[Document] = []
    for td in tabular_docs:
        td_meta = dict(td.metadata or {})
        td_meta["parent_id"] = None
        chunks.append(Document(page_content=td.page_content, metadata=td_meta))

    for im in image_docs:
        im_meta = dict(im.metadata or {})
        im_meta["parent_id"] = None
        chunks.append(Document(page_content=im.page_content, metadata=im_meta))

    if narrative_docs:
        if active_strategy == "parent_child":
            parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=PARENT_CHUNK_SIZE,
                chunk_overlap=PARENT_OVERLAP,
                separators=["\n\n\n", "\n\n", "\n", ". ", "; ", ": ", " ", ""],
                length_function=len,
            )
            child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHILD_CHUNK_SIZE,
                chunk_overlap=CHILD_OVERLAP,
                separators=["\n\n\n", "\n\n", "\n", ". ", "; ", ": ", " ", ""],
                length_function=len,
            )

            parent_counts: Dict[str, int] = {}
            child_chunks: List[Document] = []

            for page_doc in narrative_docs:
                src = page_doc.metadata.get("source", "unknown")
                page_num = page_doc.metadata.get("page", 0)

                parent_texts = parent_splitter.split_text(page_doc.page_content)
                for p_text in parent_texts:
                    if not p_text.strip():
                        continue
                    parent_counts[src] = parent_counts.get(src, 0) + 1
                    p_idx = parent_counts[src]

                    child_texts = child_splitter.split_text(p_text)
                    cursor = 0
                    for c_text in child_texts:
                        if not c_text.strip():
                            continue
                        pos = page_doc.page_content.find(c_text, cursor)
                        if pos == -1:
                            pos = page_doc.page_content.find(c_text)
                        char_start = max(0, pos)
                        char_end = char_start + len(c_text)
                        if pos != -1:
                            cursor = pos + 1
                        c_meta = dict(page_doc.metadata)
                        c_meta["source"] = src
                        c_meta["page"] = page_num
                        c_meta["parent_index"] = p_idx
                        c_meta["parent_content"] = p_text
                        c_meta["parent_id"] = None
                        c_meta["char_start"] = char_start
                        c_meta["char_end"] = char_end
                        child_chunks.append(Document(page_content=c_text, metadata=c_meta))

            chunks.extend(child_chunks)
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n\n\n", "\n\n", "\n", ". ", "; ", ": ", " ", ""],
                length_function=len,
                add_start_index=True,
            )
            chunks.extend(splitter.split_documents(narrative_docs))

    # Assign chunk indices & structured citation metadata
    source_counts: Dict[str, int] = {}
    for chunk in chunks:
        src = str(chunk.metadata.get("source", "unknown"))
        source_counts[src] = source_counts.get(src, 0) + 1
        c_idx = source_counts[src]
        page_0 = int(chunk.metadata.get("page", 0) or 0)
        page_number = page_0 + 1
        char_start = int(chunk.metadata.get("char_start", chunk.metadata.get("start_index", 0)) or 0)
        char_end = int(chunk.metadata.get("char_end") or (char_start + len(chunk.page_content)))
        chunk.metadata["chunk_index"] = c_idx
        chunk.metadata["doc_id"] = src
        chunk.metadata["page_number"] = page_number
        chunk.metadata["char_start"] = char_start
        chunk.metadata["char_end"] = char_end
        chunk.metadata["chunk_id"] = f"{src}:p{page_number}:c{c_idx}"
        chunk.metadata["heading_path"] = _extract_heading_path(chunk.page_content)

    logger.info(f"Chunking complete ({active_strategy}): {len(chunks)} total chunks created.")
    return chunks


def append_to_user_index(
    user_id: str,
    chunks: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> int:
    """
    Append new document chunks to user's FAISS index with caching and progress events.
    """
    index_path = get_user_index_path(user_id)
    os.makedirs(index_path, exist_ok=True)

    if progress_callback:
        progress_callback("Embedding...", 0.60)

    t0 = time.time()
    logger.info(f"Embedding {len(chunks)} chunks for user '{user_id[:8]}'")
    
    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]

    # Check embedding cache via SQLAlchemy
    cached_embeddings: Dict[str, list] = {}

    model_name = getattr(embedding_model, "model_name", EMBEDDING_MODEL)
    text_hashes = [_hash_text(t, model_name) for t in texts]

    # Look up all hashes in batched queries (max 500 hashes per query)
    unique_hashes = list(set(text_hashes))
    BATCH_SIZE = 500
    with get_connection() as db_conn:
        for i in range(0, len(unique_hashes), BATCH_SIZE):
            batch = unique_hashes[i : i + BATCH_SIZE]
            stmt = select(embedding_cache.c.hash, embedding_cache.c.embedding).where(
                embedding_cache.c.hash.in_(batch)
            )
            for h, emb_bytes in db_conn.execute(stmt).fetchall():
                try:
                    if emb_bytes is not None:
                        cached_embeddings[h] = np.frombuffer(bytes(emb_bytes), dtype=np.float32).tolist()
                except Exception:
                    pass

    hits = sum(1 for h in text_hashes if h in cached_embeddings)
    misses = len(text_hashes) - hits
    log_event("INGEST", "embedding_cache", hits=hits, misses=misses)
    logger.info(
        f"Embedding cache: {hits} hits, {misses} misses ({hits / len(texts) * 100:.1f}% hit rate)"
        if texts else "Embedding cache: 0 chunks"
    )

    # Encode only unique chunks NOT found in cache
    unique_uncached: Dict[str, str] = {}
    for t, h in zip(texts, text_hashes):
        if h not in cached_embeddings and h not in unique_uncached:
            unique_uncached[h] = t

    if unique_uncached:
        uncached_hashes = list(unique_uncached.keys())
        to_encode = [unique_uncached[h] for h in uncached_hashes]

        if hasattr(embedding_model, "client") and hasattr(embedding_model.client, "encode"):
            new_embs = embedding_model.client.encode(
                to_encode,
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()
        else:
            new_embs = embedding_model.embed_documents(to_encode)

        now_str = datetime.now(timezone.utc).isoformat()
        with transaction() as db_conn:
            for h, emb in zip(uncached_hashes, new_embs):
                cached_embeddings[h] = emb
                emb_bytes = np.asarray(emb, dtype=np.float32).tobytes()
                exists = db_conn.execute(
                    select(embedding_cache.c.hash).where(embedding_cache.c.hash == h)
                ).first()
                if not exists:
                    db_conn.execute(
                        embedding_cache.insert().values(
                            hash=h,
                            embedding=emb_bytes,
                            created_at=now_str,
                        )
                    )

    # Rebuild the full embedding list in the original chunk order
    embeddings = [cached_embeddings[h] for h in text_hashes]
    embed_ms = (time.time() - t0) * 1000

    from src.config import VECTOR_BACKEND
    if VECTOR_BACKEND == "pgvector":
        if progress_callback:
            progress_callback("Building Index...", 0.85)

        from src.vectorstores import get_vector_store
        from src.vectorstores.base import Chunk
        store = get_vector_store("pgvector")

        # Ingest parents if chunks were produced by parent_child strategy
        parents_to_insert = []
        seen_p = set()
        for doc in chunks:
            p_idx = doc.metadata.get("parent_index")
            p_content = doc.metadata.get("parent_content")
            src_fn = str(doc.metadata.get("source", ""))
            if p_idx is not None and p_content and (src_fn, p_idx) not in seen_p:
                seen_p.add((src_fn, p_idx))
                parents_to_insert.append({
                    "filename": src_fn,
                    "page": int(doc.metadata.get("page", 0)),
                    "parent_index": int(p_idx),
                    "content": p_content,
                })

        if parents_to_insert:
            parent_id_map = store.add_parents(user_id=user_id, parents_data=parents_to_insert)
            for doc in chunks:
                p_idx = doc.metadata.get("parent_index")
                src_fn = str(doc.metadata.get("source", ""))
                if p_idx is not None and (src_fn, p_idx) in parent_id_map:
                    doc.metadata["parent_id"] = parent_id_map[(src_fn, p_idx)]

        chunk_objs = []
        for doc, emb in zip(chunks, embeddings):
            meta = doc.metadata or {}
            chunk_objs.append(
                Chunk(
                    content=doc.page_content,
                    filename=str(meta.get("source", "")),
                    page=int(meta.get("page", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata=meta,
                    embedding=emb,
                    parent_id=meta.get("parent_id"),
                )
            )

        store.add_chunks(user_id=user_id, chunks=chunk_objs)

        if progress_callback:
            progress_callback("Saving...", 0.95)

        logger.info(f"Indexed {len(chunks)} chunks in pgvector in {embed_ms:.0f} ms")
        return len(chunks)

    text_embeddings = list(zip(texts, embeddings))
    new_vs = FAISS.from_embeddings(text_embeddings, embedding_model, metadatas=metadatas)

    if progress_callback:
        progress_callback("Building Index...", 0.85)

    lock = get_user_lock(user_id)
    with lock:
        index_file = os.path.join(index_path, "index.faiss")
        if os.path.exists(index_file):
            logger.info("Existing FAISS index found — merging...")
            existing_vs = FAISS.load_local(
                index_path, embedding_model,
                allow_dangerous_deserialization=True,
            )
            existing_vs.merge_from(new_vs)
            existing_vs.save_local(index_path)
        else:
            new_vs.save_local(index_path)
            logger.info("Fresh FAISS index created.")

        from src.retriever import invalidate_user_cache
        invalidate_user_cache(user_id)

    if progress_callback:
        progress_callback("Saving...", 0.95)

    logger.info(f"Indexed {len(chunks)} chunks in {embed_ms:.0f} ms")
    return len(chunks)


def run_ingestion(
    file_path: str,
    user_id: str,
    original_filename: Optional[str] = None,
    analyze_images: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Master Ingestion Pipeline with stage callbacks, metrics logging, tabular optimization,
    and multimodal vision analysis.
    """
    display_name = original_filename or Path(file_path).name
    file_size_kb = Path(file_path).stat().st_size / 1024
    ext = Path(file_path).suffix.lower()
    t_start = time.time()

    logger.info(f"Starting ingestion: user='{user_id[:8]}' file='{display_name}' ({file_size_kb:.1f} KB)")

    from src.config import MULTIMODAL_ENABLED, PII_MASKING

    # Standalone image check: reject if analysis is skipped (PII mode or disabled)
    if ext in IMAGE_EXTENSIONS:
        if not (MULTIMODAL_ENABLED and analyze_images is not False and PII_MASKING == "off"):
            raise ValueError(
                f"Image analysis is skipped or disabled for '{display_name}' (PII_MASKING='{PII_MASKING}'). "
                "Standalone image files require active multimodal vision analysis."
            )

    multimodal_active = False
    pii_warning = False
    if MULTIMODAL_ENABLED and analyze_images is not False:
        if PII_MASKING in ("cloud", "always"):
            pii_warning = True
            logger.warning(
                f"PII_MASKING is set to '{PII_MASKING}'. Skipping multimodal image analysis for '{display_name}' "
                "to prevent sending images to cloud LLM provider."
            )
        else:
            multimodal_active = True

    if progress_callback:
        progress_callback("Reading...", 0.15)

    documents = load_document(file_path)
    documents = enrich_metadata(documents, display_name)

    images_found_count = 0
    images_described_count = 0
    images_skipped_count = 0
    images_failed_count = 0
    vision_calls_count = 0
    vision_cache_hits_count = 0

    if multimodal_active:
        if progress_callback:
            progress_callback("Analyzing images...", 0.25)
        ocr_pages = {doc.metadata.get("page", 0) for doc in documents if doc.metadata.get("ocr")}
        from src.multimodal.extractor import extract_images
        from src.multimodal.describer import describe_images

        extracted_images, skipped_images = extract_images(file_path, display_name, ocr_pages=ocr_pages)
        images_found_count = len(extracted_images) + skipped_images
        images_skipped_count = skipped_images

        if extracted_images:
            desc_res = describe_images(extracted_images)
            described_list = desc_res["described"]
            images_failed_count = desc_res["failed_count"]
            vision_calls_count = desc_res.get("api_calls", 0)
            vision_cache_hits_count = desc_res.get("cache_hits", 0)
            images_described_count = len(described_list)

            total_pages_count = len(documents) if documents else 1
            for desc_obj in described_list:
                img_doc = Document(
                    page_content=desc_obj.chunk_text,
                    metadata={
                        "source": display_name,
                        "page": desc_obj.item.page,
                        "type": "image_description",
                        "image_index": desc_obj.item.index,
                        "total_pages": total_pages_count,
                    },
                )
                documents.append(img_doc)

    if progress_callback:
        progress_callback("Chunking...", 0.35)

    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError(
            f"No extractable text found in '{display_name}'. "
            "If this document contains scanned images, OCR is required."
        )

    embedding_model = get_embedding_model()

    total_chunks = append_to_user_index(
        user_id=user_id,
        chunks=chunks,
        embedding_model=embedding_model,
        progress_callback=progress_callback,
    )

    register_document(
        user_id=user_id,
        filename=display_name,
        pages=len(documents),
        chunks=total_chunks,
        size_kb=file_size_kb,
        images_described=images_described_count,
    )

    total_seconds = round(time.time() - t_start, 2)
    logger.info(
        f"Ingestion complete: '{display_name}' in {total_seconds}s "
        f"({len(documents)} pages, {total_chunks} chunks, {images_described_count} images described)"
    )

    if progress_callback:
        progress_callback("Complete", 1.0)

    return {
        "status": "success",
        "file": display_name,
        "pages": len(documents),
        "chunks": total_chunks,
        "elapsed_seconds": total_seconds,
        "images_found": images_found_count,
        "images_described": images_described_count,
        "images_skipped": images_skipped_count,
        "images_failed": images_failed_count,
        "vision_calls": vision_calls_count,
        "vision_cache_hits": vision_cache_hits_count,
        "pii_warning": pii_warning,
    }


def remove_document_from_index(user_id: str, filename: str) -> int:
    """
    Remove all chunks matching `filename` from the user's FAISS index.
    Rebuilds the index from the remaining chunks by reading all docstore entries
    whose source != filename, re-using cached embeddings from the embedding cache,
    and saving the updated index. If no chunks remain, removes the index directory.
    Uses the per-user file lock. Invalidate retriever cache upon completion.
    Returns the number of removed chunks.
    """
    from src.config import VECTOR_BACKEND
    if VECTOR_BACKEND == "pgvector":
        from src.vectorstores import get_vector_store
        store = get_vector_store("pgvector")
        removed = store.delete_document(user_id, filename)
        logger.info(f"User '{user_id[:8]}': deleted {removed} chunks from pgvector for '{filename}'.")
        return removed

    import shutil
    index_path = get_user_index_path(user_id)
    faiss_file = os.path.join(index_path, "index.faiss")
    if not os.path.exists(faiss_file):
        return 0

    embedding_model = get_embedding_model()
    lock = get_user_lock(user_id)
    with lock:
        existing_vs = FAISS.load_local(
            index_path,
            embedding_model,
            allow_dangerous_deserialization=True,
        )

        remaining_docs: List[Document] = []
        removed_count = 0
        for doc in existing_vs.docstore._dict.values():
            meta = doc.metadata or {}
            if meta.get("source") == filename:
                removed_count += 1
            else:
                remaining_docs.append(doc)

        if not remaining_docs:
            shutil.rmtree(index_path, ignore_errors=True)
            logger.info(f"User '{user_id[:8]}': all chunks removed, deleted FAISS index directory.")
        else:
            texts = [d.page_content for d in remaining_docs]
            metadatas = [d.metadata for d in remaining_docs]
            text_hashes = [_hash_text(t) for t in texts]

            cached_embeddings: Dict[str, List[float]] = {}
            with get_connection() as db_conn:
                for i in range(0, len(text_hashes), 500):
                    batch = text_hashes[i:i + 500]
                    stmt = select(embedding_cache.c.hash, embedding_cache.c.embedding).where(
                        embedding_cache.c.hash.in_(batch)
                    )
                    for h, emb_bytes in db_conn.execute(stmt).fetchall():
                        try:
                            if emb_bytes is not None:
                                cached_embeddings[h] = np.frombuffer(bytes(emb_bytes), dtype=np.float32).tolist()
                        except Exception:
                            pass

            missing = [t for t, h in zip(texts, text_hashes) if h not in cached_embeddings]
            if missing:
                if hasattr(embedding_model, "client") and hasattr(embedding_model.client, "encode"):
                    new_embs = embedding_model.client.encode(
                        missing,
                        batch_size=EMBEDDING_BATCH_SIZE,
                        show_progress_bar=False,
                        normalize_embeddings=True,
                    ).tolist()
                else:
                    new_embs = embedding_model.embed_documents(missing)
                for t, emb in zip(missing, new_embs):
                    h = _hash_text(t)
                    cached_embeddings[h] = emb

            embeddings = [cached_embeddings[h] for h in text_hashes]
            text_embeddings = list(zip(texts, embeddings))
            rebuilt_vs = FAISS.from_embeddings(text_embeddings, embedding_model, metadatas=metadatas)
            rebuilt_vs.save_local(index_path)
            logger.info(
                f"User '{user_id[:8]}': rebuilt FAISS index with {len(remaining_docs)} remaining chunks (removed {removed_count})."
            )

        from src.retriever import invalidate_user_cache
        invalidate_user_cache(user_id)

    return removed_count

