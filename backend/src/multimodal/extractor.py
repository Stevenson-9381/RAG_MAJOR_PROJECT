"""
src/multimodal/extractor.py — Image Extraction from Documents
──────────────────────────────────────────────────────────────
Extracts images from PDFs (PyMuPDF), DOCX (word/media/), PPTX (python-pptx),
and standalone images (.png, .jpg, .jpeg).

Enforces size filters, deduplication by SHA-256, RGB JPEG normalization,
longest-side resizing (VISION_MAX_SIDE_PX), quality step-down to fit API
payload limits, and per-document image caps (VISION_MAX_IMAGES_PER_DOC).
"""

from __future__ import annotations

import io
import os
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Set, Optional

from PIL import Image

from src.config import (
    VISION_MIN_SIDE_PX,
    VISION_MIN_AREA_PX,
    VISION_RENDER_DPI,
    VISION_MAX_SIDE_PX,
    VISION_MAX_IMAGES_PER_DOC,
)
from src.logger import get_logger

logger = get_logger("MULTIMODAL_EXTRACTOR")

# 20MB limit from Groq docs; 15MB safe threshold for raw image data to fit base64 request
MAX_GROQ_BASE64_BYTES = 15 * 1024 * 1024


@dataclass
class ImageItem:
    filename: str
    page: int
    index: int
    bytes: bytes
    width: int
    height: int
    source_kind: str


def normalize_and_compress_image(raw_bytes: bytes) -> Optional[Tuple[bytes, int, int]]:
    """
    Convert raw image bytes to RGB JPEG, resize so longest side is at most
    VISION_MAX_SIDE_PX, and lower quality if needed to fit API payload limits.
    Returns (jpeg_bytes, width, height) or None if unparseable.
    """
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = img.convert("RGB")
            orig_w, orig_h = img.size

            if max(orig_w, orig_h) > VISION_MAX_SIDE_PX:
                img.thumbnail((VISION_MAX_SIDE_PX, VISION_MAX_SIDE_PX), Image.Resampling.LANCZOS)

            final_w, final_h = img.size

            # Encode as JPEG, stepping down quality if necessary
            for quality in (85, 65, 45, 25):
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality)
                b = buf.getvalue()
                if len(b) * 1.35 < MAX_GROQ_BASE64_BYTES:
                    return b, final_w, final_h

            return b, final_w, final_h
    except Exception as e:
        logger.warning(f"Failed to normalize image: {e}")
        return None


def extract_images(
    file_path: str,
    original_filename: Optional[str] = None,
    ocr_pages: Optional[Set[int]] = None,
) -> Tuple[List[ImageItem], int]:
    """
    Extract, deduplicate, filter, and normalize images from a document.

    Args:
        file_path: Absolute or relative path to file.
        original_filename: User-facing file name.
        ocr_pages: Set of 0-based page numbers that already underwent OCR fallback.

    Returns:
        (kept_images, skipped_count)
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    fname = original_filename or path.name

    ocr_set = ocr_pages or set()
    raw_items: List[Tuple[int, bytes, int, int, str]] = []

    if ext == ".pdf":
        raw_items = _extract_from_pdf(str(path), ocr_set)
    elif ext == ".docx":
        raw_items = _extract_from_docx(str(path))
    elif ext == ".pptx":
        raw_items = _extract_from_pptx(str(path))
    elif ext in (".png", ".jpg", ".jpeg"):
        raw_items = _extract_from_standalone(str(path))
    else:
        return [], 0

    # In-document deduplication by SHA-256 of raw image bytes
    seen_hashes: Set[str] = set()
    deduped_candidates: List[Tuple[int, bytes, int, int, str]] = []

    for page, img_bytes, w, h, kind in raw_items:
        h_val = hashlib.sha256(img_bytes).hexdigest()
        if h_val in seen_hashes:
            continue
        seen_hashes.add(h_val)
        deduped_candidates.append((page, img_bytes, w, h, kind))

    # Normalize each candidate image to RGB JPEG
    normalized_items: List[ImageItem] = []
    for idx, (page, img_bytes, _, _, kind) in enumerate(deduped_candidates, start=1):
        res = normalize_and_compress_image(img_bytes)
        if res is None:
            continue
        norm_bytes, norm_w, norm_h = res
        normalized_items.append(
            ImageItem(
                filename=fname,
                page=page,
                index=idx,
                bytes=norm_bytes,
                width=norm_w,
                height=norm_h,
                source_kind=kind,
            )
        )

    total_extracted = len(normalized_items)

    # Enforce VISION_MAX_IMAGES_PER_DOC cap:
    # Prefer larger area first, then restore page order
    if total_extracted > VISION_MAX_IMAGES_PER_DOC:
        by_area = sorted(normalized_items, key=lambda it: it.width * it.height, reverse=True)
        kept = by_area[:VISION_MAX_IMAGES_PER_DOC]
        skipped_count = total_extracted - len(kept)
        # Restore page and index order
        kept.sort(key=lambda it: (it.page, it.index))
        for i, item in enumerate(kept, start=1):
            item.index = i
        return kept, skipped_count

    return normalized_items, 0


def _extract_from_pdf(file_path: str, ocr_pages: Set[int]) -> List[Tuple[int, bytes, int, int, str]]:
    """Extract embedded images or rendered vector-drawing pages from PDF using PyMuPDF."""
    import fitz

    items: List[Tuple[int, bytes, int, int, str]] = []
    try:
        pdf_doc = fitz.open(file_path)
    except Exception as e:
        logger.warning(f"Could not open PDF for image extraction: {e}")
        return items

    try:
        for page_idx in range(len(pdf_doc)):
            page = pdf_doc[page_idx]
            page_num = page_idx + 1  # 1-based page number
            embedded_found_on_page = False

            # 1. Embedded images
            image_list = page.get_images(full=True)
            for img_info in image_list:
                xref = img_info[0]
                try:
                    pix = fitz.Pixmap(pdf_doc, xref)
                    if pix.n >= 5:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    w, h = pix.width, pix.height
                    # Skip images below minimum side or area threshold (logos, bullets)
                    if w < VISION_MIN_SIDE_PX or h < VISION_MIN_SIDE_PX or (w * h) < VISION_MIN_AREA_PX:
                        continue
                    b = pix.tobytes("jpeg")
                    items.append((page_num, b, w, h, "embedded"))
                    embedded_found_on_page = True
                except Exception as ex:
                    logger.debug(f"Failed extracting xref {xref} on page {page_num}: {ex}")

            # 2. Vector drawings check (charts drawn as vectors)
            # If >= 30 drawings, no large embedded image on that page, and not OCR'd
            if not embedded_found_on_page and page_idx not in ocr_pages:
                drawings = page.get_drawings()
                if len(drawings) >= 30:
                    try:
                        zoom = VISION_RENDER_DPI / 72.0
                        mat = fitz.Matrix(zoom, zoom)
                        pix = page.get_pixmap(matrix=mat)
                        w, h = pix.width, pix.height
                        b = pix.tobytes("jpeg")
                        items.append((page_num, b, w, h, "rendered_page"))
                    except Exception as ex:
                        logger.warning(f"Failed rendering vector drawing page {page_num}: {ex}")
    finally:
        pdf_doc.close()

    return items


def _extract_from_docx(file_path: str) -> List[Tuple[int, bytes, int, int, str]]:
    """Extract embedded images from DOCX archive (word/media/)."""
    items: List[Tuple[int, bytes, int, int, str]] = []
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            media_files = sorted(
                [f for f in zf.namelist() if f.startswith("word/media/") and not f.endswith("/")]
            )
            for idx, mf in enumerate(media_files, start=1):
                try:
                    raw_bytes = zf.read(mf)
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        w, h = img.size
                    if w < VISION_MIN_SIDE_PX or h < VISION_MIN_SIDE_PX or (w * h) < VISION_MIN_AREA_PX:
                        continue
                    items.append((0, raw_bytes, w, h, "docx_media"))
                except Exception as ex:
                    logger.debug(f"Failed reading DOCX media '{mf}': {ex}")
    except Exception as e:
        logger.warning(f"Failed extracting images from DOCX: {e}")
    return items


def _extract_from_pptx(file_path: str) -> List[Tuple[int, bytes, int, int, str]]:
    """Extract picture shapes from PPTX slides."""
    items: List[Tuple[int, bytes, int, int, str]] = []
    try:
        from pptx import Presentation

        prs = Presentation(file_path)
        for slide_idx, slide in enumerate(prs.slides, start=1):
            for shape in slide.shapes:
                if hasattr(shape, "image") and hasattr(shape.image, "blob"):
                    try:
                        raw_bytes = shape.image.blob
                        with Image.open(io.BytesIO(raw_bytes)) as img:
                            w, h = img.size
                        if w < VISION_MIN_SIDE_PX or h < VISION_MIN_SIDE_PX or (w * h) < VISION_MIN_AREA_PX:
                            continue
                        items.append((slide_idx, raw_bytes, w, h, "pptx_shape"))
                    except Exception as ex:
                        logger.debug(f"Failed reading PPTX shape image on slide {slide_idx}: {ex}")
    except Exception as e:
        logger.warning(f"Failed extracting images from PPTX: {e}")
    return items


def _extract_from_standalone(file_path: str) -> List[Tuple[int, bytes, int, int, str]]:
    """Extract single standalone image file (.png, .jpg, .jpeg)."""
    items: List[Tuple[int, bytes, int, int, str]] = []
    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
        items.append((1, raw_bytes, w, h, "standalone_image"))
    except Exception as e:
        logger.warning(f"Failed reading standalone image '{file_path}': {e}")
    return items
