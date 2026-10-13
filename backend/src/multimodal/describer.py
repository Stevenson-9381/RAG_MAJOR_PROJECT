"""
src/multimodal/describer.py — Vision Image Describer & Cache
────────────────────────────────────────────────────────────
Calls Groq Chat Completions API with a vision model to generate structured
descriptions for extracted images.

Includes:
- Pydantic schema ImageDescription
- SQLite/PostgreSQL caching via vision_cache table
- Concurrency pool using VISION_CONCURRENCY workers
- Exponential backoff retries for 429 and network timeouts
- Graceful error isolation (failures counted, never fail the upload)
"""

from __future__ import annotations

import base64
import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

import groq
from groq import Groq
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy import select

from src.config import (
    GROQ_API_KEY,
    VISION_MODEL,
    VISION_TIMEOUT_SECONDS,
    VISION_CONCURRENCY,
    VISION_PROMPT_VERSION,
)
from src.db.engine import transaction, get_connection
from src.db.schema import vision_cache
from src.logger import get_logger, log_error
from src.multimodal.extractor import ImageItem
from src.multimodal.prompts import VISION_SYSTEM_PROMPT
from src.utils.retry import retry_with_backoff

logger = get_logger("MULTIMODAL_DESCRIBER")


class ImageDescription(BaseModel):
    kind: Literal["chart", "table", "diagram", "photo", "screenshot", "scanned_text", "other"]
    description: str = Field(..., max_length=600)
    text_in_image: str = Field(default="", max_length=500)
    key_data: List[str] = Field(default_factory=list, max_length=12)
    relevant: bool = True

    @field_validator("text_in_image", mode="before")
    @classmethod
    def coerce_text_in_image(cls, v: Any) -> str:
        if isinstance(v, list):
            return " ".join(str(x) for x in v)[:500]
        if v is None:
            return ""
        return str(v)[:500]

    @field_validator("key_data", mode="before")
    @classmethod
    def coerce_key_data(cls, v: Any) -> List[str]:
        if isinstance(v, dict):
            return [f"{k}: {val}" for k, val in v.items()][:12]
        if isinstance(v, list):
            return [str(item) for item in v][:12]
        if v is None:
            return []
        return [str(v)]


class DescribedImage:
    def __init__(self, item: ImageItem, description: ImageDescription, chunk_text: str):
        self.item = item
        self.description = description
        self.chunk_text = chunk_text


def compute_cache_key(image_bytes: bytes, model: str, prompt_version: str) -> str:
    """SHA-256 of image bytes + model + prompt_version."""
    img_sha = hashlib.sha256(image_bytes).hexdigest()
    raw = f"{img_sha}:{model}:{prompt_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_description(cache_key: str) -> Optional[ImageDescription]:
    """Retrieve cached vision description from vision_cache table if present."""
    try:
        with get_connection() as conn:
            stmt = select(vision_cache.c.result_json).where(vision_cache.c.hash == cache_key)
            row = conn.execute(stmt).first()
            if row and row[0]:
                data = json.loads(row[0])
                return ImageDescription.model_validate(data)
    except Exception as e:
        logger.debug(f"Cache lookup failed for key {cache_key[:12]}: {e}")
    return None


def store_cached_description(
    cache_key: str,
    model: str,
    prompt_version: str,
    desc: ImageDescription,
) -> None:
    """Store vision description in vision_cache table."""
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        with transaction() as conn:
            conn.execute(
                vision_cache.insert().values(
                    hash=cache_key,
                    model=model,
                    prompt_version=prompt_version,
                    result_json=desc.model_dump_json(),
                    created_at=now_iso,
                )
            )
    except Exception as e:
        logger.debug(f"Failed storing vision cache key {cache_key[:12]}: {e}")


def build_chunk_text(page: int, desc: ImageDescription) -> str:
    """
    Format chunk text:
    "[Image on page {page}: {kind}] {description} Text in image: {text_in_image} Data: {key_data joined with '; '}"
    Truncate to 1000 characters.
    """
    key_data_str = "; ".join(desc.key_data) if desc.key_data else "None"
    text_content = desc.text_in_image or "None"
    chunk = (
        f"[Image on page {page}: {desc.kind}] {desc.description} "
        f"Text in image: {text_content} Data: {key_data_str}"
    ).strip()
    return chunk[:1000]


@retry_with_backoff(retries=3, backoff_factor=1.5)
def _call_groq_vision_api(client: Groq, model: str, messages: list[dict]) -> str:
    """Single call to Groq vision chat completion with backoff retries."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
        timeout=VISION_TIMEOUT_SECONDS,
    )
    if not response.choices:
        raise RuntimeError("Empty response choices from Groq vision API.")
    return response.choices[0].message.content or ""


def describe_single_image(
    item: ImageItem,
    client: Optional[Groq] = None,
    model: Optional[str] = None,
    max_retries: int = 2,
) -> Tuple[Optional[DescribedImage], bool, bool]:
    """
    Describe a single image.

    Returns:
        (DescribedImage or None, is_cache_hit: bool, is_failure: bool)
    """
    active_model = model or VISION_MODEL
    prompt_ver = VISION_PROMPT_VERSION
    cache_key = compute_cache_key(item.bytes, active_model, prompt_ver)

    # 1. Check cache
    cached = get_cached_description(cache_key)
    if cached is not None:
        if not cached.relevant:
            return None, True, False
        chunk = build_chunk_text(item.page, cached)
        return DescribedImage(item, cached, chunk), True, False

    # 2. Build Groq request
    groq_client = client or Groq(api_key=GROQ_API_KEY)
    b64_str = base64.b64encode(item.bytes).decode("utf-8")
    img_data_uri = f"data:image/jpeg;base64,{b64_str}"

    json_schema = json.dumps(ImageDescription.model_json_schema())
    prompt_text = (
        f"{VISION_SYSTEM_PROMPT}\n\n"
        f"JSON Schema:\n{json_schema}\n"
        "Return valid JSON matching this schema only."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": img_data_uri}},
            ],
        }
    ]

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            raw_json = _call_groq_vision_api(groq_client, active_model, messages)
            data = json.loads(raw_json)
            desc = ImageDescription.model_validate(data)

            # Store in cache
            store_cached_description(cache_key, active_model, prompt_ver, desc)

            if not desc.relevant:
                return None, False, False

            chunk = build_chunk_text(item.page, desc)
            return DescribedImage(item, desc, chunk), False, False
        except (ValidationError, json.JSONDecodeError, ValueError) as val_err:
            last_err = val_err
            logger.warning(
                f"Invalid JSON for image {item.filename} p{item.page} "
                f"(attempt {attempt + 1}/{max_retries + 1}): {val_err}"
            )
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": raw_json if 'raw_json' in locals() else "{}"})
                messages.append({
                    "role": "user",
                    "content": f"Your last output was invalid: {val_err}. Return valid JSON matching the schema only.",
                })
        except Exception as api_err:
            last_err = api_err
            log_error("MULTIMODAL_DESCRIBER", f"Groq vision API error for {item.filename} p{item.page}", api_err)
            break

    logger.warning(f"Failed to describe image {item.filename} p{item.page} idx {item.index}: {last_err}")
    return None, False, True


def describe_images(
    images: List[ImageItem],
    client: Optional[Groq] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process a list of ImageItem instances concurrently.

    Returns:
        {
            "described": List[DescribedImage],
            "failed_count": int,
            "calls_count": int,
            "cache_hits": int,
        }
    """
    if not images:
        return {
            "described": [],
            "failed_count": 0,
            "calls_count": 0,
            "cache_hits": 0,
        }

    active_client = client or Groq(api_key=GROQ_API_KEY)
    active_model = model or VISION_MODEL

    results: List[Tuple[int, Optional[DescribedImage], bool, bool]] = []
    max_workers = max(1, min(VISION_CONCURRENCY, len(images)))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(describe_single_image, img, active_client, active_model): (i, img)
            for i, img in enumerate(images)
        }
        for future in as_completed(future_map):
            idx, _ = future_map[future]
            try:
                desc_obj, cache_hit, failure = future.result()
                results.append((idx, desc_obj, cache_hit, failure))
            except Exception as e:
                logger.error(f"Unexpected worker exception in describe_images: {e}")
                results.append((idx, None, False, True))

    # Sort results back to original image order
    results.sort(key=lambda x: x[0])

    described: List[DescribedImage] = []
    cache_hits = 0
    failures = 0
    calls = 0

    for _, desc_obj, is_hit, is_fail in results:
        if is_hit:
            cache_hits += 1
        elif not is_fail:
            calls += 1

        if is_fail:
            failures += 1

        if desc_obj is not None:
            described.append(desc_obj)

    return {
        "described": described,
        "failed_count": failures,
        "calls_count": calls,
        "cache_hits": cache_hits,
    }
