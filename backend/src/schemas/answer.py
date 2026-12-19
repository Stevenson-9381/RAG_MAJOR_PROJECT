"""
src/schemas/answer.py — Validated Answer & Citation Schemas (Pydantic v2)
─────────────────────────────────────────────────────────────────────────
Extracts and validates in-text citations against retrieved sources, checks
for model refusal, and outputs structured answer payloads.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from src.config import CONFIDENCE_BANDS

NO_CITATION_REFUSAL_TEXT = "I don't know — this isn't covered in the uploaded documents."

RefusalReason = Literal[
    "no_retrieval",
    "gate_rejected",
    "guardrail_blocked",
    "not_in_document",
]

# Pattern matching [Source: filename], [Source: filename, Page: N],
# [Source: filename, Page N], or [Source N: filename, Page: N]
CITATION_PATTERN = re.compile(
    r"\[Source(?:\s+\d+)?:?\s*([^,\]]+?)(?:,\s*Page:?\s*(\d+))?\]",
    re.IGNORECASE,
)


class Citation(BaseModel):
    filename: str
    doc_id: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    quote: Optional[str] = None
    score: Optional[float] = None
    confidence: Optional[Literal["high", "medium", "low"]] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    valid: bool


def score_to_confidence(score: Optional[float]) -> Literal["high", "medium", "low"]:
    """Map reranker score to high | medium | low using config/retrieval.yaml cutoffs."""
    if score is None:
        return "low"
    high_min = float(CONFIDENCE_BANDS.get("high_min", 1.0))
    medium_min = float(CONFIDENCE_BANDS.get("medium_min", -3.0))
    if score >= high_min:
        return "high"
    if score >= medium_min:
        return "medium"
    return "low"


def _extract_quote(text: str) -> str:
    """Return the first 1-2 sentences of a chunk/preview as supporting quote."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(sentences[:2])[:320]


class RetrievalDebug(BaseModel):
    top_score: Optional[float] = None
    gate_threshold: Optional[float] = None
    chunks_before_guardrail: int = 0
    chunks_after_guardrail: int = 0


class AnswerPayload(BaseModel):
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    refused: bool
    refusal_reason: Optional[RefusalReason] = None
    debug: Optional[RetrievalDebug] = None
    citations_valid: bool
    provider: str


def build_answer_payload(
    answer_text: str,
    sources: List[Any],
    provider: str,
    refusal_reason: Optional[RefusalReason] = None,
    debug: Optional[Dict[str, Any]] = None,
) -> AnswerPayload:
    """
    Extract citations from answer text and validate each against retrieved sources.

    - Extracts all [Source: ...] tags using regex.
    - Matches filenames against the retrieved sources (case-insensitive).
    - Sets valid=True if the cited file is present in retrieved sources, else False.
    - Sets refused=True if answer contains refusal sentence ("I don't know").
    - citations_valid is True if all citations are valid.
    """
    # Collect set of retrieved filenames & lookup map for enrichment
    retrieved_files = set()
    source_entries: List[Dict[str, Any]] = []
    for s in (sources or []):
        if isinstance(s, dict):
            f = s.get("file") or s.get("filename") or s.get("source")
            if f:
                retrieved_files.add(str(f).strip().lower())
                source_entries.append({
                    "filename": str(f).strip(),
                    "doc_id": s.get("doc_id") or str(f).strip(),
                    "page": s.get("page") or s.get("page_number"),
                    "chunk_id": s.get("chunk_id"),
                    "quote": _extract_quote(s.get("preview") or s.get("text") or ""),
                    "score": s.get("relevance_score"),
                    "char_start": s.get("char_start"),
                    "char_end": s.get("char_end"),
                })
        elif isinstance(s, str):
            retrieved_files.add(s.strip().lower())
        elif hasattr(s, "filename"):
            retrieved_files.add(str(s.filename).strip().lower())
        elif hasattr(s, "metadata") and isinstance(s.metadata, dict):
            f = s.metadata.get("source") or s.metadata.get("file")
            if f:
                retrieved_files.add(str(f).strip().lower())
                source_entries.append({
                    "filename": str(f).strip(),
                    "doc_id": s.metadata.get("doc_id") or str(f).strip(),
                    "page": s.metadata.get("page_number") or (int(s.metadata.get("page", 0)) + 1),
                    "chunk_id": s.metadata.get("chunk_id"),
                    "quote": _extract_quote(getattr(s, "page_content", "")),
                    "score": s.metadata.get("relevance_score"),
                    "char_start": s.metadata.get("char_start"),
                    "char_end": s.metadata.get("char_end"),
                })

    citations: List[Citation] = []
    for match in CITATION_PATTERN.finditer(answer_text):
        raw_filename = match.group(1).strip()
        page_str = match.group(2)
        page = int(page_str) if page_str else None
        is_valid = raw_filename.lower() in retrieved_files

        matched_entry = None
        for entry in source_entries:
            if entry["filename"].lower() == raw_filename.lower():
                if page is None or entry.get("page") == page:
                    matched_entry = entry
                    break
        if matched_entry is None:
            for entry in source_entries:
                if entry["filename"].lower() == raw_filename.lower():
                    matched_entry = entry
                    break

        score_val = float(matched_entry["score"]) if (matched_entry and matched_entry.get("score") is not None) else None
        citations.append(
            Citation(
                filename=raw_filename,
                doc_id=(matched_entry["doc_id"] if matched_entry else raw_filename),
                page=page if page is not None else (matched_entry.get("page") if matched_entry else None),
                chunk_id=matched_entry.get("chunk_id") if matched_entry else None,
                quote=matched_entry.get("quote") if matched_entry else None,
                score=score_val,
                confidence=score_to_confidence(score_val),
                char_start=matched_entry.get("char_start") if matched_entry else None,
                char_end=matched_entry.get("char_end") if matched_entry else None,
                valid=is_valid,
            )
        )

    refused = "i don't know" in answer_text.lower()
    final_answer = answer_text
    effective_reason: Optional[RefusalReason] = refusal_reason if refused else None

    # No-citation guard: prose with zero citations is downgraded to not_in_document
    if not refused and len(citations) == 0:
        final_answer = NO_CITATION_REFUSAL_TEXT
        refused = True
        effective_reason = "not_in_document"

    debug_obj = RetrievalDebug(**debug) if isinstance(debug, dict) else debug
    citations_valid = all(c.valid for c in citations)

    return AnswerPayload(
        answer=final_answer,
        citations=citations,
        refused=refused,
        refusal_reason=effective_reason,
        debug=debug_obj,
        citations_valid=citations_valid,
        provider=str(provider),
    )
