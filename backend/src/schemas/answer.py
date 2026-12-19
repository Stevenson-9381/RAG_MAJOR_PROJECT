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
    page: Optional[int] = None
    valid: bool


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
    # Collect set of retrieved filenames (case-insensitive)
    retrieved_files = set()
    for s in (sources or []):
        if isinstance(s, dict):
            f = s.get("file") or s.get("filename") or s.get("source")
            if f:
                retrieved_files.add(str(f).strip().lower())
        elif isinstance(s, str):
            retrieved_files.add(s.strip().lower())
        elif hasattr(s, "filename"):
            retrieved_files.add(str(s.filename).strip().lower())
        elif hasattr(s, "metadata") and isinstance(s.metadata, dict):
            f = s.metadata.get("source") or s.metadata.get("file")
            if f:
                retrieved_files.add(str(f).strip().lower())

    citations: List[Citation] = []
    for match in CITATION_PATTERN.finditer(answer_text):
        raw_filename = match.group(1).strip()
        page_str = match.group(2)
        page = int(page_str) if page_str else None
        is_valid = raw_filename.lower() in retrieved_files

        citations.append(
            Citation(
                filename=raw_filename,
                page=page,
                valid=is_valid,
            )
        )

    refused = "i don't know" in answer_text.lower()
    effective_reason: Optional[RefusalReason] = refusal_reason if refused else None
    debug_obj = RetrievalDebug(**debug) if isinstance(debug, dict) else debug
    citations_valid = all(c.valid for c in citations)

    return AnswerPayload(
        answer=answer_text,
        citations=citations,
        refused=refused,
        refusal_reason=effective_reason,
        debug=debug_obj,
        citations_valid=citations_valid,
        provider=str(provider),
    )
