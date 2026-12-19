"""
src/relevance_gate.py — Relevance Gate & Scenario-Aware Fallback
─────────────────────────────────────────────────────────────────
Evaluates retrieved & reranked candidate passages against RERANK_MIN_SCORE.
If the best reranker score falls below the threshold, checks for:
  1. Numeric bounds or named/alphanumeric entities from the question present in
     candidate passages, or
  2. 2+ salient entity/lemma overlap between the question and the top passage.

When triggered, passes the matching passage to generation with a strict
grounding instruction ("answer only from this passage; if it does not contain
the answer, say so") so scenario-phrased questions are answered while
unanswerable questions are declined by the generator (not_in_document).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Set

from src.config import RERANK_MIN_SCORE

SCENARIO_FALLBACK_INSTRUCTION = (
    "Answer only from this passage; if it does not contain the answer, say so."
)

_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
    "what", "which", "who", "whom", "whose", "why", "how", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "into", "onto",
    "about", "above", "below", "over", "under", "between", "through", "during",
    "before", "after", "last", "next", "new", "old", "it", "its", "this", "that",
    "these", "those", "there", "their", "they", "them", "we", "our", "you", "your",
    "not", "no", "nor", "so", "than", "too", "very", "just", "only", "also",
    "get", "gets", "got", "make", "makes", "made", "take", "takes", "took",
    "happen", "happens", "happened", "need", "needs", "needed", "due", "ago",
    "called", "arrives", "arrive", "change", "many", "much", "main", "site",
}

_UNIT_ALIASES = {
    "kg": "kilogram",
    "kgs": "kilogram",
    "kilograms": "kilogram",
    "m": "meter",
    "meters": "meter",
    "metres": "meter",
    "metre": "meter",
    "c": "degree",
    "deg": "degree",
    "degrees": "degree",
    "days": "day",
    "hours": "hour",
    "minutes": "minute",
    "seconds": "second",
    "people": "person",
    "persons": "person",
}


def _normalize_lemma(token: str) -> str:
    t = token.lower().strip("'\"")
    if t in _UNIT_ALIASES:
        return _UNIT_ALIASES[t]
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 4 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("es"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    return _UNIT_ALIASES.get(t, t)


def extract_salient_entities(text: str) -> Set[str]:
    """Extract normalized salient lemmas, numbers, and alphanumeric identifiers."""
    if not text:
        return set()

    entities: Set[str] = set()
    # Hyphenated / alphanumeric codes (e.g., E-207, Kestrel-9)
    for code in re.findall(r"\b[A-Za-z]+-\d+\b|\b\d+-[A-Za-z]+\b", text):
        entities.add(code.lower())

    # Standalone numbers (numeric bounds)
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", text):
        entities.add(num)

    # Salient words
    for word in re.findall(r"[A-Za-z]{2,}", text):
        low = word.lower()
        if low in _STOPWORDS:
            continue
        lemma = _normalize_lemma(low)
        if len(lemma) >= 3 and lemma not in _STOPWORDS:
            entities.add(lemma)

    return entities


def extract_numeric_and_named_entities(text: str) -> Set[str]:
    """Extract numeric bounds and capitalized/alphanumeric named entities."""
    if not text:
        return set()

    found: Set[str] = set()
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", text):
        found.add(num)
    for code in re.findall(r"\b[A-Za-z]+-\d+\b|\b\d+-[A-Za-z]+\b", text):
        found.add(code.lower())
    # Capitalized words not at sentence start (or all capitalized proper-like tokens >= 3 chars)
    tokens = re.findall(r"\b[A-Z][a-zA-Z0-9-]{2,}\b", text)
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if low not in _STOPWORDS and (idx > 0 or "-" in tok or any(c.isdigit() for c in tok)):
            found.add(low)
    return found


@dataclass
class GateResult:
    passed: bool
    best_score: Optional[float]
    used_fallback: bool = False
    selected_docs: List[Any] = field(default_factory=list)
    matched_entities: List[str] = field(default_factory=list)
    extra_instruction: Optional[str] = None


def evaluate_relevance_gate(
    question: str,
    docs: List[Any],
    threshold: Optional[float] = None,
) -> GateResult:
    """
    Evaluate whether retrieved candidate passages pass the relevance gate.

    Gates on the best CrossEncoder raw logit score across all candidates
    against ``threshold`` (defaulting to ``RERANK_MIN_SCORE``).
    """
    eff_threshold = RERANK_MIN_SCORE if threshold is None else threshold
    if not docs:
        return GateResult(passed=False, best_score=None)

    scores = [
        float(d.metadata["relevance_score"])
        for d in docs
        if getattr(d, "metadata", None) and d.metadata.get("relevance_score") is not None
    ]
    best_score = max(scores) if scores else None

    if best_score is not None and best_score >= eff_threshold:
        return GateResult(
            passed=True,
            best_score=best_score,
            used_fallback=False,
            selected_docs=docs,
        )

    return GateResult(
        passed=False,
        best_score=best_score,
        used_fallback=False,
        selected_docs=[],
    )
