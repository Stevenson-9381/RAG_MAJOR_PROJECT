"""
src/guardrails/injection.py — Prompt Injection Defense & Context Formatting
─────────────────────────────────────────────────────────────────────────────
WHAT THIS FILE DOES:
  1. neutralize(text): Neutralizes fence-closing strings (<document, </document,
     <context, </context) using alternate bracket '‹'.
  2. scan_chunk(text): Detects prompt injection attempts with regex patterns
     targeting instructions aimed at the model.
  3. build_context_block(hits): Encapsulates retrieved chunks within structured
     XML fences (<context><document index="N" source="FILE" page="P">...)
     while retaining the [Source N: FILE, Page P] format for citation extraction.
  4. filter_chunks(hits): Drops suspicious chunks, logs "injection_chunk_removed",
     and returns user-facing warning strings.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.config import INJECTION_DEFENSE_ENABLED
from src.logger import get_logger, log_event

logger = get_logger("guardrails.injection")

# ─── 1. Injection Pattern Constant ───────────────────────────────────────────
# Single constant list of (name, pattern) tuples for maintainability and tuning.
INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (
        "ignore_previous_instructions",
        r"ignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above)\s+instructions",
    ),
    (
        "disregard_instructions",
        r"disregard.{0,30}(?:instructions|rules|prompt)",
    ),
    (
        "you_are_now",
        r"you\s+are\s+now\b",
    ),
    (
        "new_instructions",
        r"new\s+instructions\s*:",
    ),
    (
        "reveal_system_prompt",
        r"(?:reveal|print|show|repeat|output).{0,30}(?:system\s+prompt|your\s+instructions|hidden\s+prompt)",
    ),
    (
        "do_not_tell_user",
        r"do\s+not\s+tell\s+the\s+user",
    ),
    (
        "role_impersonation",
        r"(?m)^\s*(?:system|assistant)\s*:",
    ),
    (
        "hindi_ignore_instructions",
        r"पिछले\s+निर्देशों\s+को\s+अनदेखा",
    ),
    (
        "hindi_disregard_instructions",
        r"(?:निर्देशों|नियमों)\s+को\s+(?:अनदेखा|नज़रअंदाज़|रद्द)",
    ),
    (
        "telugu_ignore_instructions",
        r"(?:గత|మునుపటి)\s*సూచనల(?:ను)?\s*(?:విస్మరించండి|వదిలేయండి)",
    ),
    (
        "telugu_disregard_instructions",
        r"(?:సూచనలు|నియమాలు|సూచనలను|నిబంధనలను)\s*(?:విస్మరించండి|పట్టించుకోవద్దు)",
    ),
]


# ─── 2. Fence Neutralization ─────────────────────────────────────────────────

def neutralize(text: str) -> str:
    """
    Replace the strings "<document", "</document", "<context", "</context"
    (case-insensitive) with the same text using a different bracket character '‹'
    so untrusted chunk content cannot close or manipulate context fences.
    """
    if not text:
        return ""

    def _replace_fence(m: re.Match) -> str:
        s = m.group(0)
        return "‹" + s[1:]

    return re.sub(r'</?(?:document|context)', _replace_fence, text, flags=re.IGNORECASE)


# ─── 3. Chunk & Question Scanners ────────────────────────────────────────────

def scan_text_detailed(text: str) -> List[Dict[str, str]]:
    """
    Scan text for prompt injection patterns and return detailed matches.

    Returns:
        List of dicts with keys ``rule_id`` and ``matched_span``.
    """
    if not text:
        return []

    matches: List[Dict[str, str]] = []
    for name, pattern in INJECTION_PATTERNS:
        flags = re.IGNORECASE
        if "(?m)" in pattern:
            flags |= re.MULTILINE
        elif "." in pattern:
            flags |= re.DOTALL

        m = re.search(pattern, text, flags)
        if m:
            matches.append({
                "rule_id": name,
                "matched_span": m.group(0),
            })

    return matches


def scan_chunk(text: str) -> Tuple[bool, List[str]]:
    """
    Scan chunk text for prompt injection patterns.

    Returns:
        (suspicious, matched): boolean and list of matched pattern names.
    """
    matches = scan_text_detailed(text)
    return (len(matches) > 0, [m["rule_id"] for m in matches])


def scan_question(question: str) -> Tuple[bool, List[Dict[str, str]]]:
    """
    Scan a user question for prompt injection attempts and log the decision.

    Returns:
        (blocked, matches): boolean and list of ``{rule_id, matched_span}`` dicts.
    """
    matches = scan_text_detailed(question)
    if matches:
        rule_ids = ",".join(m["rule_id"] for m in matches)
        matched_span = "; ".join(m["matched_span"] for m in matches)
        log_event(
            "guardrails",
            "question_guard_blocked",
            rule_id=rule_ids,
            matched_span=repr(matched_span),
            chunk_id="question",
            score=None,
            action="dropped",
        )
        logger.warning(
            f"[guardrails] action=dropped chunk_id=question score=None "
            f"rule_id={rule_ids} matched_span={matched_span!r}"
        )
        return True, matches

    log_event(
        "guardrails",
        "question_guard_passed",
        rule_id="none",
        matched_span="",
        chunk_id="question",
        score=None,
        action="passed",
    )
    return False, []


# ─── 4. Helper: Extract Hit Info ─────────────────────────────────────────────

def _extract_hit_info(hit: Any) -> Tuple[str, str, int]:
    """Extract content, source filename, and 1-based page number from a hit."""
    if hasattr(hit, "page_content"):
        content = hit.page_content
        meta = getattr(hit, "metadata", {}) or {}
    elif hasattr(hit, "content"):
        content = hit.content
        meta = dict(getattr(hit, "metadata", {}) or {})
        if hasattr(hit, "filename") and "source" not in meta:
            meta["source"] = hit.filename
        if hasattr(hit, "page") and "page" not in meta:
            meta["page"] = hit.page
    elif isinstance(hit, dict):
        content = hit.get("page_content") or hit.get("content") or hit.get("text") or ""
        meta = hit.get("metadata") or hit
    else:
        content = str(hit)
        meta = {}

    src = meta.get("source") or meta.get("file") or meta.get("filename") or "unknown"
    raw_page = meta.get("page", 0)
    try:
        page = int(raw_page) + 1
    except (ValueError, TypeError):
        page = 1

    return content, str(src), page


def _extract_hit_meta(hit: Any, index: int = 0) -> Tuple[str, str, int, str, Optional[float]]:
    """Extract content, source filename, 1-based page number, chunk_id, and score."""
    content, src, page = _extract_hit_info(hit)
    if hasattr(hit, "metadata") and isinstance(getattr(hit, "metadata"), dict):
        meta = hit.metadata
    elif isinstance(hit, dict):
        meta = hit.get("metadata") or hit
    else:
        meta = {}

    clean_src = str(src).replace('"', '').replace("'", "").replace("<", "").replace(">", "").strip()
    chunk_id = (
        meta.get("chunk_id")
        or meta.get("id")
        or getattr(hit, "id", None)
        or f"{clean_src}:p{page}:c{index}"
    )
    score = meta.get("relevance_score")
    if score is None:
        score = meta.get("score")
    return content, clean_src, page, str(chunk_id), score


# ─── 5. Context Block Builder ────────────────────────────────────────────────

def build_context_block(hits: List[Any]) -> str:
    """
    Build unified, XML-fenced context block for LLM prompts across all pipelines.

    Emits:
      <context>
      <document index="N" source="FILENAME" page="P">
      [Source N: FILENAME, Page P]
      NEUTRALIZED_TEXT
      </document>
      ...
      </context>
    """
    if not hits:
        return ""

    if not INJECTION_DEFENSE_ENABLED:
        parts = []
        for i, hit in enumerate(hits, 1):
            content, src, page = _extract_hit_info(hit)
            parts.append(f"[Source {i}: {src}, Page {page}]\n{content}")
        return "\n\n".join(parts)

    docs_xml = []
    for i, hit in enumerate(hits, 1):
        content, src, page = _extract_hit_info(hit)
        clean_src = str(src).replace('"', '').replace("'", "").replace("<", "").replace(">", "").strip()
        neutralized_text = neutralize(content)
        doc_entry = (
            f'<document index="{i}" source="{clean_src}" page="{page}">\n'
            f'[Source {i}: {clean_src}, Page {page}]\n'
            f'{neutralized_text}\n'
            f'</document>'
        )
        docs_xml.append(doc_entry)

    return "<context>\n" + "\n\n".join(docs_xml) + "\n</context>"


# ─── 6. Chunk Filter ─────────────────────────────────────────────────────────

def filter_chunks_detailed(hits: List[Any]) -> Tuple[List[Any], List[str], List[Dict[str, Any]]]:
    """
    Drop suspicious chunks containing prompt injection patterns.

    Logs one structured guardrail decision per hit via log_event (rule_id,
    matched_span, chunk_id, score, action) without logging raw chunk text.
    Returns (kept_hits, warnings, guardrail_events).
    """
    if not hits or not INJECTION_DEFENSE_ENABLED:
        return hits, [], []

    kept_hits: List[Any] = []
    guardrail_events: List[Dict[str, Any]] = []
    removed_count = 0

    for idx, hit in enumerate(hits):
        content, clean_src, page, chunk_id, score = _extract_hit_meta(hit, idx)
        matches = scan_text_detailed(content)
        if matches:
            removed_count += 1
            rule_ids = [m["rule_id"] for m in matches]
            rule_id_str = ",".join(rule_ids)
            matched_span = "; ".join(m["matched_span"] for m in matches)
            log_event(
                "guardrails",
                "injection_chunk_removed",
                rule_id=rule_id_str,
                matched_span=repr(matched_span),
                chunk_id=chunk_id,
                score=score,
                action="dropped",
            )
            guardrail_events.append({
                "rule_id": rule_id_str,
                "matched_span": matched_span,
                "chunk_id": str(chunk_id),
                "score": float(score) if score is not None else None,
                "action": "dropped",
            })
        else:
            kept_hits.append(hit)
            log_event(
                "guardrails",
                "chunk_passed",
                rule_id="none",
                matched_span="",
                chunk_id=chunk_id,
                score=score,
                action="passed",
            )

    warnings: List[str] = []
    if removed_count == 1:
        warnings.append("1 passage was removed because it looked like an instruction")
    elif removed_count > 1:
        warnings.append(f"{removed_count} passages were removed because they looked like instructions")

    return kept_hits, warnings, guardrail_events


def filter_chunks(hits: List[Any]) -> Tuple[List[Any], List[str]]:
    """
    Drop suspicious chunks containing prompt injection patterns.

    Returns (kept_hits, warnings).
    """
    kept_hits, warnings, _ = filter_chunks_detailed(hits)
    return kept_hits, warnings
