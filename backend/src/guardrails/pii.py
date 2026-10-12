"""
src/guardrails/pii.py — Personally Identifiable Information (PII) Masking
────────────────────────────────────────────────────────────────────────
Detects and masks sensitive personal data before requests leave the server
for cloud LLMs (Groq), and restores original values in answers for the user.

Detected PII Types:
  - EMAIL: RFC-compliant email addresses
  - PHONE: Indian mobile (+91 / 10-digit starting 6-9) and international formats
  - AADHAAR: 12-digit Indian identification (grouped 4-4-4 or plain)
  - PAN: 10-character alphanumeric Permanent Account Number (5 letters, 4 digits, 1 letter)
  - CARD: 13-19 digit credit/debit cards validated by Luhn algorithm
  - SSN: 9-digit US Social Security Number (###-##-####)
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, List, Tuple


# ─── Luhn Algorithm for Payment Cards ────────────────────────────────────────

def is_valid_luhn(card_str: str) -> bool:
    """Verify card number using the standard Luhn (mod 10) algorithm."""
    digits = [int(c) for c in card_str if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        if i % 2 == 1:
            doubled = d * 2
            checksum += (doubled - 9) if doubled > 9 else doubled
        else:
            checksum += d
    return checksum % 10 == 0


# ─── Regex Patterns ──────────────────────────────────────────────────────────

# Email: standard pattern
EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# SSN: ###-##-#### (bounded so not part of longer number)
SSN_REGEX = re.compile(
    r"(?<!\d)(?<!\d[-\s])\d{3}-\d{2}-\d{4}(?![-\s]?\d)"
)

# PAN: 5 letters, 4 digits, 1 letter
PAN_REGEX = re.compile(
    r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"
)

# Aadhaar: 12 digits, grouped 4-4-4 or plain, must not be part of longer number
AADHAAR_REGEX = re.compile(
    r"(?<!\d)(?<!\d[-\s])(?:\d{4}\s\d{4}\s\d{4}|\d{4}-\d{4}-\d{4}|\d{12})(?![-\s]?\d)"
)

# Card candidate: 13-19 digits with spaces or hyphens (must pass Luhn check)
CARD_CANDIDATE_REGEX = re.compile(
    r"(?<!\d)(?<!\d[-\s])(?:\d[ -]?){12,18}\d(?![-\s]?\d)"
)

# Phone: Indian mobile (10 digits starting with 6-9, optional +91 prefix)
INDIAN_PHONE_REGEX = re.compile(
    r"(?<!\d)(?<!\d[-\s])(?:\+91[\s-]?)?[6-9](?:[\s-]?\d){9}(?![-\s]?\d)"
)

# Phone: International forms (+<country code> ...)
INTL_PHONE_REGEX = re.compile(
    r"(?<!\d)(?<!\d[-\s])\+[1-9]\d{0,3}[\s-]?(?:\(?\d{1,4}\)?[\s-]?)?\d{1,4}[\s-]?\d{1,4}[\s-]?\d{1,9}(?![-\s]?\d)"
)


# ─── PII Masker ──────────────────────────────────────────────────────────────

class PiiMasker:
    """
    Scans text for sensitive PII and replaces instances with deterministic placeholders.
    Maintains a bidirectionally consistent mapping (same value -> same placeholder)
    for the lifetime of a request.
    """

    def __init__(self):
        self._forward: dict[str, str] = {}    # raw_value -> placeholder
        self._reverse: dict[str, str] = {}    # placeholder -> raw_value
        self._counts: dict[str, int] = defaultdict(int)

    @property
    def mapping(self) -> dict[str, str]:
        """Return copy of placeholder -> raw_value mapping."""
        return dict(self._reverse)

    def _get_or_create_placeholder(self, pii_type: str, raw_val: str) -> str:
        if raw_val in self._forward:
            return self._forward[raw_val]
        self._counts[pii_type] += 1
        placeholder = f"[{pii_type}_{self._counts[pii_type]}]"
        self._forward[raw_val] = placeholder
        self._reverse[placeholder] = raw_val
        return placeholder

    def _find_pii_spans(self, text: str) -> List[Tuple[int, int, str, str]]:
        """Identify non-overlapping PII spans in priority order."""
        accepted_spans: List[Tuple[int, int, str, str]] = []

        def overlaps(s: int, e: int) -> bool:
            return any(s < existing_e and e > existing_s for existing_s, existing_e, _, _ in accepted_spans)

        # 1. EMAIL (highest priority to avoid matching digits in local parts)
        for m in EMAIL_REGEX.finditer(text):
            s, e = m.span()
            if not overlaps(s, e):
                accepted_spans.append((s, e, "EMAIL", m.group()))

        # 2. SSN
        for m in SSN_REGEX.finditer(text):
            s, e = m.span()
            if not overlaps(s, e):
                accepted_spans.append((s, e, "SSN", m.group()))

        # 3. PAN
        for m in PAN_REGEX.finditer(text):
            s, e = m.span()
            if not overlaps(s, e):
                accepted_spans.append((s, e, "PAN", m.group()))

        # 4. CARD (13-19 digits, strictly verified by Luhn checksum)
        for m in CARD_CANDIDATE_REGEX.finditer(text):
            s, e = m.span()
            val = m.group()
            digits = [c for c in val if c.isdigit()]
            if 13 <= len(digits) <= 19 and is_valid_luhn(val):
                if not overlaps(s, e):
                    accepted_spans.append((s, e, "CARD", val))

        # 5. AADHAAR (12 digits, grouped or plain)
        for m in AADHAAR_REGEX.finditer(text):
            s, e = m.span()
            if not overlaps(s, e):
                accepted_spans.append((s, e, "AADHAAR", m.group()))

        # 6. PHONE (Indian mobile)
        for m in INDIAN_PHONE_REGEX.finditer(text):
            s, e = m.span()
            if not overlaps(s, e):
                accepted_spans.append((s, e, "PHONE", m.group()))

        # 7. PHONE (International)
        for m in INTL_PHONE_REGEX.finditer(text):
            s, e = m.span()
            val = m.group()
            digits = [c for c in val if c.isdigit()]
            if 7 <= len(digits) <= 15:
                if not overlaps(s, e):
                    accepted_spans.append((s, e, "PHONE", val))

        return accepted_spans

    def mask(self, text: str) -> str:
        """Replace detected PII with deterministic placeholders."""
        if not text or not isinstance(text, str):
            return text
        spans = self._find_pii_spans(text)
        if not spans:
            return text

        # Replace spans right-to-left so earlier string offsets remain valid
        for s, e, pii_type, raw_val in sorted(spans, key=lambda x: x[0], reverse=True):
            placeholder = self._get_or_create_placeholder(pii_type, raw_val)
            text = text[:s] + placeholder + text[e:]
        return text

    def mask_messages(self, messages: list[dict]) -> list[dict]:
        """Mask content across a list of chat message dictionaries."""
        masked_messages = []
        for m in messages:
            m_copy = dict(m)
            if "content" in m_copy and isinstance(m_copy["content"], str):
                m_copy["content"] = self.mask(m_copy["content"])
            masked_messages.append(m_copy)
        return masked_messages

    def unmask(self, text: str) -> str:
        """Replace placeholders in text with their original values."""
        if not text or not isinstance(text, str) or not self._reverse:
            return text
        # Replace longer placeholders first to avoid substring collisions
        for placeholder, original in sorted(self._reverse.items(), key=lambda x: len(x[0]), reverse=True):
            text = text.replace(placeholder, original)
        return text


# ─── Stream Unmasker ─────────────────────────────────────────────────────────

class StreamUnmasker:
    """
    Buffers streaming tokens to prevent placeholders like [EMAIL_1] from being
    split and exposed across token chunk boundaries.
    """

    def __init__(self, masker: PiiMasker):
        self.masker = masker
        self._buffer: str = ""

    def feed(self, token: str) -> str:
        """
        Feed token into buffer and return text safe to emit immediately.
        Holds back any text from an unfinished '[' until ']' arrives or the
        buffer passes 20 characters.
        """
        if not token:
            return ""
        self._buffer += token

        # If no open bracket exists in the buffer, emit everything unmasked
        last_open = self._buffer.rfind("[")
        if last_open == -1:
            out = self.masker.unmask(self._buffer)
            self._buffer = ""
            return out

        # If the last open bracket is already closed, emit through that closing bracket
        close = self._buffer.find("]", last_open)
        if close != -1:
            out = self.masker.unmask(self._buffer[:close + 1])
            remainder = self._buffer[close + 1:]
            self._buffer = ""
            if remainder:
                out += self.feed(remainder)
            return out

        # The last open bracket '[' has no matching ']' yet
        unfinished_len = len(self._buffer) - last_open
        if unfinished_len > 20:
            # Buffer passed 20 characters without closing ']', emit everything
            out = self.masker.unmask(self._buffer)
            self._buffer = ""
            return out

        # Safe to emit any text preceding the open bracket
        if last_open > 0:
            out = self.masker.unmask(self._buffer[:last_open])
            self._buffer = self._buffer[last_open:]
            return out

        # Buffer starts with '[' and is <= 20 chars, hold back
        return ""

    def flush(self) -> str:
        """Flush remaining buffered characters at the end of the stream."""
        if not self._buffer:
            return ""
        out = self.masker.unmask(self._buffer)
        self._buffer = ""
        return out
