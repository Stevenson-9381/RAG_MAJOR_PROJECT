"""
src/text_norm.py — General Number-Word & Unit Normalization for Search (S3)
──────────────────────────────────────────────────────────────────────────
Produces normalized representations of English number words (e.g., "six hundred
and forty" -> "640", "minus five" -> "-5", "three point four" -> "3.4") and
common SI units ("kilograms" -> "kg", "metres" -> "m", "degrees celsius" -> "C")
so BM25 and retrieval match regardless of whether numbers are spelled out or
written as digits.
"""

from __future__ import annotations

import re
from typing import Dict

_ONES: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_TENS: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES: Dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
}

_UNIT_MAP: Dict[str, str] = {
    "kilograms": "kg",
    "kilogram": "kg",
    "metres": "m",
    "metre": "m",
    "meters": "m",
    "meter": "m",
    "percent": "%",
    "celsius": "c",
    "degrees": "deg",
    "degree": "deg",
}

_WORD_SET = set(_ONES) | set(_TENS) | set(_SCALES) | {"and", "minus", "negative", "point"}


def _words_to_number_str(tokens: list[str]) -> str | None:
    """Convert a sequence of English number words into a numeric string."""
    if not tokens:
        return None
    neg = False
    idx = 0
    if tokens[0] in ("minus", "negative"):
        neg = True
        idx = 1
    if idx >= len(tokens):
        return None

    # Handle "X point Y"
    if "point" in tokens[idx:]:
        pt_pos = tokens.index("point", idx)
        int_part = _words_to_number_str(tokens[idx:pt_pos])
        frac_tokens = tokens[pt_pos + 1:]
        if int_part is None or not frac_tokens:
            return None
        frac_digits = []
        for ft in frac_tokens:
            if ft in _ONES and _ONES[ft] < 10:
                frac_digits.append(str(_ONES[ft]))
            else:
                return None
        val_str = f"{int_part}.{''.join(frac_digits)}"
        return f"-{val_str}" if neg else val_str

    current = 0
    total = 0
    has_num = False
    for tok in tokens[idx:]:
        if tok == "and":
            continue
        if tok in _ONES:
            current += _ONES[tok]
            has_num = True
        elif tok in _TENS:
            current += _TENS[tok]
            has_num = True
        elif tok == "hundred":
            current = (current or 1) * 100
            has_num = True
        elif tok == "thousand":
            total += (current or 1) * 1000
            current = 0
            has_num = True
        else:
            return None

    if not has_num:
        return None
    val = total + current
    return f"-{val}" if neg else str(val)


def normalize_numbers_and_units(text: str) -> str:
    """
    Return `text` augmented with normalized numeric and unit tokens so both
    spelled-out numbers ("six hundred and forty") and digits ("640") match.
    """
    if not text:
        return ""

    # Tokenize keeping hyphenated number words split (e.g. "forty-one" -> "forty", "one")
    raw_tokens = re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?", text.lower())
    extra_tokens: list[str] = []

    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if tok in _UNIT_MAP:
            extra_tokens.append(_UNIT_MAP[tok])
        if tok in _WORD_SET and tok != "and":
            j = i
            while j < len(raw_tokens) and raw_tokens[j] in _WORD_SET:
                j += 1
            num_str = _words_to_number_str(raw_tokens[i:j])
            if num_str is not None:
                extra_tokens.append(num_str)
                i = j
                continue
        i += 1

    if not extra_tokens:
        return text
    return f"{text}\n[norm: {' '.join(extra_tokens)}]"
