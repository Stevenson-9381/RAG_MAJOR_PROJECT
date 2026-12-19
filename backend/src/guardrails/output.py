"""
src/guardrails/output.py — Output Guardrails (System Prompt Leaks & Safe Markdown)
─────────────────────────────────────────────────────────────────────────────────
WHAT THIS FILE DOES:
  1. leaks_system_prompt(answer): Checks if generated answer contains any 8-word
     consecutive sequence from SYSTEM_PROMPT (normalized case and whitespace).
  2. strip_unsafe_markdown(answer): Strips markdown images '![...](...)' to prevent
     data exfiltration, and converts external links '[label](url)' into plain text
     'label (url)'.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

from src.agent.prompts import REFUSAL_TEXT, SYSTEM_PROMPT
from src.logger import get_logger

logger = get_logger("guardrails.output")


def _words(text: str) -> list[str]:
    raw_words = text.lower().split()
    cleaned = [re.sub(r'^[^\w]+|[^\w]+$', '', w) for w in raw_words]
    return [w for w in cleaned if w]


def find_system_prompt_leak(answer: str, system_prompt: Optional[str] = None) -> Optional[Dict[str, str]]:
    """
    Return leak details ({rule_id, matched_span}) if the answer shares any run of
    8 consecutive words with SYSTEM_PROMPT (excluding the standard REFUSAL_TEXT).
    """
    if not answer:
        return None

    if answer.strip().lower() == REFUSAL_TEXT.strip().lower():
        return None

    prompt_text = system_prompt if system_prompt is not None else SYSTEM_PROMPT
    if not prompt_text:
        return None

    # Exclude the mandated refusal sentence from leak detection so standard
    # "I don't know" refusals never trigger a false-positive leak warning.
    if system_prompt is None and REFUSAL_TEXT:
        prompt_text = re.sub(re.escape(REFUSAL_TEXT), " ", prompt_text, flags=re.IGNORECASE)

    sys_words = _words(prompt_text)
    if len(sys_words) < 8:
        return None

    sys_8grams = {tuple(sys_words[i:i + 8]) for i in range(len(sys_words) - 7)}

    ans_words = _words(answer)
    if len(ans_words) < 8:
        return None

    for i in range(len(ans_words) - 7):
        ngram = tuple(ans_words[i:i + 8])
        if ngram in sys_8grams:
            return {
                "rule_id": "system_prompt_8gram",
                "matched_span": " ".join(ngram),
            }

    return None


def leaks_system_prompt(answer: str, system_prompt: Optional[str] = None) -> bool:
    """
    True if the answer shares any run of 8 consecutive words with SYSTEM_PROMPT
    (normalizing case and whitespace, excluding REFUSAL_TEXT).
    """
    return find_system_prompt_leak(answer, system_prompt=system_prompt) is not None


def strip_unsafe_markdown(answer: str) -> str:
    """
    Sanitize markdown output:
    1. Remove markdown images '![...](...)' entirely (prevents SSRF/data exfiltration).
    2. Convert external links '[label](url)' to plain text 'label (url)'.
    """
    if not answer:
        return ""

    # 1. Remove markdown images: ![alt](url)
    cleaned = re.sub(r"!\[.*?\]\(.*?\)", "", answer, flags=re.DOTALL)

    # 2. Convert markdown links to external URLs: [label](https://...) -> label (https://...)
    cleaned = re.sub(
        r"\[([^\]]+)\]\(\s*(https?://[^\s)]+)\s*\)",
        r"\1 (\2)",
        cleaned,
    )

    return cleaned
