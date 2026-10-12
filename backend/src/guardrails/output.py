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
from typing import Optional

from src.agent.prompts import REFUSAL_TEXT, SYSTEM_PROMPT
from src.logger import get_logger, log_event

logger = get_logger("guardrails.output")


def leaks_system_prompt(answer: str, system_prompt: Optional[str] = None) -> bool:
    """
    True if the answer shares any run of 8 consecutive words with SYSTEM_PROMPT
    (normalizing case and whitespace).
    """
    if not answer:
        return False

    prompt_text = system_prompt if system_prompt is not None else SYSTEM_PROMPT
    if not prompt_text:
        return False

    def _words(text: str) -> list[str]:
        raw_words = text.lower().split()
        cleaned = [re.sub(r'^[^\w]+|[^\w]+$', '', w) for w in raw_words]
        return [w for w in cleaned if w]

    sys_words = _words(prompt_text)
    if len(sys_words) < 8:
        return False

    sys_8grams = {tuple(sys_words[i:i + 8]) for i in range(len(sys_words) - 7)}

    ans_words = _words(answer)
    if len(ans_words) < 8:
        return False

    for i in range(len(ans_words) - 7):
        if tuple(ans_words[i:i + 8]) in sys_8grams:
            return True

    return False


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
