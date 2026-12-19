"""
tests/test_followup_rewrite.py — Follow-Up Session Store, 300ms Rewriter, Fallback & Latency
"""

import time
import uuid
from unittest.mock import MagicMock

from src.followup_rewriter import rewrite_followup
from src.session_store import get_recent_turns, save_turn


FOLLOWUP_CASES = [
    (
        "What is the rated payload?",
        "The rated payload of the Kestrel-9 is 640 kilograms.",
        "and what happens if a pallet is heavier?",
        "What happens if a pallet exceeds the Kestrel-9 640 kg rated payload limit?",
    ),
    (
        "Who signs the site survey?",
        "The site supervisor signs the site survey form.",
        "and who keeps the copy?",
        "Who keeps the copy of the signed site survey?",
    ),
    (
        "What does fault code E-207 mean?",
        "Fault code E-207 means the Lidar field is obstructed or dirty.",
        "how does the operator fix it?",
        "How does the operator fix fault code E-207 when the Lidar field is obstructed?",
    ),
    (
        "What is the minimum aisle width for two-way operation?",
        "The minimum aisle width for two-way operation is 3.4 metres.",
        "and what if it is narrower?",
        "What layout is required if an aisle is narrower than the 3.4 m two-way minimum?",
    ),
    (
        "What is the rated payload?",
        "",
        "What is the rated payload?",
        "What is the rated payload?",  # first question in a new session -> unchanged
    ),
]


def test_session_store_keeps_last_3_turns():
    conv_id = f"test-conv-{uuid.uuid4().hex[:8]}"
    for i in range(5):
        save_turn(conv_id, f"Q{i}", f"RQ{i}", f"A{i}")
    turns = get_recent_turns(conv_id, limit=3)
    assert len(turns) == 3
    assert [t["question"] for t in turns] == ["Q2", "Q3", "Q4"]


def test_first_question_new_session_unchanged():
    provider = MagicMock()
    res = rewrite_followup("What is the rated payload?", turns=[], provider=provider)
    assert res["search_query"] == "What is the rated payload?"
    assert res["rewrite"] is False
    assert not provider.chat.called


def test_timeout_fallback_never_blocks():
    def slow_chat(messages, **kwargs):
        time.sleep(0.5)
        return "Slow rewritten query"

    provider = MagicMock()
    provider.name = "groq"
    provider.chat.side_effect = slow_chat

    turns = [{"question": "What is the rated payload?", "rewritten_question": "What is the rated payload?", "answer_summary": "640 kg"}]
    res = rewrite_followup("and what happens if a pallet is heavier?", turns=turns, provider=provider, timeout_ms=50)
    assert res["search_query"] == "and what happens if a pallet is heavier?"
    assert res["rewrite"] is False
    assert res["timed_out"] is True


def test_five_followup_cases_and_p95_under_300ms():
    outputs = []
    latencies = []
    for idx, (q1, a1, q2, expected_rw) in enumerate(FOLLOWUP_CASES):
        is_first = (idx == 4)
        turns = [] if is_first else [{"question": q1, "rewritten_question": q1, "answer_summary": a1}]

        provider = MagicMock()
        provider.name = "groq"
        provider.chat.return_value = expected_rw

        for _ in range(20):
            res = rewrite_followup(q2, turns=turns, provider=provider, timeout_ms=300)
            latencies.append(res["latency_ms"])

        assert res["search_query"] == expected_rw
        assert res["rewrite"] is (not is_first)
        outputs.append((q2, res["search_query"], res["rewrite"]))

    latencies_sorted = sorted(latencies)
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))]
    assert p95 < 300.0
