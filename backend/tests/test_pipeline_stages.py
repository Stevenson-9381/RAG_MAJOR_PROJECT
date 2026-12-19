"""
tests/test_pipeline_stages.py — Regression Tests for S3, S9, Completeness & Tracer
──────────────────────────────────────────────────────────────────────────────────
"""

from unittest.mock import MagicMock, patch
from langchain.schema import Document

from src.completeness import (
    DecomposedQuestions,
    SubAnswer,
    SubAnswersPayload,
    answer_with_completeness,
    verify_quote,
)
from src.text_norm import normalize_numbers_and_units


def test_s3_normalize_numbers_and_units():
    """S3 normalization converts spelled-out numbers and units to canonical tokens."""
    norm1 = normalize_numbers_and_units("The rated payload is six hundred and forty kilograms.")
    assert "640" in norm1
    assert "kg" in norm1

    norm2 = normalize_numbers_and_units("Not rated below minus five degrees Celsius.")
    assert "-5" in norm2
    assert "deg" in norm2

    norm3 = normalize_numbers_and_units("Minimum aisle width is three point four metres.")
    assert "3.4" in norm3
    assert "m" in norm3

    norm4 = normalize_numbers_and_units("Above forty-one degrees the unit derates.")
    assert "41" in norm4


def test_step4_verify_quote_verbatim_only():
    """Quote verification accepts verbatim quotes and rejects fabricated quotes."""
    chunks = [
        Document(
            page_content="The Amber Lock is a two-person rule: the second person holds the pendant.",
            metadata={"source": "manual.pdf", "chunk_index": 4},
        )
    ]
    assert verify_quote("The Amber Lock is a two-person rule", chunks) is True
    assert verify_quote("The Amber Lock requires five supervisors", chunks) is False


def test_step4_completeness_decomposition_and_targeted_retry():
    """Multi-part question runs targeted sub-retrieval when one sub-answer is missing."""
    initial_docs = [
        Document(
            page_content="Any work inside the chassis envelope requires the lockout sequence known on site as the Amber Lock.",
            metadata={"source": "manual.pdf", "page": 0, "chunk_index": 4, "chunk_id": "c4"},
        )
    ]
    retry_doc = Document(
        page_content="The Amber Lock is a two-person rule: the second person holds the pendant.",
        metadata={"source": "manual.pdf", "page": 0, "chunk_index": 5, "chunk_id": "c5"},
    )

    mock_provider = MagicMock()
    mock_provider.generate_structured.side_effect = [
        DecomposedQuestions(sub_questions=["What is the lockout procedure called?", "How many people does it need?"]),
        SubAnswersPayload(items=[
            SubAnswer(
                sub_question="What is the lockout procedure called?",
                answerable=True,
                answer="Amber Lock",
                supporting_quote="lockout sequence known on site as the Amber Lock",
                chunk_id="c4",
            ),
            SubAnswer(
                sub_question="How many people does it need?",
                answerable=False,
                answer="not_in_document",
                supporting_quote="",
                chunk_id="",
            ),
        ]),
        SubAnswersPayload(items=[
            SubAnswer(
                sub_question="How many people does it need?",
                answerable=True,
                answer="Two people",
                supporting_quote="The Amber Lock is a two-person rule",
                chunk_id="c5",
            ),
        ]),
    ]

    with patch("src.completeness.expand_neighbor_chunks", side_effect=lambda docs, uid: docs), \
         patch("src.completeness.retrieve_and_rerank", return_value=[retry_doc]):
        res = answer_with_completeness(
            "What is the lockout procedure called and how many people does it need?",
            "user_1",
            initial_docs,
            mock_provider,
        )

    assert res is not None
    assert res["complete"] is True
    assert res["refusal_reason"] is None
    assert "Amber Lock" in res["answer"]
    assert "Two people" in res["answer"]
