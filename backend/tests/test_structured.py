"""
tests/test_structured.py — Tests for Structured Output & Citation Validation
─────────────────────────────────────────────────────────────────────────────
Verifies:
- FakeProvider: valid JSON passes
- FakeProvider: invalid JSON then valid JSON succeeds on retry
- FakeProvider: always-invalid raises StructuredOutputError
- build_answer_payload: cited file not in sources -> valid False
- build_answer_payload: refusal detected ("I don't know")
- build_answer_payload: valid citations produce citations_valid=True
"""

import pytest
from pydantic import BaseModel, Field

from src.llm_provider import LLMProvider, StructuredOutputError
from src.schemas.answer import Citation, AnswerPayload, build_answer_payload


class SampleSchema(BaseModel):
    title: str
    count: int = Field(..., ge=1)


class FakeProvider(LLMProvider):
    """Test LLM provider that returns predetermined responses sequentially."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_history: list[list[dict]] = []

    @property
    def name(self) -> str:
        return "fake_provider"

    def chat(self, messages: list[dict], stream: bool = True, yield_reasoning: bool = False):
        if not self._responses:
            raise RuntimeError("No more responses configured in FakeProvider.")
        return self._responses.pop(0)

    def _call_structured_raw(self, messages: list[dict], schema: type[BaseModel]) -> str:
        self.call_history.append([dict(m) for m in messages])
        if not self._responses:
            raise RuntimeError("No more responses configured in FakeProvider.")
        return self._responses.pop(0)


def test_valid_json_passes():
    """Valid JSON matching schema parses on first attempt."""
    provider = FakeProvider(['{"title": "Overview", "count": 5}'])
    messages = [{"role": "user", "content": "Generate overview"}]

    res = provider.generate_structured(messages, SampleSchema)
    assert isinstance(res, SampleSchema)
    assert res.title == "Overview"
    assert res.count == 5
    assert len(provider.call_history) == 1


def test_invalid_json_then_valid_succeeds_on_retry():
    """Invalid JSON triggers retry with feedback message and succeeds on second attempt."""
    provider = FakeProvider([
        "Sorry, I cannot give JSON directly.",  # invalid JSON
        '{"title": "Retry Success", "count": 2}',  # valid JSON
    ])
    messages = [{"role": "user", "content": "Generate overview"}]

    res = provider.generate_structured(messages, SampleSchema, max_retries=2)
    assert isinstance(res, SampleSchema)
    assert res.title == "Retry Success"
    assert res.count == 2
    assert len(provider.call_history) == 2

    # Verify that second call contained the error feedback message
    second_call_messages = provider.call_history[1]
    assert any("Your last output was invalid:" in m.get("content", "") for m in second_call_messages)


def test_always_invalid_raises_structured_output_error():
    """Always-invalid JSON exhausts retries and raises StructuredOutputError."""
    provider = FakeProvider([
        '{"title": "Bad"}',  # missing required 'count' field
        "Still not JSON",
        '{"title": "Invalid count", "count": 0}',  # ge=1 violated
    ])
    messages = [{"role": "user", "content": "Generate overview"}]

    with pytest.raises(StructuredOutputError) as exc_info:
        provider.generate_structured(messages, SampleSchema, max_retries=2)

    assert "failed to generate valid structured output" in str(exc_info.value).lower()
    assert len(provider.call_history) == 3


def test_answer_payload_cited_file_not_in_sources():
    """Cited filename that is not in retrieved sources is marked valid=False."""
    answer = "The SLA provides 99.9% uptime [Source: invented_handbook.pdf]."
    sources = [{"file": "real_sla.pdf", "page": 1}]

    payload = build_answer_payload(answer, sources, provider="groq")
    assert isinstance(payload, AnswerPayload)
    assert len(payload.citations) == 1
    citation = payload.citations[0]
    assert citation.filename == "invented_handbook.pdf"
    assert citation.valid is False
    assert payload.citations_valid is False
    assert payload.refused is False


def test_answer_payload_refusal_detected():
    """Refusal answer ('I don't know') sets refused=True."""
    refusal_answer = "I don't know — this isn't covered in the uploaded documents."
    sources = []

    payload = build_answer_payload(refusal_answer, sources, provider="gate")
    assert payload.refused is True
    assert payload.citations == []
    assert payload.citations_valid is True
    assert payload.provider == "gate"


def test_answer_payload_valid_citations():
    """Valid citation in retrieved sources sets valid=True and citations_valid=True."""
    answer = (
        "Employees get 25 days PTO [Source: handbook.docx, Page: 3]. "
        "Uptime SLA is 99.99% [Source: sla.pdf]."
    )
    sources = [
        {"file": "handbook.docx", "page": 3},
        {"file": "sla.pdf", "page": 1},
    ]

    payload = build_answer_payload(answer, sources, provider="groq")
    assert len(payload.citations) == 2
    assert payload.citations[0].filename == "handbook.docx"
    assert payload.citations[0].page == 3
    assert payload.citations[0].valid is True

    assert payload.citations[1].filename == "sla.pdf"
    assert payload.citations[1].valid is True

    assert payload.citations_valid is True
    assert payload.refused is False
