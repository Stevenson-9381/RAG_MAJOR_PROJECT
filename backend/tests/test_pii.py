"""
tests/test_pii.py — Comprehensive Unit & Integration Tests for PII Masking
──────────────────────────────────────────────────────────────────────────
Tests:
  - Each PII type masked with valid and invalid examples (including 16-digit Luhn failure)
  - Deterministic same-value -> same-placeholder mapping within request
  - Lossless round-trip mask -> unmask
  - StreamUnmasker buffering split placeholder across streaming tokens
  - Cloud mode with Ollama provider does NOT mask
  - Fake cloud provider never receives raw PII
"""

import os
import sys
from typing import Generator, List, Optional, Tuple, Union
import pytest
from pydantic import BaseModel

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from src.guardrails.pii import (
    PiiMasker,
    StreamUnmasker,
    is_valid_luhn,
)
from src.llm_provider import LLMProvider, PiiMaskingProviderWrapper, wrap_provider


# ─── 1. Luhn & Card Validation ───────────────────────────────────────────────

def test_luhn_algorithm():
    # 1234-5678-9012-3452 is valid Luhn (checksum % 10 == 0)
    assert is_valid_luhn("1234-5678-9012-3452") is True
    assert is_valid_luhn("1234567890123452") is True
    assert is_valid_luhn("4000001234567899") is True

    # 1234-5678-9012-3456 fails Luhn
    assert is_valid_luhn("1234-5678-9012-3456") is False
    assert is_valid_luhn("1234567890123456") is False

    # Length constraints (< 13 or > 19 digits)
    assert is_valid_luhn("123456789012") is False  # 12 digits
    assert is_valid_luhn("12345678901234567890") is False  # 20 digits


def test_card_masking_and_invalid_luhn_not_masked():
    masker = PiiMasker()

    # Valid Luhn card -> masked
    valid_card = "1234-5678-9012-3452"
    masked = masker.mask(f"Card number is {valid_card}")
    assert "[CARD_1]" in masked
    assert valid_card not in masked

    # 16-digit number failing Luhn -> NOT masked
    invalid_card = "1234-5678-9012-3456"
    unmasked = masker.mask(f"Tracking code is {invalid_card}")
    assert "[CARD_" not in unmasked
    assert invalid_card in unmasked


# ─── 2. Individual PII Types (Valid vs Invalid) ──────────────────────────────

def test_email_masking():
    masker = PiiMasker()
    # Valid
    valid_email = "employee.name@example.org"
    res = masker.mask(f"Contact {valid_email} for assistance.")
    assert "[EMAIL_1]" in res
    assert valid_email not in res

    # Invalid
    invalid_texts = ["not-an-email", "@missinguser.com", "user@", "plainword"]
    for text in invalid_texts:
        assert masker.mask(text) == text


def test_phone_masking():
    masker = PiiMasker()
    # Valid Indian mobile
    p1 = "+91 9876543210"
    p2 = "9876543210"
    p3 = "+91-87654-32109"
    m1 = masker.mask(f"Call {p1} or {p2} or {p3}")
    assert "[PHONE_1]" in m1
    assert "[PHONE_2]" in m1
    assert "[PHONE_3]" in m1
    assert p1 not in m1 and p2 not in m1 and p3 not in m1

    # Valid International
    intl1 = "+1-555-123-4567"
    intl2 = "+44 20 7946 0958"
    m_intl = masker.mask(f"US: {intl1}, UK: {intl2}")
    assert "[PHONE_4]" in m_intl
    assert "[PHONE_5]" in m_intl

    # Invalid (too short, doesn't match mobile prefixes, math formulas)
    invalids = ["Call 12345", "Total is +1", "Model 1234567890"]
    for inv in invalids:
        # 1234567890 starts with 1, which is not an Indian mobile prefix (6-9)
        assert "[PHONE_" not in masker.mask(inv)


def test_aadhaar_masking():
    masker = PiiMasker()
    # Valid 12-digit grouped & plain
    a1 = "1234 5678 9012"
    a2 = "1234-5678-9012"
    a3 = "987654321098"
    masked = masker.mask(f"Aadhaar records: {a1}, {a2}, {a3}")
    assert "[AADHAAR_1]" in masked
    assert "[AADHAAR_2]" in masked
    assert "[AADHAAR_3]" in masked
    assert a1 not in masked and a2 not in masked and a3 not in masked

    # Invalid (11 digits, 13 digits - must not be part of longer number)
    assert "[AADHAAR_" not in masker.mask("Invoice 1234567890123")
    assert "[AADHAAR_" not in masker.mask("Short 12345678901")


def test_pan_masking():
    masker = PiiMasker()
    # Valid PAN: 5 letters, 4 digits, 1 letter
    pan1 = "ABCDE1234F"
    pan2 = "xyzpq9876m"
    masked = masker.mask(f"PAN: {pan1} and {pan2}")
    assert "[PAN_1]" in masked
    assert "[PAN_2]" in masked
    assert pan1 not in masked and pan2 not in masked

    # Invalid PAN
    invalids = ["ABCD1234F", "ABCDEF1234F", "ABCDE12345", "12345ABCDE"]
    for inv in invalids:
        assert "[PAN_" not in masker.mask(f"ID: {inv}")


def test_ssn_masking():
    masker = PiiMasker()
    # Valid SSN: ###-##-####
    ssn = "123-45-6789"
    masked = masker.mask(f"SSN: {ssn}")
    assert "[SSN_1]" in masked
    assert ssn not in masked

    # Invalid SSN
    invalids = ["123-456-789", "123456789", "12-345-6789"]
    for inv in invalids:
        assert "[SSN_" not in masker.mask(inv)


# ─── 3. Determinism: Same Value -> Same Placeholder ──────────────────────────

def test_same_value_same_placeholder():
    masker = PiiMasker()
    email_a = "lead@enterprise.com"
    email_b = "support@enterprise.com"

    text = f"First mention {email_a}, second mention {email_a}, and third mention {email_a}."
    masked = masker.mask(text)

    # All three mentions must receive [EMAIL_1]
    assert masked.count("[EMAIL_1]") == 3
    assert "[EMAIL_2]" not in masked

    # Distinct value receives [EMAIL_2]
    masked_b = masker.mask(f"Another email is {email_b} and again {email_a}.")
    assert "[EMAIL_2]" in masked_b
    assert "[EMAIL_1]" in masked_b


# ─── 4. Round Trip: Mask -> Unmask ───────────────────────────────────────────

def test_round_trip_mask_unmask():
    masker = PiiMasker()
    original_text = (
        "Customer profile: Email: john.doe@secure.org, Phone: +91 9876543210, "
        "Aadhaar: 1234 5678 9012, PAN: ABCDE1234F, Card: 1234-5678-9012-3452, "
        "SSN: 987-65-4321. Please verify."
    )

    masked = masker.mask(original_text)
    assert "john.doe@secure.org" not in masked
    assert "+91 9876543210" not in masked
    assert "1234 5678 9012" not in masked
    assert "ABCDE1234F" not in masked
    assert "1234-5678-9012-3452" not in masked
    assert "987-65-4321" not in masked

    # Verify all placeholder types present
    assert "[EMAIL_1]" in masked
    assert "[PHONE_1]" in masked
    assert "[AADHAAR_1]" in masked
    assert "[PAN_1]" in masked
    assert "[CARD_1]" in masked
    assert "[SSN_1]" in masked

    # Unmask restores exact original text
    restored = masker.unmask(masked)
    assert restored == original_text


# ─── 5. StreamUnmasker Split Placeholder Handling ────────────────────────────

def test_stream_unmasker_handles_placeholder_split_across_tokens():
    masker = PiiMasker()
    raw_email = "alice@example.com"
    # Seed mapping
    masker.mask(f"User email: {raw_email}")
    assert masker.mapping.get("[EMAIL_1]") == raw_email

    unmasker = StreamUnmasker(masker)

    # Stream tokens that split [EMAIL_1] across boundaries: "[EM", "AIL_", "1]"
    t1 = unmasker.feed("[EM")
    assert t1 == "", "Expected incomplete opening bracket to be held back"

    t2 = unmasker.feed("AIL_")
    assert t2 == "", "Expected incomplete placeholder to remain buffered"

    t3 = unmasker.feed("1]")
    assert t3 == raw_email, "Expected closing bracket to trigger unmasking"

    t4 = unmasker.feed(" is confirmed.")
    assert t4 == " is confirmed."

    remaining = unmasker.flush()
    assert remaining == ""


def test_stream_unmasker_with_surrounding_text():
    masker = PiiMasker()
    raw_phone = "+91 9876543210"
    masker.mask(f"Phone: {raw_phone}")
    assert masker.mapping.get("[PHONE_1]") == raw_phone

    unmasker = StreamUnmasker(masker)
    tokens = ["Contact ", "[PH", "ONE", "_1", "]", " right away."]
    emitted = []
    for tok in tokens:
        out = unmasker.feed(tok)
        if out:
            emitted.append(out)
    final = unmasker.flush()
    if final:
        emitted.append(final)

    full_output = "".join(emitted)
    assert full_output == f"Contact {raw_phone} right away."


# ─── 6. Provider Wrapper & Cloud Mode Verification ───────────────────────────

class MockOllamaProvider(LLMProvider):
    def __init__(self):
        super().__init__()
        self.received_messages: List[dict] = []

    @property
    def name(self) -> str:
        return "ollama"

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
    ):
        self.received_messages = list(messages)
        content = "Ollama response with " + messages[-1]["content"]
        if stream:
            def _gen():
                yield content
            return _gen()
        return content


class MockGroqProvider(LLMProvider):
    def __init__(self):
        super().__init__()
        self.received_messages: List[dict] = []

    @property
    def name(self) -> str:
        return "groq"

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
    ):
        self.received_messages = list(messages)
        user_content = messages[-1]["content"]
        reply = f"Acknowledged: {user_content}"
        if stream:
            def _gen():
                yield reply
            return _gen()
        return reply


def test_cloud_mode_with_ollama_provider_does_not_mask(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "cloud")
    ollama = MockOllamaProvider()
    wrapped = PiiMaskingProviderWrapper(ollama)

    raw_query = "My confidential email is user@internal.local"
    messages = [{"role": "user", "content": raw_query}]

    # Call wrapped chat
    res = wrapped.chat(messages, stream=False)

    # In cloud mode, Ollama calls MUST NOT be masked
    assert len(ollama.received_messages) == 1
    assert ollama.received_messages[0]["content"] == raw_query
    assert "user@internal.local" in ollama.received_messages[0]["content"]
    assert "[EMAIL_" not in ollama.received_messages[0]["content"]


def test_fake_cloud_provider_never_receives_raw_email(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "cloud")
    groq = MockGroqProvider()
    wrapped = PiiMaskingProviderWrapper(groq)

    secret_email = "confidential_ceo@enterprise.com"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": f"The secret contact is {secret_email}."},
    ]

    # Execute chat call through wrapper
    result = wrapped.chat(messages, stream=False)

    # 1. Verify Groq provider NEVER received raw email
    assert len(groq.received_messages) == 2
    groq_user_msg = groq.received_messages[1]["content"]
    assert secret_email not in groq_user_msg, "Security violation: Raw email sent to cloud provider!"
    assert "[EMAIL_1]" in groq_user_msg, "Expected placeholder in cloud provider message"

    # 2. Verify wrapper unmasked result for caller/user
    assert secret_email in result, "User should see their unmasked email in response"
    assert "[EMAIL_1]" not in result


def test_fake_cloud_provider_streaming_unmasks_to_user(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "cloud")
    groq = MockGroqProvider()
    wrapped = PiiMaskingProviderWrapper(groq)

    secret_phone = "+91 9988776655"
    messages = [{"role": "user", "content": f"Dial {secret_phone}"}]

    stream_gen = wrapped.chat(messages, stream=True)
    chunks = list(stream_gen)
    full_output = "".join(chunks)

    # Provider received masked placeholder
    assert secret_phone not in groq.received_messages[0]["content"]
    assert "[PHONE_1]" in groq.received_messages[0]["content"]

    # Stream returned to user has unmasked phone
    assert secret_phone in full_output
    assert "[PHONE_1]" not in full_output


class ContactInfo(BaseModel):
    email: str
    note: str


def test_fake_cloud_provider_structured_unmasks_to_caller(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "cloud")

    class StructuredMockGroq(MockGroqProvider):
        def generate_structured(self, messages: list[dict], schema: type[BaseModel], max_retries: int = 2):
            self.received_messages = list(messages)
            # Returns structured object containing placeholder
            return schema(email="[EMAIL_1]", note="Contact: [EMAIL_1]")

    groq = StructuredMockGroq()
    wrapped = PiiMaskingProviderWrapper(groq)

    secret = "ceo@corporate.example"
    messages = [{"role": "user", "content": f"Find {secret}"}]

    res = wrapped.generate_structured(messages, ContactInfo)

    # 1. Groq received placeholder
    assert secret not in groq.received_messages[0]["content"]
    assert "[EMAIL_1]" in groq.received_messages[0]["content"]

    # 2. Returned Pydantic model is unmasked
    assert isinstance(res, ContactInfo)
    assert res.email == secret
    assert res.note == f"Contact: {secret}"

