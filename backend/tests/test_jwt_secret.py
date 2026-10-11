"""
tests/test_jwt_secret.py — JWT Secret Key Validation Unit Tests
────────────────────────────────────────────────────────────────
Verifies strict JWT secret requirements:
  1. Missing or empty secret raises RuntimeError.
  2. Secret shorter than 32 characters raises RuntimeError.
  3. Valid 64-character secret passes validation.
"""

import pytest
from src.auth import validate_jwt_secret


def test_missing_jwt_secret_fails(monkeypatch):
    """Missing or empty JWT_SECRET_KEY must raise RuntimeError."""
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="missing or empty"):
        validate_jwt_secret()

    with pytest.raises(RuntimeError, match="missing or empty"):
        validate_jwt_secret("")

    with pytest.raises(RuntimeError, match="missing or empty"):
        validate_jwt_secret("   ")


def test_short_jwt_secret_fails():
    """Secret shorter than 32 characters must raise RuntimeError."""
    short_secret = "short-key-12345"
    assert len(short_secret) < 32

    with pytest.raises(RuntimeError, match="too short"):
        validate_jwt_secret(short_secret)


def test_valid_64_char_secret_passes():
    """A valid 64-character secret must pass validation and be returned."""
    valid_secret = "a" * 64
    assert len(valid_secret) == 64

    result = validate_jwt_secret(valid_secret)
    assert result == valid_secret
