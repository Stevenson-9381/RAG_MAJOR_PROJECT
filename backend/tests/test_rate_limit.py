"""
tests/test_rate_limit.py — Tests for SlowAPI Rate Limiting
──────────────────────────────────────────────────────────
Verifies:
(a) 6 login attempts in a minute -> the 6th returns 429 with Retry-After.
(b) 429 response contains {"detail": "Too many requests", "retry_after": <int>}.
(c) The limiter can be reset between tests via reset_rate_limiter().
(d) Limits for different authenticated users are independent.
(e) /health is exempt from rate limiting.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.rate_limit import reset_rate_limiter
from api import app, get_current_user


@pytest.fixture(autouse=True)
def clean_limiter():
    """Ensure limiter storage is reset before and after every test."""
    reset_rate_limiter()
    yield
    reset_rate_limiter()


def test_auth_rate_limit_six_logins_triggers_429():
    """6 login attempts in a minute -> the 6th attempt returns HTTP 429 with Retry-After."""
    client = TestClient(app)

    # 1st to 5th login attempts (will return 401 for invalid credentials, but are counted)
    for i in range(5):
        resp = client.post("/auth/login", json={"username": f"user_{i}", "password": "wrongpassword"})
        assert resp.status_code in (401, 200), f"Attempt {i+1} failed with unexpected status {resp.status_code}"

    # 6th attempt must be rate-limited with HTTP 429
    blocked_resp = client.post("/auth/login", json={"username": "user_6", "password": "wrongpassword"})
    assert blocked_resp.status_code == 429
    assert "Retry-After" in blocked_resp.headers
    retry_after = blocked_resp.headers["Retry-After"]
    assert int(retry_after) > 0

    data = blocked_resp.json()
    assert data["detail"] == "Too many requests"
    assert "retry_after" in data
    assert isinstance(data["retry_after"], int)


def test_limiter_reset_restores_quota():
    """Resetting the limiter clears the counter, allowing new requests."""
    client = TestClient(app)

    # Exhaust the 5/min login quota
    for _ in range(5):
        client.post("/auth/login", json={"username": "user", "password": "wrong"})
    assert client.post("/auth/login", json={"username": "user", "password": "wrong"}).status_code == 429

    # Reset limiter
    reset_rate_limiter()

    # Quota is restored
    resp = client.post("/auth/login", json={"username": "user", "password": "wrong"})
    assert resp.status_code != 429


def test_authenticated_user_limits_are_independent(monkeypatch):
    """Different authenticated users have independent quotas on user-keyed endpoints."""
    import src.config as config
    # Set a small chat limit for testing
    monkeypatch.setattr(config, "RATE_LIMIT_CHAT", "2/minute")
    reset_rate_limiter()

    client = TestClient(app)

    # User A sends requests up to limit
    user_a = {"user_id": "user_alpha", "username": "alpha"}
    app.dependency_overrides[get_current_user] = lambda: user_a

    # Two requests for User A succeed/process
    # Mock dependencies or test /conversations / status with user key
    from src.auth import create_access_token
    token_a = create_access_token({"sub": "user_alpha", "username": "alpha"})
    token_b = create_access_token({"sub": "user_beta", "username": "beta"})

    headers_a = {"Authorization": f"Bearer {token_a}"}
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # Exhaust user A's 2/min limit on /conversations
    resp_a1 = client.get("/conversations", headers=headers_a)
    resp_a2 = client.get("/conversations", headers=headers_a)
    assert resp_a1.status_code == 200
    assert resp_a2.status_code == 200

    # User B should NOT be affected by User A's activity
    app.dependency_overrides[get_current_user] = lambda: {"user_id": "user_beta", "username": "beta"}
    resp_b = client.get("/conversations", headers=headers_b)
    assert resp_b.status_code == 200

    app.dependency_overrides.clear()


def test_health_endpoint_is_exempt():
    """The /health check endpoint is exempt from rate limits."""
    client = TestClient(app)
    # Ping /health well over the normal rate limit
    for _ in range(20):
        resp = client.get("/health")
        assert resp.status_code == 200
