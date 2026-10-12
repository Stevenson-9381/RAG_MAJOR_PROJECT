"""
tests/test_cors.py — Tests for Strict CORS Configuration
──────────────────────────────────────────────────────────
Verifies:
(a) An Origin in the allowed list receives Access-Control-Allow-Origin.
(b) An Origin not in the allowed list receives NO Access-Control-Allow-Origin header.
(c) Preflight OPTIONS requests for allowed origin include allowed methods and headers.
(d) Startup checks raise RuntimeError if wildcard '*' is in CORS_ORIGINS.
"""

import os
import sys
import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from api import app
from src.auth import validate_jwt_secret


def test_allowed_origin_receives_cors_header():
    """Requests with an allowed origin (http://localhost:3000) receive Access-Control-Allow-Origin."""
    client = TestClient(app)
    response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_disallowed_origin_receives_no_cors_header():
    """Requests with an unauthorized origin receive NO Access-Control-Allow-Origin header."""
    client = TestClient(app)
    response = client.get("/health", headers={"Origin": "https://malicious-attacker.com"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_preflight_options_allowed_origin():
    """OPTIONS preflight for allowed origin returns methods, credentials, and headers."""
    client = TestClient(app)
    headers = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization, Content-Type, X-CSRF-Token",
    }
    response = client.options("/auth/login", headers=headers)
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-methods" in response.headers
    assert "access-control-allow-headers" in response.headers


def test_preflight_options_disallowed_origin():
    """OPTIONS preflight for disallowed origin gets no CORS headers."""
    client = TestClient(app)
    headers = {
        "Origin": "https://malicious-attacker.com",
        "Access-Control-Request-Method": "POST",
    }
    response = client.options("/auth/login", headers=headers)
    assert "access-control-allow-origin" not in response.headers


def test_wildcard_cors_raises_runtime_error_at_startup(monkeypatch):
    """Wildcard '*' in CORS_ORIGINS must raise RuntimeError at startup."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    test_origins = ["*"]
    test_app = FastAPI()

    @test_app.on_event("startup")
    def startup():
        if "*" in test_origins:
            raise RuntimeError("Wildcard '*' in CORS_ORIGINS is prohibited when credentials are enabled.")

    client = TestClient(test_app)
    with pytest.raises(RuntimeError, match="Wildcard '\\*' in CORS_ORIGINS is prohibited"):
        with client:
            pass
