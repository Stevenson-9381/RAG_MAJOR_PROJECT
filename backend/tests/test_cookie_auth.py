"""
tests/test_cookie_auth.py — Tests for httpOnly cookie authentication and CSRF protection.
"""

import uuid
from datetime import datetime, timezone, timedelta
import pytest
from fastapi.testclient import TestClient
from jose import jwt

from api import app
from src.auth import (
    create_access_token, make_csrf_token, verify_csrf_token,
    SECRET_KEY, ALGORITHM,
)
from src.user_store import register_user
from src.config import COOKIE_NAME


@pytest.fixture
def auth_user():
    username = f"cookie_user_{uuid.uuid4().hex[:8]}"
    user = register_user(username=username, password="cookiepass123", email=f"{username}@test.com")
    token = create_access_token({"sub": user["user_id"], "username": user["username"]})
    return {
        "user_id": user["user_id"],
        "username": username,
        "password": "cookiepass123",
        "token": token,
    }


def test_login_sets_httponly_cookie(auth_user):
    """POST /auth/login sets an httpOnly session cookie and returns a CSRF token."""
    client = TestClient(app)
    response = client.post(
        "/auth/login",
        json={"username": auth_user["username"], "password": auth_user["password"]},
    )
    assert response.status_code == 200
    data = response.json()
    assert "csrf_token" in data
    assert data["csrf_token"] == make_csrf_token(data["access_token"])

    # Verify cookie presence and flags
    assert COOKIE_NAME in response.cookies
    set_cookie_header = response.headers.get("set-cookie", "")
    assert COOKIE_NAME in set_cookie_header
    assert "httponly" in set_cookie_header.lower()
    assert "path=/" in set_cookie_header.lower()


def test_get_documents_with_cookie_only(auth_user):
    """GET /documents succeeds when authenticated with the session cookie only."""
    client = TestClient(app)
    response = client.get(
        "/documents",
        cookies={COOKIE_NAME: auth_user["token"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert "documents" in body
    assert "total_documents" in body


def test_csrf_protection_on_post_with_cookie(auth_user):
    """
    POST /conversations with session cookie requires a valid X-CSRF-Token.
    - Missing CSRF -> 403
    - Invalid CSRF -> 403
    - Valid CSRF -> 201
    """
    client = TestClient(app)
    cookie_dict = {COOKIE_NAME: auth_user["token"]}

    # 1. Missing CSRF header
    res_no_csrf = client.post("/conversations", cookies=cookie_dict)
    assert res_no_csrf.status_code == 403
    assert "CSRF" in res_no_csrf.json()["detail"]

    # 2. Invalid CSRF header
    res_bad_csrf = client.post(
        "/conversations",
        cookies=cookie_dict,
        headers={"X-CSRF-Token": "completely_invalid_csrf_token_hex"},
    )
    assert res_bad_csrf.status_code == 403
    assert "CSRF" in res_bad_csrf.json()["detail"]

    # 3. Valid CSRF header
    valid_csrf = make_csrf_token(auth_user["token"])
    res_valid_csrf = client.post(
        "/conversations",
        cookies=cookie_dict,
        headers={"X-CSRF-Token": valid_csrf},
    )
    assert res_valid_csrf.status_code == 201
    assert "id" in res_valid_csrf.json()


def test_bearer_token_works_without_csrf_header(auth_user):
    """A Bearer token in Authorization header skips the CSRF check."""
    client = TestClient(app)
    response = client.post(
        "/conversations",
        headers={"Authorization": f"Bearer {auth_user['token']}"},
    )
    assert response.status_code == 201
    assert "id" in response.json()


def test_logout_clears_cookie_and_prevents_subsequent_access(auth_user):
    """POST /auth/logout clears the session cookie and prevents subsequent authenticated access."""
    client = TestClient(app)

    # Login to establish cookie in client session
    login_res = client.post(
        "/auth/login",
        json={"username": auth_user["username"], "password": auth_user["password"]},
    )
    assert login_res.status_code == 200
    assert COOKIE_NAME in client.cookies

    # Verify session works
    assert client.get("/documents").status_code == 200

    # Logout
    logout_res = client.post("/auth/logout")
    assert logout_res.status_code == 200
    assert "Logged out" in logout_res.json()["message"]

    # Verify cookie is invalidated/cleared in the client
    res_after = client.get("/documents")
    assert res_after.status_code == 401


def test_expired_token_rejected_from_both_sources(auth_user):
    """An expired token is rejected with 401 from both Bearer header and session cookie."""
    client = TestClient(app)

    expired_payload = {
        "sub": auth_user["user_id"],
        "username": auth_user["username"],
        "exp": datetime.now(timezone.utc) - timedelta(hours=2),
    }
    expired_token = jwt.encode(expired_payload, SECRET_KEY, algorithm=ALGORITHM)

    # 1. Bearer header with expired token -> 401
    res_bearer = client.get(
        "/documents",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert res_bearer.status_code == 401

    # 2. Cookie with expired token -> 401
    res_cookie = client.get(
        "/documents",
        cookies={COOKIE_NAME: expired_token},
    )
    assert res_cookie.status_code == 401


def test_bearer_precedence_over_cookie_if_both_present(auth_user):
    """If both Bearer header and Cookie are present, Bearer takes precedence (skips CSRF)."""
    client = TestClient(app)
    # Even if cookie is invalid, Bearer token authenticates successfully
    response = client.post(
        "/conversations",
        headers={"Authorization": f"Bearer {auth_user['token']}"},
        cookies={COOKIE_NAME: "invalid_cookie_string"},
    )
    assert response.status_code == 201
