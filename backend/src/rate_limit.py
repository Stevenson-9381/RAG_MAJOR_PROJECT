"""
src/rate_limit.py — Centralized Rate Limiting via SlowAPI
──────────────────────────────────────────────────────────
Provides client identification by user ID (when JWT is present) or
client IP, registers limits from config, and configures 429 response handling.
"""

import time
from typing import Optional
from fastapi import Request
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.auth import decode_access_token
from src.config import (
    RATE_LIMIT_ENABLED,
    RATE_LIMIT_AUTH,
    RATE_LIMIT_UPLOAD,
    RATE_LIMIT_CHAT,
    RATE_LIMIT_DEFAULT,
)


def get_ip_key(request: Request) -> str:
    """Always key by client IP address (used for auth endpoints)."""
    ip = get_remote_address(request) or "127.0.0.1"
    return f"ip:{ip}"


def get_rate_limit_key(request: Request) -> str:
    """
    Key function:
      If a valid JWT is present in Authorization header or cookies,
      returns 'user:<user_id>', else 'ip:<client ip>'.
    """
    token: Optional[str] = None

    # 1. Authorization header: Bearer <token>
    auth_header = request.headers.get("Authorization") or ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
    elif "access_token" in request.cookies:
        token = request.cookies.get("access_token")
    elif "token" in request.cookies:
        token = request.cookies.get("token")

    if token:
        try:
            payload = decode_access_token(token)
            if payload and payload.get("sub"):
                return f"user:{payload['sub']}"
        except Exception:
            pass

    return get_ip_key(request)


# Limiter instance configured with default limits and in-memory storage
limiter = Limiter(
    key_func=get_rate_limit_key,
    default_limits=[RATE_LIMIT_DEFAULT],
    enabled=RATE_LIMIT_ENABLED,
    headers_enabled=False,
)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """
    Build custom 429 response with Retry-After header and
    JSON {"detail": "Too many requests", "retry_after": <seconds>}.
    """
    retry_after = 60
    current_limit = getattr(request.state, "view_rate_limit", None)
    if current_limit:
        try:
            window_stats = limiter.limiter.get_window_stats(current_limit[0], *current_limit[1])
            reset_in = 1 + window_stats[0]
            retry_after = max(1, int(round(reset_in - time.time())))
        except Exception:
            pass

    return JSONResponse(
        status_code=429,
        content={"detail": "Too many requests", "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


def reset_rate_limiter() -> None:
    """Reset limiter in-memory storage counters (used in testing)."""
    try:
        limiter.limiter.storage.reset()
    except Exception:
        pass
