"""
tests/conftest.py — Test configuration and DLL initialization
─────────────────────────────────────────────────────────────
Pre-loads PyTorch on Windows to prevent DLL loader access violations
when pytest plugins (anyio/asyncio) initialize runtime hooks first.
"""

try:
    import torch  # noqa: F401
except ImportError:
    pass

from src.db.migrate import run_migrations
run_migrations()
