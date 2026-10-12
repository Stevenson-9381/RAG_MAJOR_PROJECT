"""
backend/mcp_server.py — Read-Only Model Context Protocol (MCP) Server for DocMind
─────────────────────────────────────────────────────────────────────────────────
Exposes user documents to MCP clients (Claude Desktop) with validated inputs,
per-user permissions, rate limiting, and structured audit logging.
Reuses the shared service layer from src/tools/service.py.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

# Step 5: Force MCP_MODE=1 immediately so all logs go to stderr
os.environ["MCP_MODE"] = "1"

# Ensure backend directory is in sys.path
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from pydantic import ValidationError

try:
    from mcp.server.fastmcp import FastMCP
except (ImportError, ModuleNotFoundError):
    from mcp.server.mcpserver import MCPServer as FastMCP

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError

from src.auth import decode_access_token
from src.config import MCP_SERVER_ENABLED
from src.logger import get_logger
from src.tools import service
from src.tools.schemas import GetDocumentInput, SearchInput
from src.user_store import get_user_by_id

logger = get_logger("MCP_SERVER")

# ─── Server Configuration ─────────────────────────────────────────────────────

AUDIT_LOG_PATH = os.path.join(_BACKEND_DIR, "vectorstore", "mcp_audit.log")
IS_HTTP_MODE = False

# Step 1: Initialize FastMCP instance
mcp = FastMCP("docmind")


# ─── Step 6: Rate Guard (30 calls/minute) ──────────────────────────────────────

class RateGuard:
    """In-memory rate limiter permitting at most max_calls in period_seconds."""

    def __init__(self, max_calls: int = 30, period_seconds: float = 60.0):
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self.call_timestamps: list[float] = []
        self._lock = threading.Lock()

    def check_and_record(self) -> bool:
        with self._lock:
            now = time.time()
            cutoff = now - self.period_seconds
            self.call_timestamps = [t for t in self.call_timestamps if t > cutoff]
            if len(self.call_timestamps) >= self.max_calls:
                return False
            self.call_timestamps.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self.call_timestamps.clear()


rate_guard = RateGuard(max_calls=30, period_seconds=60.0)


# ─── Step 4: Audit Logging ────────────────────────────────────────────────────

def write_audit_log(
    user_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    result_count: int,
    latency_ms: float,
    status: str,
) -> None:
    """
    Append one JSON line per call to vectorstore/mcp_audit.log.
    Records: timestamp, hashed user_id, tool name, arguments (query truncated to 200 chars),
    result count, latency ms, status. Document text is NEVER logged.
    """
    try:
        log_path = AUDIT_LOG_PATH
        # Also ensure directory exists
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        clean_args: dict[str, Any] = {}
        for k, v in arguments.items():
            if k == "query" and isinstance(v, str):
                clean_args[k] = v[:200]
            elif k in ("filename", "top_k", "page", "max_chars"):
                clean_args[k] = v

        hashed_user_id = hashlib.sha256(user_id.encode("utf-8")).hexdigest()

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "hashed_user_id": hashed_user_id,
            "tool_name": tool_name,
            "arguments": clean_args,
            "result_count": result_count,
            "latency_ms": round(latency_ms, 2),
            "status": status,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        logger.error(f"Failed writing audit log: {e}")


# ─── Step 3: Error Helpers ────────────────────────────────────────────────────

def _format_validation_error(err: Any) -> str:
    """Format Pydantic ValidationError or ValueError into a concise, readable string."""
    if isinstance(err, ValidationError):
        messages = []
        for e in err.errors():
            loc = ".".join(str(p) for p in e.get("loc", []))
            msg = e.get("msg", "")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(messages)
    return str(err)


# ─── Identity & Token Validation ──────────────────────────────────────────────

def validate_token(token: Optional[str]) -> str:
    """
    Validate a DocMind JWT token and return the associated user_id.
    Refuses if token is missing, invalid, expired, or user is not found in registry.
    """
    if not token or not str(token).strip():
        raise ValueError("DOCMIND_API_TOKEN is missing or empty.")
    payload = decode_access_token(token.strip())
    if not payload:
        raise ValueError("DOCMIND_API_TOKEN is invalid or expired.")
    user_id = payload.get("sub")
    if not user_id:
        raise ValueError("DOCMIND_API_TOKEN payload contains no user identity ('sub').")
    user = get_user_by_id(user_id)
    if not user:
        raise ValueError(f"User '{user_id}' not found in user registry.")
    return user["user_id"]


def get_authenticated_user_id(ctx: Optional[Context] = None) -> str:
    """
    Resolve the user_id for the current tool call.
    - In HTTP mode: requires Authorization: Bearer <JWT> header per request.
    - In stdio mode: uses the bound user from DOCMIND_API_TOKEN.
    """
    if ctx is not None:
        headers: Optional[Mapping[str, str]] = None
        try:
            headers = ctx.headers
        except Exception:
            headers = None

        if headers:
            auth_val = headers.get("authorization") or headers.get("Authorization")
            if auth_val and auth_val.startswith("Bearer "):
                jwt_str = auth_val[7:].strip()
                try:
                    return validate_token(jwt_str)
                except ValueError as err:
                    raise ToolError(f"Authentication failed: {err}") from None
            elif IS_HTTP_MODE:
                raise ToolError(
                    "Authentication failed: 'Authorization: Bearer <JWT>' header is required in HTTP mode."
                )

    if IS_HTTP_MODE:
        raise ToolError(
            "Authentication failed: 'Authorization: Bearer <JWT>' header is required in HTTP mode."
        )

    token = os.getenv("DOCMIND_API_TOKEN")
    try:
        return validate_token(token)
    except ValueError as err:
        raise ToolError(f"Authentication failed: {err}") from None


# ─── Step 2: Register 3 Tools ─────────────────────────────────────────────────

@mcp.tool(
    name="search_documents",
    description=(
        "Search through indexed documents in the user's isolated library using hybrid "
        "(vector + BM25) retrieval and reranking. Arguments: 'query' (str, 1-500 chars), "
        "'top_k' (int, 1-10, default 4). Returns ranked relevant text chunks with source "
        "document names, page numbers, and relevance scores. Use this tool when you need "
        "to find information or answers across the user's document collection."
    ),
)
def search_documents(query: str, top_k: int = 4, ctx: Optional[Context] = None) -> dict:
    """Search user documents with hybrid retrieval and reranking."""
    start_time = time.perf_counter()
    tool_name = "search_documents"
    args = {"query": query, "top_k": top_k}
    user_id = "unknown"

    try:
        user_id = get_authenticated_user_id(ctx)

        if not rate_guard.check_and_record():
            write_audit_log(user_id, tool_name, args, 0, 0.0, "rate_limited")
            raise ToolError("Rate limit exceeded: maximum 30 tool calls per minute.")

        try:
            input_data = SearchInput(query=query, top_k=top_k)
        except (ValidationError, ValueError) as val_err:
            msg = _format_validation_error(val_err)
            write_audit_log(user_id, tool_name, args, 0, (time.perf_counter() - start_time) * 1000, "validation_error")
            raise ToolError(f"Validation error: {msg}") from None

        try:
            output = service.search_docs(user_id, input_data)
        except service.EmptyLibrary:
            from src.tools.schemas import SearchOutput
            output = SearchOutput(hits=[], blocked_by_gate=False)

        latency_ms = (time.perf_counter() - start_time) * 1000
        write_audit_log(user_id, tool_name, args, len(output.hits), latency_ms, "success")
        return output.model_dump()

    except ToolError:
        raise
    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        write_audit_log(user_id, tool_name, args, 0, latency_ms, "error")
        raise ToolError(f"Error executing search_documents: {str(e)}") from None


@mcp.tool(
    name="list_documents",
    description=(
        "List all documents currently available in the user's isolated library. "
        "Takes no arguments. Returns a list of document metadata records including "
        "filename, page count, chunk count, file size in KB, and upload timestamp. "
        "Use this tool first to discover which documents are available before reading or searching."
    ),
)
def list_documents(ctx: Optional[Context] = None) -> dict:
    """List all documents registered in this user's isolated library."""
    start_time = time.perf_counter()
    tool_name = "list_documents"
    args: dict[str, Any] = {}
    user_id = "unknown"

    try:
        user_id = get_authenticated_user_id(ctx)

        if not rate_guard.check_and_record():
            write_audit_log(user_id, tool_name, args, 0, 0.0, "rate_limited")
            raise ToolError("Rate limit exceeded: maximum 30 tool calls per minute.")

        output = service.list_docs(user_id)

        latency_ms = (time.perf_counter() - start_time) * 1000
        write_audit_log(user_id, tool_name, args, output.total, latency_ms, "success")
        return output.model_dump()

    except ToolError:
        raise
    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        write_audit_log(user_id, tool_name, args, 0, latency_ms, "error")
        raise ToolError(f"Error executing list_documents: {str(e)}") from None


@mcp.tool(
    name="get_document",
    description=(
        "Retrieve text content of a specific document from the user's isolated library. "
        "Arguments: 'filename' (str, required, name of document), 'page' (optional int, "
        "1-based page number to fetch a single page), 'max_chars' (int, maximum characters "
        "to return, up to 20000, default 6000). Returns document text and whether content was "
        "truncated. Use this tool when you need to inspect full or page-level content of a known document."
    ),
)
def get_document(
    filename: str,
    page: Optional[int] = None,
    max_chars: int = 6000,
    ctx: Optional[Context] = None,
) -> dict:
    """Retrieve document text from the user's FAISS docstore."""
    start_time = time.perf_counter()
    tool_name = "get_document"
    args = {"filename": filename, "page": page, "max_chars": max_chars}
    user_id = "unknown"

    try:
        user_id = get_authenticated_user_id(ctx)

        if not rate_guard.check_and_record():
            write_audit_log(user_id, tool_name, args, 0, 0.0, "rate_limited")
            raise ToolError("Rate limit exceeded: maximum 30 tool calls per minute.")

        try:
            input_data = GetDocumentInput(filename=filename, page=page, max_chars=max_chars)
        except (ValidationError, ValueError) as val_err:
            msg = _format_validation_error(val_err)
            write_audit_log(user_id, tool_name, args, 0, (time.perf_counter() - start_time) * 1000, "validation_error")
            raise ToolError(f"Validation error: {msg}") from None

        try:
            output = service.get_document(user_id, input_data)
        except service.DocumentNotFound:
            latency_ms = (time.perf_counter() - start_time) * 1000
            write_audit_log(user_id, tool_name, args, 0, latency_ms, "not_found")
            raise ToolError(f"Document not found: {filename}") from None

        latency_ms = (time.perf_counter() - start_time) * 1000
        count = 1 if output.text else 0
        write_audit_log(user_id, tool_name, args, count, latency_ms, "success")
        return output.model_dump()

    except ToolError:
        raise
    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        write_audit_log(user_id, tool_name, args, 0, latency_ms, "error")
        raise ToolError(f"Error executing get_document: {str(e)}") from None


# ─── Server Entry Point ───────────────────────────────────────────────────────

def main() -> None:
    global IS_HTTP_MODE

    if not MCP_SERVER_ENABLED:
        sys.stderr.write("ERROR: MCP server is disabled by MCP_SERVER_ENABLED feature flag.\n")
        sys.stderr.flush()
        sys.exit(1)

    parser = argparse.ArgumentParser(description="DocMind Read-Only MCP Server")
    parser.add_argument("--http", action="store_true", help="Run with Streamable HTTP transport")
    parser.add_argument("--port", type=int, default=8765, help="Port for HTTP transport (default: 8765)")
    args = parser.parse_args()

    if args.http:
        IS_HTTP_MODE = True
        logger.info(f"Starting DocMind MCP server in HTTP mode on port {args.port}...")
        mcp.run(transport="streamable-http", port=args.port)
    else:
        # Step Design: Validate DOCMIND_API_TOKEN at startup, refuse if invalid
        token = os.getenv("DOCMIND_API_TOKEN")
        try:
            user_id = validate_token(token)
            logger.info(f"DocMind MCP server bound to user_id={user_id[:8]}... (transport: stdio)")
        except ValueError as err:
            sys.stderr.write(f"ERROR: MCP Server startup refused: {err}\n")
            sys.stderr.flush()
            sys.exit(1)

        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
