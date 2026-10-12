"""
scripts/mcp_smoke.py — Smoke test script for DocMind MCP Server over stdio
────────────────────────────────────────────────────────────────────────
Connects to backend/mcp_server.py using the MCP stdio client,
lists tools (asserts exactly 3 tools), and calls list_documents.
"""

from __future__ import annotations

import asyncio
import os
import sys

# Locate backend directory
script_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(script_dir, "..", "backend", "mcp_server.py")):
    backend_dir = os.path.abspath(os.path.join(script_dir, "..", "backend"))
elif os.path.exists(os.path.join(script_dir, "backend", "mcp_server.py")):
    backend_dir = os.path.abspath(os.path.join(script_dir, "backend"))
elif os.path.exists(os.path.join(script_dir, "..", "mcp_server.py")):
    backend_dir = os.path.abspath(os.path.join(script_dir, ".."))
else:
    backend_dir = os.path.abspath(".")

if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from src.auth import create_access_token
from src.user_store import _load_registry, register_user

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


def get_or_create_token() -> str:
    """Ensure a registered user exists and generate a valid JWT access token."""
    reg = _load_registry()
    users = reg.get("users", {})
    if users:
        first_user = next(iter(users.values()))
        user_id = first_user["user_id"]
        username = first_user["username"]
    else:
        test_user = register_user("mcp_smoke_user", "password1234")
        user_id = test_user["user_id"]
        username = test_user["username"]

    return create_access_token({"sub": user_id, "username": username})


async def run_smoke():
    token = get_or_create_token()
    python_bin = sys.executable
    server_script = os.path.join(backend_dir, "mcp_server.py")

    env = os.environ.copy()
    env["DOCMIND_API_TOKEN"] = token
    env["PYTHONPATH"] = backend_dir

    server_params = StdioServerParameters(
        command=python_bin,
        args=[server_script],
        env=env,
    )

    print("Connecting to DocMind MCP Server via stdio...")
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Step 10: List tools (expect exactly 3)
            tool_list = await session.list_tools()
            tools = tool_list.tools
            print(f"\nDiscovered {len(tools)} tools (expected 3):")
            for t in tools:
                summary = t.description.split(".")[0] if t.description else ""
                print(f" - {t.name}: {summary}")

            if len(tools) != 3:
                raise RuntimeError(f"Expected exactly 3 tools, got {len(tools)}: {[t.name for t in tools]}")

            # Step 10: Call list_documents
            print("\nCalling 'list_documents' tool...")
            result = await session.call_tool("list_documents", {})
            print("list_documents result:")
            for content in result.content:
                if hasattr(content, "text"):
                    print(content.text)
                else:
                    print(content)

            print("\nSmoke test PASSED: 3 tools registered and list_documents executed successfully.")


if __name__ == "__main__":
    asyncio.run(run_smoke())
