# DocMind Model Context Protocol (MCP) Integration

This guide explains how to connect DocMind to MCP-compliant clients such as **Claude Desktop** to allow Claude to query and read your indexed documents with per-user authentication and full authorization boundaries.

---

## 1. Overview & Security Architecture

- **Transport**: Standard I/O (`stdio`) by default for Claude Desktop; streamable HTTP transport available via `--http --port 8765`.
- **Identity & Boundaries**: The server binds to a single user identity authenticated via a DocMind JWT (`DOCMIND_API_TOKEN`). All tool calls execute within that user's isolated library and FAISS docstore. No tool accepts a user ID parameter.
- **Read-Only**: The MCP server is strictly read-only. It cannot upload, modify, or delete documents.
- **Rate Limit**: Enforces a guard of 30 tool calls per minute.
- **Audit Logging**: Every tool invocation is logged to `vectorstore/mcp_audit.log` with timing, hashed user ID, and parameters (query truncated to 200 characters). Document text is never logged.

---

## 2. Obtaining Your Access Token

DocMind tokens are standard JWTs issued upon login.

### Option A: Via cURL or Postman
Authenticate against the DocMind backend API:

```bash
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"username\": \"your_username\", \"password\": \"your_password\"}"
```

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsIn...",
  "token_type": "bearer",
  "user_id": "a1b2c3d4-..."
}
```

Copy the `access_token` string.

> **Note on Token Expiry**:
> DocMind JWT tokens expire after **24 hours** (`ACCESS_TOKEN_EXPIRE_HOURS = 24`). If Claude Desktop reports authentication failure, generate a fresh token and update your configuration.

---

## 3. Claude Desktop Configuration

Claude Desktop stores its configuration in:
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json` (e.g. `C:\Users\<username>\AppData\Roaming\Claude\claude_desktop_config.json`)
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`

Add the `docmind` server definition to the `mcpServers` block:

```json
{
  "mcpServers": {
    "docmind": {
      "command": "E:\\RAG-PROJECT-combined\\merged\\backend\\venv\\Scripts\\python.exe",
      "args": [
        "E:\\RAG-PROJECT-combined\\merged\\backend\\mcp_server.py"
      ],
      "env": {
        "DOCMIND_API_TOKEN": "<jwt>"
      }
    }
  }
}
```

*(Replace `<jwt>` with your actual JWT access token and update Windows paths to match your local installation if necessary).*

Restart Claude Desktop after updating this file.

---

## 4. Available MCP Tools

The server exposes exactly three validated, read-only tools:

### `list_documents()`
- **Description**: Lists all documents currently available in the user's isolated library.
- **Arguments**: None.
- **Output**: JSON object containing document metadata (filename, page count, chunk count, file size in KB, and upload timestamp).
- **When to Use**: Call first to discover what documents are present in your library.

### `search_documents(query: str, top_k: int = 4)`
- **Description**: Searches through indexed documents using hybrid retrieval (BM25 + FAISS vector search) and cross-encoder reranking.
- **Arguments**:
  - `query` (`str`, 1–500 characters): The natural language query or question.
  - `top_k` (`int`, 1–10, default `4`): Number of relevant document chunks to return.
- **Output**: Ranked hits with document filename, page number, relevance score, and content snippet.
- **When to Use**: Query specific facts or find relevant excerpts across your library.

### `get_document(filename: str, page: int | None = None, max_chars: int = 6000)`
- **Description**: Retrieves text content of a specific document from the user's docstore.
- **Arguments**:
  - `filename` (`str`, required): Name of the file (e.g., `report.pdf`). Path traversal sequences (`../`, `/`, `\`) are strictly rejected.
  - `page` (`int`, optional): 1-based page number to fetch only a single page.
  - `max_chars` (`int`, optional, default `6000`, max `20000`): Maximum characters to return.
- **Output**: Document text and a truncation flag.
- **When to Use**: Read full document content or inspect a particular page.

---

## 5. HTTP Transport Mode (Alternative)

For remote or streamable HTTP integrations, the server supports HTTP mode:

```bash
python backend/mcp_server.py --http --port 8765
```

In HTTP mode:
- Requires the header `Authorization: Bearer <JWT>` on each request.
- The user is resolved dynamically per request rather than bound at startup.
