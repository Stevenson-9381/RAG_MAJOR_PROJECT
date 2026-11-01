
# DocMind — System Architecture & Design Specification

DocMind is a multi-tenant, production-grade Retrieval-Augmented Generation (RAG) system engineered for high-accuracy document intelligence, strict conversational grounding, and zero hallucinations on ungrounded domain queries.

---

## 1. System Architecture Diagram

```mermaid
graph TD
    User["Web Browser / Client"] -->|"HTTP / SSE (Port 3000)"| Frontend["Next.js 14 Frontend<br/>(React, Tailwind, Lucide)"]
    Frontend -->|"REST / SSE Stream (Port 8000)"| FastAPI["FastAPI Backend<br/>(JWT, CSRF, SlowAPI Limiter)"]

    subgraph Backend Core ["Backend Services & Guardrails"]
        FastAPI --> Guardrails["Security Guardrails<br/>(Upload Verifier, Injection Filter, PII Masker)"]
        Guardrails --> RouterNode["Query Router & Answer Cache<br/>(SHA-256 Invalidation, Routing)"]
        
        RouterNode -->|"AGENT_ENABLED=true"| AgentGraph["LangGraph Autonomous Agent<br/>(Router -> Retrieve -> Grade -> Rewrite -> Answer -> Self-Check)"]
        RouterNode -->|"AGENT_ENABLED=false"| LegacyPipeline["Optimized Hybrid Pipeline<br/>(Dense + Sparse -> CrossEncoder)"]
        
        AgentGraph -->|"Tool Dispatch"| ToolsService["Tools Service Layer<br/>(search_docs, list_docs, summarize_doc, delete_document)"]
        ToolsService --> Storage
        LegacyPipeline --> Storage
    end

    subgraph Storage ["Unified Multi-Tenant Storage Layer"]
        Storage --> SQLDB[("Unified Database<br/>SQLite WAL / PostgreSQL<br/>(Users, Docs, Convs, Messages, Cache)")]
        Storage --> FAISS[("Per-User Vector Stores<br/>FAISS (Local) / PgVectorStore (PG)<br/>with FileLock Concurrency")]
    end

    subgraph External ["External Services & Interfaces"]
        AgentGraph -.->|"LLM Inference"| GroqAPI["Groq Cloud API<br/>(Qwen 3.8 27B / GPT-OSS 120B)"]
        FastAPI -.->|"Offline Models / Benchmarking"| Ollama["Local Ollama Service<br/>(Qwen, Llama 3, Mistral)"]
        FastAPI -.->|"Observability & Tracing"| Langfuse["Langfuse Tracing<br/>(Traces, Spans, Generation Metrics)"]
        FastAPI -.->|"Desktop Agent Integration"| MCPServer["MCP Server<br/>(mcp_server.py / Stdio & SSE)"]
    end
```

---

## 2. The `/stream` Request Flow (Step by Step)

When a user submits a query in the chat interface, the request executes through the following deterministic pipeline:

1. **Authentication & Session Validation**:
   - The browser sends `POST /stream` with an HttpOnly session cookie (`docmind_session`) or `Authorization: Bearer <token>`, along with the `X-CSRF-Token` header.
   - FastAPI dependency `get_current_user` decodes and verifies the HMAC-SHA256 JWT, asserting user isolation boundaries.
2. **Rate Limiting & Security Guardrails**:
   - SlowAPI evaluates the user's sliding window rate (`20/minute` for chat).
   - Input guardrails enforce `MAX_QUESTION_CHARS` (2,000 characters).
   - Prompt injection heuristic scanner inspects the query for adversarial jailbreaks and instruction-override delimiters.
3. **Conversation State Retrieval**:
   - The system retrieves conversation history from the `conversations` and `messages` tables via `src.conversation_store`. If `conversation_id` is omitted, a new conversation session is created.
4. **Answer Cache Lookup**:
   - If `ANSWER_CACHE_ENABLED=true`, a SHA-256 lookup key is computed from: `(PROMPT_VERSION, library_version, model_name, normalized_question)`.
   - If an unexpired entry exists in `answer_cache`, the response emits cached source metadata, streams the stored answer immediately, records `cached: true`, and skips all downstream retrieval and LLM calls.
5. **Routing & Execution Strategy**:
   - If `ROUTING_ENABLED=true`, question complexity is analyzed: simple, concise factual questions are directed to `GROQ_MODEL_FAST`.
   - If `AGENT_ENABLED=true` (or request specifies `use_agent: true`), execution is handed to the LangGraph state graph.
   - Otherwise, the standard hybrid retrieval pipeline executes.
6. **Hybrid Candidate Retrieval**:
   - **Dense Vector Search**: Generates a 384-dimensional query embedding via `sentence-transformers/all-MiniLM-L6-v2` and retrieves top candidates from FAISS (or PostgreSQL pgvector via HNSW).
   - **Sparse Lexical Search**: Runs BM25 token matching across document chunks.
   - **SHA-256 Deduplication**: Merges and deduplicates candidate passages across both search techniques.
7. **CrossEncoder Neural Re-Ranking**:
   - Candidate pairs `(query, passage)` are scored using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
   - Candidates are re-ranked by semantic cross-attention and pruned to the top 4 context blocks (`FINAL_CONTEXT_K=4`).
   - If `RELEVANCE_GATE_ENABLED=true` and the top candidate score falls below `RERANK_MIN_SCORE` (1.70), retrieval short-circuits and refuses the query with zero hallucinations.
8. **Token-by-Token SSE Streaming**:
   - The prompt is formatted with structured XML document tags (`<context><document ...>`) to prevent context injection.
   - The LLM stream is transformed into Server-Sent Events (`data: {"event": "token", "token": "..."}\n\n`).
   - Intermediate reasoning events (`event: step`) and verification events (`event: verification`) are emitted as available.
9. **Persistence & Observability Finalization**:
   - Upon completion, the assistant response, token usage, latency, and source citations are saved to the `messages` table.
   - The answer is written to `answer_cache`.
   - Langfuse trace spans are closed with accurate token counts and execution latencies.
   - An `event: done` frame terminates the stream.

---

## 3. Data Stores & Storage Schema

The unified storage layer maintains strict multi-tenant isolation across all persistent state:

- `users`: User authentication accounts, PBKDF2/bcrypt hashed passwords, optional emails, and account creation dates.
- `documents`: Per-user registered documents, metadata (filename, page count, chunk count, file size in KB).
- `conversations`: Chat sessions with UUID primary keys, user ID foreign keys, auto-generated titles, and update timestamps.
- `messages`: Chronological conversation turns (role, content, token counts, latency ms, sources JSON, cached boolean).
- `embedding_cache`: Hash-indexed cache of precomputed vector embeddings avoiding duplicate embedding operations.
- `user_state`: Key-value library version tracking per user to ensure immediate cache invalidation upon upload or deletion.
- `answer_cache`: Semantic answer cache storing query keys, response text, sources JSON, model name, and TTL timestamps.
- `parents`: Hierarchical parent text blocks (2,000 chars) for parent-child chunking mode (PostgreSQL).
- `chunks`: Dense vector embeddings (384-dim) and chunk metadata for pgvector mode (PostgreSQL).
- `schema_meta`: System metadata recording the active embedding model and database migration history.
- `vectorstore/{user_id}/faiss_index/index.faiss`: Binary FAISS dense index containing per-user L2 normalized vector embeddings.
- `vectorstore/{user_id}/faiss_index/index.pkl`: Serialized metadata and docstore mapping for user FAISS vectors.
- `vectorstore/{user_id}/.index.lock`: Per-user filelock preventing write-write race conditions during concurrent ingestion.

---

## 4. Security & Isolation Controls

1. **Stateless JWT Authentication**: Access tokens signed using HMAC-SHA256 (`JWT_SECRET_KEY`) with a 24-hour expiration window.
2. **First-Party Cookies & CSRF Protection**: Session token stored in an `httpOnly`, `SameSite=Lax` cookie (`docmind_session`), paired with a cryptographic double-submit `X-CSRF-Token` header on all mutation requests.
3. **SlowAPI Multi-Tier Rate Limiting**: Per-IP and per-user sliding window limits (`5/min` auth, `10/hour` uploads, `20/min` chat, `120/min` general).
4. **Strict Document Upload Verification**: File extension whitelisting, magic byte signature inspection, zip-bomb mitigation, and upload size capping (`MAX_UPLOAD_SIZE_BYTES=100MB`).
5. **Prompt Injection Defense Layer**: Lexical regex filters against instruction overrides, structural XML context sandboxing, and Markdown sanitization preventing phishing URLs and data exfiltration images.
6. **PII Masking**: Optional regex scrubbing of sensitive identifiers (SSNs, phone numbers, email addresses) before embedding or LLM dispatch.
7. **Human-in-the-Loop (HITL) Approval Barrier**: The LangGraph agent graph pauses before destructive actions (`delete_document`), emitting an approval event and requiring user confirmation before proceeding.

---

## 5. Configuration Parameters & Defaults

| Environment Variable | Default Value | Description |
| :--- | :---: | :--- |
| `DATABASE_URL` | `sqlite:///vectorstore/docmind.db` | SQLAlchemy connection string (SQLite for dev; PostgreSQL for production) |
| `VECTOR_BACKEND` | `faiss` | Vector store implementation (`faiss` or `pgvector`) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face dense embedding model (384 dimensions) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | PyTorch CrossEncoder neural re-ranking model |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Primary generation model on Groq Cloud |
| `AGENT_ENABLED` | `false` | Enables autonomous multi-step LangGraph agent graph |
| `ANSWER_CACHE_ENABLED` | `true` | Enables deterministic semantic answer caching |
| `ANSWER_CACHE_TTL_HOURS` | `24` | TTL duration for cached answers |
| `ROUTING_ENABLED` | `false` | Enables autonomous model routing between fast and flagship models |
| `CHUNKING_STRATEGY` | `recursive` | Document chunking strategy (`recursive` or `parent_child`) |
| `RATE_LIMIT_ENABLED` | `true` | Enables SlowAPI request throttling |
| `INJECTION_DEFENSE_ENABLED` | `true` | Enables prompt injection defenses and context boundary fences |
| `COOKIE_SECURE` | `false` | Requires HTTPS for session cookies (set to true in production) |
| `COOKIE_SAMESITE` | `lax` | SameSite cookie policy (`lax` or `strict`) |
| `MAX_UPLOAD_SIZE_BYTES` | `104857600` | Maximum single-document upload payload size in bytes (100 MB) |
| `FINAL_CONTEXT_K` | `4` | Number of re-ranked context chunks included in generation prompt |
