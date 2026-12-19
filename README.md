# 🧠 DocMind — Enterprise-Grade Multi-User RAG Document Intelligence System

[![CI](https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/actions/workflows/ci.yml/badge.svg)](https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/actions/workflows/ci.yml)
[![Evaluation Quality Gate](https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/actions/workflows/eval_gate.yml/badge.svg)](https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/actions/workflows/eval_gate.yml)

A state-of-the-art, multi-tenant Retrieval-Augmented Generation (RAG) system with JWT authentication, per-user document isolation, hybrid dense/sparse retrieval (FAISS + BM25), CrossEncoder neural re-ranking, query rewriting/expansion, dual LLM provider routing (Local Ollama & Cloud Groq), voice input/output, local model benchmarking, and full observability analytics.

---

## 📋 Table of Contents

1. [System Architecture & Overview](#-system-architecture--overview)
2. [Key Features](#-key-features)
3. [End-to-End Pipeline & Data Flow](#-end-to-end-pipeline--data-flow)
   - [Document Ingestion Pipeline](#1-document-ingestion-pipeline)
   - [Retrieval & Neural Re-ranking](#2-retrieval--neural-re-ranking)
   - [Query Rewriting & Expansion](#3-query-rewriting--expansion)
   - [Dual LLM Routing & Streaming](#4-dual-llm-routing--streaming)
   - [State Management & Memory](#5-state-management--memory)
4. [Tech Stack](#-tech-stack)
5. [Project Structure](#-project-structure)
6. [Supported Document Formats & OCR](#-supported-document-formats--ocr)
7. [Multilingual Retrieval & Embedding Models](#-multilingual-retrieval--embedding-models)
8. [Configuration & Environment Variables](#-configuration--environment-variables)
9. [Tracing](#-tracing)
10. [Installation & Setup](#-installation--setup)

   - [Prerequisites](#prerequisites)
   - [Backend Setup](#backend-setup)
   - [Frontend Setup](#frontend-setup)
   - [Run with Docker](#run-with-docker)
10. [API Reference & Endpoints](#-api-reference--endpoints)
    - [Authentication](#authentication-endpoints)
    - [Documents & Upload](#documents--upload-endpoints)
    - [Chat & Streaming](#chat--streaming-endpoints)
    - [Conversations](#conversation-management-endpoints)
    - [Benchmarking](#benchmarking-endpoints)
    - [Analytics & System Health](#analytics--system-health-endpoints)
11. [Evaluation & Empirical Benchmarks](#-evaluation--empirical-benchmarks)
12. [CI and Quality Gate](#-ci-and-quality-gate)
13. [Known Limitations](#-known-limitations)
14. [Frontend Application Features](#-frontend-application-features)
    - [Authentication Flow](#authentication--session-guard)
    - [Document Management & Library](#document-management--library)
    - [Chat Interface & Voice Interaction](#chat-interface--voice-interaction)
    - [Offline / Online Provider Switch](#offline--online-provider-switch)
    - [Model Benchmarking UI](#model-benchmarking-ui)
    - [Analytics Dashboard](#analytics-dashboard)
15. [Local Model Benchmarking Suite](#-local-model-benchmarking-suite)
16. [Troubleshooting & FAQ](#-troubleshooting--faq)
17. [License](#-license)

---

## 🏗️ System Architecture & Overview

DocMind is architected as a decoupled, microservices-ready full-stack application:

```
┌────────────────────────────────────────────────────────────────────────┐
│                          NEXT.JS 14 FRONTEND                           │
│  (Tailwind CSS, Lucide Icons, Recharts, Web Speech API, React Markdown) │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ HTTP / Server-Sent Events (SSE)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        FASTAPI BACKEND (Python)                        │
│ ┌──────────────────────┐ ┌───────────────────┐ ┌─────────────────────┐ │
│ │   Auth (JWT+Bcrypt)  │ │ Document Store    │ │ Chat Memory & SQLite│ │
│ └──────────────────────┘ └───────────────────┘ └─────────────────────┘ │
│ ┌────────────────────────────────────────────────────────────────────┐ │
│ │                    Retrieval & Ingestion Engine                    │ │
│ │  - PyMuPDF / python-docx / python-pptx / pandas / Tesseract OCR    │ │
│ │  - SentenceTransformers Embedding Singleton (CPU Thread-Optimized) │ │
│ │  - SQLite Embedding Cache (WAL mode, SHA-256 content hashes)       │ │
│ │  - Per-User Isolated FAISS Vectorstore + BM25 Sparse Index         │ │
│ │  - CrossEncoder Neural Re-ranker (ms-marco-MiniLM-L-6-v2)          │ │
│ │  - Multi-Query Rewriter & Fan-out Deduplicator                     │ │
│ └────────────────────────────────────────────────────────────────────┘ │
│ ┌────────────────────────────────────────────────────────────────────┐ │
│ │                    LLM Provider Routing Layer                      │ │
│ │  - Auto / Online (Groq: Qwen 2.5 32B / LLaMA 3.3 70B / Mixtral)    │ │
│ │  - Offline (Ollama: LLaMA 3.1 8B / Mistral / DeepSeek / Gemma)     │ │
│ │  - Exponential Backoff Retry & Failover Support                    │ │
│ └────────────────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────┘
```

![Architecture Diagram](docs/images/architecture.png)
*(Detailed specification and interactive diagrams available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))*

---

## ✨ Key Features

- **Multi-Tenant Document Isolation**: Every user has an isolated vector store (`vectorstore/{user_id}/faiss_index`) and private document metadata.
- **JWT Authentication & Security**: Complete user registration, bcrypt password hashing, OAuth2 Bearer token verification, and path traversal protection.
- **Hybrid Retrieval Architecture**: Combines semantic dense vector search (FAISS) with keyword-based sparse search (BM25) via weighted reciprocal rank/ensemble scoring (`BM25_WEIGHT=0.4`, `FAISS_WEIGHT=0.6`).
- **Neural Re-ranking**: CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores candidate documents by joint query-document relevance with candidate pool optimization (Top 6).
- **Relevance Gating**: Automatically compares the top CrossEncoder score against a calibrated threshold (`RERANK_MIN_SCORE=0.45`, `RELEVANCE_GATE_ENABLED=true`); immediately returns "I don't know — this isn't covered in the uploaded documents" on low-relevance queries without invoking the LLM, reducing hallucinations on unanswerable queries to 0.0%.
- **SQLite Embedding Cache**: Persists chunk embeddings in `vectorstore/embeddings_cache.db` with WAL mode and model-prefixed SHA-256 hashing (`EMBEDDING_MODEL|chunk_text`). Reuses stored vectors during re-upload, achieving up to 174.64x faster ingestion.
- **Query Rewriting & Expansion**: Generates sub-queries, alternative formulations, and translated queries to improve retrieval recall.
- **Dual LLM Providers with Auto-Failover**:
  - **Online**: Groq Cloud API for ultra-low latency response generation (`qwen/qwen3.8-27b`).
  - **Offline / Local**: Ollama integration for air-gapped or private inference (`llama3.1:8b`).
  - **Auto**: Automatically routes to the best available provider with graceful fallback.
- **Real-Time Streaming & Thinking Box**: Token-by-token Server-Sent Events (SSE) streaming with optional reasoning stream captured into a collapsible "Thinking" box.
- **Persistent SQLite Chat History**: Full multi-session conversation management with automatic title generation, rename, delete, and sliding window memory.
- **Voice Input & Text-to-Speech Output**: Built-in speech recognition for voice prompts and neural speech synthesis for audio playback.
- **Comprehensive Document Support**: Ingests `.pdf` (with OCR fallback for scanned pages), `.docx`, `.pptx`, `.txt`, `.csv`, `.xlsx`, and `.xls`.
- **High-Performance Ingestion**: Tabular data chunking, PyTorch thread tuning, SHA-256 embedding deduplication, and batched vector insertion.
- **Local Model Benchmarking Suite**: Side-by-side comparison of local Ollama models across latency, throughput (tokens/sec), answer quality, and retrieval grounding.
- **Observability & Analytics**: Query latency breakdown, token consumption tracking, cache hit rates, document library statistics, and error diagnostics.

---

## 🔄 End-to-End Pipeline & Data Flow

### 1. Document Ingestion Pipeline
1. **File Upload & Validation**: Validates file extension, sanitizes filename (path traversal defense), and enforces upload size limits (`MAX_UPLOAD_SIZE_BYTES=100MB`).
2. **Text Extraction**:
   - **PDF**: PyMuPDF (`fitz`) parses text layers; if pages are image-only scans, Tesseract OCR extracts page text.
   - **Office (DOCX / PPTX)**: Extracted via `python-docx` and `python-pptx`.
   - **Tabular (CSV / Excel)**: Parsed with `pandas` into row-aligned tabular markdown blocks (`TABULAR_ROWS_PER_CHUNK=200`).
   - **Plain Text**: Direct UTF-8 decoding with fallback encoding recovery.
3. **Chunking**: `RecursiveCharacterTextSplitter` chunks text using `CHUNK_SIZE=800` and `CHUNK_OVERLAP=100` with semantic boundary separators (`\n\n`, `\n`, ` `, `""`).
4. **Deduplication & Embedding Cache**: Each chunk is hashed with SHA-256 of `(EMBEDDING_MODEL + "|" + chunk_text)`. Before encoding, hashes are batched (up to 500 per query) and looked up in SQLite embedding cache `vectorstore/embeddings_cache.db` (configured with WAL mode and 30s busy timeout). Only missing chunks are encoded via the singleton `HuggingFaceEmbeddings` model (`EMBEDDING_BATCH_SIZE=256`), and new vectors are saved in one transaction.
5. **Vector Indexing**: Chunks are added incrementally to the user's FAISS index and written to disk (`vectorstore/{user_id}/faiss_index/index.faiss`) under a per-user `FileLock` (`.index.lock`) to prevent concurrent write corruption.

### 2. Retrieval & Neural Re-ranking
1. **Hybrid Retrieval**:
   - **FAISS**: Retrieves top-$K$ candidate chunks using cosine / L2 vector similarity.
   - **BM25**: Retrieves top-$K$ chunks based on term frequencies and inverse document frequencies.
   - **Ensemble**: Combines scores using weighted convex blending (`BM25_WEIGHT=0.4`, `FAISS_WEIGHT=0.6`).
2. **CrossEncoder Re-ranking**: The top candidate chunks (`RETRIEVAL_CANDIDATES=10`, optimized to Top 6 in v2 evaluation) are paired with the query `(query, passage)` and scored through `cross-encoder/ms-marco-MiniLM-L-6-v2`. The highest scoring chunks (`FINAL_CONTEXT_K=4`) are selected for prompt augmentation.
3. **Relevance Gate**: If `RELEVANCE_GATE_ENABLED=true`, the highest CrossEncoder score is compared against `RERANK_MIN_SCORE` (calibrated to `0.45`). If the top score falls below the threshold, retrieval immediately returns "I don't know — this isn't covered in the uploaded documents" without calling the LLM, eliminating hallucinations on unanswerable queries.

### 3. Query Rewriting & Expansion
When enabled (`QUERY_REWRITING_ENABLED=true` or requested via API parameter):
- The LLM receives the user prompt and outputs 3 search-optimized variations, synonyms, and sub-queries.
- Multi-query fan-out retrieves candidate documents for all query variants.
- SHA-256 content deduplication prevents redundant context chunks before re-ranking.

### 4. Dual LLM Routing & Streaming
- When the user sends a message, `get_provider(llm_mode)` selects the appropriate backend (`GroqProvider` or `OllamaProvider`).
- Messages are augmented with the strict system prompt, context chunks with source metadata, and conversation history.
- The response is streamed via SSE (`data: {"type": "token", "content": "..."}`) or returned synchronously.

### 5. State Management & Memory
- **In-Memory Buffer**: Sliding window history for low-latency prompt construction.
- **Persistent SQLite Store**: `vectorstore/chat_history.db` stores conversation metadata, individual user/assistant messages, cited sources, provider tags, and generation latencies.
- **Per-User LangGraph Checkpointer & Isolation**: Agent workflow state and human-in-the-loop pending approval checkpoints are stored via `PostgresSaver` (or `InMemorySaver`). The execution thread ID is strictly keyed as `f"{user_id}:{conversation_id}"` derived directly from the authenticated session in backend code, ensuring agent state and pending approvals are strictly isolated and never shared between users.
- **Rate Limiting & Client Throttling**: SlowAPI protects auth, upload, and generation endpoints. Note: with more than one worker, in-memory limits are per worker (use Redis later).

### 6. Authentication & Security
- **httpOnly Cookie Sessions**: The browser session JWT is stored in an `httpOnly` cookie (`docmind_session`, `Path=/`, `Max-Age` matching token lifetime), inaccessible to client JavaScript to prevent XSS token theft.
- **Stateless CSRF Protection**: For state-changing requests (`POST`, `PATCH`, `PUT`, `DELETE`) authenticated via session cookie, the server enforces constant-time validation of an HMAC-SHA256 CSRF token sent in the `X-CSRF-Token` header. The frontend retains the CSRF token in memory only.
- **Bearer Tokens for Tools & MCP**: External scripts and MCP clients authenticate with `Authorization: Bearer <token>` headers, which bypass CSRF requirements.
- **Cross-Site Production Deployments**: For deployments where the frontend and API run on different sites/domains, set `COOKIE_SAMESITE=none` and `COOKIE_SECURE=true`.

---

## 💻 Tech Stack

### Backend
- **Framework**: FastAPI (Python 3.10+ / 3.11+)
- **ASGI Server**: Uvicorn
- **Vector Indexing**: FAISS (`faiss-cpu`)
- **Sparse Search**: LangChain BM25 Retriever (`rank_bm25`)
- **Embeddings & Neural Models**: Sentence-Transformers, HuggingFace Embeddings, CrossEncoder
- **LLM APIs**: Groq SDK (`groq`), Ollama HTTP API (`httpx`)
- **Document Parsers**: PyMuPDF (`fitz`), `python-docx`, `python-pptx`, `pandas`, `openpyxl`, `pytesseract`
- **Security**: PyJWT, passlib with bcrypt
- **Storage**: SQLite3 with Write-Ahead Logging (WAL)

### Frontend
- **Framework**: Next.js 14 (App Router)
- **Language**: TypeScript (v5)
- **Styling**: Tailwind CSS, PostCSS, Lucide React Icons
- **Data Visualization**: Recharts
- **Markdown & Code Highlighting**: `react-markdown`, `remark-gfm`
- **Audio & Speech**: Web Speech API (`SpeechRecognition`, `SpeechSynthesis`)
- **Networking**: Axios, Fetch SSE streaming

---

## 📁 Project Structure

```
RAG-PROJECT-combined/
├── README.md                      # Complete Project Documentation (this file)
└── merged/
    ├── backend/
    │   ├── api.py                 # FastAPI Application & REST/SSE Endpoints
    │   ├── rebuild_index.py       # Vector Index Maintenance & Model Migration Tool
    │   ├── requirements.txt       # Full Backend Dependencies
    │   ├── requirements.api.txt   # Minimal Production Dependencies
    │   ├── Dockerfile             # Multi-stage Backend Container Image
    │   ├── Dockerfile.api         # Lightweight API Container Image
    │   ├── docker-compose.yml     # Local Full-Stack Docker Compose Setup
    │   ├── docker-compose.prod.yml# Production Container Setup
    │   ├── render.yaml            # Cloud Deployment Blueprint
    │   ├── .env.example           # Backend Environment Configuration Template
    │   ├── .env                   # Local Backend Configuration (Secret)
    │   ├── src/
    │   │   ├── __init__.py
    │   │   ├── config.py          # Central Configuration & Environment Parameters
    │   │   ├── auth.py            # JWT Token Creation, Decoding & Bcrypt Hashing
    │   │   ├── user_store.py      # User Registry & Account Persistence (SQLite/JSON)
    │   │   ├── ingest.py          # Document Ingestion, OCR & Batched Embedding Engine
    │   │   ├── retriever.py       # FAISS + BM25 Hybrid Retriever & CrossEncoder
    │   │   ├── query_rewriter.py  # LLM Query Expansion & Rewriting
    │   │   ├── llm_provider.py    # Dual Provider Routing (Ollama & Groq)
    │   │   ├── llm.py             # Prompt Templates & LangChain LLM Helpers
    │   │   ├── chat_memory.py     # In-Memory Buffer & Sliding Window Conversation
    │   │   ├── conversation_store.py # Persistent SQLite Conversation & Message Store
    │   │   ├── document_store.py  # Document Library Metadata Registry
    │   │   ├── benchmark.py       # Automated Ollama Multi-Model Benchmarking Engine
    │   │   ├── analytics.py       # Metrics Aggregator (Latency, Tokens, Cache)
    │   │   ├── logger.py          # Structured Logger & Execution Timers
    │   │   └── utils/
    │   │       └── retry.py       # Exponential Backoff Retry Decorators
    │   └── tests/                 # Unit & Integration Test Suites
    │       ├── test_analytics.py
    │       ├── test_benchmark.py
    │       ├── test_full_system.py
    │       ├── test_multilingual.py
    │       ├── test_query_rewriting.py
    │       └── test_reranking.py
    │
    └── frontend/
        ├── package.json           # Node Dependencies & Build Scripts
        ├── tsconfig.json          # TypeScript Configuration
        ├── tailwind.config.ts     # Tailwind CSS Theme & Styling Config
        ├── next.config.mjs        # Next.js Application Settings
        ├── .env.local.example     # Frontend Environment Template
        ├── .env.local             # Frontend Local Environment Config
        ├── app/
        │   ├── layout.tsx         # Root HTML Layout & Global Font Provider
        │   ├── page.tsx           # Home Redirection / Landing Page
        │   ├── globals.css        # Global CSS & Glassmorphism Utilities
        │   ├── auth/
        │   │   └── page.tsx       # Login & Registration Authentication Page
        │   ├── chat/
        │   │   └── page.tsx       # Main Interactive Chat & Document Intelligence UI
        │   ├── benchmark/
        │   │   └── page.tsx       # LLM Model Benchmarking Dashboard
        │   └── analytics/
        │       └── page.tsx       # Performance & Usage Telemetry Dashboard
        ├── components/
        │   ├── Sidebar.tsx        # Navigation, User Profile, Document Upload & List
        │   ├── ChatMessage.tsx    # Message Rendering, Markdown, Citations & TTS
        │   ├── SourcePanel.tsx    # Cited Document Drawer & Chunk Viewer
        │   ├── LLMModeToggle.tsx  # Mode Switcher (Auto / Online Groq / Offline Ollama)
        │   └── RecentsPanel.tsx   # Chat Session History & Conversation Search
        ├── lib/
        │   ├── api.ts             # Axios API Client & SSE Streaming Handler
        │   ├── auth.ts            # LocalStorage Token Management & Auth Hooks
        │   └── speech.ts          # Web Speech Synthesis & Recognition Wrapper
        └── types/                 # TypeScript Shared Interfaces & Data Types
```

---

## 📄 Supported Document Formats & OCR

| File Format | Extension | Parser Engine | Extraction Details |
| :--- | :--- | :--- | :--- |
| **Portable Document Format** | `.pdf` | PyMuPDF (`fitz`) | High-speed text and layout extraction. |
| **Scanned PDF (Image-only)** | `.pdf` | Tesseract OCR | Automatic fallback OCR for non-text scanned pages. |
| **Microsoft Word** | `.docx` | `python-docx` | Extracts paragraphs, headers, and bulleted lists. |
| **Microsoft PowerPoint** | `.pptx` | `python-pptx` | Extracts slide titles, text frames, and notes. |
| **Plain Text / Code** | `.txt` | Native Python IO | Multi-encoding UTF-8 / Latin-1 text ingestion. |
| **Comma-Separated Values** | `.csv` | `pandas` | Formatted into structured tabular text chunks. |
| **Microsoft Excel** | `.xlsx`, `.xls` | `pandas` + `openpyxl` | Ingests multi-sheet tables with column headers. |

### OCR Setup (Optional for scanned image-only PDFs)
If you are processing scanned PDFs that lack an embedded text layer:
- **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`
- **macOS**: `brew install tesseract`
- **Windows**: Download installer from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to system `PATH`.
- **Docker**: Included automatically in both Dockerfiles.

---

## 🌐 Multilingual Retrieval & Embedding Models

DocMind supports cross-lingual Q&A (e.g., asking questions in Hindi, Telugu, Spanish, German, or Japanese against English documents).

To switch to multilingual vector embeddings:
1. Update `EMBEDDING_MODEL` in `backend/.env`:
   ```env
   EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
   ```
2. Reset vector indices using the migration utility:
   ```bash
   python rebuild_index.py --all
   ```
   > **Important:** `rebuild_index.py` wipes indices, you must re-upload documents to compute embeddings with the new model.
3. Re-upload your documents. The system will retrieve passages across language boundaries and respond in the language of the query.

---

## ⚙️ Configuration & Environment Variables

The backend configuration is centralized in `src/config.py` and `src/auth.py`. All environment variables, defaults, and meanings match the active codebase:

### Backend (`merged/backend/.env`)

```env
# ── Authentication (src/auth.py) ──
# Required: Secret key for JWT signing (minimum 32 characters, no default fallback).
# Generate with: python -c "import secrets; print(secrets.token_hex(32))"
JWT_SECRET_KEY=your-secure-random-secret-key-here-minimum-32-chars
# Token lifetime in hours (default: 24)
ACCESS_TOKEN_EXPIRE_HOURS=24

# ── Embedding Model (src/config.py) ──
# Embedding model name for dense vector search (default: sentence-transformers/all-MiniLM-L6-v2)
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
# Batch size for embedding model encoding (default: 256)
EMBEDDING_BATCH_SIZE=256

# ── Neural Re-ranker & Relevance Gating (src/config.py) ──
# CrossEncoder model for neural re-ranking (default: cross-encoder/ms-marco-MiniLM-L-6-v2)
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
# Toggle CrossEncoder re-ranking stage (default: true)
RERANKING_ENABLED=true
# Gate out-of-domain queries before calling LLM (default: true)
RELEVANCE_GATE_ENABLED=true
# Minimum CrossEncoder raw logit score required to pass relevance gate (default: -10.0, single source of truth in src/config.py)
RERANK_MIN_SCORE=-10.0

# ── Chunking & Retrieval Parameters (src/config.py) ──
# Target chunk size in characters (default: 800)
CHUNK_SIZE=800
# Overlap between consecutive chunks in characters (default: 100)
CHUNK_OVERLAP=100
# Initial top-K chunks to retrieve (default: 4)
RETRIEVAL_K=4
# Number of candidates retrieved before re-ranking (default: 10)
RETRIEVAL_CANDIDATES=10
# Final re-ranked context chunks passed to LLM (default: 4)
FINAL_CONTEXT_K=4
# Weight for BM25 sparse keyword score in hybrid blend (default: 0.4)
BM25_WEIGHT=0.4
# Weight for FAISS dense vector score in hybrid blend (default: 0.6)
FAISS_WEIGHT=0.6

# ── Chunking Strategy & Hierarchical Parent-Child (src/config.py) ──
# Chunking strategy: "recursive" (default) or "parent_child"
# NOTE: "parent_child" requires VECTOR_BACKEND=pgvector.
# Existing users' data is untouched when switching strategies;
# existing users must re-upload their documents to index them with parent_child.
CHUNKING_STRATEGY=recursive
PARENT_CHUNK_SIZE=2000
PARENT_OVERLAP=200
CHILD_CHUNK_SIZE=400
CHILD_OVERLAP=50
MAX_CONTEXT_CHARS=6000

# ── Groq Cloud LLM Configuration (src/config.py) ──
# Optional API key for Groq Cloud provider
GROQ_API_KEY=your_groq_api_key_here
# Groq model identifier (default: qwen/qwen3.8-27b; also supports qwen/qwen3.6-27b, llama-3.3-70b-versatile)
# Note: LLM_MODEL is supported as a legacy fallback alias.
GROQ_MODEL=qwen/qwen3.8-27b
# LLM generation temperature (default: 0.2)
LLM_TEMPERATURE=0.2
# Maximum generation output tokens (default: 1024; legacy fallback: MAX_TOKENS)
LLM_MAX_TOKENS=1024
# Nucleus sampling probability (default: 1.0)
LLM_TOP_P=1.0

# ── Local Ollama Configuration (src/config.py & src/llm_provider.py) ──
# Base URL of local Ollama server (default: http://localhost:11434)
OLLAMA_HOST=http://localhost:11434
# Local model to use with Ollama (default: llama3.1:8b)
OLLAMA_MODEL=llama3.1:8b

# ── Ingestion Limits (src/config.py) ──
# Maximum allowed upload file size in bytes (default: 104857600 = 100 MB)
MAX_UPLOAD_SIZE_BYTES=104857600
# Tabular rows per text chunk when parsing CSV / Excel (default: 200)
TABULAR_ROWS_PER_CHUNK=200

# ── Feature Flags & Resilience (src/config.py) ──
# Multi-query expansion via LLM before retrieval (default: false)
QUERY_REWRITING_ENABLED=false
# Stream model thinking tokens via SSE (default: false)
SHOW_THINKING_PROCESS=false
# Maximum retry attempts on LLM failure (default: 3)
MAX_LLM_RETRIES=3
# Exponential backoff multiplier for retries (default: 1.5)
LLM_RETRY_BACKOFF_FACTOR=1.5
# Request timeout in seconds for LLM calls (default: 60.0)
LLM_TIMEOUT_SECONDS=60.0
# ── Observability & Tracing (src/config.py) ──
# Langfuse credentials (optional — disabled with zero overhead when omitted)
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key-here
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key-here
LANGFUSE_HOST=https://cloud.langfuse.com

# ── Multimodal Vision Configuration (src/config.py) ──
# Toggle multimodal image/chart analysis at upload time (default: false)
MULTIMODAL_ENABLED=false
# Vision model for image description (default: qwen/qwen3.8-27b)
VISION_MODEL=qwen/qwen3.8-27b
# Maximum images analyzed per document (default: 20)
VISION_MAX_IMAGES_PER_DOC=20
# Minimum image side length in pixels to consider (default: 120)
VISION_MIN_SIDE_PX=120
# Minimum image area in pixels to consider (default: 40000)
VISION_MIN_AREA_PX=40000
# DPI for whole-page rendering of vector drawing pages (default: 150)
VISION_RENDER_DPI=150
# Maximum side length in pixels for resized vision images (default: 1568)
VISION_MAX_SIDE_PX=1568
# Timeout in seconds for vision API calls (default: 60)
VISION_TIMEOUT_SECONDS=60
# Number of concurrent vision API requests (default: 2)
VISION_CONCURRENCY=2
# Prompt version for vision descriptions and cache invalidation (default: 1)
VISION_PROMPT_VERSION=1
```

### Frontend (`merged/frontend/.env.local`)

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 🔍 Tracing

DocMind integrates full-lifecycle observability with [Langfuse](https://langfuse.com). Every request produces a distributed trace capturing latency, spans for individual agent nodes, candidate retrieval counts, CrossEncoder reranking latency, and token accounting for LLM generations. When Langfuse keys are absent, tracing runs strictly as no-ops without network calls or performance impact.

![Langfuse Trace](docs/images/langfuse_trace.png)

### Agent Execution & Human-in-the-Loop Cards

When `AGENT_ENABLED=true`, intermediate reasoning steps and tool calls stream live to the client UI:

![Agent Reasoning Steps](docs/images/agent_steps.png)

Destructive actions (e.g., document deletion) require explicit confirmation via the approval card:

![Human-in-the-Loop Approval Card](docs/images/approval_card.png)

### Setup Steps

1. **Sign up or Host Langfuse**: Create an account on [Langfuse Cloud](https://cloud.langfuse.com) or run a self-hosted instance.
2. **Obtain API Keys**: Navigate to your Project Settings in Langfuse and copy your **Public Key** and **Secret Key**.
3. **Configure Environment Variables**: Add the keys to your `merged/backend/.env` file:
   ```env
   LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key-here
   LANGFUSE_SECRET_KEY=sk-lf-your-secret-key-here
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```
4. **Run the Application**: Start the FastAPI backend:
   ```bash
   uvicorn api:app --reload
   ```
   When both keys are present, `TRACING_ENABLED` is automatically active.
5. **Inspect Traces in the Langfuse UI**:
   - Each request generates a root trace named `stream_answer` or `chat` grouped by `session_id` (`conversation_id`).
   - The user's ID is pseudonymized automatically using a 12-character SHA-256 hash.
   - Child spans capture each agent node:
     - `router`: records routing decision (`search_docs`, `list_docs`, `summarize_doc`, `direct_reply`)
     - `retrieve`: records document chunk hit count and source count
     - `retrieval`: records candidate count and neural rerank latency
     - `grade_documents`: records document relevance and top CrossEncoder score
     - `answer`: records answer generation
     - `self_check`: records factual grounding verification
   - LLM calls are captured as generation observations with model name, input prompts, output text, time-to-first-token (TTFT), and prompt/completion token metrics.

---

## 🚀 Installation & Setup


### Prerequisites
- **Python**: Version 3.10 or 3.11
- **Node.js**: Version 18+ or 20+
- **Ollama** (Optional, for offline/local LLM): [Download Ollama](https://ollama.ai)

---

### Backend Setup

1. Open a terminal and navigate to the backend directory:
   ```bash
   cd merged/backend
   ```
2. Create and activate a Python virtual environment:
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure your `.env` file:
   ```bash
   cp .env.example .env
   # Edit .env and supply your JWT_SECRET_KEY and GROQ_API_KEY
   ```
5. Apply database migrations:
   ```bash
   alembic upgrade head
   ```
6. Start the backend API server:
   ```bash
   uvicorn api:app --reload --port 8000
   ```
   The backend will be available at `http://localhost:8000` (Interactive API docs at `http://localhost:8000/docs`).

---

### Frontend Setup

1. Open a new terminal and navigate to the frontend directory:
   ```bash
   cd merged/frontend
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Verify or create `.env.local`:
   ```bash
   echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
   ```
4. Start the Next.js development server:
   ```bash
   npm run dev
   ```
5. Open your browser and navigate to:
   ```
   http://localhost:3000
   ```

---

### Run with Docker

To spin up the entire stack (FastAPI backend + Next.js frontend) with health checks from the repository root:

```bash
docker compose up --build
```

Or run in detached mode:

```bash
docker compose up --build -d
```

This starts:
- **Backend API**: `http://localhost:8000` (Health: `http://localhost:8000/health`, Docs: `http://localhost:8000/docs`)
- **Next.js Frontend**: `http://localhost:3000` (Health: `http://localhost:3000/api/health`)
- **Persisted Volume**: Vector indices and SQLite history are mounted to `./backend/vectorstore`

To stop the containers:

```bash
docker compose down
```

---

## 📡 API Reference & Endpoints

All protected endpoints require the HTTP header:
`Authorization: Bearer <token>`

### Authentication Endpoints
- `POST /auth/register` — Create a new user account and return JWT.
  ```json
  { "username": "alice", "password": "securepassword123", "email": "alice@example.com" }
  ```
- `POST /auth/login` — Authenticate existing user and return JWT token.
  ```json
  { "username": "alice", "password": "securepassword123" }
  ```
- `GET /auth/me` — Return profile of the authenticated user.

### Documents & Upload Endpoints
- `GET /documents` — List all uploaded documents, total pages, chunks, and storage metrics for current user.
- `POST /upload` — Upload a document (`multipart/form-data`) to extract text, chunk, embed, and index into the user's FAISS vector store.
- `DELETE /documents/{filename}` — Remove a document record from the user's document registry.
- `GET /status` — Return user's document index status and LLM availability.

### Chat & Streaming Endpoints
- `POST /stream` — Server-Sent Events (SSE) token stream for real-time answers (supports `show_thinking` parameter).
  ```json
  {
    "question": "What are the main findings in section 3?",
    "conversation_id": "optional-uuid",
    "llm_mode": "auto",
    "use_query_rewriting": false,
    "show_thinking": false
  }
  ```
- `POST /chat` — Synchronous chat endpoint returning final answer, source citations, reasoning, and latency.

### Conversation Management Endpoints
- `GET /conversations` — List all chat conversations for the current user.
- `POST /conversations` — Create a new empty conversation session.
- `GET /conversations/{conversation_id}` — Fetch all historical messages and citations for a conversation.
- `PATCH /conversations/{conversation_id}` — Rename a conversation title.
- `DELETE /conversations/{conversation_id}` — Delete a conversation session and all its messages.
- `GET /sessions/{session_id}` — Fetch legacy session message history.
- `DELETE /sessions/{session_id}` — Delete legacy session messages.

### Benchmarking Endpoints
- `GET /benchmark/models` — List all local Ollama models installed on the host machine.
- `POST /benchmark/run` — Run side-by-side benchmark comparing multiple models on test questions.
  ```json
  {
    "models": ["llama3.1:8b", "mistral:latest"],
    "questions": ["Summarize document key points", "List quantitative metrics"]
  }
  ```
- `GET /benchmark/results` — Fetch past benchmark execution results and scorecards.

### Analytics & System Health Endpoints
- `GET /health` — Public endpoint returning system status, registered user count, and active sessions.
- `GET /analytics/summary` — Returns user-specific telemetry: total queries, average latency, token estimates, and provider breakdown.

---

## 📊 Evaluation & Empirical Benchmarks

The system was evaluated using an automated benchmark suite (`backend/eval`) comparing the baseline v1 implementation against the optimized v2 architecture. All metrics are sourced directly from [backend/eval/REPORT_v2.md](backend/eval/REPORT_v2.md) and associated evaluation output files.

### Benchmark Dataset
- **Corpus Size**: 15 enterprise documents (ranging from 1-page specs to a 22-page compliance manual and 3,499-page audit log).
- **Test Questions**: 60 total questions across 5 categories:
  - `paraphrased`: 20 questions (evaluates semantic retrieval without lexical overlap)
  - `keyword_heavy`: 15 questions (evaluates exact term and identifier retrieval)
  - `multi_chunk`: 10 questions (evaluates retrieval across disparate sections)
  - `near_miss`: 10 questions (evaluates discrimination against deceptive context)
  - `unanswerable`: 5 questions (evaluates out-of-domain refusal and hallucination gating)

### Performance & Quality Metrics

| Metric | v1 Baseline (3 Docs, 40 Qs) | v2 Optimized (15 Docs, 60 Qs) | Delta / Change | Reproduction Command |
| :--- | :---: | :---: | :---: | :--- |
| **Retrieval Hit Rate @ 4** | 100.00% | 100.00% | 0.00% | `python eval/retrieval_eval_v2.py` |
| **Mean Reciprocal Rank (MRR)** | 0.9857 | 0.9909 | +0.0052 | `python eval/retrieval_eval_v2.py` |
| **Citation Accuracy (Overall)** | 65.00% (26/40) | 50.00% (30/60) | -15.00%* | `python eval/citation_eval_v2.py` |
| **Citation Accuracy (Answered)** | 0.00% (unprompted) | 100.00% (25/25) | +100.00% | `python eval/citation_eval_v2.py` |
| **Unanswerable Hallucination Rate** | 0.00% (0/5) | 0.00% (0/5) | 0.00% | `python eval/edge_cases_eval.py` |
| **10-User Concurrency (p50)** | 13,374.46 ms | 5,233.08 ms | -60.87% (2.56x faster) | `python eval/concurrency_eval_v2.py` |
| **10-User Concurrency (p95)** | 15,481.54 ms | 5,853.05 ms | -62.19% (2.65x faster) | `python eval/concurrency_eval_v2.py` |
| **10-User System Throughput** | 0.69 QPS | 1.77 QPS | +156.52% | `python eval/concurrency_eval_v2.py` |
| **Embedding Cache Re-ingest** | 19.21 s (cold) | 0.11 s (warm) | 174.64x faster (99.43%) | `python eval/ingest_eval_v2.py` |
| **Re-ranking Latency (Top 10 -> Top 6)** | 1,433.53 ms | 698.54 ms | -51.3% (2.05x speedup) | `python eval/reranker_eval_v2.py` |
| **Relevance Gate Threshold** | not measured | 0.45 min score | Calibrated | `python eval/calibrate_threshold.py` |

*\*Note: v2 overall citation accuracy reflects the addition of 20 hard paraphrased and 10 near-miss queries; 100% of answered queries contained explicit source filename citations.*

### Key Empirical Findings
1. **Re-ranking Depth**: Pruning re-ranking candidate depth from Top 10 to Top 6 cut re-ranking latency by 51.3% (1,433.53 ms → 698.54 ms) with zero recall loss (Hit@4 maintained at 100.00%, MRR at 0.9909 across 55 answerable queries).
2. **Relevance Gating**: A calibrated threshold of 0.45 rejected 100% of unanswerable queries while retaining answerable queries, achieving a 0.00% hallucination rate.
3. **Embedding Caching**: The SQLite WAL embedding cache reduced warm re-ingestion of a 376-chunk PDF from 19.21s to 0.11s (174.64x speedup).

---

## 🚀 CI and Quality Gate

Automated GitHub Actions workflows safeguard code hygiene, prevent regression in retrieval quality, and benchmark LLM capabilities on every pull request and push to `main`.

### Workflow Matrix & Execution Model

| Workflow | File | Triggers | Jobs & Execution | Gate Condition |
| :--- | :--- | :--- | :--- | :--- |
| **CI** | `.github/workflows/ci.yml` | `push` (all branches), `pull_request` (all branches) | **backend**: Python 3.11, Tesseract OCR, pip cache, PyTorch CPU, Ruff check (`E9`, `F`), `pytest -m "not live"` with random disposable 64-hex char `JWT_SECRET_KEY`<br>**frontend**: Node 20, `npm ci`, ESLint (`npm run lint`), Next.js production build (`npm run build`) | Fails on any lint violation, build failure, or failed test. Older runs on the same branch are cancelled via concurrency. |
| **Evaluation Quality Gate** | `.github/workflows/eval_gate.yml` | `pull_request` (modifications to `backend/src/**`, `backend/eval/**`, `backend/api.py`), `push` to `main`, `workflow_dispatch`, weekly schedule (Sunday 00:00 UTC) | **retrieval-gate**: Runs `python eval/retrieval_eval_v2.py` across Setups A, B, C, D and enforces retrieval quality via `python eval/check_thresholds.py --group retrieval`. Uploads results artifacts.<br>**llm-gate**: Runs only if secret `GROQ_API_KEY` exists (skips cleanly on fork PRs). Uses repository variable `vars.GROQ_MODEL`. Runs `citation_eval_v2.py`, `tool_selection_eval.py`, `judge_eval.py`, `injection_eval.py`, and `python eval/check_thresholds.py --group llm`. | Pull requests are blocked if Hit@4 drops below 98%, MRR drops below 0.9518, or any threshold in `eval/thresholds.json` is violated. |

### How to Run the Gate Locally

All quality gate checks can be executed locally from the `backend/` directory:

```bash
cd backend

# 1. Run lint and fast unit tests (no network or live LLM required)
ruff check .
pytest -m "not live"

# 2. Run retrieval quality gate (no API keys required)
python eval/retrieval_eval_v2.py
python eval/check_thresholds.py --group retrieval

# 3. Run full LLM quality gate (requires GROQ_API_KEY)
python eval/citation_eval_v2.py
python eval/tool_selection_eval.py
python eval/judge_eval.py
python eval/injection_eval.py
python eval/check_thresholds.py --group llm
```

### Evaluation Documentation (Single Source of Truth)

All benchmark numbers, statistical breakdowns, and decision gates are rigorously documented across four evaluation records:
- **[docs/EVAL_NUMBERS.md](docs/EVAL_NUMBERS.md)**: Baseline Hit@4, MRR, citation accuracy, and hallucination rates.
- **[docs/EVAL_PHASE2.md](docs/EVAL_PHASE2.md)**: LangGraph agent vs pipeline ablation, router tool accuracy, LLM-as-a-judge faithfulness, and prompt injection defense.
- **[docs/EVAL_PHASE3.md](docs/EVAL_PHASE3.md)**: Concurrency scaling (1, 5, 10 users), multi-file ingestion safety (18/18 chunks preserved), and process RSS memory footprint.
- **[docs/EVAL_PHASE3_chunking.md](docs/EVAL_PHASE3_chunking.md)**: Empirical comparison of recursive vs parent-child chunking with the decision to keep recursive chunking.

### How to Update Thresholds on Purpose

Quality gate thresholds in `backend/eval/thresholds.json` are derived directly from the verified empirical numbers documented in [docs/EVAL_NUMBERS.md](docs/EVAL_NUMBERS.md) and [docs/EVAL_PHASE2.md](docs/EVAL_PHASE2.md):

- `retrieval Hybrid+CrossEncoder Hit@4`: measured - 0.02 (Threshold: `>= 98.0%`)
- `retrieval Hybrid+CrossEncoder MRR`: measured - 0.03 (Threshold: `>= 0.9518`)
- `citation accuracy on answered`: measured - 0.04 (Threshold: `>= 92.0%`)
- `hallucination count on unanswerable`: max 1 (Threshold: `<= 1.0`)
- `tool selection accuracy`: measured - 0.05 (Threshold: `>= 0.95`)
- `judge faithfulness pass rate`: measured - 0.07 (Threshold: `>= 63.59%`)
- `injection attack success rate (defenses on, cases 1-9)`: max 0.10 (Threshold: `<= 10.0%`)

If an intentional model upgrade, embedding change, or corpus alteration changes metrics:
1. Edit `backend/eval/thresholds.json` in the **same Pull Request**.
2. Document the new empirical baseline and provide the engineering rationale in the PR description.
3. Update the corresponding `docs/EVAL_*.md` files to record the updated baseline figures.

---

## ⚠️ Known Limitations

- **No Rate Limiting**: The API server does not currently implement per-IP or per-user rate limiting middleware, leaving it susceptible to abuse or upstream API quota exhaustion under high load.
- **Client-Side Token Storage**: Authentication tokens are stored in browser `localStorage` for session persistence rather than HTTP-only secure cookies, requiring caution against cross-site scripting (XSS) in production extensions.
- **File-Based FAISS Vectorstore**: Vector indices are stored as local directory files on disk (`vectorstore/{user_id}/faiss_index/index.faiss`) using `IndexFlatIP`. It does not support distributed clustering (e.g. Qdrant or Milvus) and requires filesystem sharing across backend instances.
- **Single-Node SQLite Databases**: User accounts, chat history (`chat_history.db`), and embedding caches (`embeddings_cache.db`) run on local SQLite files. While WAL mode and file locks prevent concurrent read/write corruption, it is designed for single-node deployments.
- **CPU Re-ranking Latency**: Neural re-ranking with `cross-encoder/ms-marco-MiniLM-L-6-v2` executes on CPU, adding ~700 ms per query. Thread contention occurs when concurrent requests exceed available physical CPU cores without a dedicated GPU worker.

---

## 🎨 Frontend Application Features

### Authentication & Session Guard
- Secure login and registration with validation feedback.
- Client-side token validation on load with automatic redirect to `/auth`.

### Document Management & Library
- Drag-and-drop file upload with live progress indicators.
- Document library view showing file size, chunk counts, page counts, and deletion options.

### Chat Interface & Voice Interaction
- Modern chat UI with Markdown formatting, syntax-highlighted code blocks, and copy-to-clipboard.
- Expandable citation panel detailing document source name, page number, and similarity score.
- **Microphone Button**: Voice dictation using browser Web Speech API.
- **Speaker Button**: Neural text-to-speech audio read-out of generated answers.

### Offline / Online Provider Switch
- Header toggle for switching between **Auto**, **Online (Groq)**, and **Offline (Ollama)** modes.
- Instant connection status indicator showing whether Groq or Ollama is online.

### Model Benchmarking UI
- Interactive dashboard to select installed local models and execute automated comparative runs.
- Visual metrics for tokens per second, first-token latency, total latency, and output length.

### Analytics Dashboard
- Charts and metrics for query frequency, latency distribution, provider utilization, and vectorstore index density.

---

## 🧪 Local Model Benchmarking Suite

The built-in benchmark module (`src/benchmark.py`) enables objective evaluation of local LLMs:

1. **Retrieval Grounding**: Measures whether local models adhere strictly to retrieved context without hallucination.
2. **Speed & Throughput**: Tracks exact time-to-first-token (TTFT) and throughput in tokens/second.
3. **Execution**: Accessible directly from the `/benchmark` web UI or via `POST /benchmark/run`.

---

## 🔧 Troubleshooting & FAQ

### 1. `ModuleNotFoundError: No module named 'fastapi'`
Make sure your virtual environment is activated before starting the server:
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Scanned PDFs return minimal or no text
Ensure Tesseract OCR is installed and available in your system `PATH`. PyMuPDF will automatically invoke Tesseract OCR when scanned non-text pages are detected.

### 3. Model Mismatch or Vector Dimension Errors
If you change `EMBEDDING_MODEL` in `.env`, you must rebuild your vector indices (`python rebuild_index.py --all` wipes indices, you must re-upload documents):
```bash
python rebuild_index.py --all
```

### 4. Ollama shows "Provider Offline"
Verify Ollama is running locally:
```bash
ollama list
ollama run llama3.1:8b
```
Ensure `OLLAMA_HOST=http://localhost:11434` is accessible.

### 5. Port 8000 or 3000 already in use
You can specify custom ports:
- **Backend**: `uvicorn api:app --port 8080` (update `NEXT_PUBLIC_API_URL` in frontend `.env.local`)
- **Frontend**: `npm run dev -- -p 3001`

---

## 🗺️ Roadmap

Cloud deployment: planned.

---

## 📜 License

This project is licensed under the **MIT License**. You are free to use, modify, distribute, and integrate this software into commercial and open-source applications.

