"""
src/config.py — Centralized Configuration & Environment Settings (Phase 11)
─────────────────────────────────────────────────────────────────────────────
WHAT THIS FILE DOES:
  Serves as the single source of truth for shared system configuration,
  environment variables, default model paths, and tuning parameters.

WHY CENTRALIZED CONFIG?
  Previously, EMBEDDING_MODEL was defined independently in ingest.py and
  retriever.py. If one changed without the other, ingestion and retrieval
  would use different vector models with mismatched vector dimensions (e.g.
  384 vs 768), causing deserialization errors or garbage retrieval results.

MULTILINGUAL SUPPORT:
  - Default: "sentence-transformers/all-MiniLM-L6-v2" (384-dim, English optimized)
  - Multilingual option: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (384-dim, 50+ languages)
"""

import os
from pathlib import Path
import yaml
from dotenv import load_dotenv

load_dotenv()

# ─── Embedding Model ─────────────────────────────────────────────────────────
# Single source of truth for both ingestion and retrieval.
# Override via EMBEDDING_MODEL env var in .env file.
# Note: Changing this requires re-ingesting all uploaded documents!
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# ─── Re-ranking Model ─────────────────────────────────────────────────────────
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

# ─── Text Chunking ────────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# ─── Retrieval & Re-ranking Parameters ────────────────────────────────────────
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 4))
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", 30))
FINAL_CONTEXT_K = int(os.getenv("FINAL_CONTEXT_K", 6))

BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", 0.4))
FAISS_WEIGHT = float(os.getenv("FAISS_WEIGHT", 0.6))

# ─── Groq LLM Configuration ───────────────────────────────────────────────────
# Single source of truth for Groq cloud LLM provider configuration.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", os.getenv("LLM_MODEL", "qwen/qwen3.8-27b"))
MODEL_NAME = GROQ_MODEL  # Centralized alias

LLM_TEMPERATURE = 0.0 if os.getenv("EVAL_MODE") == "ci" else float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", os.getenv("MAX_TOKENS", "1024")))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", "1.0"))

# ─── Local Ollama Configuration ───────────────────────────────────────────────
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# ─── Feature Flags ────────────────────────────────────────────────────────────
RERANKING_ENABLED = os.getenv("RERANKING_ENABLED", "true").lower() in ("true", "1", "yes")
QUERY_REWRITING_ENABLED = os.getenv("QUERY_REWRITING_ENABLED", "false").lower() in ("true", "1", "yes")
SHOW_THINKING_PROCESS = os.getenv("SHOW_THINKING_PROCESS", "false").lower() in ("true", "1", "yes")
RELEVANCE_GATE_ENABLED = os.getenv("RELEVANCE_GATE_ENABLED", "true").lower() in ("true", "1", "yes")
# CrossEncoder raw logit scale (roughly -11.5 to +7.5 for ms-marco-MiniLM-L-6-v2).
# Single source of truth: backend/config/retrieval.yaml
_RETRIEVAL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "retrieval.yaml"


def load_retrieval_config() -> dict:
    """Load retrieval configuration from config/retrieval.yaml."""
    with open(_RETRIEVAL_CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "rerank_min_score" not in data:
        raise KeyError(f"Missing 'rerank_min_score' in {_RETRIEVAL_CONFIG_PATH}")
    return data


_RETRIEVAL_CONFIG = load_retrieval_config()
RERANK_MIN_SCORE_SOURCE = "config/retrieval.yaml"
RERANK_MIN_SCORE = float(_RETRIEVAL_CONFIG["rerank_min_score"])
CONFIDENCE_BANDS = _RETRIEVAL_CONFIG.get("confidence_bands", {"high_min": 1.0, "medium_min": -3.0})
AGENT_ENABLED = os.getenv("AGENT_ENABLED", "false").lower() in ("true", "1", "yes")
MCP_SERVER_ENABLED = os.getenv("MCP_SERVER_ENABLED", "true").lower() in ("true", "1", "yes")
AGENT_CHECKPOINTER = os.getenv("AGENT_CHECKPOINTER", "memory").lower()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///vectorstore/docmind.db")
if DATABASE_URL.startswith("postgresql://") and not DATABASE_URL.startswith("postgresql+psycopg://"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

_pg_default = "postgresql://postgres:postgres@localhost:5432/docmind"
if DATABASE_URL.startswith("postgresql"):
    _pg_default = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
POSTGRES_URL = os.getenv("POSTGRES_URL", _pg_default)
if POSTGRES_URL.startswith("postgresql+psycopg://"):
    POSTGRES_URL = POSTGRES_URL.replace("postgresql+psycopg://", "postgresql://")

# ─── Vector Backend & PGVector Configuration ──────────────────────────────────
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "faiss").lower()
FTS_CONFIG = os.getenv("FTS_CONFIG", "english")
HNSW_M = int(os.getenv("HNSW_M", 16))
HNSW_EF_CONSTRUCTION = int(os.getenv("HNSW_EF_CONSTRUCTION", 64))
HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", 100))

if VECTOR_BACKEND == "pgvector" and not (
    DATABASE_URL.startswith("postgresql://") or DATABASE_URL.startswith("postgresql+psycopg://")
):
    raise ValueError(
        f"VECTOR_BACKEND is set to 'pgvector', but DATABASE_URL is not PostgreSQL: '{DATABASE_URL}'. "
        "Please configure DATABASE_URL to a PostgreSQL instance (e.g., postgresql+psycopg://user:pass@host:5432/db) "
        "or set VECTOR_BACKEND='faiss'."
    )

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
TRACING_ENABLED = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)

# ─── Ingestion & High Performance Batching ──────────────────────────────────
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 256))
TABULAR_ROWS_PER_CHUNK = int(os.getenv("TABULAR_ROWS_PER_CHUNK", 200))
MAX_UPLOAD_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", 100 * 1024 * 1024))  # 100MB limit


# ─── Retry & Timeout Parameters ──────────────────────────────────────────────
MAX_LLM_RETRIES = int(os.getenv("MAX_LLM_RETRIES", 3))
LLM_RETRY_BACKOFF_FACTOR = float(os.getenv("LLM_RETRY_BACKOFF_FACTOR", 1.5))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", 60.0))

# ─── Security: CORS & Upload Limits ──────────────────────────────────────────
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000")
MAX_DOCS_PER_USER = int(os.getenv("MAX_DOCS_PER_USER", 50))

# ─── Security: Rate Limiting ─────────────────────────────────────────────────
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in ("true", "1", "yes")
RATE_LIMIT_AUTH = os.getenv("RATE_LIMIT_AUTH", "5/minute")
RATE_LIMIT_UPLOAD = os.getenv("RATE_LIMIT_UPLOAD", "10/hour")
RATE_LIMIT_CHAT = os.getenv("RATE_LIMIT_CHAT", "20/minute")
RATE_LIMIT_DEFAULT = os.getenv("RATE_LIMIT_DEFAULT", "120/minute")

# ─── Security: Session Cookie & CSRF ─────────────────────────────────────────
COOKIE_NAME = "docmind_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() in ("true", "1", "yes")
COOKIE_SAMESITE = os.getenv("COOKIE_SAMESITE", "lax").lower()
RETURN_TOKEN_IN_BODY = os.getenv("RETURN_TOKEN_IN_BODY", "true").lower() in ("true", "1", "yes")

# ─── Security: Prompt Injection & Question Guard ─────────────────────────────
INJECTION_DEFENSE_ENABLED = os.getenv("INJECTION_DEFENSE_ENABLED", "true").lower() in ("true", "1", "yes")
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", 2000))

# ─── Privacy: PII Masking ────────────────────────────────────────────────────
PII_MASKING = os.getenv("PII_MASKING", "off").lower()

# ─── Answer Cache ─────────────────────────────────────────────────────────────
ANSWER_CACHE_ENABLED = os.getenv("ANSWER_CACHE_ENABLED", "true").lower() in ("true", "1", "yes")
ANSWER_CACHE_TTL_HOURS = int(os.getenv("ANSWER_CACHE_TTL_HOURS", 24))
ANSWER_CACHE_MAX_PER_USER = int(os.getenv("ANSWER_CACHE_MAX_PER_USER", 200))
# Increase PROMPT_VERSION whenever a prompt changes to invalidate cached answers
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "1")

# ─── Model Routing ────────────────────────────────────────────────────────────
ROUTING_ENABLED = os.getenv("ROUTING_ENABLED", "false").lower() in ("true", "1", "yes")
GROQ_MODEL_FAST = os.getenv("GROQ_MODEL_FAST", "")
FAST_UTILITY_MODEL = os.getenv("FAST_UTILITY_MODEL", GROQ_MODEL_FAST or "llama-3.1-8b-instant")
ROUTE_MAX_QUESTION_WORDS = int(os.getenv("ROUTE_MAX_QUESTION_WORDS", 15))
ROUTE_MIN_TOP_SCORE = float(os.getenv("ROUTE_MIN_TOP_SCORE", 1.70))

# ─── Chunking Strategy (Phase 3: Parent-Child Chunking) ────────────────────────
CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "recursive").lower()
PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", 2000))
PARENT_OVERLAP = int(os.getenv("PARENT_OVERLAP", 200))
CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", 400))
CHILD_OVERLAP = int(os.getenv("CHILD_OVERLAP", 50))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", 6000))

if CHUNKING_STRATEGY == "parent_child" and VECTOR_BACKEND != "pgvector":
    raise RuntimeError(
        f"CHUNKING_STRATEGY is set to 'parent_child', but VECTOR_BACKEND is '{VECTOR_BACKEND}'. "
        "parent_child works only with pgvector. Please configure VECTOR_BACKEND='pgvector' or use CHUNKING_STRATEGY='recursive'."
    )

# ─── Multimodal Vision Configuration ─────────────────────────────────────────
MULTIMODAL_ENABLED = os.getenv("MULTIMODAL_ENABLED", "false").lower() in ("true", "1", "yes")
VISION_MODEL = os.getenv("VISION_MODEL", GROQ_MODEL)
VISION_MAX_IMAGES_PER_DOC = int(os.getenv("VISION_MAX_IMAGES_PER_DOC", 20))
VISION_MIN_SIDE_PX = int(os.getenv("VISION_MIN_SIDE_PX", 120))
VISION_MIN_AREA_PX = int(os.getenv("VISION_MIN_AREA_PX", 40000))
VISION_RENDER_DPI = int(os.getenv("VISION_RENDER_DPI", 150))
VISION_MAX_SIDE_PX = int(os.getenv("VISION_MAX_SIDE_PX", 1568))
VISION_TIMEOUT_SECONDS = float(os.getenv("VISION_TIMEOUT_SECONDS", 60.0))
VISION_CONCURRENCY = int(os.getenv("VISION_CONCURRENCY", 2))
VISION_PROMPT_VERSION = os.getenv("VISION_PROMPT_VERSION", "1")



