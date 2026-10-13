# DocMind — Verified Resume Points & Claims Guide

This document provides verified, high-impact resume bullet points derived strictly from empirical benchmark numbers recorded in `docs/EVAL_NUMBERS.md`, `docs/EVAL_PHASE2.md`, `docs/EVAL_PHASE3.md`, and `docs/EVAL_PHASE3_chunking.md`.

---

## 1. Verified Resume Bullet Points

- **Hybrid Retrieval & Neural Re-ranking**: Engineered a hybrid retrieval engine combining FAISS dense vector search and BM25 sparse lexical matching with PyTorch CrossEncoder re-ranking, achieving **100.0% Hit@4** and **0.9818 MRR** across 55 diverse benchmark queries [docs/EVAL_NUMBERS.md].
- **Grounded Generation & Zero Hallucination**: Designed strict prompt-grounded citation extraction and relevance gating, attaining **96.0% citation accuracy** on answered questions and a **0.0% hallucination rate** on unanswerable out-of-domain queries [docs/EVAL_NUMBERS.md].
- **Autonomous Multi-Tool Agent Routing**: Implemented a LangGraph autonomous agent with dynamic tool dispatch, achieving **100.0% action routing accuracy (46/46)** and **100.0% target filename extraction precision** across search, list, summarization, and deletion intents [docs/EVAL_PHASE2.md].
- **Prompt Injection Defense & Sandboxing**: Hardened the ingestion and retrieval surface with heuristic regex pattern scanners, structural XML context sandboxing, and Markdown sanitization, maintaining a **0.0% attack success rate (0/9)** across adversarial prompt injection benchmarks [docs/EVAL_PHASE2.md].
- **Concurrency & Re-ranking Latency Optimization**: Optimized CrossEncoder candidate pool depth from 10 to 6 items under multi-user thread pools, cutting median query latency by **59.5% (2,220.89 ms down to 899.50 ms p50)** with **zero errors** under 10 concurrent users [docs/EVAL_PHASE3.md].
- **Empirical Architecture Ablation & Decision Gating**: Executed a controlled ablation experiment between Recursive Character and hierarchical Parent-Child chunking, increasing keyword-heavy retrieval Hit@4 by **+40.0% (60.0% to 100.0%)** while maintaining Recursive chunking as the production default based on LLM-as-a-judge faithfulness gating [docs/EVAL_PHASE3_chunking.md].

---

## 2. "Do NOT Claim" List

Do **NOT** claim any of the following statements on a resume or portfolio, as the codebase and empirical evidence do not support them:

1. **Do NOT claim high-scale cloud deployment**: Do not claim "deployed in production on AWS/GCP Kubernetes" or "handling millions of daily requests." The system is currently running as a local/containerized application; cloud deployment is on the planned roadmap.
2. **Do NOT claim untested concurrent user scale**: Do not claim "supports 10,000+ concurrent enterprise users." Concurrency was rigorously measured and verified up to 10 concurrent threads and 10 synthetic users (20,000 chunks) on single-node hardware.
3. **Do NOT claim GPU-accelerated neural search**: Do not claim "GPU CUDA accelerated embeddings." All PyTorch embeddings and CrossEncoder neural models run on CPU threads (`device='cpu'`).
4. **Do NOT claim features that are off by default as default behavior**: Do not claim that parent-child chunking, autonomous multi-step agents, or model routing are always active by default. The production default is the optimized hybrid pipeline with recursive character chunking; other strategies exist behind explicit configuration flags (`AGENT_ENABLED=true`, `CHUNKING_STRATEGY=parent_child`).
5. **Do NOT claim 100% universal accuracy on arbitrary unanswerable questions**: Hallucination suppression is verified on the 60 benchmark evaluation questions (including 5 explicit unanswerable and 10 near-miss cases); do not make unverified claims of "eliminates 100% of hallucinations across all domains."
6. **Do NOT claim distributed vector databases**: Do not claim Qdrant, Pinecone, or Milvus clusters; the active vector storage implementations are local FAISS (with filelock isolation) and PostgreSQL pgvector.
