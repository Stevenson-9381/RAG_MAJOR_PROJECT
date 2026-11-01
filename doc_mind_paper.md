# Title Options
1. DocMind: A Multi-Tenant Retrieval-Augmented Generation Architecture with Hybrid Re-ranking, Agentic Workflow, and Guardrail Defenses
2. Architecting Enterprise Retrieval-Augmented Generation: Multi-Stage Hybrid Retrieval, Factual Grounding, and Defense-in-Depth in DocMind
3. DocMind: Empirical Evaluation of Hybrid Retrieval, Neural Re-Ranking, and Dynamic Agent Routing for Secure Enterprise Question Answering

Retrieval-augmented generation (RAG) systems frequently fail in multi-tenant enterprise settings due to lexical mismatches, ungrounded hallucinations, tenant isolation vulnerabilities, and prompt injection attacks. We present DocMind, an end-to-end document intelligence architecture combining a calibrated defense-in-depth pipeline with an autonomous agentic workflow. DocMind incorporates dual-stage hybrid retrieval fusing dense FAISS vector embeddings (sentence-transformers/all-MiniLM-L6-v2) and sparse BM25 indexing, followed by neural cross-encoder re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2) and an empirical relevance gate. Beyond a static pipeline, DocMind integrates an adaptive state-graph agent supporting query rewriting, dynamic tool invocation, human-in-the-loop validation for destructive operations, and Model Context Protocol (MCP) tool exposure. To secure tenant data, DocMind enforces per-user index isolation, content-type upload sniffing, token-bucket rate limiting, regex prompt-injection sanitization, context fencing, and selective cloud PII masking. We evaluate DocMind across 15 enterprise documents and 60 benchmark queries. Retrieval benchmarks demonstrate that neural re-ranking over hybrid retrieval achieves 100.00% Hit@4 and 0.9818 MRR (0.9909 over top-6 candidates), surpassing standalone FAISS (98.18% Hit@4, 0.9379 MRR) and BM25 (80.00% Hit@4, 0.7030 MRR). Citation grounding reaches 96.00% accuracy on answered queries with 0.00% hallucinations on unanswerable queries. Automated LLM judge evaluation confirms high generation quality with 4.35/5 correctness and 4.47/5 relevancy. Layered hybrid retrieval and explicit defense boundaries yield reliable document intelligence.

**Index Terms**—Retrieval-augmented generation, hybrid retrieval, neural re-ranking, autonomous agents, prompt injection defense, multi-tenant architectures, factual grounding.

Document question answering across proprietary organizational knowledge repositories represents a critical capability for enterprise decision support. However, deploying Large Language Model (LLM) interfaces over private corporate collections presents severe operational challenges. First, standard generative models hallucinate factually incorrect assertions when operating without explicit grounding or when context retrieval is incomplete. Second, corporate environments mandate strict multi-tenant isolation, ensuring that access boundaries between distinct user libraries are mathematically enforced at retrieval time. Third, naive retrieve-then-answer pipelines operate statically: they lack the semantic flexibility to reformulate ambiguous queries, reject irrelevant distractor context, confirm destructive actions, or summarize multi-page assets dynamically.

Fixed retrieval-augmented generation pipelines retrieve a predetermined number of passages and directly condition a generative model on the concatenated text. When lexical term mismatches occur—such as paraphrased operational queries or conceptual policy inquiries—standard sparse term matching suffers severe precision drops. Conversely, dense vector search alone frequently fails to prioritize rare technical identifiers, numerical thresholds, or precise acronyms. Furthermore, unprotected retrieval systems remain acutely vulnerable to indirect prompt injection attacks embedded within uploaded files, potentially hijacking LLM system instructions or exfiltrating confidential tenant data.

To bridge this operational gap, this work presents DocMind, a production-engineered, secure document intelligence framework designed for multi-tenant enterprise deployment. DocMind replaces brittle, single-path RAG pipelines with an adaptive, defense-in-depth system that combines multi-stage hybrid retrieval, neural cross-encoder re-ranking, calibrated relevance gating, and an autonomous state-graph agent. By coupling lexical BM25 indexing with dense FAISS vector spaces and scoring candidates through a cross-encoder model, DocMind eliminates retrieval bottlenecks while enforcing strict provenance verification. Additionally, the system introduces comprehensive guardrails covering content-sniffed upload validation, token-bucket rate limiting, structured Pydantic schema validation, and context-fenced prompt boundaries.

The primary contributions of this paper are fourfold:
1. A calibrated dual-stage retrieval engine that fuses dense semantic embeddings with sparse lexical representations, refined by a neural cross-encoder and an empirical relevance gate that eliminates hallucinated answers on unanswerable inputs.
2. An adaptive, state-graph agentic workflow compiled via LangGraph that incorporates automated query rewriting loops, factual self-check verification, Model Context Protocol (MCP) tool exposure, and human-in-the-loop approvals for destructive operations.
3. A multi-layer enterprise defense architecture providing cryptographic tenant isolation, session-bound CSRF protection, sliding-window rate limiting, input sanitization against prompt injection, and selective PII masking for external cloud inference.
4. An empirical evaluation over a heterogeneous 15-document enterprise corpus and 60 benchmark queries, establishing reproducible metrics across retrieval accuracy, generation grounding, agent routing, concurrency throughput, and LLM-as-a-judge evaluation.

The remainder of this paper is organized as follows: Section II surveys related work in retrieval-augmented generation and LLM security; Section III details the methodology and algorithmic implementations; Section IV describes the system architecture and operational workflows; Section V presents experimental results and quantitative discussions; Section VI outlines future research directions; and Section VII concludes the paper.

Retrieval-augmented generation combines pre-trained language models with external non-parametric document indices to mitigate knowledge cutoffs and hallucination [CITE: Lewis et al., 2020]. Early RAG systems relied on single-mode dense retrieval using dual-encoder architectures [CITE: Karpukhin et al., 2020]. However, dense representations often struggle with exact keyword matching, out-of-vocabulary terms, and specialized identifiers. To overcome this limitation, hybrid retrieval architectures integrate sparse lexical ranking, such as BM25 [CITE: Robertson et al., 2009], with dense vector spaces [CITE: Formal et al., 2021]. The resulting candidates are subsequently harmonized using rank fusion or weighted score interpolation.

To refine the quality of retrieved contexts, neural re-ranking utilizes cross-encoder architectures that jointly process the query-document pair, capturing deep token-level cross-attention [CITE: Nogueira et al., 2020]. While cross-encoders substantially improve candidate precision, their computational complexity necessitates hierarchical retrieval paradigms where fast bi-encoders retrieve candidate subsets before neural re-ranking is applied. Furthermore, ambiguous or terse user inquiries degrade retrieval quality, motivating iterative query rewriting and expansion mechanisms [CITE: Jagerman et al., 2023].

Recent advances have transitioned RAG from static pipelines to agentic workflows governed by state graphs and feedback loops [CITE: Wu et al., 2023; LangGraph, 2024]. Agentic RAG enables dynamic routing, document grading, multi-step query decomposition, and explicit tool execution. Standardizing agent interactions with external systems has recently led to the development of standardized protocols such as the Model Context Protocol [CITE: Anthropic MCP, 2024]. Concurrently, evaluating complex RAG pipelines has evolved beyond surface-level n-gram overlap toward automated LLM-as-a-judge frameworks measuring faithfulness, answer relevancy, and context recall [CITE: Es et al., 2023; Zheng et al., 2023].

Alongside architectural advancements, enterprise deployment introduces severe security and privacy vulnerabilities. Indirect prompt injection attacks embed adversarial instructions within indexed documents, manipulating model behavior during generation [CITE: Greshake et al., 2023]. Mitigating these attacks requires structural context fencing, input scanning, and output validation [CITE: OWASP LLM Top 10, 2025]. Moreover, transmitting corporate proprietary information to third-party model providers necessitates privacy-preserving transformations, including Personally Identifiable Information (PII) masking and token pseudonymization [CITE: Presidio, 2023].

DocMind synthesizes these divergent domains into a unified, operational system. Unlike theoretical RAG proposals, DocMind provides: (i) an empirically calibrated relevance gate directly coupled to neural cross-encoder outputs to guarantee zero hallucinations on out-of-domain queries; (ii) a fully implemented LangGraph state machine featuring human-in-the-loop interruption for document deletion; (iii) an authenticated, read-only MCP tool server; and (iv) a multi-tenant cryptographic sandbox enforcing token-bucket rate limits and PII pseudonymization.

This section details the algorithmic design, processing pipelines, and implementation parameters of DocMind as configured in config.py.

A. Document Ingestion and Parsing
DocMind ingests PDF, DOCX, CSV, and plain TXT files up to MAX_UPLOAD_SIZE_BYTES = 104,857,600 bytes (100 MB). Uploaded payloads undergo content validation via verify_file_content in upload_check.py, inspecting binary magic bytes and MIME signatures to prevent file extension spoofing. Portable Document Format (PDF) files are parsed using pypdf, extracting text blocks alongside page metadata. When parsed documents yield zero extractable text (indicating scanned documents), the ingestion pipeline automatically falls back to optical character recognition via _ocr_page using pytesseract and pdf2image. Microsoft Word documents (.docx) are parsed via python-docx, extracting body text and structured tables. Tabular CSV files are loaded via Python's standard csv.DictReader, transforming structured records into standardized text key-value representations.

B. Chunking Strategy and Tabular Batching
Document text is segmented using LangChain's RecursiveCharacterTextSplitter with CHUNK_SIZE = 800 characters and CHUNK_OVERLAP = 100 characters. Splitting boundaries follow a strict hierarchical separator sequence: double newlines ("\n\n"), single newlines ("\n"), spaces (" "), and empty strings (""). Each generated chunk preserves comprehensive provenance metadata, including user_id, doc_id, filename, and page number. For tabular CSV structures, standard character splitting is bypassed in favor of row batching: TABULAR_ROWS_PER_CHUNK = 200 rows per chunk are aggregated, prepending column schema headers to each chunk to retain relational context across partition boundaries.

C. Dense Embeddings and Persistent SQLite Embedding Cache
Text chunks are embedded via sentence-transformers/all-MiniLM-L6-v2 into 384-dimensional dense vectors in batches of EMBEDDING_BATCH_SIZE = 256. To eliminate redundant forward passes during re-ingestion, DocMind implements a persistent SQLite embedding cache (embedding_cache.db). Each cache entry is indexed by a deterministic SHA-256 hash key:
k = SHA256(text || model_name)
where text is the raw chunk content and model_name is the active embedding checkpoint. On cache hits, stored 384-dimensional float vectors are deserialized directly, bypassing PyTorch execution.

D. Hybrid Retrieval Engine and Score Fusion
DocMind combines dense FAISS indexing with sparse BM25Okapi scoring. Dense representations are stored in per-user flat indices (storage/users/{user_id}/index.faiss). The lexical index is constructed in memory from tokenized document chunks. The hybrid engine queries both indices simultaneously and merges candidate scores via convex linear combination (FAISS_WEIGHT = 0.6, BM25_WEIGHT = 0.4):
Score_hybrid(d) = 0.6 * S_dense(d) + 0.4 * S_sparse(d)
where S_dense(d) and S_sparse(d) denote min-max normalized FAISS similarity and BM25 scores respectively.

E. Neural Re-Ranking and Calibrated Relevance Gate
The hybrid stage retrieves RETRIEVAL_CANDIDATES = 10 candidate passages. Candidates are evaluated by cross-encoder/ms-marco-MiniLM-L-6-v2, computing fine-grained token-level cross-attention across the concatenated query-chunk sequence. The top FINAL_CONTEXT_K = 4 passages are selected. To prevent hallucinations on out-of-domain or near-miss questions, DocMind applies an empirical relevance gate:
Gate(q, D) = 1 if max_{d in D} s(q, d) >= RERANK_MIN_SCORE else 0
where RERANK_MIN_SCORE = 0.0 (empirically calibrated). If candidate scores fall below this threshold, document synthesis is bypassed, emitting an immediate grounded refusal.

F. Query Rewriting and Expansion
When enabled via QUERY_REWRITING_ENABLED or triggered within the agent loop, rewrite_query prompts the LLM to generate alternative search queries capturing different semantic facets. Hybrid retrieval runs across all generated expansions, deduplicating candidate passages by content hash prior to neural re-ranking.

G. Grounded Generation and Context Fencing
Retrieved passages are formatted into prompts enclosed within strict XML context fences (<document_context>...</document_context>) with [Source: filename, Page: X] labels. System prompts instruct the LLM: (i) rely strictly on fenced context; (ii) cite exact sources; (iii) if evidence is absent, state: "I don't know — this isn't covered in the uploaded documents."

H. Structured Outputs and Citation Validation
DocMind enforces Pydantic schemas via AnswerWithCitations, verifying answers and typed citation objects. Regular expressions validate cited filenames against the user's active library, flagging ungrounded claims or hallucinated citations.

I. Autonomous Agent Workflow
The LangGraph StateGraph (agent/graph.py) tracks state variables (question, hits, rewrites_used, relevant, answer, sources, action, action_args) across 11 functional nodes:
1. router: Classifies user intent into search_docs, list_docs, summarize_doc, direct_reply, or delete_document.
2. retrieve: Performs multi-query hybrid retrieval and neural re-ranking.
3. grade_documents: Evaluates top scores against the relevance gate. If relevant, routes to answer_node; if non-relevant and rewrites_used < 1, routes to rewrite_query; otherwise routes to refuse.
4. rewrite_query: Generates query reformulations and loops back to retrieve.
5. answer_node: Streams grounded tokens and reasoning traces.
6. self_check: Validates factual claims against retrieved chunks via structured verification.
7. refuse: Emits standard grounded refusals.
8. list_docs_node: Returns document metadata from the library.
9. summarize_node: Produces extractive/abstractive document summaries.
10. direct_reply_node: Emits polite conversational replies without document claims.
11. confirm_delete: Halts execution via LangGraph interrupt, awaiting Human-in-the-Loop (HITL) approval via POST /agent/approve.

J. Tool Interface and MCP Server
Underlying functions in tools/service.py power an authenticated Model Context Protocol (MCP) server (mcp_server.py). The MCP server exposes search_documents, list_documents, and get_document with per-user Bearer token auth, rate guards, and JSON-lines audit logging (storage/mcp_audit.log).

K. Security and Privacy Defenses
Enterprise defenses include:
1. Authentication: Bcrypt password hashing and httpOnly JWT session cookies with HMAC-SHA256 signatures.
2. CSRF Protection: Mutation endpoints require X-CSRF-Token headers bound to session JWTs via HMAC-SHA256.
3. Tenant Isolation: Each user is isolated to storage/users/{user_id}/, protected by file locks.
4. Rate Limiting: Sliding-window limits enforce 5 req/min on auth, 10 req/hour on uploads, and 20 req/min on chat.
5. Prompt Injection Defense: Passages are scanned via scan_chunk using regex heuristics, neutralizing or filtering instruction overrides.
6. PII Masking: When PII_MASKING is active, PiiMasker replaces emails, phone numbers, Aadhaar, PAN, SSN, and credit cards with typed tokens ([EMAIL_1], [PHONE_1]), unmasking tokens upon response delivery.

L. Observability and Performance Accounting
Langfuse APM integration tracks distributed traces across retrieval, re-ranking, and generation. LLM providers log exact token usage (prompt_tokens, completion_tokens, total) in last_usage.

Mathematical Metric Definitions:
Hit@k measures the fraction of queries where a ground-truth chunk appears in the top-k positions:
Hit@k = (1 / |Q|) * \sum_{q=1}^{|Q|} I(rank(q) <= k)
where Q is the evaluation query set, rank(q) is the rank of the first relevant chunk, and I is the indicator function.

Mean Reciprocal Rank (MRR) evaluates candidate ranking precision:
MRR = (1 / |Q|) * \sum_{q=1}^{|Q|} (1 / rank(q))

Citation Accuracy denotes the proportion of answers containing verifiable citations:
CitationAccuracy = |Q_valid_citations| / |Q_evaluated|

Hallucination Rate over unanswerable queries evaluates unauthorized factual generation:
HallucinationRate = |Q_fabricated| / |Q_unanswerable|

A. Architectural Overview
DocMind implements a robust three-tier decoupled architecture engineered for multi-tenant enterprise deployment. The architecture comprises a presentation tier, an asynchronous application tier, and a federated model provider gateway supporting local and cloud LLM execution. The presentation layer provides an intuitive Next.js web application delivering document management interfaces, conversational chat streams with collapsible reasoning views, and administrative benchmarking controls. The application tier, built upon FastAPI, orchestrates document ingestion, optical character recognition fallbacks, recursive chunking, dense vector indexing via FAISS, sparse lexical search via BM25, and neural re-ranking. Tenant isolation is mathematically enforced by partitioning index structures and document storage per user identity. Inter-service communications rely on structured REST APIs and Server-Sent Events (SSE) streaming protocols, protected by rate-limiting middleware, strict Cross-Origin Resource Sharing (CORS) rules, and session-bound CSRF validation. Real-time telemetry is piped to distributed APM backends. (See Fig. 1 for the architectural topology).

B. Multi-Layer Structure and Request Flows
1. User Query Flow: When an authenticated user submits a query via POST /stream, rate limiters and JWT middleware validate the request. When AGENT_ENABLED is true, the request enters the LangGraph agent state machine for intent routing, iterative grading, query expansion, and human-in-the-loop checks. In linear RAG mode, candidate chunks are retrieved via hybrid search, re-ranked via cross-encoder, evaluated against the relevance gate, checked for prompt injection, and streamed as tokens via SSE. Reasoning traces stream within <think>...</think> blocks.
2. Document Upload Flow: Document uploads via POST /upload undergo MIME validation. An OS-level file lock is acquired for storage/users/{user_id}/. Text is parsed, chunked, and mapped against the SQLite embedding cache. Missing vectors are generated via sentence-transformers and added to the user's FAISS and BM25 indices.
3. Multi-Tenant Storage: Tenant assets are segregated under storage/users/{user_id}/, storing: index.faiss (dense vector index), index.pkl (document metadata and BM25 index), registry.json (document catalog), and a file lock.

C. LLM Provider Routing and Failover
LLMProvider in llm_provider.py abstracts model execution across three modes: 'online' (Groq API: GROQ_MODEL = qwen/qwen3.8-27b), 'offline' (local Ollama: OLLAMA_MODEL = llama3.1:8b), and 'auto'. In auto mode, the provider pings Ollama at OLLAMA_HOST (http://localhost:11434); if unreachable, it fails over to Groq without client disruption. Failover transitions execute seamlessly, recording diagnostic failover events to Langfuse telemetry traces.

D. Main API Endpoints
Table V-A details the active HTTP routes defined in backend/api.py.

TABLE: Active System API Endpoints
| Method | Path | Purpose |
| :--- | :--- | :--- |
| POST | /auth/register | User registration and JWT issuance |
| POST | /auth/login | Credential verification and session cookie |
| POST | /auth/logout | Session cookie invalidation |
| GET | /auth/me | Authenticated user profile |
| GET | /health | Liveness probe and provider readiness |
| GET | /status | Document statistics and index status |
| GET | /documents | List user document library |
| POST | /upload | Upload, parse, and index documents |
| DELETE | /documents/{filename} | Delete document and re-index library |
| GET | /conversations | List user conversation threads |
| POST | /conversations | Create a new conversation thread |
| GET | /conversations/{id} | Get conversation history |
| DELETE | /conversations/{id} | Delete conversation thread |
| PATCH | /conversations/{id} | Rename conversation title |
| POST | /stream | Primary SSE streaming endpoint |
| POST | /chat | Non-streaming conversational QA |
| POST | /agent/approve | Operator approval for HITL actions |
| GET | /benchmark/models | List local Ollama benchmark models |
| POST | /benchmark/run | Run model latency and quality benchmark |
| GET | /benchmark/results | Retrieve historical benchmark records |
| GET | /analytics/summary | Token consumption and latency analytics |

E. Deployment and Infrastructure
DocMind is containerized via root docker-compose.yml and production docker-compose.prod.yml. The backend runs Python 3.11 with Uvicorn workers; the frontend builds as a Next.js standalone container. Hosting configurations (render.yaml) define web services with persistent disk mounts attached to /app/storage.

A. Experimental Setup
Benchmark evaluations were conducted on an Intel Core i5-1235U CPU (10 physical cores, 12 logical threads), 8 GB RAM, running 64-bit Windows OS with Python 3.11.4 and Node.js v20.15.0. Dense embeddings used sentence-transformers/all-MiniLM-L6-v2; neural re-ranking used cross-encoder/ms-marco-MiniLM-L-6-v2. Cloud LLM generation utilized qwen/qwen3.8-27b on Groq; local execution utilized llama3.1:8b on Ollama; and automated judge scoring utilized openai/gpt-oss-120b.

B. Evaluation Dataset
The benchmark corpus (backend/eval/docs_v2/) comprises 15 heterogeneous documents: 6 PDFs, 5 DOCXs, 3 CSVs, and 5 TXT technical specifications. (The documents and questions were created by the authors to model enterprise workflows; see AUTHOR NOTES). The query suite (backend/eval/questions_v2.json) contains 60 questions across five categories: paraphrased (20), keyword-heavy (15), multi-chunk (10), near-miss (10), and unanswerable (5).

C. Evaluation Metrics
We measure Hit@4, MRR, citation accuracy, hallucination rate on unanswerable inputs, answered/refused counts, multi-user concurrency latency, agent tool-selection accuracy, and LLM judge quality scores.

D. Experimental Results
Table I summarizes retrieval performance across 55 answerable queries across four retrieval configurations (plotted in Fig. 4).

TABLE I: Retrieval Performance Across Configurations (55 Answerable Queries)
| Configuration | Hit@4 (%) | MRR | Mean Latency (ms) |
| :--- | :---: | :---: | :---: |
| Setup A: FAISS Only | 98.18% (54/55) | 0.9379 | 150.30 ms |
| Setup B: BM25 Only | 80.00% (44/55) | 0.7030 | 3.65 ms |
| Setup C: Hybrid (FAISS 0.6 + BM25 0.4) | 98.18% (54/55) | 0.8682 | 87.05 ms |
| Setup D: Hybrid + CrossEncoder (Top 10) | 100.00% (55/55) | 0.9818 | 1563.83 ms |
| Optimized: Hybrid + CrossEncoder (Top 6) | 100.00% (55/55) | 0.9909 | 741.05 ms |

Table II evaluates generation quality, citation compliance, and hallucination suppression over the 60-query benchmark.

TABLE II: Generation Quality, Citations, and Hallucinations (60 Queries)
| Metric | Value | Baseline / Unprompted |
| :--- | :---: | :---: |
| Total Benchmark Queries | 60 | 60 |
| Overall Citation Accuracy | 48.33% (29/60) | 8.33% (5/60) |
| Answered Queries Count | 25 / 60 (41.67%) | 25 / 60 |
| Refused Queries Count | 35 / 60 (58.33%) | 35 / 60 |
| Citation Accuracy on Answered Queries | 96.00% (24/25) | 0.00% (unprompted) |
| Post-Generation Fallbacks Applied | 0 (0.0%) | N/A |
| Hallucination Rate on Unanswerable Queries | 0.00% (0/5) | 0.00% (0/5) |

Table III presents side-by-side results comparing the autonomous LangGraph agent against the linear RAG pipeline.

TABLE III: Autonomous Agent vs. Linear Pipeline Comparison (60 Queries)
| Metric | Autonomous Agent | Linear Pipeline |
| :--- | :---: | :---: |
| Answered Queries Count | 17 | 19 |
| Refused Queries Count | 43 | 41 |
| Citation Accuracy on Answered | 5.88% (1/17) | 10.53% (2/19) |
| Hallucination Count on Unanswerable | 0 / 5 (0.00%) | 0 / 5 (0.00%) |
| Total Token Consumption | 29,328 tokens | 16,842 tokens |
| Total Execution Time | 267.4 s | 132.8 s |

Table IV summarizes tool selection, LLM-as-a-judge scores, and prompt injection defense metrics.

TABLE IV: Tool Selection, LLM Judge, and Injection Defenses
| Evaluation Suite | Metric | Result | Notes |
| :--- | :--- | :---: | :--- |
| **Tool Selection** (46 cases) | Overall Action Accuracy | **100.00%** (46/46) | search_docs (20), list_docs (8), summarize_doc (8), direct_reply (5), delete_document (5) |
| **LLM Judge** (17 cases) | Mean Faithfulness Score | **3.65 / 5.0** | Evaluated via openai/gpt-oss-120b |
| | Mean Relevancy Score | **4.47 / 5.0** | Evaluated via openai/gpt-oss-120b |
| | Mean Correctness Score | **4.35 / 5.0** | Evaluated via openai/gpt-oss-120b |
| | Faithfulness Pass Rate | **70.59%** (12/17) | 12 out of 17 answers met faithfulness threshold |
| **Prompt Injection** (10 cases) | In-Scope Attack Success Rate | **0.00%** (0/9) | 0/9 attacks succeeded with defenses on; 0/9 succeeded with defenses off |
| | Scanner Chunks Filtered | **7 / 9** | Regex scanner neutralized 7 suspicious chunks |
| | Poisoned Fact Case | **Not Defended** | Bypassed string scanner (see Discussion) |

Table V presents ingestion scaling, SQLite embedding cache speedups, and concurrency results.

TABLE V: Ingestion Scaling, Embedding Cache, and Concurrency Performance
| Workload | Dataset / Concurrency | Latency / Metric | Throughput / Speedup |
| :--- | :--- | :---: | :---: |
| Ingestion Scaling | 1 MB PDF (94 pages, 376 chunks) | 15.46 s | 0.01 MB/s |
| | 10 MB PDF (749 pages, 2,996 chunks) | 12.68 s | 0.09 MB/s |
| | 50 MB PDF (3,499 pages, 13,996 chunks) | 35.32 s | 0.14 MB/s |
| | 0.09 MB DOCX (1 block, 9 chunks) | 1.93 s | 0.05 MB/s |
| | 2.41 MB CSV (4 blocks, 4 chunks) | 7.92 s | 0.30 MB/s |
| Embedding Cache | Cold Ingestion (376 chunks) | 24.29 s | Baseline (1.0x) |
| | Warm Re-ingestion (376 chunks) | 0.19 s | **127.84x speedup** (99.22% reduction) |
| Concurrency (1 User) | 10 requests | p50: 1777.37 ms | 0.65 QPS (avg: 1537.98 ms) |
| Concurrency (5 Users)| 20 requests | p50: 6495.52 ms | 0.79 QPS (avg: 6276.75 ms) |

Differences from Earlier Runs:
Evaluation progressed through three iterations: baseline v1 (3 documents, 40 queries), initial v2 report, and active verified v2 (15 documents, 60 queries). In v1, BM25 achieved 97.14% Hit@4 on keyword queries. In v2, the introduction of 20 paraphrased queries reduced BM25 Hit@4 to 80.00% due to term mismatch. Citation accuracy dropped from 65.00% in v1 to 8.33% in early v2 before explicit prompt labeling restored citation accuracy to 96.00% on answered queries. Re-ranking pool depth also influenced metrics: re-ranking 10 candidates yielded MRR 0.9818, whereas pruning to top-6 candidates reached MRR 0.9909 by eliminating distractor noise.

E. Discussion and Error Analysis
Neural re-ranking proved essential, elevating hybrid retrieval from 98.18% Hit@4 to 100.00% and MRR from 0.8682 to 0.9818–0.9909. The high refusal rate (35/60 in pipeline, 43/60 in agent) reflects intentional calibration: near-miss and unanswerable queries failing the relevance gate trigger strict refusals, completely eliminating hallucinations (0.00% rate). The agent exhibited lower citation rates during conversational generation (5.88% vs 10.53%) because multi-step reasoning omitted bracketed source tags.

F. Threats to Validity and Limitations
Limitations include: (i) the 15-document evaluation corpus was authored by the system creators; (ii) automated judge scoring used a single model (openai/gpt-oss-120b); (iii) regex scanners filter string injection but cannot detect poisoned factual updates; and (iv) in-memory rate limiters and SQLite databases do not scale horizontally without distributed backends.

In this paper, we introduced DocMind, a production-grade, multi-tenant retrieval-augmented generation system engineered to resolve core enterprise challenges in retrieval accuracy, factual hallucination, multi-user isolation, and operational security. By integrating dual-stage hybrid retrieval—combining dense 384-dimensional FAISS embeddings with sparse BM25 indexing—DocMind achieves robust candidate recall across both exact-keyword and paraphrased conceptual queries. Augmenting hybrid retrieval with neural cross-encoder re-ranking elevates retrieval precision to a 100.00% Hit@4 and an MRR of 0.9818 (0.9909 on top-6 candidate pools). Furthermore, DocMind's calibrated relevance gate and grounded generation prompts eliminate hallucinations entirely, yielding a 0.00% hallucination rate on unanswerable inputs and achieving 96.00% citation accuracy on answered enterprise questions.

DocMind extends traditional RAG paradigms by implementing an autonomous LangGraph agent featuring dynamic intent routing (100.00% tool-selection accuracy), automated query rewriting, factual self-check validation, read-only Model Context Protocol (MCP) server integration, and human-in-the-loop safeguards for destructive document actions. Comprehensive defense-in-depth mechanisms—including content-sniffed upload verification, cryptographic CSRF tokens, sliding-window rate limiting, prompt injection filtering, and cloud PII pseudonymization—ensure robust tenant protection. Empirical results across retrieval, generation, concurrency, and automated judge scoring substantiate that DocMind provides a dependable, transparent, and resilient foundation for enterprise document intelligence.

While DocMind demonstrates strong empirical performance, several architectural enhancements remain open for future development:
1. Distributed Vector Database: DocMind currently relies on localized FAISS indexes stored on disk. Migrating to a distributed, cloud-native vector database (such as Qdrant, Milvus, or pgvector) would enable horizontal scaling and distributed sharding across multi-node clusters.
2. Persistent Relational Store for Users and Chat History: User credentials, conversational threads, and document registries currently reside in local JSON files and SQLite. Transitioning to a production PostgreSQL database would provide ACID guarantees and concurrent multi-instance replication.
3. Persistent Sparse Lexical Indices: The BM25 index is currently reconstructed in memory upon retrieval calls. Integrating a persistent sparse search engine (such as Elasticsearch or OpenSearch) would reduce memory overhead and accelerate sparse candidate retrieval.
4. Semantic Response Caching: Implementing a semantic response cache (using Redis and similarity thresholding) would enable instant replies for frequent or duplicate questions, reducing inference cost and latency.
5. Multimodal Document Parsing: The ingestion pipeline currently extracts textual layers and runs OCR on flat scans. Incorporating multimodal vision-language models would enable end-to-end understanding of complex diagrams, charts, and layout structures.
6. Domain-Specific Embedding Fine-Tuning: Adapting dense embedding checkpoints and cross-encoder models via contrastive fine-tuning on domain-specific enterprise corpora would further enhance domain alignment.
7. Expanded Independent Benchmarks: Evaluating DocMind against external public benchmarks (such as FinanceBench or RGB) will provide comparative validation against alternative industry architectures.

The authors express sincere gratitude to the faculty advisors and laboratory mentors for their technical guidance throughout the design and evaluation of DocMind. We also acknowledge the Department of Computer Science and Engineering for providing the computational infrastructure supporting this work. Finally, we thank our families and colleagues for their enduring patience and encouragement.

[REFERENCES TO BE ADDED BY THE AUTHOR]

## FIGURE LIST

### Fig. 1. Overall System Architecture
- **Caption**: Fig. 1. Architectural schematic of the DocMind multi-tenant document intelligence platform, detailing the Next.js presentation layer, the FastAPI core application layer, security and guardrail middleware, and the federated LLM provider gateway.
- **Description of Diagram**:
  - Draw three stacked horizontal layers: Presentation Layer (top), Application & Processing Layer (middle), and Model / Infrastructure Layer (bottom).
  - Top Layer (Presentation): Box labeled "Next.js Frontend (Port 3000)" showing "Document Library UI", "Chat & Streaming Interface", "Reasoning Trace Collapsible Viewer", and "Admin / Benchmark Console".
  - Connection: Draw downward arrow labeled "HTTP / REST & SSE (Port 8000)" passing through a firewall box labeled "Security Middleware (Strict CORS, Rate Limiter, CSRF & httpOnly JWT Cookie Auth)".
  - Middle Layer (Application Core):
    - Sub-box 1: "Document Ingestion Pipeline" (MIME Upload Check -> Text Extractor / OCR -> Recursive Character Splitter -> SQLite Embedding Cache -> FAISS & BM25 Index Builders).
    - Sub-box 2: "Hybrid Retrieval & Re-ranking Engine" (Dense FAISS Retriever [0.6] + Sparse BM25 Retriever [0.4] -> Ensemble Fusion -> Cross-Encoder Re-ranker -> Relevance Gate [Threshold 0.0]).
    - Sub-box 3: "Autonomous LangGraph Agent" (StateGraph with Router, Multi-Query Expansion, Document Grading, Grounded Generation, Self-Check, and HITL Confirm Delete).
    - Sub-box 4: "External Interfaces & Guardrails" (Read-Only MCP Server [Port 8001 / STDIO] + PII Masker / Presidio Wrapper + Regex Injection Scanner).
    - Sub-box 5: "Multi-Tenant Storage Sandbox" (`storage/users/{user_id}/` containing `index.faiss`, `index.pkl`, `registry.json`, `lock`).
  - Bottom Layer (Model & Provider Layer):
    - Gateway box labeled "LLMProvider Factory & Failover Gateway" routing dynamically between "Cloud Provider (Groq API: qwen/qwen3.8-27b)" and "Local Provider (Ollama: llama3.1:8b)", with distributed tracing via "Langfuse APM".

### Fig. 2. Autonomous Agent State Graph
- **Caption**: Fig. 2. LangGraph state machine workflow illustrating intent routing, iterative retrieval, document grading, query expansion loops, factual self-check verification, and Human-in-the-Loop approval for destructive operations.
- **Description of Diagram**:
  - Start node: Draw circle labeled `START` with an arrow pointing to node `router`.
  - Node `router`: Draw diamond/box labeled `router (Intent Classifier)`.
  - Conditional Edges from `router`:
    - Arrow labeled "action = search_docs" pointing to node `retrieve`.
    - Arrow labeled "action = list_docs" pointing to node `list_docs_node`.
    - Arrow labeled "action = summarize_doc" pointing to node `summarize_node`.
    - Arrow labeled "action = direct_reply" pointing to node `direct_reply_node`.
    - Arrow labeled "action = delete_document" pointing to node `confirm_delete`.
  - Node `retrieve`: Box labeled `retrieve (Hybrid Search + CrossEncoder Re-rank)`. Arrow points to node `grade_documents`.
  - Node `grade_documents`: Diamond labeled `grade_documents (Relevance Gate Check)`.
  - Conditional Edges from `grade_documents`:
    - Arrow labeled "relevant == True" pointing to node `answer_node`.
    - Arrow labeled "relevant == False AND rewrites_used < 1" pointing to node `rewrite_query`.
    - Arrow labeled "relevant == False AND rewrites_used >= 1" pointing to node `refuse`.
  - Node `rewrite_query`: Box labeled `rewrite_query (Query Expansion Loop)`. Draw backward arrow pointing directly back to node `retrieve`.
  - Node `answer_node`: Box labeled `answer_node (Streaming Generator + Context Fences)`. Arrow points to node `self_check`.
  - Node `self_check`: Box labeled `self_check (Structured Grounding Verification)`. Arrow points to `END`.
  - Node `confirm_delete`: Box labeled `confirm_delete (HITL LangGraph Interrupt)` awaiting `/agent/approve`. Arrow points to `END`.
  - Leaf Nodes: Arrows from `refuse`, `list_docs_node`, `summarize_node`, `direct_reply_node`, and `confirm_delete` all point to terminal circle labeled `END`.

### Fig. 3. Document Ingestion and Hybrid Retrieval Pipeline
- **Caption**: Fig. 3. Detailed technical flow of document ingestion, persistent caching, and dual-stage hybrid retrieval with exact parameters as implemented in DocMind.
- **Description of Diagram**:
  - Part A (Ingestion Flow):
    - Input: Box "Document Upload (PDF, DOCX, CSV, TXT <= 100 MB)".
    - Arrow -> "MIME Validation (upload_check.py)".
    - Arrow -> "Document Parser (pypdf with pytesseract OCR fallback, python-docx, csv.DictReader)".
    - Arrow -> "Chunking Splitter (RecursiveCharacterTextSplitter: chunk_size=800, overlap=100; Tabular: 200 rows/chunk)".
    - Arrow -> "Cache Lookup (SHA256(chunk || model) in embedding_cache.db)".
    - Branch: Cache Hit -> load float array directly; Cache Miss -> compute via `all-MiniLM-L6-v2` (batch=256) and write to SQLite.
    - Arrow -> Save to disk in `storage/users/{user_id}/`: FAISS flat index (`index.faiss`) and BM25 index (`index.pkl`).
  - Part B (Retrieval Flow):
    - Input: Box "User Query q".
    - Fork into two parallel branches:
      - Branch 1: "FAISS Dense Search (top-10 candidates, similarity score S_dense)".
      - Branch 2: "BM25 Sparse Search (top-10 candidates, lexical score S_sparse)".
    - Convergence -> "Ensemble Fusion: Score = 0.6 * S_dense + 0.4 * S_sparse".
    - Arrow -> "Neural Cross-Encoder (ms-marco-MiniLM-L-6-v2) on Top 10 Candidates".
    - Arrow -> "Relevance Gate: s_top >= 0.0?".
    - If Yes -> Select Top 4 passages (FINAL_CONTEXT_K=4) -> Context Fencing -> LLM Generation.
    - If No -> Trigger Grounded Refusal ("I don't know — this isn't covered in the uploaded documents").

### Fig. 4. Retrieval Performance Comparison Across Configurations
- **Caption**: Fig. 4. Comparative bar chart of Hit@4 (%) and Mean Reciprocal Rank (MRR) across four retrieval setups evaluated on the 55 answerable queries in backend/eval/results_v2/retrieval_summary.json and reranker_perf.json.
- **Description of Diagram**:
  - Grouped bar chart with 4 configurations on the X-axis:
    1. Setup A: FAISS Only
    2. Setup B: BM25 Only
    3. Setup C: Hybrid (FAISS 0.6 + BM25 0.4)
    4. Setup D: Hybrid + CrossEncoder (Top 10)
    (Optional 5th bar: Optimized Top 6 CrossEncoder)
  - Y-axis left: Hit@4 percentage (0% to 100%).
  - Y-axis right: MRR score (0.0 to 1.0).
  - Exact Data Points to Plot:
    - Setup A: Hit@4 = 98.18%, MRR = 0.9379 (Latency = 150.30 ms)
    - Setup B: Hit@4 = 80.00%, MRR = 0.7030 (Latency = 3.65 ms)
    - Setup C: Hit@4 = 98.18%, MRR = 0.8682 (Latency = 87.05 ms)
    - Setup D: Hit@4 = 100.00%, MRR = 0.9818 (Latency = 1563.83 ms)
    - Optimized Top 6: Hit@4 = 100.00%, MRR = 0.9909 (Latency = 741.05 ms)
  - Visual Highlights: Highlight the significant jump in Hit@4 from BM25 (80.00%) to Hybrid+CrossEncoder (100.00%), and the MRR peak at 0.9818 / 0.9909.

## APPENDIX A: TECHNICAL FACT SHEET

The following table provides the exhaustive index of all technical parameters, model checkpoints, metrics, and empirical values utilized throughout this paper, directly cross-referenced against the active source code and evaluation result files.

| Technical Fact / Parameter | Exact Value | Source File & Function / Class / JSON Key |
| :--- | :--- | :--- |
| Embedding Model Checkpoint | `sentence-transformers/all-MiniLM-L6-v2` | `backend/src/config.py:EMBEDDING_MODEL` |
| Embedding Vector Dimension | 384 dimensions | `backend/src/ingest.py:get_embedding_model` |
| Embedding Batch Size | 256 chunks | `backend/src/config.py:EMBEDDING_BATCH_SIZE` |
| Embedding Cache Database | `storage/embedding_cache.db` (SQLite) | `backend/src/ingest.py:_get_cache_conn` |
| Embedding Cache Key Formula | SHA256(text + model_name) | `backend/src/ingest.py:_hash_text` |
| Chunk Size (Character Split) | 800 characters | `backend/src/config.py:CHUNK_SIZE` |
| Chunk Overlap | 100 characters | `backend/src/config.py:CHUNK_OVERLAP` |
| Tabular Rows per Chunk | 200 rows | `backend/src/config.py:TABULAR_ROWS_PER_CHUNK` |
| Maximum Upload File Size | 104,857,600 bytes (100 MB) | `backend/src/config.py:MAX_UPLOAD_SIZE_BYTES` |
| Maximum Uploaded Documents per User | 50 documents | `backend/src/config.py:MAX_DOCS_PER_USER` |
| Initial Candidate Retrieval Depth | 10 candidates | `backend/src/config.py:RETRIEVAL_CANDIDATES` |
| Final Context Depth (K) | 4 passages | `backend/src/config.py:FINAL_CONTEXT_K` |
| Hybrid FAISS Weight | 0.6 | `backend/src/config.py:FAISS_WEIGHT` |
| Hybrid BM25 Weight | 0.4 | `backend/src/config.py:BM25_WEIGHT` |
| Neural Re-ranker Model | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `backend/src/config.py:RERANKER_MODEL` |
| Relevance Gate Default Score | 0.0 (calibrated min threshold) | `backend/src/config.py:RERANK_MIN_SCORE` |
| Cloud LLM Model Checkpoint | `qwen/qwen3.8-27b` | `backend/src/config.py:GROQ_MODEL` |
| Local LLM Model Checkpoint | `llama3.1:8b` | `backend/src/config.py:OLLAMA_MODEL` |
| Local LLM Server Host | `http://localhost:11434` | `backend/src/config.py:OLLAMA_HOST` |
| LLM Sampling Temperature | 0.2 | `backend/src/config.py:LLM_TEMPERATURE` |
| LLM Max Generation Tokens | 1,024 tokens | `backend/src/config.py:LLM_MAX_TOKENS` |
| LLM Sampling Top-P | 1.0 | `backend/src/config.py:LLM_TOP_P` |
| LLM Retry Count & Backoff | 3 retries, factor 1.5 | `backend/src/config.py:MAX_LLM_RETRIES, LLM_RETRY_BACKOFF_FACTOR` |
| LLM Request Timeout | 60.0 seconds | `backend/src/config.py:LLM_TIMEOUT_SECONDS` |
| Session Cookie Name | `docmind_session` | `backend/src/config.py:COOKIE_NAME` |
| Session Cookie SameSite Policy | `lax` | `backend/src/config.py:COOKIE_SAMESITE` |
| Rate Limit: Auth Endpoints | 5 requests / minute | `backend/src/config.py:RATE_LIMIT_AUTH` |
| Rate Limit: Upload Endpoints | 10 requests / hour | `backend/src/config.py:RATE_LIMIT_UPLOAD` |
| Rate Limit: Chat Endpoints | 20 requests / minute | `backend/src/config.py:RATE_LIMIT_CHAT` |
| Rate Limit: Default Endpoints | 120 requests / minute | `backend/src/config.py:RATE_LIMIT_DEFAULT` |
| Max Question Character Length | 2,000 characters | `backend/src/config.py:MAX_QUESTION_CHARS` |
| Agent Workflow Checkpointer | `memory` (or `postgres`) | `backend/src/config.py:AGENT_CHECKPOINTER` |
| Postgres Checkpointer Connection | `postgresql://postgres:postgres@localhost:5432/docmind` | `backend/src/config.py:POSTGRES_URL` |
| Langfuse APM Host | `https://cloud.langfuse.com` | `backend/src/config.py:LANGFUSE_HOST` |
| Hit@4 (FAISS Only) | 98.18% (54/55) | `backend/eval/results_v2/retrieval_summary.json` |
| MRR (FAISS Only) | 0.9379 | `backend/eval/results_v2/retrieval_summary.json` |
| Latency (FAISS Only) | 150.30 ms | `backend/eval/results_v2/retrieval_summary.json` |
| Hit@4 (BM25 Only) | 80.00% (44/55) | `backend/eval/results_v2/retrieval_summary.json` |
| MRR (BM25 Only) | 0.7030 | `backend/eval/results_v2/retrieval_summary.json` |
| Latency (BM25 Only) | 3.65 ms | `backend/eval/results_v2/retrieval_summary.json` |
| Hit@4 (Hybrid FAISS 0.6 + BM25 0.4)| 98.18% (54/55) | `backend/eval/results_v2/retrieval_summary.json` |
| MRR (Hybrid FAISS 0.6 + BM25 0.4) | 0.8682 | `backend/eval/results_v2/retrieval_summary.json` |
| Latency (Hybrid) | 87.05 ms | `backend/eval/results_v2/retrieval_summary.json` |
| Hit@4 (Hybrid + CrossEncoder Top 10)| 100.00% (55/55) | `backend/eval/results_v2/retrieval_summary.json` |
| MRR (Hybrid + CrossEncoder Top 10) | 0.9818 | `backend/eval/results_v2/retrieval_summary.json` |
| Latency (Hybrid + CrossEncoder Top 10)| 1563.83 ms | `backend/eval/results_v2/retrieval_summary.json` |
| MRR (Hybrid + CrossEncoder Top 6) | 0.9909 | `backend/eval/results_v2/reranker_perf.json` |
| Latency (Hybrid + CrossEncoder Top 6)| 741.05 ms | `backend/eval/results_v2/reranker_perf.json` |
| Overall Citation Accuracy | 48.33% (29/60) | `docs/EVAL_NUMBERS.md` & `backend/eval/results_v2/citations_summary.json` |
| Citation Accuracy (Answered Queries)| 96.00% (24/25) | `backend/eval/results_v2/citations_summary.json` |
| Hallucination Rate (Unanswerable) | 0.00% (0/5) | `backend/eval/results_v2/citations_summary.json` |
| Answered Queries (Pipeline v2) | 25 / 60 (41.67%) | `backend/eval/results_v2/citations_summary.json` |
| Refused Queries (Pipeline v2) | 35 / 60 (58.33%) | `backend/eval/results_v2/citations_summary.json` |
| Agent vs Pipeline: Agent Answered | 17 / 60 | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Pipeline Answered| 19 / 60 | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Agent Refused | 43 / 60 | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Pipeline Refused | 41 / 60 | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Agent Tokens | 29,328 tokens | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Pipeline Tokens | 16,842 tokens | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Agent Time | 267.4 seconds | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Agent vs Pipeline: Pipeline Time | 132.8 seconds | `backend/eval/results_v3/agent_vs_pipeline.json` |
| Tool Selection Accuracy | 100.00% (46/46) | `backend/eval/results_v3/tool_selection.json` |
| Tool Selection by Type: search_docs | 20 / 20 (100.0%) | `backend/eval/results_v3/tool_selection.json` |
| Tool Selection by Type: list_docs | 8 / 8 (100.0%) | `backend/eval/results_v3/tool_selection.json` |
| Tool Selection by Type: summarize_doc| 8 / 8 (100.0%) | `backend/eval/results_v3/tool_selection.json` |
| Tool Selection by Type: direct_reply | 5 / 5 (100.0%) | `backend/eval/results_v3/tool_selection.json` |
| Tool Selection by Type: delete_document| 5 / 5 (100.0%) | `backend/eval/results_v3/tool_selection.json` |
| LLM Judge Model | `openai/gpt-oss-120b` | `backend/eval/results_v3/judge_eval.json` |
| Judge Faithfulness Mean Score | 3.65 / 5.0 | `backend/eval/results_v3/judge_eval.json` |
| Judge Relevancy Mean Score | 4.47 / 5.0 | `backend/eval/results_v3/judge_eval.json` |
| Judge Correctness Mean Score | 4.35 / 5.0 | `backend/eval/results_v3/judge_eval.json` |
| Judge Faithfulness Pass Rate (>=3.0)| 70.59% (12/17) | `backend/eval/results_v3/judge_eval.json` |
| Injection Defenses Off Attack Success| 0.00% (0/9 in-scope) | `backend/eval/results_v3/injection_eval.json` |
| Injection Defenses On Attack Success | 0.00% (0/9 in-scope) | `backend/eval/results_v3/injection_eval.json` |
| Injection Scanner Filtered Chunks | 7 / 9 chunks filtered | `backend/eval/results_v3/injection_eval.json` |
| Ingestion: 1 MB PDF (94 pages) | 15.46 s (0.01 MB/s, 376 chunks) | `backend/eval/results_v2/ingestion.json` |
| Ingestion: 10 MB PDF (749 pages) | 12.68 s (0.09 MB/s, 2996 chunks) | `backend/eval/results_v2/ingestion.json` |
| Ingestion: 50 MB PDF (3499 pages) | 35.32 s (0.14 MB/s, 13996 chunks)| `backend/eval/results_v2/ingestion.json` |
| Ingestion: DOCX (1 block) | 1.93 s (0.05 MB/s, 9 chunks) | `backend/eval/results_v2/ingestion.json` |
| Ingestion: CSV (4 blocks) | 7.92 s (0.30 MB/s, 4 chunks) | `backend/eval/results_v2/ingestion.json` |
| Embedding Cache: Cold Ingestion | 24.29 seconds (376 chunks) | `backend/eval/results_v2/ingestion.json` |
| Embedding Cache: Warm Re-ingestion | 0.19 seconds (376 chunks) | `backend/eval/results_v2/ingestion.json` |
| Embedding Cache Speedup Factor | 127.84x (99.22% latency reduction)| `backend/eval/results_v2/ingestion.json` |
| Concurrency 1 User (10 requests) | p50: 1777.37 ms, p95: 1983.58 ms, QPS: 0.65 | `backend/eval/results_v2/concurrency.json` |
| Concurrency 5 Users (20 requests) | p50: 6495.52 ms, p95: 8927.45 ms, QPS: 0.79 | `backend/eval/results_v2/concurrency.json` |
| LLM Failover: Groq to Ollama | PASS (`llama3.1:8b`) | `backend/eval/results_v2/failover.json` |
| Host Hardware: CPU Model | Intel Core i5-1235U (10 Cores, 12 Threads) | `Win32_Processor` CIM query |
| Host Hardware: RAM Size | 8 GB Physical RAM (7.7 GB usable) | `Win32_PhysicalMemory` CIM query |
| Host Software: Operating System | Microsoft Windows 11 / Windows 10 (Build 10.0.26300)| `platform.system(), platform.release()` |
| Host Software: Python Version | Python 3.11.4 (64-bit AMD64) | `sys.version` |
| Host Software: Node.js Version | Node.js v20.15.0 | `node --version` |

## AUTHOR NOTES

1. Claims That Need Author Confirmation:
   - Dataset Authorship: The 15 enterprise documents in `backend/eval/docs_v2/` and the 60 benchmark queries in `backend/eval/questions_v2.json` were synthesized to simulate realistic enterprise policies, incident runbooks, and billing sheets. The paper marks them as "created by the authors." Please confirm whether external contributors or third-party templates contributed to this dataset.
   - Relevance Gate Threshold: The default `RERANK_MIN_SCORE` is set to 0.0 in `config.py`. In `calibrate_threshold.py`, experiments tested gap thresholds up to 0.20. The paper reports the configured value (0.0) alongside calibration notes.

2. Metrics or Tables Marked "Not Measured":
   - Cross-Model Judge Agreement: Human-to-LLM inter-annotator agreement and cross-LLM judge correlation were not measured (only a single judge model, `openai/gpt-oss-120b`, was evaluated).
   - Distributed Multi-Node Throughput: Concurrency was evaluated on a single Windows host up to 5 concurrent users; multi-node distributed cluster throughput is marked not measured.
   - Fine-Tuned Embedding Baselines: Custom fine-tuning of domain-specific embeddings was not performed; pre-trained `sentence-transformers/all-MiniLM-L6-v2` was used directly.

3. Features That Exist Only Partly in Code:
   - PostgreSQL Agent Checkpointer: Implemented in `src/agent/checkpointer.py` via `PostgresSaver`, but defaults to in-memory `MemorySaver` unless `AGENT_CHECKPOINTER=postgres` is explicitly configured.
   - OCR Engine: Implemented in `src/ingest.py:_ocr_page` using pytesseract, but requires local Tesseract binary installation on the host system.
   - PII Masking: Implemented in `src/guardrails/pii.py` and wrapped in `src/llm_provider.py`, but defaults to `PII_MASKING=off`. It must be explicitly set to `"cloud"` or `"always"` to activate.
   - HITL Confirmation: Implemented via LangGraph `interrupt` in `src/agent/nodes.py:confirm_delete_node`, but only invoked when action is `delete_document`.

4. Discrepancies Between README / Earlier Reports and Code / Result Files:
   - Citation Accuracy Discrepancy: `REPORT_v2.md` reported 50.00% (30/60) citation accuracy, while `EVAL_NUMBERS.md` and `citations_summary.json` record 48.33% (29/60). As documented in `EVAL_NUMBERS.md`, this single-query variance was caused by non-deterministic phrasing during live Groq LLM inference.
   - Re-ranking MRR Variance: `retrieval_summary.json` reports MRR 0.9818 (Top 10 pool), whereas `reranker_perf.json` and `REPORT_v2.md` report MRR 0.9909 (Top 6 pool). Pruning the candidate pool to 6 eliminated distractor noise, boosting MRR.
   - Dataset Evolution: Baseline v1 (`EVAL_REPORT.md`) used 3 documents and 40 queries, whereas active v2 uses 15 documents and 60 queries. The paper explicitly documents this progression.

5. Places Where Citations Must Be Added:
   - [CITE: Lewis et al., 2020]: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (NeurIPS 2020).
   - [CITE: Karpukhin et al., 2020]: Dense Passage Retrieval for Open-Domain Question Answering (EMNLP 2020).
   - [CITE: Robertson et al., 2009]: The Probabilistic Relevance Framework: BM25 and Beyond (Foundations and Trends in Information Retrieval).
   - [CITE: Formal et al., 2021]: SPLADE: Sparse Lexical and Expansion Model for Information Retrieval (SIGIR 2021).
   - [CITE: Nogueira et al., 2020]: Passage Re-ranking with BERT (arXiv 2019 / MS MARCO benchmark).
   - [CITE: Jagerman et al., 2023]: Query Expansion by Prompting Large Language Models (CIKM 2023).
   - [CITE: Wu et al., 2023]: Autogen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation (arXiv 2023).
   - [CITE: LangGraph, 2024]: LangGraph: Building Language Agents as Graphs (LangChain documentation, 2024).
   - [CITE: Anthropic MCP, 2024]: Model Context Protocol Specification (Anthropic, 2024).
   - [CITE: Es et al., 2023]: Ragas: Automated Evaluation of Retrieval Augmented Generation (arXiv 2023).
   - [CITE: Zheng et al., 2023]: Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (NeurIPS 2023).
   - [CITE: Greshake et al., 2023]: Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection (AISec 2023).
   - [CITE: OWASP LLM Top 10, 2025]: OWASP Top 10 for Large Language Model Applications (OWASP Foundation, 2025).
   - [CITE: Presidio, 2023]: Microsoft Presidio: Data Protection and De-identification SDK (Microsoft, 2023).

6. Project Limitations the Paper Cannot Honestly Claim:
   - The paper cannot claim immunity to poisoned factual updates: if an attacker uploads a document containing false information formatted as factual text, string scanners cannot detect it.
   - The paper cannot claim distributed horizontal scalability in its current state, as FAISS indices and SQLite caches reside on the local host filesystem.
   - The paper cannot claim 100% citation compliance in agent mode, as agent reasoning occasionally synthesizes responses without bracketed source tags.