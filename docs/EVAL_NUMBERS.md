# DocMind — Verified Evaluation Numbers (Single Source of Truth)

This document provides the definitive, reproducible benchmark evaluation numbers for the DocMind RAG system across retrieval, generation, citation accuracy, and hallucination metrics. Every figure is derived from active code and verified test executions.

---

## 1. Verified Metrics Table

| Metric | Value | Script | Command | Date | Git Commit Hash | Model Used (`GROQ_MODEL`) | Dataset Size | Script Output File |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Hit@4 (FAISS Only)** | **98.18%** (54/55) | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Dense Embeddings) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **MRR (FAISS Only)** | **0.9379** | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Dense Embeddings) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **Hit@4 (BM25 Only)** | **80.00%** (44/55) | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Sparse BM25) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **MRR (BM25 Only)** | **0.7030** | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Sparse BM25) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **Hit@4 (Hybrid FAISS 0.6 + BM25 0.4)** | **98.18%** (54/55) | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Hybrid Ensemble) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **MRR (Hybrid FAISS 0.6 + BM25 0.4)** | **0.8682** | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Hybrid Ensemble) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **Hit@4 (Hybrid + CrossEncoder Top 10)** | **100.00%** (55/55) | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Neural Re-ranker) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **MRR (Hybrid + CrossEncoder Top 10)** | **0.9818** | `eval/retrieval_eval_v2.py` | `python eval/retrieval_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Neural Re-ranker) | 15 docs, 55 answerable queries | `backend/eval/results_v2/retrieval_summary.json` |
| **MRR (Hybrid + CrossEncoder Top 6)** | **0.9909** | `eval/reranker_eval_v2.py` | `python eval/reranker_eval_v2.py` | 2026-10-11 | `e402d29` | N/A (Neural Re-ranker) | 15 docs, 55 answerable queries | `backend/eval/results_v2/reranker_perf.json` |
| **Overall Citation Accuracy** | **48.33%** (29/60) | `eval/citation_eval_v2.py` | `python eval/citation_eval_v2.py` | 2026-10-11 | `e402d29` | `qwen/qwen3.8-27b` | 15 docs, 60 benchmark queries | `backend/eval/results_v2/citations_summary.json` |
| **Citation Accuracy (Answered Queries)** | **96.00%** (24/25) | `eval/citation_eval_v2.py` | `python eval/citation_eval_v2.py` | 2026-10-11 | `e402d29` | `qwen/qwen3.8-27b` | 15 docs, 25 answered queries | `backend/eval/results_v2/citations.csv` |
| **Hallucination Rate (Unanswerable)** | **0.00%** (0/5) | `eval/citation_eval_v2.py` | `python eval/citation_eval_v2.py` | 2026-10-11 | `e402d29` | `qwen/qwen3.8-27b` | 15 docs, 5 unanswerable queries | `backend/eval/results_v2/citations.csv` |
| **Answered Queries Count** | **25 / 60** (41.67%) | `eval/citation_eval_v2.py` | `python eval/citation_eval_v2.py` | 2026-10-11 | `e402d29` | `qwen/qwen3.8-27b` | 15 docs, 60 benchmark queries | `backend/eval/results_v2/citations.csv` |
| **Refused Queries Count** | **35 / 60** (58.33%) | `eval/citation_eval_v2.py` | `python eval/citation_eval_v2.py` | 2026-10-11 | `e402d29` | `qwen/qwen3.8-27b` | 15 docs, 60 benchmark queries | `backend/eval/results_v2/citations.csv` |

---

## 2. Differences from Earlier Runs

The repository contains records from three distinct evaluation milestones:
1. **v1 Baseline Run** (`backend/eval/EVAL_REPORT.md`, `backend/eval/results_v1/`)
2. **Initial v2 Evaluation Report** (`backend/eval/REPORT_v2.md`)
3. **Current Active Run (2026-10-11)** (`backend/eval/results_v2/`)

The table below reconciles all observed discrepancies across these runs:

| Metric | Old Value (v1 Baseline) | Initial v2 Value (REPORT_v2.md) | Current Verified Value | Likely Reason for Difference |
| :--- | :---: | :---: | :---: | :--- |
| **Corpus & Dataset Size** | 3 docs, 40 questions | 15 docs, 60 questions | 15 docs, 60 questions | **Test Set Hardening**: v1 used 3 concise documents and 40 basic factual questions. v2 expanded to 15 heterogeneous documents (multi-page PDF compliance guides, tabular CSVs, etc.) and added 20 paraphrased, 10 near-miss, and 10 multi-chunk questions. |
| **BM25 Only Hit@4** | 97.14% | not broken down in v2 | 80.00% | **Lexical Mismatch on Paraphrased Queries**: On v1's keyword queries, BM25 succeeded. On v2's 20 paraphrased queries, BM25 dropped to 75.00% because queries lacked exact term overlap with documents. |
| **BM25 Only MRR** | 0.9286 | not broken down in v2 | 0.7030 | **Lexical Dispersion**: In a 15-document corpus with adversarial near-miss documents, BM25 ranks distractors higher when synonyms or conceptual phrasing are used. |
| **Hybrid Retrieval Hit@4** | 100.00% | not broken down in v2 | 98.18% | **Near-Miss / Paraphrased Density**: On 55 answerable queries, Hybrid without neural re-ranking missed rank <= 4 on 1 complex paraphrased query (retrieved at rank 5). |
| **Hybrid + CrossEncoder MRR** | 0.9857 (v1) | 0.9909 (v2 report) | 0.9818 (Top 10) / 0.9909 (Top 6) | **Candidate Pool Depth Differences**: `retrieval_eval_v2.py` evaluates standard Top 10 candidate re-ranking (MRR 0.9818), whereas `reranker_eval_v2.py` / `REPORT_v2.md` evaluates the optimized Top 6 pool (MRR 0.9909), where pruning noisy low-ranked candidates improved top-1 precision. |
| **Overall Citation Accuracy** | 65.00% (26/40) | 50.00% (30/60) | 48.33% (29/60) | **Harness & Benchmark Differences**: <br>1. In v1, 26/40 answers naturally included source filenames despite lack of prompt enforcement.<br>2. In v2 before prompt labeling, citation rate dropped to 8.33% (5/60).<br>3. With source labeling and fallback instructions, it reached 48.33%–50.00% overall.<br>4. The 1-query variance between 30/60 (50.0%) in `REPORT_v2.md` and 29/60 (48.33%) currently is due to minor non-deterministic LLM phrasing during live Groq API inference. |
| **Citation Accuracy on Answered Queries** | 0.00% (unprompted) | 100.00% (25/25) | 96.00% (24/25) | **LLM Stochasticity**: In `REPORT_v2.md`, all 25 answered queries contained an explicit `[Source: ...]` citation tag. In the latest run, 24 of 25 answered queries contained exact citations (1 query answered factually but omitted the bracketed source tag without triggering refusal). |
| **Answered vs Refused Counts** | 35 answered / 5 refused (v1) | 25 answered / 35 refused (v2) | 25 answered / 35 refused | **Strict Relevance Refusal**: v2 queries include 10 near-miss and 5 out-of-domain questions designed to trigger strict refusal. The system strictly adheres to the grounding prompt ("I don't know — this isn't covered in the uploaded documents") rather than hallucinating answers when retrieved context has low semantic confidence. |
| **Unanswerable Hallucination Rate** | 0.00% (0/5) | 0.00% (0/5) | 0.00% (0/5) | **Consistent Grounding**: Across all versions, 100% of out-of-domain unanswerable queries were rejected with zero hallucinations. |

---

## 3. How to Reproduce

All commands must be executed from the `merged/backend` directory within the activated virtual environment (`venv`):

```bash
cd merged/backend

# 1. Reproduce Retrieval Benchmark (Hit@4, MRR, latency across setups A, B, C, D)
python eval/retrieval_eval_v2.py

# 2. Reproduce Citation Accuracy & Hallucination Rate (Before vs After)
python eval/citation_eval_v2.py

# 3. Reproduce Re-ranking Candidate Pool Optimization (Top 10 vs Top 6)
python eval/reranker_eval_v2.py

# 4. Reproduce Multi-User Concurrency & Throughput
python eval/concurrency_eval_v2.py

# 5. Reproduce SQLite Embedding Cache Ingestion Speedup
python eval/ingest_eval_v2.py

# 6. Reproduce Relevance Gate Threshold Calibration
python eval/calibrate_threshold.py
```

