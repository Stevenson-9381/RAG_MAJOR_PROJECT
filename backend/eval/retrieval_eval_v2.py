"""
eval/retrieval_eval_v2.py — Harder Retrieval Benchmark (Phase 3 & pgvector)
──────────────────────────────────────────────────────────────────────────
Evaluates 4 retrieval setups across 15 real documents in eval/docs_v2
using the 60-question hard benchmark (eval/questions_v2.json):
  A) Dense Vector Search Only (FAISS or pgvector)
  B) Sparse Keyword Search Only (BM25 or Postgres FTS)
  C) Hybrid (0.6 dense + 0.4 sparse)
  D) Hybrid + CrossEncoder Re-ranking

Supports --backend faiss|pgvector.
Saves results to:
  - eval/results_v2/retrieval_summary.json (for faiss)
  - results_v3/retrieval_pg.json and eval/results_v3/retrieval_pg.json (for pgvector)
"""

from __future__ import annotations
import os
import sys
import json
import time
import shutil
import random
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except Exception:
    pass

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.schema import Document

from src.db.migrate import run_migrations
from src.ingest import load_document, enrich_metadata, chunk_documents, append_to_user_index, get_embedding_model
from src.retriever import rerank

run_migrations()

EVAL_USER_ID = "eval_v2_runner"
DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
RESULTS_DIR_V2 = BACKEND_DIR / "eval" / "results_v2"
RESULTS_DIR_V3 = BACKEND_DIR / "eval" / "results_v3"
ROOT_RESULTS_V3 = BACKEND_DIR.parent / "results_v3"


def prepare_eval_index_v2(backend: str = "faiss") -> Tuple[Any, List[Document]]:
    """Ingest all documents in eval/docs_v2 into dedicated test index."""
    RESULTS_DIR_V2.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR_V3.mkdir(parents=True, exist_ok=True)
    ROOT_RESULTS_V3.mkdir(parents=True, exist_ok=True)

    os.environ["VECTOR_BACKEND"] = backend

    doc_files = sorted(list(DOCS_DIR.iterdir()))
    if not doc_files:
        raise FileNotFoundError(f"No documents found in {DOCS_DIR}")

    all_chunks: List[Document] = []
    print(f"\n[PHASE 3] Ingesting {len(doc_files)} evaluation documents from {DOCS_DIR.name} (backend={backend})...")
    embedding_model = get_embedding_model()

    for doc_path in doc_files:
        raw_docs = load_document(str(doc_path))
        raw_docs = enrich_metadata(raw_docs, doc_path.name)
        chunks = chunk_documents(raw_docs)
        all_chunks.extend(chunks)

    if backend == "pgvector":
        from src.vectorstores import get_vector_store
        store = get_vector_store("pgvector")
        store.wipe_user(EVAL_USER_ID)
        append_to_user_index(
            user_id=EVAL_USER_ID,
            chunks=all_chunks,
            embedding_model=embedding_model,
        )
        print(f"[PHASE 3] Total indexed chunks in pgvector store: {len(all_chunks)}")
        return store, all_chunks
    else:
        index_path = BACKEND_DIR / "vectorstore" / EVAL_USER_ID
        if index_path.exists():
            shutil.rmtree(index_path)

        append_to_user_index(
            user_id=EVAL_USER_ID,
            chunks=all_chunks,
            embedding_model=embedding_model,
        )
        vectorstore = FAISS.load_local(
            str(index_path / "faiss_index"),
            embedding_model,
            allow_dangerous_deserialization=True,
        )
        indexed_docs = list(vectorstore.docstore._dict.values())
        print(f"[PHASE 3] Total indexed chunks in test FAISS store: {len(indexed_docs)}")
        return vectorstore, indexed_docs


def is_chunk_relevant(doc: Document, q_item: Dict[str, Any]) -> bool:
    """
    Determines if retrieved chunk matches expected ground truth.
    Handles single or multi-source targets and entity keyword overlap.
    """
    if q_item["type"] == "unanswerable":
        return False

    chunk_text = doc.page_content.lower()
    source_file = doc.metadata.get("source", "").lower()
    expected_sources = [s.strip().lower() for s in q_item["source_file"].split(";") if s.strip()]

    # Source file match check
    source_matched = any(exp in source_file for exp in expected_sources)
    if not source_matched:
        return False

    # Key entity matching from expected answer
    expected_answer = q_item["expected_answer"].lower()
    stopwords = {"the", "a", "an", "is", "are", "and", "or", "to", "in", "of", "for", "with", "at", "by", "on", "from", "that", "this", "which", "per", "via", "then", "under"}
    tokens = [tok.strip(".,;:()$%-[]") for tok in expected_answer.split() if tok.strip(".,;:()$%-[]") not in stopwords and len(tok.strip(".,;:()$%-[]")) > 2]

    if not tokens:
        return True

    matches = sum(1 for tok in tokens if tok in chunk_text)
    match_ratio = matches / len(tokens)
    return match_ratio >= 0.25


def evaluate_query(retrieved_docs: List[Document], q_item: Dict[str, Any], top_k: int = 4) -> Tuple[int, float, int]:
    if q_item["type"] == "unanswerable":
        return (0, 0.0, -1)

    top_docs = retrieved_docs[:top_k]
    for rank, doc in enumerate(top_docs, start=1):
        if is_chunk_relevant(doc, q_item):
            return (1, 1.0 / rank, rank)

    return (0, 0.0, -1)


def run_phase3_evaluation(backend: str = "faiss"):
    store_or_vs, indexed_docs = prepare_eval_index_v2(backend=backend)

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    answerable_qs = [q for q in questions if q["type"] != "unanswerable"]
    total_answerable = len(answerable_qs)
    print(f"\n[PHASE 3] Running retrieval benchmark ({backend}) on {len(questions)} total questions ({total_answerable} answerable, {len(questions)-total_answerable} unanswerable)...")

    if backend == "pgvector":
        from src.retrieval.hybrid_pg import retrieve_candidates_pg
        model = get_embedding_model()

        def _embed_query(text: str) -> List[float]:
            if hasattr(model, "client") and hasattr(model.client, "encode"):
                return model.client.encode([text], normalize_embeddings=True)[0].tolist()
            return model.embed_query(text)

        setups = {
            "A: pgvector Dense Only": {
                "fetch": lambda q: [
                    Document(page_content=h.content, metadata={**h.metadata, "source": h.filename, "page": h.page, "chunk_index": h.chunk_index})
                    for h in store_or_vs.search_dense(EVAL_USER_ID, _embed_query(q), k=4)
                ]
            },
            "B: Postgres Sparse Only": {
                "fetch": lambda q: [
                    Document(page_content=h.content, metadata={**h.metadata, "source": h.filename, "page": h.page, "chunk_index": h.chunk_index})
                    for h in store_or_vs.search_sparse(EVAL_USER_ID, q, k=4)
                ]
            },
            "C: Hybrid (Dense 0.6 + Sparse 0.4)": {
                "fetch": lambda q: retrieve_candidates_pg(q, EVAL_USER_ID, k=4)
            },
            "D: Hybrid + CrossEncoder": {
                "fetch": lambda q: [
                    doc for doc, _score in rerank(q, retrieve_candidates_pg(q, EVAL_USER_ID, k=10))
                ]
            },
        }
    else:
        # FAISS setup
        faiss_retriever_4 = store_or_vs.as_retriever(search_kwargs={"k": 4})
        faiss_retriever_10 = store_or_vs.as_retriever(search_kwargs={"k": 10})

        bm25_retriever_4 = BM25Retriever.from_documents(indexed_docs)
        bm25_retriever_4.k = 4

        bm25_retriever_10 = BM25Retriever.from_documents(indexed_docs)
        bm25_retriever_10.k = 10

        hybrid_retriever_4 = EnsembleRetriever(
            retrievers=[bm25_retriever_4, faiss_retriever_4],
            weights=[0.4, 0.6],
        )
        hybrid_retriever_10 = EnsembleRetriever(
            retrievers=[bm25_retriever_10, faiss_retriever_10],
            weights=[0.4, 0.6],
        )

        setups = {
            "A: FAISS Only": {"fetch": lambda q: faiss_retriever_4.invoke(q)},
            "B: BM25 Only": {"fetch": lambda q: bm25_retriever_4.invoke(q)},
            "C: Hybrid (FAISS 0.6 + BM25 0.4)": {"fetch": lambda q: hybrid_retriever_4.invoke(q)},
            "D: Hybrid + CrossEncoder": {"fetch": lambda q: [doc for doc, _ in rerank(q, hybrid_retriever_10.invoke(q))]},
        }

    per_query_records = []
    summary_results = {}
    question_types = ["paraphrased", "keyword_heavy", "multi_chunk", "near_miss"]

    for setup_name, setup_cfg in setups.items():
        print(f"\nEvaluating: {setup_name}...")
        type_hits = {t: 0 for t in question_types}
        type_rr = {t: 0.0 for t in question_types}
        type_counts = {t: 0 for t in question_types}
        type_latencies = {t: [] for t in question_types}

        all_latencies = []
        overall_hits = 0
        overall_rr = 0.0

        for q in questions:
            q_id = q["id"]
            q_type = q["type"]
            q_text = q["question"]

            t0 = time.perf_counter()
            docs = setup_cfg["fetch"](q_text)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            all_latencies.append(elapsed_ms)

            hit, mrr, rank = evaluate_query(docs, q, top_k=4)

            if q_type != "unanswerable":
                overall_hits += hit
                overall_rr += mrr
                type_hits[q_type] += hit
                type_rr[q_type] += mrr
                type_counts[q_type] += 1
                type_latencies[q_type].append(elapsed_ms)

            per_query_records.append({
                "setup": setup_name,
                "question_id": q_id,
                "type": q_type,
                "question": q_text,
                "hit_at_4": hit if q_type != "unanswerable" else 0,
                "mrr": round(mrr, 4) if q_type != "unanswerable" else 0.0,
                "first_hit_rank": rank if rank != -1 else "Miss",
                "latency_ms": round(elapsed_ms, 2),
                "top1_source": docs[0].metadata.get("source", "None") if docs else "None",
            })

        overall_hit_rate = overall_hits / total_answerable
        overall_mrr = overall_rr / total_answerable
        overall_lat = sum(all_latencies) / len(all_latencies)
        p50_lat = float(np.percentile(all_latencies, 50))
        p95_lat = float(np.percentile(all_latencies, 95))

        type_breakdown = {}
        for t in question_types:
            c = type_counts[t]
            type_breakdown[t] = {
                "count": c,
                "hit_at_4": round((type_hits[t] / c) * 100, 2) if c > 0 else 0.0,
                "mrr": round(type_rr[t] / c, 4) if c > 0 else 0.0,
                "latency_ms": round(sum(type_latencies[t]) / c, 2) if c > 0 else 0.0,
            }

        summary_results[setup_name] = {
            "overall_hit_at_4_pct": round(overall_hit_rate * 100, 2),
            "overall_mrr": round(overall_mrr, 4),
            "overall_latency_ms": round(overall_lat, 2),
            "p50_latency_ms": round(p50_lat, 2),
            "p95_latency_ms": round(p95_lat, 2),
            "by_type": type_breakdown,
        }

    # Save outputs
    if backend == "pgvector":
        out_json_v3 = RESULTS_DIR_V3 / "retrieval_pg.json"
        out_json_root = ROOT_RESULTS_V3 / "retrieval_pg.json"
        with open(out_json_v3, "w", encoding="utf-8") as f:
            json.dump(summary_results, f, indent=2)
        with open(out_json_root, "w", encoding="utf-8") as f:
            json.dump(summary_results, f, indent=2)
        print(f"\n[PHASE 3] Saved pgvector summary metrics to {out_json_v3.resolve()} and {out_json_root.resolve()}")
    else:
        out_csv = RESULTS_DIR_V2 / "retrieval.csv"
        out_json = RESULTS_DIR_V2 / "retrieval_summary.json"
        df = pd.DataFrame(per_query_records)
        df.to_csv(out_csv, index=False)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary_results, f, indent=2)
        print(f"\n[PHASE 3] Saved FAISS summary metrics to {out_json.resolve()}")

    # Print summary tables
    print("\n" + "="*95)
    print(f"{'SETUP':<32} | {'HIT@4 (%)':<10} | {'MRR':<8} | {'AVG (ms)':<10} | {'P50 (ms)':<10} | {'P95 (ms)':<10}")
    print("="*95)
    for setup, data in summary_results.items():
        print(f"{setup:<32} | {data['overall_hit_at_4_pct']:<10.2f} | {data['overall_mrr']:<8.4f} | {data['overall_latency_ms']:<10.2f} | {data['p50_latency_ms']:<10.2f} | {data['p95_latency_ms']:<10.2f}")
    print("="*95)

    # Gate check for pgvector hybrid + rerank
    if backend == "pgvector":
        d_key = "D: Hybrid + CrossEncoder"
        d_res = summary_results.get(d_key, {})
        h4 = d_res.get("overall_hit_at_4_pct", 0.0)
        mrr = d_res.get("overall_mrr", 0.0)
        print(f"\n[GATE CHECK] pgvector Hybrid + Re-ranking: Hit@4 = {h4:.2f}%, MRR = {mrr:.4f}")
        if h4 < 98.0 or mrr < 0.95:
            print(f"❌ GATE FAILED: Required Hit@4 >= 98.0% and MRR >= 0.95, got Hit@4={h4:.2f}%, MRR={mrr:.4f}")
            raise RuntimeError(f"Gate check failed for pgvector hybrid + rerank: Hit@4={h4:.2f}%, MRR={mrr:.4f}")
        print("✅ GATE PASSED: Hit@4 >= 0.98 and MRR >= 0.95 achieved.")

    return summary_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval accuracy across benchmark setups.")
    parser.add_argument("--backend", type=str, default="faiss", choices=["faiss", "pgvector"], help="Vector backend")
    args = parser.parse_args()
    run_phase3_evaluation(backend=args.backend)
