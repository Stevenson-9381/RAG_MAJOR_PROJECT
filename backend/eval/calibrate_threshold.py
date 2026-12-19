"""
backend/eval/calibrate_threshold.py — Calibrate Relevance Gate Rerank Threshold
─────────────────────────────────────────────────────────────────────────────
Runs retrieval and CrossEncoder re-ranking for all questions in questions_v2.json,
records the top-1 rerank score, and computes the optimal relevance threshold to
filter out unanswerable queries without degrading answerable retrieval recall.
"""

import os
import sys
import json
import statistics
from pathlib import Path
from typing import List, Dict, Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import numpy as np

from src.ingest import (
    load_document, enrich_metadata, chunk_documents,
    append_to_user_index, get_embedding_model,
)
from src.config import load_retrieval_config
from src.retriever import retrieve_and_rerank

EVAL_USER_ID = "eval_v2_runner"
DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"


def ensure_eval_index():
    """Ensure eval documents are ingested into the evaluation user's FAISS index."""
    index_faiss = BACKEND_DIR / "vectorstore" / EVAL_USER_ID / "faiss_index" / "index.faiss"
    if index_faiss.exists():
        print(f"[CALIBRATE] Using existing eval FAISS index at {index_faiss}")
        return

    print(f"[CALIBRATE] Building eval index for '{EVAL_USER_ID}' from {DOCS_DIR}...")
    doc_files = sorted(list(DOCS_DIR.iterdir()))
    all_chunks = []
    for doc_path in doc_files:
        raw_docs = load_document(str(doc_path))
        raw_docs = enrich_metadata(raw_docs, doc_path.name)
        chunks = chunk_documents(raw_docs)
        all_chunks.extend(chunks)

    embedding_model = get_embedding_model()
    append_to_user_index(
        user_id=EVAL_USER_ID,
        chunks=all_chunks,
        embedding_model=embedding_model,
    )
    print(f"[CALIBRATE] Successfully indexed {len(all_chunks)} chunks.")


def main():
    current_cfg = load_retrieval_config()
    current_threshold = float(current_cfg["rerank_min_score"])
    print(f"[CALIBRATE] Current configured rerank_min_score (config/retrieval.yaml): {current_threshold}")
    ensure_eval_index()

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    print(f"[CALIBRATE] Evaluating {len(questions)} questions from {QUESTIONS_FILE.name}...")

    answerable_scores = []
    unanswerable_scores = []

    for i, q in enumerate(questions, 1):
        query = q["question"]
        q_type = q.get("type", "unknown")
        is_unanswerable = (q_type == "unanswerable")

        docs = retrieve_and_rerank(query, user_id=EVAL_USER_ID)
        if docs and "relevance_score" in docs[0].metadata:
            top1 = float(docs[0].metadata["relevance_score"])
        else:
            top1 = -10.0

        if is_unanswerable:
            unanswerable_scores.append(top1)
            label = "UNANSWERABLE"
        else:
            answerable_scores.append(top1)
            label = "ANSWERABLE"

        print(f"[{i:02d}/{len(questions):02d}] ({label:<12}) Top-1: {top1:+.4f} | '{query[:50]}...'")

    # Compute statistics
    ans_min = min(answerable_scores)
    ans_med = statistics.median(answerable_scores)
    ans_max = max(answerable_scores)

    unans_min = min(unanswerable_scores)
    unans_med = statistics.median(unanswerable_scores)
    unans_max = max(unanswerable_scores)

    # 95th percentile threshold for keeping >= 95% of answerable questions
    # (i.e. at most 5% rejected, so threshold <= 5th percentile of answerable)
    p5_answerable = float(np.percentile(answerable_scores, 5))

    print("\n" + "=" * 60)
    print("CALIBRATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"Answerable Questions ({len(answerable_scores)} total):")
    print(f"  Min:    {ans_min:+.4f}")
    print(f"  Median: {ans_med:+.4f}")
    print(f"  Max:    {ans_max:+.4f}")
    print(f"  5th percentile (95% kept): {p5_answerable:+.4f}")

    print(f"\nUnanswerable Questions ({len(unanswerable_scores)} total):")
    print(f"  Min:    {unans_min:+.4f}")
    print(f"  Median: {unans_med:+.4f}")
    print(f"  Max:    {unans_max:+.4f}")

    # Threshold selection:
    # Must reject ALL unanswerable (threshold > unans_max)
    # Must keep >= 95% of answerable (threshold <= p5_answerable)
    if p5_answerable > unans_max:
        # Choose midpoint rounded to 2 decimal places
        suggested = round((unans_max + p5_answerable) / 2.0, 2)
    else:
        # If overlap, suggest just above unans_max
        suggested = round(unans_max + 0.05, 2)

    kept_ans = sum(1 for s in answerable_scores if s >= suggested)
    rej_unans = sum(1 for s in unanswerable_scores if s < suggested)

    print("\n" + "-" * 60)
    print(f"SUGGESTED RERANK_MIN_SCORE: {suggested}")
    print(f"  Rejects {rej_unans}/{len(unanswerable_scores)} unanswerable ({rej_unans/len(unanswerable_scores)*100:.1f}%)")
    print(f"  Keeps {kept_ans}/{len(answerable_scores)} answerable ({kept_ans/len(answerable_scores)*100:.1f}%)")
    print("=" * 60)

    # Output json results
    results_path = BACKEND_DIR / "eval" / "calibration_summary.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "answerable": {
                "count": len(answerable_scores),
                "min": ans_min,
                "median": ans_med,
                "max": ans_max,
                "p5": p5_answerable,
            },
            "unanswerable": {
                "count": len(unanswerable_scores),
                "min": unans_min,
                "median": unans_med,
                "max": unans_max,
            },
            "suggested_threshold": suggested,
        }, f, indent=2)


if __name__ == "__main__":
    main()
