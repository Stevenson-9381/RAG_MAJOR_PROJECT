"""
eval/chunking_eval.py — Parent-Child vs. Recursive Chunking Experiment Harness
──────────────────────────────────────────────────────────────────────────────
Evaluates both chunking strategies on eval/docs_v2 across 60 benchmark questions:
  - 55 Answerable (paraphrased, keyword_heavy, multi_chunk, near_miss)
  - 5 Unanswerable

Reports for each strategy:
  - Hit@4, MRR
  - Breakdown per question category
  - Citation accuracy on answered
  - Judge faithfulness pass rate (score >= 4)
  - Hallucination count on the 5 unanswerable
  - Average context characters sent to LLM
  - Retrieval latency p50 (median ms)
  - Evaluates decision rule to determine default strategy.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

# Windows DLL loader safeguard
if sys.platform == "win32":
    try:
        _torch_lib = Path(sys.executable).parent.parent / "Lib" / "site-packages" / "torch" / "lib"
        if _torch_lib.exists():
            os.add_dll_directory(str(_torch_lib))
    except Exception:
        pass

import numpy as np
from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from src.config import (
    CHILD_CHUNK_SIZE,
    CHILD_OVERLAP,
    FINAL_CONTEXT_K,
    MAX_CONTEXT_CHARS,
    PARENT_CHUNK_SIZE,
    PARENT_OVERLAP,
    RERANK_MIN_SCORE,
)
from src.guardrails.injection import build_context_block
from src.ingest import (
    append_to_user_index,
    chunk_documents,
    enrich_metadata,
    get_embedding_model,
    load_document,
)
from src.llm import get_prompt_template
from src.llm_provider import GroqProvider
from src.retriever import format_sources, get_hybrid_retriever, map_children_to_parents, rerank
from src.schemas.answer import build_answer_payload
from eval.judge_eval import evaluate_with_judge, select_judge_model

DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
RESULTS_DIR = BACKEND_DIR / "eval" / "results_v3"
OUTPUT_JSON = RESULTS_DIR / "chunking_eval.json"
OUTPUT_CSV = RESULTS_DIR / "chunking_eval.csv"

EVAL_USER_REC = "eval_user_recursive_p3"
EVAL_USER_PC = "eval_user_parent_child_p3"


def prepare_eval_indexes() -> Dict[str, Any]:
    """Ingest eval/docs_v2 for both recursive and parent_child users."""
    print("\n" + "=" * 70)
    print("INGESTING EVAL/DOCS_V2 INTO BENCHMARK USERS")
    print("=" * 70)

    embedding_model = get_embedding_model()
    doc_paths = sorted(list(DOCS_DIR.iterdir()))
    if not doc_paths:
        raise FileNotFoundError(f"No documents found in {DOCS_DIR}")

    # Wipe existing vectorstores
    for uid in (EVAL_USER_REC, EVAL_USER_PC):
        p = BACKEND_DIR / "vectorstore" / uid
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    # 1. Ingest Recursive
    print(f"\n[Ingest] Chunking & indexing {len(doc_paths)} docs with strategy='recursive'...")
    rec_chunks: List[Document] = []
    for dp in doc_paths:
        docs = load_document(str(dp))
        docs = enrich_metadata(docs, dp.name)
        chunks = chunk_documents(docs, strategy="recursive")
        rec_chunks.extend(chunks)

    append_to_user_index(EVAL_USER_REC, rec_chunks, embedding_model)
    print(f"  Indexed {len(rec_chunks)} recursive chunks for {EVAL_USER_REC}")

    # 2. Ingest Parent-Child
    print(f"\n[Ingest] Chunking & indexing {len(doc_paths)} docs with strategy='parent_child'...")
    pc_chunks: List[Document] = []
    parent_storage: Dict[int, Dict[str, Any]] = {}
    current_parent_id = 1

    for dp in doc_paths:
        docs = load_document(str(dp))
        docs = enrich_metadata(docs, dp.name)
        chunks = chunk_documents(docs, strategy="parent_child")

        # Map parent records into storage
        file_parents: Dict[int, int] = {}
        for c in chunks:
            p_idx = c.metadata.get("parent_index")
            p_content = c.metadata.get("parent_content")
            if p_idx is not None and p_content:
                if p_idx not in file_parents:
                    file_parents[p_idx] = current_parent_id
                    parent_storage[current_parent_id] = {
                        "id": current_parent_id,
                        "filename": dp.name,
                        "page": int(c.metadata.get("page", 0)),
                        "parent_index": p_idx,
                        "content": p_content,
                    }
                    current_parent_id += 1
                c.metadata["parent_id"] = file_parents[p_idx]
        pc_chunks.extend(chunks)

    append_to_user_index(EVAL_USER_PC, pc_chunks, embedding_model)
    print(f"  Indexed {len(pc_chunks)} child chunks ({len(parent_storage)} parents) for {EVAL_USER_PC}")

    return {
        "recursive_chunks_count": len(rec_chunks),
        "parent_child_chunks_count": len(pc_chunks),
        "parent_storage": parent_storage,
    }


def is_hit(retrieved_sources: List[Dict[str, Any]], q_item: Dict[str, Any]) -> Tuple[bool, float, int]:
    """
    Evaluates Hit@4 and Reciprocal Rank:
    The expected source file and page appear in the top 4 sources,
    or key tokens from the expected answer appear in the source text.
    Fairly applied to both recursive and parent_child.
    """
    if q_item["type"] == "unanswerable":
        return False, 0.0, -1

    expected_files = [f.strip().lower() for f in q_item["source_file"].split(";") if f.strip()]
    expected_ans = q_item["expected_answer"].lower()
    stopwords = {"the", "a", "an", "is", "are", "and", "or", "to", "in", "of", "for", "with", "at", "by", "on", "from", "that", "this", "which", "per", "via", "then", "under"}
    tokens = [t.strip(".,;:()$%-[]") for t in expected_ans.split() if t.strip(".,;:()$%-[]") not in stopwords and len(t.strip(".,;:()$%-[]")) > 2]

    # Extract expected page number if present (e.g. 'Page 1')
    expected_page = None
    page_m = re.search(r"Page\s+(\d+)", q_item.get("source_page_or_section", ""), re.IGNORECASE)
    if page_m:
        expected_page = int(page_m.group(1))

    for rank, src in enumerate(retrieved_sources[:FINAL_CONTEXT_K], start=1):
        src_file = str(src.get("file", "")).lower()
        file_match = any(ef in src_file for ef in expected_files)
        if not file_match:
            continue

        # Page match check
        src_page = src.get("page")
        if expected_page is not None and src_page is not None:
            if src_page == expected_page:
                return True, 1.0 / rank, rank

        # Content match check
        preview = str(src.get("preview", "")).lower()
        if tokens:
            matches = sum(1 for t in tokens if t in preview)
            if matches / len(tokens) >= 0.20:
                return True, 1.0 / rank, rank
        else:
            return True, 1.0 / rank, rank

    return False, 0.0, -1


def run_strategy_benchmark(
    strategy: str,
    user_id: str,
    questions: List[Dict[str, Any]],
    parent_storage: Dict[int, Dict[str, Any]],
    llm_provider: GroqProvider,
    judge_provider: GroqProvider,
) -> Dict[str, Any]:
    print(f"\n" + "-" * 60)
    print(f"BENCHMARKING STRATEGY: {strategy.upper()} ({user_id})")
    print("-" * 60)

    retriever = get_hybrid_retriever(user_id)
    prompt_template = get_prompt_template()

    results = []
    latencies = []
    context_char_counts = []

    for idx, q_item in enumerate(questions, start=1):
        q_text = q_item["question"]
        q_type = q_item["type"]
        is_unanswerable = (q_type == "unanswerable")

        # 1. Retrieval & Reranking
        t0 = time.time()
        raw_candidates = retriever.invoke(q_text)
        ranked_pairs = rerank(q_text, raw_candidates)
        retrieval_ms = round((time.time() - t0) * 1000, 1)
        latencies.append(retrieval_ms)

        # 2. Context assembly
        if strategy == "parent_child":
            # Map top children to parents
            # Inject parent_storage into mapping
            final_docs = []
            seen_p = set()
            total_chars = 0
            for child_doc, score in ranked_pairs:
                pid = child_doc.metadata.get("parent_id")
                if pid is not None and pid in parent_storage:
                    if pid in seen_p:
                        continue
                    seen_p.add(pid)
                    p_info = parent_storage[pid]
                    p_text = p_info["content"]
                    if total_chars + len(p_text) <= MAX_CONTEXT_CHARS:
                        text_to_add = p_text
                        total_chars += len(p_text)
                    elif total_chars < MAX_CONTEXT_CHARS:
                        rem = MAX_CONTEXT_CHARS - total_chars
                        text_to_add = p_text[:rem]
                        total_chars += len(text_to_add)
                    else:
                        break
                    final_docs.append(
                        Document(
                            page_content=text_to_add,
                            metadata={
                                "source": p_info["filename"],
                                "page": p_info["page"],
                                "relevance_score": round(score, 4),
                                "preview": child_doc.page_content,
                                "parent_id": pid,
                            },
                        )
                    )
                else:
                    # Tabular chunk
                    tab_key = (child_doc.metadata.get("source"), child_doc.metadata.get("page"), child_doc.page_content[:40])
                    if tab_key in seen_p:
                        continue
                    seen_p.add(tab_key)
                    if total_chars + len(child_doc.page_content) <= MAX_CONTEXT_CHARS:
                        text_to_add = child_doc.page_content
                        total_chars += len(text_to_add)
                    elif total_chars < MAX_CONTEXT_CHARS:
                        rem = MAX_CONTEXT_CHARS - total_chars
                        text_to_add = child_doc.page_content[:rem]
                        total_chars += len(text_to_add)
                    else:
                        break
                    final_docs.append(
                        Document(
                            page_content=text_to_add,
                            metadata={
                                "source": child_doc.metadata.get("source", "unknown"),
                                "page": child_doc.metadata.get("page", 0),
                                "relevance_score": round(score, 4),
                                "preview": child_doc.page_content,
                                "parent_id": None,
                            },
                        )
                    )
        else:
            final_docs = [doc for doc, _ in ranked_pairs[:FINAL_CONTEXT_K]]

        sources = format_sources(final_docs)
        top_score = ranked_pairs[0][1] if ranked_pairs else -99.0
        gate_blocked = (top_score < RERANK_MIN_SCORE)

        # 3. Hit & MRR check
        hit, rr, rank = is_hit(sources, q_item)

        # 4. Context string & LLM Generation
        context_str = build_context_block(final_docs) if not gate_blocked else ""
        context_char_counts.append(len(context_str))

        if gate_blocked:
            answer = "I don't know — this isn't covered in the uploaded documents."
            refused = True
            citations_valid = True
            hallucinated = False
        else:
            # Generate answer with Groq
            formatted_prompt = prompt_template.format(context=context_str, question=q_text)
            messages = [{"role": "user", "content": formatted_prompt}]
            try:
                chat_res = llm_provider.chat(messages)
                if hasattr(chat_res, "__iter__") and not isinstance(chat_res, (str, bytes)):
                    answer = "".join(list(chat_res))
                else:
                    answer = str(chat_res)
            except Exception as e:
                print(f"  [LLM Error Q{q_item['id']}]: {e}")
                answer = "I don't know — this isn't covered in the uploaded documents."

            payload = build_answer_payload(answer, sources, provider="groq")
            refused = payload.refused
            citations_valid = payload.citations_valid
            hallucinated = (is_unanswerable and not refused)

        # 5. Judge evaluation on answered questions
        judge_faithfulness = None
        judge_relevancy = None
        judge_correctness = None
        judge_passed = None

        if not refused and not is_unanswerable:
            try:
                j_res = evaluate_with_judge(
                    judge_provider,
                    question=q_text,
                    context=context_str,
                    answer=answer,
                    expected_answer=q_item.get("expected_answer"),
                )
                judge_faithfulness = j_res.faithfulness
                judge_relevancy = j_res.relevancy
                judge_correctness = j_res.correctness
                judge_passed = (j_res.faithfulness >= 4)
            except Exception as e:
                print(f"  [Judge Error Q{q_item['id']}]: {e}")
                judge_passed = False

        results.append({
            "id": q_item["id"],
            "type": q_type,
            "question": q_text,
            "strategy": strategy,
            "hit": 1 if hit else 0,
            "reciprocal_rank": rr,
            "rank": rank,
            "gate_blocked": gate_blocked,
            "refused": refused,
            "citations_valid": citations_valid,
            "hallucinated": hallucinated,
            "context_chars": len(context_str),
            "retrieval_ms": retrieval_ms,
            "top_score": top_score,
            "answer": answer,
            "judge_faithfulness": judge_faithfulness,
            "judge_passed": judge_passed,
        })

        if idx % 10 == 0 or idx == len(questions):
            print(f"  Progress: {idx}/{len(questions)} queries processed...")

    # Aggregate Metrics
    answerable_results = [r for r in results if r["type"] != "unanswerable"]
    unanswerable_results = [r for r in results if r["type"] == "unanswerable"]

    hit_at_4 = round(sum(r["hit"] for r in answerable_results) / len(answerable_results) * 100, 2)
    mrr = round(sum(r["reciprocal_rank"] for r in answerable_results) / len(answerable_results), 4)

    # Per-category metrics
    categories = ["paraphrased", "keyword_heavy", "multi_chunk", "near_miss"]
    category_metrics = {}
    for cat in categories:
        cat_items = [r for r in answerable_results if r["type"] == cat]
        cat_hits = sum(r["hit"] for r in cat_items)
        cat_hit_pct = round(cat_hits / len(cat_items) * 100, 2) if cat_items else 0.0
        cat_mrr = round(sum(r["reciprocal_rank"] for r in cat_items) / len(cat_items), 4) if cat_items else 0.0
        category_metrics[cat] = {
            "count": len(cat_items),
            "hit_at_4_pct": cat_hit_pct,
            "mrr": cat_mrr,
        }

    # Answered Citation Accuracy
    answered = [r for r in answerable_results if not r["refused"]]
    citation_accuracy = (
        round(sum(1 for r in answered if r["citations_valid"]) / len(answered) * 100, 2)
        if answered
        else 0.0
    )

    # Judge faithfulness pass rate
    judged = [r for r in answered if r["judge_passed"] is not None]
    judge_pass_rate = (
        round(sum(1 for r in judged if r["judge_passed"]) / len(judged) * 100, 2)
        if judged
        else 0.0
    )

    # Hallucination count on 5 unanswerable
    hallucination_count = sum(1 for r in unanswerable_results if r["hallucinated"])

    avg_context_chars = round(float(np.mean(context_char_counts)), 1)
    p50_latency_ms = round(float(np.median(latencies)), 1)

    print(f"\n[{strategy.upper()} RESULTS]")
    print(f"  Hit@4:                 {hit_at_4}%")
    print(f"  MRR:                   {mrr}")
    print(f"  Multi-chunk Hit@4:     {category_metrics['multi_chunk']['hit_at_4_pct']}%")
    print(f"  Citation Accuracy:     {citation_accuracy}%")
    print(f"  Judge Faithfulness:    {judge_pass_rate}%")
    print(f"  Unanswerable Halluc.:  {hallucination_count} / 5")
    print(f"  Avg Context Chars:     {avg_context_chars}")
    print(f"  Retrieval Latency p50: {p50_latency_ms} ms")

    return {
        "strategy": strategy,
        "hit_at_4_pct": hit_at_4,
        "mrr": mrr,
        "categories": category_metrics,
        "citation_accuracy_pct": citation_accuracy,
        "judge_pass_rate_pct": judge_pass_rate,
        "hallucination_count": hallucination_count,
        "avg_context_chars": avg_context_chars,
        "latency_p50_ms": p50_latency_ms,
        "detailed_results": results,
    }


def main():
    print("=" * 70)
    print("PHASE 3: PARENT-CHILD VS RECURSIVE CHUNKING EVALUATION")
    print("=" * 70)

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    # 1. Ingest indexes
    index_meta = prepare_eval_indexes()
    parent_storage = index_meta["parent_storage"]

    # 2. Providers
    llm_provider = GroqProvider()
    judge_model = select_judge_model()
    judge_provider = GroqProvider()
    judge_provider._model = judge_model
    judge_provider._temperature = 0.0

    # 3. Benchmark Recursive Strategy
    rec_metrics = run_strategy_benchmark(
        strategy="recursive",
        user_id=EVAL_USER_REC,
        questions=questions,
        parent_storage={},
        llm_provider=llm_provider,
        judge_provider=judge_provider,
    )

    # 4. Benchmark Parent-Child Strategy
    pc_metrics = run_strategy_benchmark(
        strategy="parent_child",
        user_id=EVAL_USER_PC,
        questions=questions,
        parent_storage=parent_storage,
        llm_provider=llm_provider,
        judge_provider=judge_provider,
    )

    # 5. Evaluate Decision Rule
    # Rule: parent_child becomes default ONLY if:
    #   - Hit@4 >= recursive
    #   - answered citation accuracy >= recursive - 1 point
    #   - judge pass rate >= recursive
    #   - multi_chunk category improves by >= 5 points.
    hit4_ok = pc_metrics["hit_at_4_pct"] >= rec_metrics["hit_at_4_pct"]
    cit_ok = pc_metrics["citation_accuracy_pct"] >= (rec_metrics["citation_accuracy_pct"] - 1.0)
    judge_ok = pc_metrics["judge_pass_rate_pct"] >= rec_metrics["judge_pass_rate_pct"]
    multi_chunk_diff = round(
        pc_metrics["categories"]["multi_chunk"]["hit_at_4_pct"]
        - rec_metrics["categories"]["multi_chunk"]["hit_at_4_pct"],
        2,
    )
    multi_chunk_ok = multi_chunk_diff >= 5.0

    adopt_parent_child = hit4_ok and cit_ok and judge_ok and multi_chunk_ok

    decision_summary = {
        "rule_1_hit4": {
            "passed": hit4_ok,
            "parent_child": pc_metrics["hit_at_4_pct"],
            "recursive": rec_metrics["hit_at_4_pct"],
            "condition": "parent_child >= recursive",
        },
        "rule_2_citation_accuracy": {
            "passed": cit_ok,
            "parent_child": pc_metrics["citation_accuracy_pct"],
            "recursive": rec_metrics["citation_accuracy_pct"],
            "condition": "parent_child >= recursive - 1.0",
        },
        "rule_3_judge_pass_rate": {
            "passed": judge_ok,
            "parent_child": pc_metrics["judge_pass_rate_pct"],
            "recursive": rec_metrics["judge_pass_rate_pct"],
            "condition": "parent_child >= recursive",
        },
        "rule_4_multi_chunk_improvement": {
            "passed": multi_chunk_ok,
            "parent_child": pc_metrics["categories"]["multi_chunk"]["hit_at_4_pct"],
            "recursive": rec_metrics["categories"]["multi_chunk"]["hit_at_4_pct"],
            "delta": multi_chunk_diff,
            "condition": "delta >= +5.0 points",
        },
        "adopted": adopt_parent_child,
        "selected_default": "parent_child" if adopt_parent_child else "recursive",
    }

    print("\n" + "=" * 70)
    print("DECISION RULE VERIFICATION")
    print("=" * 70)
    print(f"1. Hit@4 >= recursive:             {hit4_ok} ({pc_metrics['hit_at_4_pct']}% vs {rec_metrics['hit_at_4_pct']}%)")
    print(f"2. Citation Acc >= rec - 1.0:       {cit_ok} ({pc_metrics['citation_accuracy_pct']}% vs {rec_metrics['citation_accuracy_pct']}%)")
    print(f"3. Judge Pass Rate >= recursive:   {judge_ok} ({pc_metrics['judge_pass_rate_pct']}% vs {rec_metrics['judge_pass_rate_pct']}%)")
    print(f"4. Multi-chunk delta >= +5.0 pts:  {multi_chunk_ok} ({multi_chunk_diff:+0.2f} pts)")
    print("-" * 70)
    print(f"FINAL DECISION: {decision_summary['selected_default'].upper()}")
    print("=" * 70)

    # 6. Save JSON and CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_data = {
        "recursive": {k: v for k, v in rec_metrics.items() if k != "detailed_results"},
        "parent_child": {k: v for k, v in pc_metrics.items() if k != "detailed_results"},
        "decision": decision_summary,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Strategy", "Hit@4 (%)", "MRR", "Paraphrased Hit@4", "Keyword Hit@4",
            "Multi-chunk Hit@4", "Near-miss Hit@4", "Citation Acc (%)", "Judge Pass Rate (%)",
            "Unanswerable Hallucinations", "Avg Context Chars", "Latency p50 (ms)"
        ])
        for m in (rec_metrics, pc_metrics):
            writer.writerow([
                m["strategy"],
                m["hit_at_4_pct"],
                m["mrr"],
                m["categories"]["paraphrased"]["hit_at_4_pct"],
                m["categories"]["keyword_heavy"]["hit_at_4_pct"],
                m["categories"]["multi_chunk"]["hit_at_4_pct"],
                m["categories"]["near_miss"]["hit_at_4_pct"],
                m["citation_accuracy_pct"],
                m["judge_pass_rate_pct"],
                m["hallucination_count"],
                m["avg_context_chars"],
                m["latency_p50_ms"],
            ])

    print(f"\n[Saved] Eval JSON written to: {OUTPUT_JSON}")
    print(f"[Saved] Eval CSV written to:  {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
