"""
eval/routing_eval.py — Model Routing Evaluation & Quality Benchmark
──────────────────────────────────────────────────────────────────
Evaluates whether simple, high-confidence queries can safely be routed to a
smaller/faster model on Groq without significant quality loss.

Requirements:
  1. Query Groq's model list endpoint, pick a production small instruct model
     different from GROQ_MODEL and the judge model. Do not guess model IDs.
  2. Compute ROUTE_MIN_TOP_SCORE = median top-1 rerank score of answerable questions.
  3. For questions that choose_model sends to "fast", run both main and fast models
     with identical retrieved context. Compare:
       - citation accuracy on answered
       - refusal agreement
       - judge faithfulness pass rate (score >= 4/5)
       - average latency
       - share of questions routed fast
  4. Decision rule: enable ROUTING_ENABLED by default only if:
       - citation accuracy drops by <= 3 points
       - judge pass rate drops by <= 5 points
       - at least 25% of questions are routed fast
     Otherwise leave it OFF.
"""

import json
import os
import sys
import time
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.schema import Document

from src.config import GROQ_MODEL, ROUTE_MAX_QUESTION_WORDS
from src.ingest import get_embedding_model
from src.retriever import rerank
from src.routing import choose_model
from src.llm_provider import GroqProvider, _get_shared_groq_client
from eval.judge_eval import evaluate_with_judge, select_judge_model

EVAL_USER_ID = "eval_v2_runner"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
RESULTS_DIR = BACKEND_DIR / "eval" / "results_v3"
RESULTS_FILE = RESULTS_DIR / "routing_eval.json"


def pick_small_groq_model(groq_model: str, judge_model: str) -> str:
    """
    Query Groq's /models endpoint and pick an active small instruct model
    different from GROQ_MODEL and judge_model.
    """
    client = _get_shared_groq_client()
    models_res = client.models.list()
    active_models = [m.id for m in models_res.data if getattr(m, "active", True)]

    # Disallow audio, guardrails, current GROQ_MODEL, and judge_model
    candidates = [
        m for m in active_models
        if m != groq_model
        and m != judge_model
        and "whisper" not in m.lower()
        and "guard" not in m.lower()
        and "safeguard" not in m.lower()
    ]

    if not candidates:
        raise RuntimeError("No suitable alternative small model found on Groq API.")

    # Prioritize 20b or 8b or 7b instruct/chat models
    small_preference = ["20b", "8b", "7b", "allam", "mini", "small"]
    for pref in small_preference:
        matches = [m for m in candidates if pref in m.lower()]
        if matches:
            return matches[0]

    return candidates[0]


def format_context_for_prompt(docs: List[Document]) -> str:
    """Format top-2 chunks with labels for generation."""
    formatted = []
    for doc in docs[:2]:
        src = doc.metadata.get("source", doc.metadata.get("filename", "Unknown Document"))
        page = doc.metadata.get("page", doc.metadata.get("page_number", 1))
        formatted.append(f"[Source: {src}, Page: {page}]\n{doc.page_content.strip()}")
    return "\n\n".join(formatted)


def check_citation(answer: str, expected_sources: List[str]) -> bool:
    """Check if any expected source filename is present in the answer text."""
    ans_lower = answer.lower()
    return any(src.lower() in ans_lower for src in expected_sources)


def is_refusal(answer: str) -> bool:
    """Check if model produced a standard refusal."""
    refusal_keywords = [
        "i don't know",
        "not covered in the uploaded documents",
        "does not mention",
        "not provided in the context",
        "cannot answer",
    ]
    ans_lower = answer.lower()
    return any(kw in ans_lower for kw in refusal_keywords)


def run_routing_eval():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("DOCMIND MODEL ROUTING EVALUATION")
    print("=" * 70)

    # 1. Select Models
    main_model = GROQ_MODEL
    judge_model = select_judge_model()
    fast_model = pick_small_groq_model(main_model, judge_model)
    print(f"[MODELS] Main Model:  {main_model}")
    print(f"[MODELS] Fast Model:  {fast_model}")
    print(f"[MODELS] Judge Model: {judge_model}")

    # 2. Load Evaluation Vector Store & Questions
    print("\n[RETRIEVAL] Loading evaluation vectorstore and BM25 index...")
    embedding_model = get_embedding_model()
    index_path = BACKEND_DIR / "vectorstore" / EVAL_USER_ID / "faiss_index"
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {index_path}. Run retrieval eval first.")

    vectorstore = FAISS.load_local(str(index_path), embedding_model, allow_dangerous_deserialization=True)
    all_chunks = list(vectorstore.docstore._dict.values())
    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = 10

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    total_questions = len(questions)
    answerable_questions = [q for q in questions if q.get("type") != "unanswerable"]

    # 3. Compute Top-1 Rerank Scores for Answerable Questions
    print(f"[RERANK] Calculating top-1 rerank scores across {len(answerable_questions)} answerable queries...")
    rerank_records = []
    top_scores = []

    rerank_cache_path = RESULTS_DIR / "rerank_cache.json"
    if rerank_cache_path.exists():
        print(f"[RERANK] Loading cached rerank results from {rerank_cache_path}...")
        with open(rerank_cache_path, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        top_scores = cached_data["top_scores"]
        rerank_records = []
        for rec in cached_data["records"]:
            raw_docs = [
                Document(page_content=h["content"], metadata=h.get("metadata") or {"source": h["filename"]})
                for h in rec["hits"]
            ]
            rerank_records.append({
                "question_item": rec["question_item"],
                "hits": rec["hits"],
                "raw_docs": raw_docs,
            })
    else:
        for q in questions:
            q_text = q["question"]
            dense_hits = vectorstore.similarity_search(q_text, k=10)
            sparse_hits = bm25.invoke(q_text)

            # Deduplicate
            seen = set()
            cands = []
            for d in dense_hits + sparse_hits:
                content = d.page_content.strip()
                if content not in seen:
                    seen.add(content)
                    cands.append(d)

            # CrossEncoder Rerank
            reranked = rerank(q_text, cands)
            top_score = reranked[0][1] if reranked else -99.0

            if q.get("type") != "unanswerable" and reranked:
                top_scores.append(top_score)

            # Convert to hit dicts with metadata for choose_model
            hit_dicts = []
            for doc, score in reranked:
                hit_dicts.append({
                    "filename": doc.metadata.get("source", doc.metadata.get("filename", "")),
                    "score": score,
                    "metadata": doc.metadata,
                    "content": doc.page_content,
                })

            rerank_records.append({
                "question_item": q,
                "hits": hit_dicts,
                "raw_docs": [doc for doc, _ in reranked],
            })

        # Save cache
        cache_export = {
            "top_scores": top_scores,
            "records": [
                {"question_item": r["question_item"], "hits": r["hits"]}
                for r in rerank_records
            ],
        }
        with open(rerank_cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_export, f)

    median_top_score = round(statistics.median(top_scores), 4)
    print(f"\n[METRIC] ROUTE_MIN_TOP_SCORE (Median Top-1 Rerank Score): {median_top_score}")

    # Set in os.environ AND src.routing module for choose_model
    import src.routing as routing_mod
    routing_mod.ROUTING_ENABLED = True
    routing_mod.GROQ_MODEL_FAST = fast_model
    routing_mod.ROUTE_MIN_TOP_SCORE = median_top_score

    os.environ["ROUTING_ENABLED"] = "true"
    os.environ["GROQ_MODEL_FAST"] = fast_model
    os.environ["ROUTE_MIN_TOP_SCORE"] = str(median_top_score)

    # 4. Determine Routed Questions
    routed_items = []
    for item in rerank_records:
        q_text = item["question_item"]["question"]
        hits = item["hits"]
        decision = choose_model(
            provider_name="groq",
            question=q_text,
            hits=hits,
            history_len=0,
        )
        if decision == "fast":
            routed_items.append(item)

    share_routed_fast = (len(routed_items) / total_questions) * 100.0
    print(f"[ROUTING] Questions Routed Fast: {len(routed_items)} / {total_questions} ({share_routed_fast:.2f}%)")

    # 5. Run Inference Comparison for Routed Queries
    print("\n[EVAL] Running Main vs Fast comparison on routed queries...")
    provider = GroqProvider()
    judge_provider = GroqProvider()
    judge_provider._model = judge_model
    judge_provider._temperature = 0.0

    main_latencies = []
    fast_latencies = []
    main_citations = 0
    fast_citations = 0
    refusal_agreements = 0
    main_faithful_passes = 0
    fast_faithful_passes = 0
    total_answered_main = 0
    total_answered_fast = 0

    evaluation_details = []

    prompt_template = (
        "You are a precise document Q&A assistant. Answer the user's question using ONLY the provided context.\n"
        "Cite the document name in your answer. If the answer cannot be found in the context, say: "
        "'I don't know — this isn't covered in the uploaded documents.'\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    for i, item in enumerate(routed_items, start=1):
        q_item = item["question_item"]
        q_text = q_item["question"]
        expected_srcs = [s.strip() for s in q_item.get("source_file", "").split(";") if s.strip()]
        exp_ans = q_item.get("ground_truth", "")
        raw_docs = item["raw_docs"]
        context_str = format_context_for_prompt(raw_docs)

        prompt_str = prompt_template.format(context=context_str, question=q_text)
        msgs = [{"role": "user", "content": prompt_str}]

        # Run Main Model
        t0 = time.perf_counter()
        ans_main = provider.chat(msgs, stream=False, model=main_model)
        main_lat = time.perf_counter() - t0
        main_latencies.append(main_lat)

        time.sleep(0.5)

        # Run Fast Model
        t0 = time.perf_counter()
        ans_fast = provider.chat(msgs, stream=False, model=fast_model)
        fast_lat = time.perf_counter() - t0
        fast_latencies.append(fast_lat)

        time.sleep(0.5)

        # Check Refusals
        ref_main = is_refusal(ans_main)
        ref_fast = is_refusal(ans_fast)
        if ref_main == ref_fast:
            refusal_agreements += 1

        # Check Citations
        cite_main = check_citation(ans_main, expected_srcs) if not ref_main else True
        cite_fast = check_citation(ans_fast, expected_srcs) if not ref_fast else True

        if not ref_main:
            total_answered_main += 1
            if cite_main:
                main_citations += 1

        if not ref_fast:
            total_answered_fast += 1
            if cite_fast:
                fast_citations += 1

        # Evaluate Faithfulness with LLM Judge
        judge_res_main = evaluate_with_judge(
            provider=judge_provider,
            question=q_text,
            context=context_str,
            answer=ans_main,
            expected_answer=exp_ans,
        )
        time.sleep(1.0)

        judge_res_fast = evaluate_with_judge(
            provider=judge_provider,
            question=q_text,
            context=context_str,
            answer=ans_fast,
            expected_answer=exp_ans,
        )
        time.sleep(1.0)

        if judge_res_main.faithfulness >= 4:
            main_faithful_passes += 1
        if judge_res_fast.faithfulness >= 4:
            fast_faithful_passes += 1

        print(
            f"  [{i}/{len(routed_items)}] '{q_text[:35]}...' | "
            f"Lat: {main_lat:.2f}s vs {fast_lat:.2f}s | "
            f"Faith: {judge_res_main.faithfulness}/5 vs {judge_res_fast.faithfulness}/5"
        )

        evaluation_details.append({
            "question": q_text,
            "main_model": main_model,
            "fast_model": fast_model,
            "main_answer": ans_main,
            "fast_answer": ans_fast,
            "main_latency_s": round(main_lat, 3),
            "fast_latency_s": round(fast_lat, 3),
            "refusal_agreement": ref_main == ref_fast,
            "main_faithfulness": judge_res_main.faithfulness,
            "fast_faithfulness": judge_res_fast.faithfulness,
        })

    # Summary Metrics
    num_routed = len(routed_items) if routed_items else 1
    main_cite_acc = (main_citations / total_answered_main * 100.0) if total_answered_main > 0 else 100.0
    fast_cite_acc = (fast_citations / total_answered_fast * 100.0) if total_answered_fast > 0 else 100.0
    cite_drop = main_cite_acc - fast_cite_acc

    refusal_agree_pct = (refusal_agreements / num_routed) * 100.0

    main_judge_pass_rate = (main_faithful_passes / num_routed) * 100.0
    fast_judge_pass_rate = (fast_faithful_passes / num_routed) * 100.0
    judge_drop = main_judge_pass_rate - fast_judge_pass_rate

    avg_main_lat = statistics.mean(main_latencies) if main_latencies else 0.0
    avg_fast_lat = statistics.mean(fast_latencies) if fast_latencies else 0.0

    # Decision Rule:
    # enable ROUTING_ENABLED by default only if:
    #   1. citation accuracy drops by <= 3 points
    #   2. judge pass rate drops by <= 5 points
    #   3. at least 25% of questions are routed fast
    criteria_citation = cite_drop <= 3.0
    criteria_judge = judge_drop <= 5.0
    criteria_share = share_routed_fast >= 25.0
    recommended_enabled = criteria_citation and criteria_judge and criteria_share

    decision_text = "ENABLE" if recommended_enabled else "KEEP OFF"

    summary = {
        "fast_model_chosen": fast_model,
        "main_model": main_model,
        "judge_model": judge_model,
        "route_min_top_score": median_top_score,
        "total_benchmark_questions": total_questions,
        "questions_routed_fast": len(routed_items),
        "share_routed_fast_pct": round(share_routed_fast, 2),
        "main_avg_latency_s": round(avg_main_lat, 3),
        "fast_avg_latency_s": round(avg_fast_lat, 3),
        "latency_speedup_ratio": round(avg_main_lat / avg_fast_lat, 2) if avg_fast_lat > 0 else 1.0,
        "refusal_agreement_pct": round(refusal_agree_pct, 2),
        "citation_accuracy": {
            "main_pct": round(main_cite_acc, 2),
            "fast_pct": round(fast_cite_acc, 2),
            "drop_pct": round(cite_drop, 2),
            "passed_threshold": criteria_citation,
        },
        "judge_faithfulness_pass_rate": {
            "main_pct": round(main_judge_pass_rate, 2),
            "fast_pct": round(fast_judge_pass_rate, 2),
            "drop_pct": round(judge_drop, 2),
            "passed_threshold": criteria_judge,
        },
        "criteria": {
            "citation_drop_lte_3": criteria_citation,
            "judge_drop_lte_5": criteria_judge,
            "share_routed_gte_25": criteria_share,
        },
        "decision": {
            "recommended_action": decision_text,
            "leave_routing_enabled_default": False,  # As mandated, keep default false
            "reason": (
                f"Citation drop: {cite_drop:.1f}% (<=3.0%: {criteria_citation}), "
                f"Judge pass drop: {judge_drop:.1f}% (<=5.0%: {criteria_judge}), "
                f"Share routed: {share_routed_fast:.1f}% (>=25%: {criteria_share})"
            ),
        },
        "details": evaluation_details,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("ROUTING EVALUATION SUMMARY & DECISION")
    print("=" * 70)
    print(f"Fast Model Picked:             {fast_model}")
    print(f"ROUTE_MIN_TOP_SCORE:           {median_top_score}")
    print(f"Share Routed Fast:             {share_routed_fast:.2f}% ({len(routed_items)}/{total_questions})")
    print(f"Average Latency:               Main {avg_main_lat:.2f}s vs Fast {avg_fast_lat:.2f}s")
    print(f"Refusal Agreement:             {refusal_agree_pct:.2f}%")
    print(f"Citation Accuracy:             Main {main_cite_acc:.2f}% vs Fast {fast_cite_acc:.2f}% (Drop: {cite_drop:.2f}%)")
    print(f"Judge Faithfulness Pass Rate:  Main {main_judge_pass_rate:.2f}% vs Fast {fast_judge_pass_rate:.2f}% (Drop: {judge_drop:.2f}%)")
    print("-" * 70)
    print(f"DECISION RULE: {decision_text}")
    print(f"Reason: {summary['decision']['reason']}")
    print(f"Saved full results to: {RESULTS_FILE}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_routing_eval()
