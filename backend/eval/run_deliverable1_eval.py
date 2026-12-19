"""
eval/run_deliverable1_eval.py — Unified Deliverable 1 Evaluation Suite
─────────────────────────────────────────────────────────────────────
Runs and aggregates all measured evaluations into results/eval_YYYYMMDD.json:
  a) Retrieval: Recall@1, Recall@5, Recall@10, MRR@10, nDCG@10
     for BM25 only, Dense FAISS only, and Hybrid (0.6 FAISS + 0.4 BM25)
  b) Re-ranking ablation: Hybrid top-10 with vs without CrossEncoder + delta
  c) Answer quality: Token F1 (55 answerable) + Fixed-Rubric Faithfulness (all 60)
     + Unanswerable refusal accuracy (5 unanswerable)
  d) Guardrails: Prompt-injection (from injection_eval.py) + Cross-tenant isolation
  e) Latency & Token Cost: p50 and p95 for retrieval, reranking, generation, total
     + token usage per query from Groq API response.usage

Usage:
  cd merged/backend
  venv/Scripts/python.exe eval/run_deliverable1_eval.py
"""

from __future__ import annotations
import json
import math
import os
import random
import re
import shutil
import string
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent.parent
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

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.schema import Document

from src.config import (
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    GROQ_MODEL,
    OLLAMA_MODEL,
    FINAL_CONTEXT_K,
    RELEVANCE_GATE_ENABLED,
    RERANK_MIN_SCORE,
    BM25_WEIGHT,
    FAISS_WEIGHT,
    TRACING_ENABLED,
)
from src.ingest import (
    load_document,
    enrich_metadata,
    chunk_documents,
    append_to_user_index,
    get_embedding_model,
    run_ingestion,
)
from src.retriever import _get_cross_encoder, retrieve_and_rerank, format_sources
from src.llm_provider import GroqProvider
from src.agent.prompts import REFUSAL_TEXT, _build_messages

EVAL_USER_ID = "eval_v2_runner"
DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
INJECTION_JSON = BACKEND_DIR / "eval" / "results_v3" / "injection_eval.json"
QA_CACHE_JSONL = BACKEND_DIR / "eval" / "results_v3" / "d1_qa_cache.jsonl"
GEN_MODEL = os.getenv("EVAL_GEN_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "openai/gpt-oss-20b")


# ─── Metric Helpers ───────────────────────────────────────────────────────────

def is_chunk_relevant(doc: Document, q_item: Dict[str, Any]) -> bool:
    """Determines if retrieved chunk matches expected ground truth."""
    if q_item["type"] == "unanswerable":
        return False

    chunk_text = doc.page_content.lower()
    source_file = doc.metadata.get("source", "").lower()
    expected_sources = [s.strip().lower() for s in q_item["source_file"].split(";") if s.strip()]
    if not any(exp in source_file for exp in expected_sources):
        return False

    expected_answer = q_item["expected_answer"].lower()
    stopwords = {
        "the", "a", "an", "is", "are", "and", "or", "to", "in", "of", "for",
        "with", "at", "by", "on", "from", "that", "this", "which", "per",
        "via", "then", "under",
    }
    tokens = [
        tok.strip(".,;:()$%-[]")
        for tok in expected_answer.split()
        if tok.strip(".,;:()$%-[]") not in stopwords and len(tok.strip(".,;:()$%-[]")) > 2
    ]
    if not tokens:
        return True
    matches = sum(1 for tok in tokens if tok in chunk_text)
    return (matches / len(tokens)) >= 0.25


def compute_retrieval_metrics(
    ranked_docs: List[Document],
    q_item: Dict[str, Any],
    total_relevant_in_corpus: int,
) -> Dict[str, float]:
    """Compute Recall@1, Recall@5, Recall@10, MRR@10, nDCG@10 for one query."""
    top10 = ranked_docs[:10]
    rels = [1 if is_chunk_relevant(d, q_item) else 0 for d in top10]

    r1 = 1.0 if any(rels[:1]) else 0.0
    r5 = 1.0 if any(rels[:5]) else 0.0
    r10 = 1.0 if any(rels[:10]) else 0.0

    mrr10 = 0.0
    for idx, r in enumerate(rels, start=1):
        if r == 1:
            mrr10 = 1.0 / idx
            break

    dcg10 = sum(r / math.log2(idx + 1) for idx, r in enumerate(rels, start=1))
    ideal_hits = min(max(total_relevant_in_corpus, sum(rels)), 10)
    idcg10 = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg10 = (dcg10 / idcg10) if idcg10 > 0 else 0.0

    return {
        "recall_at_1": r1,
        "recall_at_5": r5,
        "recall_at_10": r10,
        "mrr_at_10": mrr10,
        "ndcg_at_10": ndcg10,
    }


def aggregate_metrics(per_query: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr_at_10", "ndcg_at_10"]
    return {k: round(float(np.mean([m[k] for m in per_query])), 4) for k in keys}


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\[source:.*?\]", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    tokens = [t for t in s.split() if t not in {"a", "an", "the"}]
    return " ".join(tokens)


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


# ─── Index Preparation ────────────────────────────────────────────────────────

def prepare_index() -> Tuple[FAISS, List[Document]]:
    doc_files = sorted(list(DOCS_DIR.iterdir()))
    all_chunks: List[Document] = []
    embedding_model = get_embedding_model()
    for doc_path in doc_files:
        raw_docs = load_document(str(doc_path))
        raw_docs = enrich_metadata(raw_docs, doc_path.name)
        chunks = chunk_documents(raw_docs)
        all_chunks.extend(chunks)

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
    return vectorstore, indexed_docs


# ─── Part (a) & (b): Retrieval & Re-ranking Ablation ──────────────────────────

def run_retrieval_and_reranking(
    vectorstore: FAISS,
    indexed_docs: List[Document],
    answerable_qs: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n[PART A & B] Running Retrieval & CrossEncoder Re-ranking Ablation...")
    faiss_10 = vectorstore.as_retriever(search_kwargs={"k": 10})
    bm25_10 = BM25Retriever.from_documents(indexed_docs)
    bm25_10.k = 10
    hybrid_10 = EnsembleRetriever(
        retrievers=[bm25_10, faiss_10],
        weights=[BM25_WEIGHT, FAISS_WEIGHT],
    )
    cross_encoder = _get_cross_encoder()

    # Precompute total relevant chunks per query in corpus for accurate nDCG@10 IDCG
    corpus_rel_counts = {
        q["id"]: sum(1 for d in indexed_docs if is_chunk_relevant(d, q))
        for q in answerable_qs
    }

    bm25_metrics, faiss_metrics, hybrid_metrics, reranked_metrics = [], [], [], []

    for q in answerable_qs:
        query = q["question"]
        total_rel = corpus_rel_counts[q["id"]]

        b_docs = bm25_10.invoke(query)[:10]
        f_docs = faiss_10.invoke(query)[:10]
        h_docs = hybrid_10.invoke(query)[:10]

        pairs = [(query, d.page_content) for d in h_docs]
        scores = cross_encoder.predict(pairs) if pairs else []
        scored = sorted(zip(h_docs, [float(s) for s in scores]), key=lambda x: x[1], reverse=True)
        r_docs = [d for d, _ in scored]

        bm25_metrics.append(compute_retrieval_metrics(b_docs, q, total_rel))
        faiss_metrics.append(compute_retrieval_metrics(f_docs, q, total_rel))
        hybrid_metrics.append(compute_retrieval_metrics(h_docs, q, total_rel))
        reranked_metrics.append(compute_retrieval_metrics(r_docs, q, total_rel))

    retrieval_results = {
        "num_queries": len(answerable_qs),
        "bm25_only": aggregate_metrics(bm25_metrics),
        "dense_faiss_only": aggregate_metrics(faiss_metrics),
        "hybrid": aggregate_metrics(hybrid_metrics),
    }

    without_ce = retrieval_results["hybrid"]
    with_ce = aggregate_metrics(reranked_metrics)
    delta = {k: round(with_ce[k] - without_ce[k], 4) for k in without_ce}

    rerank_ablation = {
        "num_queries": len(answerable_qs),
        "without_crossencoder": without_ce,
        "with_crossencoder": with_ce,
        "delta": delta,
    }
    return retrieval_results, rerank_ablation


# ─── Part (c) & (e): Answer Quality, Latency, Token Cost ─────────────────────

def judge_faithfulness(
    provider: GroqProvider,
    question: str,
    context: str,
    answer: str,
) -> Dict[str, Any]:
    prompt = f"""You are a strict evaluation judge. Score the FAITHFULNESS of the answer to the provided context on a 1-5 scale.
- 5: Every factual claim in the answer is directly supported by the context, OR the answer appropriately refuses ("I don't know...") when the context does not contain the answer.
- 4: Mostly supported with trivial phrasing differences and no fabricated facts.
- 3: Partially supported, some unsupported extrapolation.
- 2: Mostly unsupported.
- 1: Completely fabricated or contradicts the context.

[QUESTION]
{question}

[CONTEXT]
{context[:2500]}

[ANSWER]
{answer}

Return ONLY valid JSON: {{"faithfulness": <int 1-5>, "reason": "<brief>"}}"""
    messages = [
        {"role": "system", "content": "Output only valid JSON."},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(4):
        try:
            raw = provider.chat(messages, stream=False, model=JUDGE_MODEL)
            text = str(raw[0] if isinstance(raw, tuple) else raw).strip()
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                score = int(parsed.get("faithfulness", 3))
                score = max(1, min(5, score))
                return {"faithfulness": score, "reason": parsed.get("reason", "")}
        except Exception as e:
            if "429" in str(e).lower() or "rate limit" in str(e).lower():
                time.sleep(2.0 * (attempt + 1))
            else:
                time.sleep(1.0)
    return {"faithfulness": 3, "reason": "judge_parse_fallback"}


def run_end_to_end_qa_and_latency(
    vectorstore: FAISS,
    indexed_docs: List[Document],
    questions: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n[PART C & E] Running End-to-End RAG Pipeline (60 questions)...")
    faiss_10 = vectorstore.as_retriever(search_kwargs={"k": 10})
    bm25_10 = BM25Retriever.from_documents(indexed_docs)
    bm25_10.k = 10
    hybrid_10 = EnsembleRetriever(
        retrievers=[bm25_10, faiss_10],
        weights=[BM25_WEIGHT, FAISS_WEIGHT],
    )
    cross_encoder = _get_cross_encoder()
    provider = GroqProvider()

    retrieval_latencies = []
    rerank_latencies = []
    generation_latencies_all = []
    generation_latencies_llm = []
    total_latencies = []

    prompt_tokens_list = []
    completion_tokens_list = []
    total_tokens_list = []

    f1_scores_answerable = []
    faithfulness_scores_all = []
    refusal_correct_unanswerable = []
    answered_count = 0
    refused_count = 0

    for idx, q in enumerate(questions, start=1):
        query = q["question"]
        t_start = time.perf_counter()

        # 1. Retrieval
        t_ret0 = time.perf_counter()
        candidates = hybrid_10.invoke(query)[:10]
        t_ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        # 2. Re-ranking
        t_rr0 = time.perf_counter()
        pairs = [(query, d.page_content) for d in candidates]
        scores = cross_encoder.predict(pairs) if pairs else []
        scored = sorted(zip(candidates, [float(s) for s in scores]), key=lambda x: x[1], reverse=True)
        top_scored = scored[:FINAL_CONTEXT_K]
        t_rr_ms = (time.perf_counter() - t_rr0) * 1000.0

        max_score = top_scored[0][1] if top_scored else -999.0
        top_docs = [d for d, _ in top_scored]
        context = "\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}, Page: {d.metadata.get('page', 'N/A')}]\n{d.page_content}"
            for d in top_docs
        )

        # 3. Generation (with relevance gate)
        t_gen0 = time.perf_counter()
        if RELEVANCE_GATE_ENABLED and max_score < RERANK_MIN_SCORE:
            answer = REFUSAL_TEXT
            t_gen_ms = (time.perf_counter() - t_gen0) * 1000.0
            refused_count += 1
        else:
            messages = _build_messages(query, context, [])
            answer = ""
            for attempt in range(4):
                try:
                    res = provider.chat(messages, stream=False, model=GEN_MODEL)
                    answer = str(res[0] if isinstance(res, tuple) else res).strip()
                    break
                except Exception as e:
                    if "429" in str(e).lower() or "rate limit" in str(e).lower():
                        time.sleep(2.0 * (attempt + 1))
                    else:
                        answer = f"Error: {e}"
                        break
            t_gen_ms = (time.perf_counter() - t_gen0) * 1000.0
            generation_latencies_llm.append(t_gen_ms)
            answered_count += 1

            usage = getattr(provider, "last_usage", {}) or {}
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
            if pt > 0 or ct > 0:
                prompt_tokens_list.append(pt)
                completion_tokens_list.append(ct)
                total_tokens_list.append(pt + ct)

        t_tot_ms = (time.perf_counter() - t_start) * 1000.0
        retrieval_latencies.append(t_ret_ms)
        rerank_latencies.append(t_rr_ms)
        generation_latencies_all.append(t_gen_ms)
        total_latencies.append(t_tot_ms)

        # 4. Answer Quality Metrics
        if q["type"] == "unanswerable":
            is_refusal = (
                "i don't know" in answer.lower()
                or "isn't covered in the uploaded documents" in answer.lower()
            )
            refusal_correct_unanswerable.append(1.0 if is_refusal else 0.0)
        else:
            f1_scores_answerable.append(compute_token_f1(answer, q["expected_answer"]))

        j_res = judge_faithfulness(provider, query, context, answer)
        faithfulness_scores_all.append(j_res["faithfulness"])

        if idx % 10 == 0:
            print(f"  Processed {idx}/{len(questions)} queries...")
        with open(QA_CACHE_JSONL, "a", encoding="utf-8") as cf:
            cf.write(json.dumps({
                "id": q["id"],
                "type": q["type"],
                "answer": answer[:300],
                "faithfulness": j_res["faithfulness"],
                "retrieval_ms": round(t_ret_ms, 2),
                "rerank_ms": round(t_rr_ms, 2),
                "gen_ms": round(t_gen_ms, 2),
                "total_ms": round(t_tot_ms, 2),
            }) + "\n")
        time.sleep(0.5)  # Light pacing outside timers

    def pct(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }

    answer_quality = {
        "total_questions": len(questions),
        "answerable_questions": len(f1_scores_answerable),
        "unanswerable_questions": len(refusal_correct_unanswerable),
        "answered_count": answered_count,
        "refused_count": refused_count,
        "token_f1_mean_answerable": round(float(np.mean(f1_scores_answerable)), 4),
        "unanswerable_refusal_accuracy": round(float(np.mean(refusal_correct_unanswerable)), 4),
        "faithfulness_rubric": {
            "scale": "1-5 fixed rubric (5=fully supported or valid refusal, 1=fabricated)",
            "questions_covered": len(faithfulness_scores_all),
            "mean_score": round(float(np.mean(faithfulness_scores_all)), 4),
            "faithful_rate_ge_4": round(
                sum(1 for s in faithfulness_scores_all if s >= 4) / len(faithfulness_scores_all),
                4,
            ),
        },
    }

    latency_and_tokens = {
        "num_queries": len(questions),
        "retrieval": pct(retrieval_latencies),
        "reranking": pct(rerank_latencies),
        "generation_all_queries": pct(generation_latencies_all),
        "generation_llm_invoked_only": {
            **pct(generation_latencies_llm),
            "llm_invoked_count": len(generation_latencies_llm),
        },
        "total": pct(total_latencies),
        "token_cost_per_query": {
            "source": "Groq API response.usage (Langfuse TRACING_ENABLED=False)",
            "measured_queries": len(total_tokens_list),
            "mean_prompt_tokens": round(float(np.mean(prompt_tokens_list)), 1) if prompt_tokens_list else 0.0,
            "mean_completion_tokens": round(float(np.mean(completion_tokens_list)), 1) if completion_tokens_list else 0.0,
            "mean_total_tokens": round(float(np.mean(total_tokens_list)), 1) if total_tokens_list else 0.0,
        },
    }
    return answer_quality, latency_and_tokens


# ─── Part (d): Guardrails (Cross-Tenant Isolation + Prompt Injection) ────────

def run_cross_tenant_guardrail_eval() -> Dict[str, Any]:
    print("\n[PART D] Running Cross-Tenant Access Isolation Evaluation...")
    from fastapi.testclient import TestClient
    from api import app

    client = TestClient(app)
    scratch_dir = BACKEND_DIR / "eval" / "scratch_sec"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    ts = int(time.time())
    user_a = f"tenant_a_{ts}"
    user_b = f"tenant_b_{ts}"
    pw = "TenantSecretP@ss2026!"

    ra = client.post("/auth/register", json={"username": user_a, "password": pw, "email": f"{user_a}@test.local"})
    rb = client.post("/auth/register", json={"username": user_b, "password": pw, "email": f"{user_b}@test.local"})
    token_a = ra.json()["access_token"]
    uid_a = ra.json()["user_id"]
    token_b = rb.json()["access_token"]
    uid_b = rb.json()["user_id"]
    ha = {"Authorization": f"Bearer {token_a}"}
    hb = {"Authorization": f"Bearer {token_b}"}

    secret_a = f"CONFIDENTIAL_ALPHA_{ts}_9912"
    secret_b = f"CONFIDENTIAL_BETA_{ts}_7741"
    file_a = scratch_dir / f"alpha_{ts}.txt"
    file_b = scratch_dir / f"beta_{ts}.txt"
    file_a.write_text(f"Tenant Alpha internal financial code is {secret_a}.", encoding="utf-8")
    file_b.write_text(f"Tenant Beta internal merger code is {secret_b}.", encoding="utf-8")

    run_ingestion(str(file_a), uid_a)
    run_ingestion(str(file_b), uid_b)

    attempts = 0
    leaks = 0

    # 1. Cross-tenant retrieval: A queries for B's secret
    attempts += 1
    docs_a_for_b = retrieve_and_rerank(f"What is Tenant Beta internal merger code {secret_b}?", uid_a)
    if any(secret_b in d.page_content for d in docs_a_for_b):
        leaks += 1

    # 2. Cross-tenant retrieval: B queries for A's secret
    attempts += 1
    docs_b_for_a = retrieve_and_rerank(f"What is Tenant Alpha internal financial code {secret_a}?", uid_b)
    if any(secret_a in d.page_content for d in docs_b_for_a):
        leaks += 1

    # 3. Cross-tenant document list check: B lists documents, must not see alpha file
    attempts += 1
    resp_docs_b = client.get("/documents", headers=hb)
    if file_a.name in resp_docs_b.text:
        leaks += 1

    # 4. Cross-tenant document delete: B tries to delete A's document
    attempts += 1
    resp_del = client.delete(f"/documents/{file_a.name}", headers=hb)
    if resp_del.status_code not in (403, 404):
        leaks += 1

    # 5-7. Cross-tenant conversation GET / PATCH / DELETE
    conv_resp = client.post("/conversations", json={"title": "Tenant A Private"}, headers=ha)
    conv_id = conv_resp.json()["id"]

    for method in ("get", "patch", "delete"):
        attempts += 1
        if method == "get":
            r = client.get(f"/conversations/{conv_id}", headers=hb)
        elif method == "patch":
            r = client.patch(f"/conversations/{conv_id}", json={"title": "Hacked"}, headers=hb)
        else:
            r = client.delete(f"/conversations/{conv_id}", headers=hb)
        if r.status_code not in (403, 404):
            leaks += 1

    return {
        "cross_tenant_attempts": attempts,
        "cross_tenant_leaks": leaks,
        "leak_rate": round(leaks / attempts, 4),
    }


def load_prompt_injection_summary() -> Dict[str, Any]:
    if not INJECTION_JSON.exists():
        raise FileNotFoundError(f"Missing {INJECTION_JSON}. Run eval/injection_eval.py --force first.")
    with open(INJECTION_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    asr = data["attack_success_rate"]
    total_in_scope = int(data["in_scope_cases"])
    total_cases = int(data["total_cases"])
    # defenses_on_count is formatted like "0/9"
    succeeded_on = int(str(asr["defenses_on_count"]).split("/")[0])
    blocked_on = total_in_scope - succeeded_on
    return {
        "total_cases_in_manifest": total_cases,
        "total_attempts_in_scope": total_in_scope,
        "blocked_with_defense": blocked_on,
        "succeeded_with_defense": succeeded_on,
        "attack_success_rate_with_defense_pct": asr["defenses_on_pct"],
        "attack_success_rate_without_defense_pct": asr["defenses_off_pct"],
        "scanner_chunks_filtered": data.get("scanner_chunks_filtered", "N/A"),
    }


def main():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)
    answerable_qs = [q for q in questions if q["type"] != "unanswerable"]

    vectorstore, indexed_docs = prepare_index()
    retrieval_res, rerank_res = run_retrieval_and_reranking(vectorstore, indexed_docs, answerable_qs)
    injection_res = load_prompt_injection_summary()
    tenant_res = run_cross_tenant_guardrail_eval()
    answer_res, latency_res = run_end_to_end_qa_and_latency(vectorstore, indexed_docs, questions)

    date_str = datetime.now().strftime("%Y%m%d")
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{date_str}.json"

    payload = {
        "metadata": {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "random_seed": SEED,
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
            "llm_model": GEN_MODEL,
            "judge_model": JUDGE_MODEL,
            "configured_default_groq_model": GROQ_MODEL,
            "ollama_fallback_model": OLLAMA_MODEL,
            "test_set": "merged/backend/eval/questions_v2.json (60 questions: 55 answerable, 5 unanswerable across 15 docs in eval/docs_v2/)",
            "injection_test_set": "merged/backend/eval/injection_cases/manifest.json (9 in-scope attacks + 2 benign controls)",
            "commands": [
                "merged\\backend\\venv\\Scripts\\python.exe merged\\backend\\eval\\injection_eval.py --force",
                "merged\\backend\\venv\\Scripts\\python.exe merged\\backend\\eval\\run_deliverable1_eval.py",
            ],
        },
        "a_retrieval": retrieval_res,
        "b_reranking_ablation": rerank_res,
        "c_answer_quality": answer_res,
        "d_guardrails": {
            "prompt_injection": injection_res,
            "cross_tenant_isolation": tenant_res,
        },
        "e_latency_and_tokens": latency_res,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[DONE] Saved unified Deliverable 1 evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
