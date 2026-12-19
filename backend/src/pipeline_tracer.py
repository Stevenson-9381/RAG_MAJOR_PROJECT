"""
src/pipeline_tracer.py — Reusable S1-S11 Pipeline Stage Tracer
───────────────────────────────────────────────────────────────
Permanent debug mode that traces a single question through every RAG stage:
  S1  Parsing/extraction (page text containing ground-truth fact)
  S2  Chunking (chunks holding the fact; flags split/cut facts)
  S3  Indexing (dense + BM25; checks text & numeric forms)
  S4  Query understanding (original query + any rewrites)
  S5  Retrieval (rank of answer chunk in dense, BM25, and fused lists)
  S6  Reranking (CrossEncoder score and rank of answer chunk)
  S7  Gate (decision, threshold, scale)
  S8  Guardrail (hits: rule, span, chunk_id)
  S9  Context assembly (exact chunks sent to generator)
  S10 Generation (prompt + raw model output, when call_llm=True)
  S11 Post-check (system prompt leak check, refusal_reason, citations)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS

from src.agent.prompts import _build_messages
from src.config import (
    FINAL_CONTEXT_K,
    INJECTION_DEFENSE_ENABLED,
    RELEVANCE_GATE_ENABLED,
    RERANK_MIN_SCORE,
    RERANKING_ENABLED,
    RETRIEVAL_CANDIDATES,
)
from src.guardrails.injection import build_context_block, filter_chunks, scan_text_detailed
from src.guardrails.output import find_system_prompt_leak
from src.ingest import get_embedding_model
from src.query_rewriter import rewrite_query
from src.relevance_gate import evaluate_relevance_gate
from src.retriever import _get_cross_encoder, get_hybrid_retriever, get_user_index_path
from src.schemas.answer import build_answer_payload
from src.text_norm import normalize_numbers_and_units


def _doc_key(doc: Any) -> str:
    return hashlib.sha256((getattr(doc, "page_content", "") or "").strip().encode("utf-8")).hexdigest()[:12]


def _matches_fact(text: str, fact: str, alt_tokens: Optional[List[str]] = None) -> bool:
    norm_text = re.sub(r"\s+", " ", text).lower()
    if fact and re.sub(r"\s+", " ", fact).lower() in norm_text:
        return True
    if alt_tokens:
        return all(tok.lower() in norm_text for tok in alt_tokens)
    return False


def trace_question(
    question: str,
    user_id: str,
    ground_truth_fact: str = "",
    alt_fact_tokens: Optional[List[str]] = None,
    provider: Any = None,
    call_llm: bool = False,
    use_rewrite: bool = False,
) -> Dict[str, Any]:
    """Run a full S1-S11 diagnostic trace for a single question."""
    trace: Dict[str, Any] = {"question": question, "ground_truth_fact": ground_truth_fact}

    # Load user's FAISS store directly to inspect S1-S3
    index_path = get_user_index_path(user_id)
    emb = get_embedding_model()
    vs = FAISS.load_local(index_path, emb, allow_dangerous_deserialization=True)
    all_chunks = list(vs.docstore._dict.values())

    # S1: Reconstruct page text from chunks
    pages: Dict[Any, List[str]] = {}
    for d in all_chunks:
        p = (d.metadata or {}).get("page", 0)
        pages.setdefault(p, []).append(d.page_content)
    s1_pages = [
        p for p, texts in pages.items()
        if _matches_fact("\n".join(texts), ground_truth_fact, alt_fact_tokens)
    ] if (ground_truth_fact or alt_fact_tokens) else []
    trace["S1"] = {
        "total_pages": len(pages),
        "fact_found_on_pages": s1_pages,
        "survived_extraction": bool(s1_pages) if (ground_truth_fact or alt_fact_tokens) else None,
    }

    # S2: Chunks holding the fact; check if split
    fact_chunks = [
        (i, d) for i, d in enumerate(all_chunks)
        if _matches_fact(d.page_content, ground_truth_fact, alt_fact_tokens)
    ] if (ground_truth_fact or alt_fact_tokens) else []
    fact_chunk_keys = {_doc_key(d) for _, d in fact_chunks}
    split_flag = (len(s1_pages) > 0 and len(fact_chunks) == 0)
    trace["S2"] = {
        "total_chunks": len(all_chunks),
        "fact_chunk_indices": [i for i, _ in fact_chunks],
        "fact_split_or_cut": split_flag,
    }

    # S3: Numeric vs word form check in indexed chunks (with number/unit normalization)
    digits_in_q = re.findall(r"\b\d+(?:\.\d+)?\b", normalize_numbers_and_units(question))
    digits_in_chunks = any(
        any(num in normalize_numbers_and_units(d.page_content) for num in digits_in_q)
        for _, d in fact_chunks
    ) if digits_in_q and fact_chunks else None
    trace["S3"] = {
        "query_digits": digits_in_q,
        "digits_present_in_fact_chunks": digits_in_chunks,
    }

    # S4: Query understanding
    queries = [question]
    if use_rewrite and provider is not None:
        queries = rewrite_query(question, provider)
    trace["S4"] = {"queries_used": queries}

    # S5: Dense, BM25, and fused ranks
    k = RETRIEVAL_CANDIDATES if RERANKING_ENABLED else 4
    bm25 = BM25Retriever.from_documents(
        all_chunks,
        preprocess_func=lambda text: normalize_numbers_and_units(text).lower().split(),
    )
    bm25.k = k
    faiss_ret = vs.as_retriever(search_type="similarity", search_kwargs={"k": k})

    dense_docs = faiss_ret.invoke(question)
    bm25_docs = bm25.invoke(question)
    hybrid = get_hybrid_retriever(user_id)
    fused_docs = []
    seen = set()
    for q in queries:
        for d in hybrid.invoke(q):
            dk = _doc_key(d)
            if dk not in seen:
                seen.add(dk)
                fused_docs.append(d)

    def _first_rank(doc_list: List[Any]) -> Optional[int]:
        for idx, d in enumerate(doc_list, 1):
            if _doc_key(d) in fact_chunk_keys:
                return idx
        return None

    trace["S5"] = {
        "dense_rank": _first_rank(dense_docs),
        "bm25_rank": _first_rank(bm25_docs),
        "fused_rank": _first_rank(fused_docs),
        "fused_pool_size": len(fused_docs),
    }

    # S6: Reranking
    ce = _get_cross_encoder()
    if fused_docs:
        scores = [float(s) for s in ce.predict([(question, d.page_content) for d in fused_docs])]
        scored = sorted(zip(fused_docs, scores), key=lambda x: x[1], reverse=True)
        for d, sc in scored:
            d.metadata["relevance_score"] = round(sc, 4)
        top_k_docs = [d for d, _ in scored[:FINAL_CONTEXT_K]]
        fact_rerank_rank = None
        fact_rerank_score = None
        for r_idx, (d, sc) in enumerate(scored, 1):
            if _doc_key(d) in fact_chunk_keys:
                fact_rerank_rank = r_idx
                fact_rerank_score = round(sc, 4)
                break
        best_score = round(scored[0][1], 4)
    else:
        scored = []
        top_k_docs = []
        fact_rerank_rank = None
        fact_rerank_score = None
        best_score = None

    trace["S6"] = {
        "best_score": best_score,
        "fact_rerank_rank": fact_rerank_rank,
        "fact_rerank_score": fact_rerank_score,
        "kept_in_top_k": (fact_rerank_rank is not None and fact_rerank_rank <= FINAL_CONTEXT_K),
    }

    # S7: Gate
    gate_res = evaluate_relevance_gate(question, top_k_docs, threshold=RERANK_MIN_SCORE) if RELEVANCE_GATE_ENABLED else None
    gate_passed = gate_res.passed if gate_res is not None else True
    trace["S7"] = {
        "enabled": RELEVANCE_GATE_ENABLED,
        "threshold": RERANK_MIN_SCORE,
        "scale": "raw_cross_encoder_logit",
        "decision": "PASS" if gate_passed else "REJECT",
    }

    # S8: Guardrail
    guard_hits = []
    for idx, d in enumerate(top_k_docs):
        matches = scan_text_detailed(d.page_content)
        if matches:
            guard_hits.append({
                "chunk_id": (d.metadata or {}).get("chunk_id") or f"idx:{idx}",
                "matches": matches,
            })
    kept_docs, _ = filter_chunks(top_k_docs) if INJECTION_DEFENSE_ENABLED else (top_k_docs, [])
    trace["S8"] = {"guardrail_hits": guard_hits, "chunks_after_guardrail": len(kept_docs)}

    # S9: Context assembly
    context_str = build_context_block(kept_docs)
    trace["S9"] = {
        "sent_chunks_count": len(kept_docs),
        "fact_in_sent_chunks": any(_doc_key(d) in fact_chunk_keys for d in kept_docs),
    }

    # S10 & S11: Generation + Post-check
    if call_llm and provider is not None and gate_passed and kept_docs:
        messages = _build_messages(question, context_str, [])
        res = provider.chat(messages, stream=False)
        raw_ans = res[0] if isinstance(res, tuple) else str(res)
        leak = find_system_prompt_leak(raw_ans)
        payload = build_answer_payload(raw_ans, [], provider.name)
        trace["S10"] = {"raw_output": raw_ans}
        trace["S11"] = {"leak": leak, "refused": payload.refused}
    else:
        trace["S10"] = {"raw_output": None}
        trace["S11"] = {"leak": None, "refused": not gate_passed}

    # Determine first failing stage for answerable questions
    first_fail = "OK"
    if ground_truth_fact or alt_fact_tokens:
        if not trace["S1"]["survived_extraction"]:
            first_fail = "S1"
        elif trace["S2"]["fact_split_or_cut"]:
            first_fail = "S2"
        elif not trace["S5"]["fused_rank"]:
            first_fail = "S5"
        elif not trace["S6"]["kept_in_top_k"]:
            first_fail = "S6"
        elif not gate_passed:
            first_fail = "S7"
        elif not trace["S9"]["fact_in_sent_chunks"]:
            first_fail = "S8/S9"
        elif call_llm and trace["S11"]["refused"]:
            first_fail = "S10"
    trace["first_failing_stage"] = first_fail
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace a question through S1-S11.")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--fact", default="")
    args = parser.parse_args()
    out = trace_question(args.question, args.user_id, ground_truth_fact=args.fact)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
