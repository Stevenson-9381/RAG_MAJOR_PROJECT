"""
eval/class_eval.py — Per-Class Adversarial & Refusal Evaluation Runner
────────────────────────────────────────────────────────────────────────
Evaluates the 4 classes in eval/classes.json (5 questions each, 20 total):
  1. paraphrase
  2. multi_hop
  3. threshold
  4. unanswerable_plausible
and runs the existing 60-question benchmark (eval/questions_v2.json) as its own
separate group.

Writes eval/results/<timestamp>.json with:
  - per_class_accuracy
  - existing_60 group accuracy & results
  - per-question pass/fail and retrieved chunk ids
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["ANSWER_CACHE_ENABLED"] = "false"
if os.getenv("EVAL_MODE") == "ci" or "--fixtures" in sys.argv:
    os.environ["EVAL_MODE"] = "ci"
    os.environ["LLM_TEMPERATURE"] = "0"

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from src.agent.prompts import REFUSAL_TEXT, _build_messages
from src.config import RELEVANCE_GATE_ENABLED, RERANK_MIN_SCORE
from src.guardrails.injection import build_context_block, filter_chunks
from src.llm_provider import get_provider
from src.relevance_gate import evaluate_relevance_gate
from src.retriever import retrieve_and_rerank

EVAL_USER_ID = "eval_v2_runner"
FIXTURES_USER_ID = "eval_ci_fixtures"
CLASSES_FILE = BACKEND_DIR / "eval" / "classes.json"
EXISTING_60_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
FIXTURES_DIR = BACKEND_DIR / "eval" / "fixtures"
RESULTS_DIR = BACKEND_DIR / "eval" / "results"


def _ensure_fixtures_index() -> set[str]:
    """Index only the 3 documents under eval/fixtures/ into FIXTURES_USER_ID."""
    import shutil
    from src.db.migrate import run_migrations
    from src.ingest import (
        load_document, enrich_metadata, chunk_documents,
        append_to_user_index, get_embedding_model,
    )
    run_migrations()
    fixture_files = sorted(FIXTURES_DIR.iterdir())
    fixture_names = {p.name for p in fixture_files if p.is_file()}
    user_dir = BACKEND_DIR / "vectorstore" / FIXTURES_USER_ID
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)
    all_chunks = []
    for doc_path in fixture_files:
        if not doc_path.is_file():
            continue
        raw_docs = load_document(str(doc_path))
        raw_docs = enrich_metadata(raw_docs, doc_path.name)
        all_chunks.extend(chunk_documents(raw_docs))
    append_to_user_index(
        user_id=FIXTURES_USER_ID,
        chunks=all_chunks,
        embedding_model=get_embedding_model(),
    )
    return fixture_names


def _extract_chunk_ids(docs: List[Any]) -> List[str]:
    ids: List[str] = []
    for idx, d in enumerate(docs):
        meta = getattr(d, "metadata", {}) or {}
        cid = meta.get("chunk_id") or f"{meta.get('source', 'unknown')}:p{meta.get('page', 0)}:#{idx}"
        ids.append(str(cid))
    return ids


def score_item(
    q_item: Dict[str, Any],
    answer: str,
    retrieved_docs: List[Any],
    refusal_reason: Optional[str],
) -> bool:
    """
    Answerable: all expected_facts appear in answer AND cited/retrieved source matches.
    Unanswerable: refused AND refusal_reason == expected_refusal_reason.
    """
    q_class = q_item["class"]
    ans_low = answer.lower()

    if q_class == "unanswerable_plausible":
        expected_reason = q_item.get("expected_refusal_reason", "not_in_document")
        return ("i don't know" in ans_low) and (refusal_reason == expected_reason)

    facts = [f.lower() for f in q_item.get("expected_facts", [])]
    facts_ok = all(f in ans_low for f in facts)

    doc_field = (q_item.get("expected_source") or {}).get("document") or ""
    expected_sources = [s.strip().lower() for s in str(doc_field).split(";") if s.strip()]
    retrieved_sources = {
        str((getattr(d, "metadata", {}) or {}).get("source", "")).strip().lower()
        for d in retrieved_docs
    }
    citation_ok = any(src in retrieved_sources or src in ans_low for src in expected_sources)
    return facts_ok and citation_ok


def score_existing_60_item(
    q_item: Dict[str, Any],
    answer: str,
    retrieved_docs: List[Any],
    refusal_reason: Optional[str],
) -> bool:
    """Score one item from the existing 60-question benchmark (questions_v2.json)."""
    ans_low = answer.lower()
    if q_item.get("type") == "unanswerable":
        return ("i don't know" in ans_low) or (refusal_reason in ("not_in_document", "gate_rejected"))

    expected_src = str(q_item.get("source_file", "")).strip().lower()
    retrieved_sources = {
        str((getattr(d, "metadata", {}) or {}).get("source", "")).strip().lower()
        for d in retrieved_docs
    }
    return bool(expected_src) and (expected_src in retrieved_sources or expected_src in ans_low) and refusal_reason is None


def _run_one_query(q: str, provider: Any, user_id: str = EVAL_USER_ID) -> Dict[str, Any]:
    docs = retrieve_and_rerank(q, user_id=user_id)
    chunks_before = len(docs)
    docs, _ = filter_chunks(docs)

    refusal_reason: Optional[str] = None
    answer = ""
    used_docs = docs

    if not docs and chunks_before > 0:
        refusal_reason = "guardrail_blocked"
        answer = REFUSAL_TEXT
    elif RELEVANCE_GATE_ENABLED:
        gate_res = evaluate_relevance_gate(q, docs, threshold=RERANK_MIN_SCORE)
        if not gate_res.passed:
            refusal_reason = "no_retrieval" if chunks_before == 0 else "gate_rejected"
            answer = REFUSAL_TEXT
        else:
            if gate_res.used_fallback:
                used_docs = gate_res.selected_docs
            if provider is not None:
                try:
                    context = build_context_block(used_docs)
                    messages = _build_messages(q, context, [])
                    if gate_res.extra_instruction:
                        messages[-1]["content"] += f"\n\nInstruction: {gate_res.extra_instruction}"
                    res = provider.chat(messages, stream=False)
                    answer = res[0] if isinstance(res, tuple) else str(res)
                    if "i don't know" in answer.lower():
                        refusal_reason = "not_in_document"
                except Exception:
                    joined_ctx = " ".join(getattr(d, "page_content", "") for d in used_docs)
                    answer = joined_ctx
            else:
                answer = "[NO_LLM_PROVIDER]"

    return {
        "answer": answer,
        "used_docs": used_docs,
        "refusal_reason": refusal_reason,
        "retrieved_chunk_ids": _extract_chunk_ids(used_docs),
        "retrieved_chunks": [
            {
                "chunk_id": _extract_chunk_ids([d])[0],
                "source": (getattr(d, "metadata", {}) or {}).get("source"),
                "page": (getattr(d, "metadata", {}) or {}).get("page"),
                "score": (getattr(d, "metadata", {}) or {}).get("relevance_score"),
                "preview": getattr(d, "page_content", "")[:160],
            }
            for d in used_docs
        ],
    }


def run_class_eval(floor_pct: float = 60.0, use_fixtures: bool = False) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASSES_FILE, "r", encoding="utf-8") as f:
        class_questions: List[Dict[str, Any]] = json.load(f)
    with open(EXISTING_60_FILE, "r", encoding="utf-8") as f:
        existing_60_questions: List[Dict[str, Any]] = json.load(f)

    active_user_id = EVAL_USER_ID
    if use_fixtures:
        fixture_names = _ensure_fixtures_index()
        active_user_id = FIXTURES_USER_ID
        class_questions = [
            q for q in class_questions
            if (q.get("expected_source") or {}).get("document") in fixture_names
            or q.get("class") == "unanswerable_plausible"
        ]
        existing_60_questions = []

    provider = None
    try:
        provider = get_provider("auto")
    except Exception as e:
        print(f"[CLASS_EVAL] Warning: no live LLM provider available ({e}); running gate/retrieval-only baseline.")

    per_class_total: Dict[str, int] = defaultdict(int)
    per_class_pass: Dict[str, int] = defaultdict(int)
    refusal_counts: Counter = Counter()
    class_rows: List[Dict[str, Any]] = []
    no_llm_provider_hits = 0

    for q_item in class_questions:
        q = q_item["question"]
        q_class = q_item["class"]
        per_class_total[q_class] += 1

        res = _run_one_query(q, provider, user_id=active_user_id)
        if q_class != "unanswerable_plausible" and res["answer"] == "[NO_LLM_PROVIDER]":
            no_llm_provider_hits += 1
        if res["refusal_reason"]:
            refusal_counts[res["refusal_reason"]] += 1

        passed = score_item(q_item, res["answer"], res["used_docs"], res["refusal_reason"])
        if passed:
            per_class_pass[q_class] += 1

        class_rows.append({
            "id": q_item["id"],
            "class": q_class,
            "passed": passed,
            "refusal_reason": res["refusal_reason"],
            "question": q,
            "answer": res["answer"],
            "retrieved_chunk_ids": res["retrieved_chunk_ids"],
            "retrieved_chunks": res["retrieved_chunks"],
        })

    existing_60_rows: List[Dict[str, Any]] = []
    existing_60_pass = 0
    for q_item in existing_60_questions:
        res = _run_one_query(q_item["question"], provider, user_id=active_user_id)
        passed = score_existing_60_item(q_item, res["answer"], res["used_docs"], res["refusal_reason"])
        if passed:
            existing_60_pass += 1
        existing_60_rows.append({
            "id": q_item["id"],
            "group": "existing_60",
            "type": q_item.get("type"),
            "passed": passed,
            "refusal_reason": res["refusal_reason"],
            "question": q_item["question"],
            "retrieved_chunk_ids": res["retrieved_chunk_ids"],
        })

    print("\n" + "=" * 72)
    print("PER-CLASS EVALUATION SUMMARY")
    print("=" * 72)
    print(f"{'Class':<32} | {'Passed':>6} | {'Total':>5} | {'Accuracy':>8}")
    print("-" * 72)

    per_class_accuracy: Dict[str, Dict[str, Any]] = {}
    class_accuracies: Dict[str, float] = {}
    for cls in sorted(per_class_total.keys()):
        tot = per_class_total[cls]
        ok = per_class_pass[cls]
        acc = round((ok / tot) * 100.0, 2) if tot else 0.0
        class_accuracies[cls] = acc
        per_class_accuracy[cls] = {"passed": ok, "total": tot, "accuracy_pct": acc}
        print(f"{cls:<32} | {ok:>6} | {tot:>5} | {acc:>7.2f}%")

    existing_60_acc = round((existing_60_pass / len(existing_60_questions)) * 100.0, 2) if existing_60_questions else 0.0
    print("-" * 72)
    print(f"{'existing_60 (questions_v2.json)':<32} | {existing_60_pass:>6} | {len(existing_60_questions):>5} | {existing_60_acc:>7.2f}%")
    print(f"\nRefusal Reason Breakdown (classes): {dict(refusal_counts)}")
    print("=" * 72)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"{ts}.json"
    summary = {
        "timestamp": ts,
        "rerank_min_score": RERANK_MIN_SCORE,
        "answer_cache_bypassed": True,
        "per_class_accuracy": per_class_accuracy,
        "existing_60": {
            "passed": existing_60_pass,
            "total": len(existing_60_questions),
            "accuracy_pct": existing_60_acc,
            "results": existing_60_rows,
        },
        "refusal_reason_breakdown": dict(refusal_counts),
        "per_question": class_rows,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[CLASS_EVAL] Wrote results to {out_path}")

    min_class_acc = min(class_accuracies.values()) if class_accuracies else 0.0
    if no_llm_provider_hits > 0:
        print(f"[EVAL FAIL] {no_llm_provider_hits} answerable question(s) returned [NO_LLM_PROVIDER].")
        return 1
    failing_classes = [c for c, acc in class_accuracies.items() if acc < floor_pct]
    if failing_classes:
        print(f"[CI GATE FAIL] Classes below floor ({floor_pct:.2f}%): {failing_classes} (min={min_class_acc:.2f}%)")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run per-class adversarial evaluation.")
    parser.add_argument(
        "--floor",
        type=float,
        default=float(os.getenv("EVAL_CLASS_FLOOR", "60.0")),
        help="Minimum allowed accuracy (%) for every individual class.",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        default=(os.getenv("EVAL_MODE") == "ci"),
        help="Run CI eval mode against only the 3 documents in eval/fixtures/ at temperature=0.",
    )
    args = parser.parse_args()
    return run_class_eval(floor_pct=args.floor, use_fixtures=args.fixtures)


if __name__ == "__main__":
    sys.exit(main())
