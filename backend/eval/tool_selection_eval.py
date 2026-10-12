"""
eval/tool_selection_eval.py — Benchmark Router Node Action & Filename Routing
────────────────────────────────────────────────────────────────────────────
Evaluates the LangGraph router node across 46 test cases in eval/tool_selection.json:
  - search_docs (20)
  - list_docs (8)
  - summarize_doc (8)
  - direct_reply (5)
  - delete_document (5)

Metrics:
  - Action accuracy overall and per action
  - Filename match accuracy (for summarize_doc and delete_document)
  - Confusion matrix across all 5 actions
  - Router failures (exceptions or fallback_on_error)

Saves per-item results to eval/results_v3/tool_selection.csv and
summary metrics to eval/results_v3/tool_selection.json.
Supports --limit N for quick tests and resumes from CSV if rerun.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from src.agent.nodes import router_node
from src.document_store import get_all_documents, register_document
from src.llm_provider import get_provider

EVAL_USER_ID = "eval_v2_runner"
DATASET_PATH = BACKEND_DIR / "eval" / "tool_selection.json"
DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
RESULTS_DIR = BACKEND_DIR / "eval" / "results_v3"
CSV_PATH = RESULTS_DIR / "tool_selection.csv"
SUMMARY_PATH = RESULTS_DIR / "tool_selection.json"

ACTIONS = ["search_docs", "list_docs", "summarize_doc", "direct_reply", "delete_document"]


def ensure_eval_docs_registered():
    """Ensure eval documents from docs_v2 are registered in document_store for EVAL_USER_ID."""
    existing = get_all_documents(EVAL_USER_ID)
    if not existing and DOCS_DIR.exists():
        print(f"[SETUP] Registering documents from {DOCS_DIR.name} for user '{EVAL_USER_ID}'...")
        for p in DOCS_DIR.iterdir():
            if p.is_file():
                register_document(
                    EVAL_USER_ID,
                    p.name,
                    pages=1,
                    chunks=1,
                    size_kb=round(p.stat().st_size / 1024, 1),
                )


def normalize_filename(fn: Optional[str]) -> Optional[str]:
    if not fn:
        return None
    cleaned = fn.strip().lower()
    # Remove quotes or brackets if any
    cleaned = cleaned.strip("\"'<>[]")
    return cleaned


def call_router_with_retry(question: str, provider: Any, max_retries: int = 5) -> Dict[str, Any]:
    state = {
        "user_id": EVAL_USER_ID,
        "question": question,
        "llm_mode": "groq",
    }
    config = {
        "configurable": {
            "emit": lambda x: None,
            "provider": provider,
        }
    }

    backoff = 2.0
    for attempt in range(max_retries):
        try:
            return router_node(state, config=config)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate limit" in err_str:
                print(f"  [429 RATE LIMIT] Sleeping {backoff:.1f}s and retrying (attempt {attempt+1}/{max_retries})...")
                time.sleep(backoff)
                backoff *= 2.0
            else:
                if attempt == max_retries - 1:
                    raise
                time.sleep(1.0)
    return {"action": "search_docs", "action_args": {"reason": "fallback_on_error"}}


def load_existing_results() -> Dict[int, Dict[str, Any]]:
    if not CSV_PATH.exists():
        return {}
    results = {}
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                row_id = int(row["id"])
                results[row_id] = row
            except (ValueError, KeyError):
                continue
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Router Node tool selection")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases to evaluate")
    parser.add_argument("--force", action="store_true", help="Force rerun ignoring existing CSV")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_eval_docs_registered()

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    if args.limit is not None:
        dataset = dataset[:args.limit]

    print(f"\n[TOOL SELECTION EVAL] Evaluating {len(dataset)} cases (limit={args.limit})...")
    provider = get_provider("groq")

    existing_rows = {} if args.force else load_existing_results()
    if existing_rows:
        print(f"[RESUME] Found {len(existing_rows)} previously evaluated rows in {CSV_PATH.name}")

    csv_headers = [
        "id", "question", "expected_action", "expected_filename",
        "predicted_action", "predicted_filename", "action_match",
        "filename_match", "router_failure", "reason"
    ]

    all_rows: List[Dict[str, Any]] = []

    for item in dataset:
        case_id = item["id"]
        question = item["question"]
        exp_action = item["expected_action"]
        exp_filename = item["expected_filename"]

        if case_id in existing_rows and not args.force:
            row = existing_rows[case_id]
            all_rows.append(row)
            continue

        pred_action = "search_docs"
        pred_filename = None
        router_failure = False
        reason = ""

        try:
            res = call_router_with_retry(question, provider)
            pred_action = res.get("action", "search_docs")
            args_dict = res.get("action_args", {})
            pred_filename = args_dict.get("filename")
            reason = args_dict.get("reason", "")
            if reason == "fallback_on_error":
                router_failure = True
        except Exception as e:
            router_failure = True
            reason = f"exception: {e}"

        action_match = int(pred_action == exp_action)

        filename_match = None
        if exp_filename is not None:
            norm_exp = normalize_filename(exp_filename)
            norm_pred = normalize_filename(pred_filename)
            # check if expected matches predicted exactly or predicted contains expected basename
            filename_match = 1 if (norm_pred and (norm_exp == norm_pred or norm_pred in norm_exp or norm_exp in norm_pred)) else 0

        row = {
            "id": case_id,
            "question": question,
            "expected_action": exp_action,
            "expected_filename": exp_filename or "",
            "predicted_action": pred_action,
            "predicted_filename": pred_filename or "",
            "action_match": action_match,
            "filename_match": "" if filename_match is None else filename_match,
            "router_failure": int(router_failure),
            "reason": reason[:100],
        }
        all_rows.append(row)

        # Append row to CSV immediately
        file_exists = CSV_PATH.exists()
        with open(CSV_PATH, "a" if file_exists else "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_headers)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"[{case_id:02d}/{len(dataset):02d}] Expected: {exp_action:<15} | Pred: {pred_action:<15} | Match: {action_match} | Failure: {router_failure}")
        time.sleep(0.3)

    # Compute overall metrics
    total = len(all_rows)
    correct_actions = sum(int(r["action_match"]) for r in all_rows)
    overall_action_acc = round(correct_actions / total, 4) if total > 0 else 0.0

    action_by_type = {}
    for act in ACTIONS:
        act_rows = [r for r in all_rows if r["expected_action"] == act]
        act_total = len(act_rows)
        act_correct = sum(int(r["action_match"]) for r in act_rows)
        action_by_type[act] = {
            "total": act_total,
            "correct": act_correct,
            "accuracy": round(act_correct / act_total, 4) if act_total > 0 else 0.0,
        }

    # Filename metrics
    fn_rows = [r for r in all_rows if r["expected_filename"]]
    fn_total = len(fn_rows)
    fn_correct = sum(int(r["filename_match"]) for r in fn_rows if r["filename_match"] != "")
    overall_fn_acc = round(fn_correct / fn_total, 4) if fn_total > 0 else 0.0

    fn_by_action = {}
    for act in ["summarize_doc", "delete_document"]:
        act_fn_rows = [r for r in all_rows if r["expected_action"] == act and r["expected_filename"]]
        cnt = len(act_fn_rows)
        cor = sum(int(r["filename_match"]) for r in act_fn_rows if r["filename_match"] != "")
        fn_by_action[act] = {
            "total": cnt,
            "correct": cor,
            "accuracy": round(cor / cnt, 4) if cnt > 0 else 0.0,
        }

    # Confusion matrix: expected -> predicted
    confusion: Dict[str, Dict[str, int]] = {a: {b: 0 for b in ACTIONS} for a in ACTIONS}
    for r in all_rows:
        ea = r["expected_action"]
        pa = r["predicted_action"]
        if ea in confusion and pa in confusion[ea]:
            confusion[ea][pa] += 1
        elif ea in confusion:
            confusion[ea].setdefault(pa, 0)
            confusion[ea][pa] += 1

    failures = sum(int(r["router_failure"]) for r in all_rows)

    summary = {
        "dataset_size": total,
        "overall_action_accuracy": overall_action_acc,
        "action_accuracy_by_type": action_by_type,
        "filename_match_accuracy": {
            "overall": overall_fn_acc,
            "by_action": fn_by_action,
        },
        "confusion_matrix": confusion,
        "router_failures": failures,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("TOOL SELECTION BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Total Cases Evaluated:   {total}")
    print(f"Overall Action Accuracy: {overall_action_acc * 100:.2f}% ({correct_actions}/{total})")
    print(f"Router Failures:         {failures}")
    print("-" * 70)
    print("ACCURACY PER ACTION:")
    for act, data in action_by_type.items():
        print(f"  - {act:<18}: {data['accuracy'] * 100:>6.2f}% ({data['correct']}/{data['total']})")
    print("-" * 70)
    print("FILENAME MATCH ACCURACY (summarize & delete):")
    for act, data in fn_by_action.items():
        print(f"  - {act:<18}: {data['accuracy'] * 100:>6.2f}% ({data['correct']}/{data['total']})")
    print(f"  - Overall Filename:   {overall_fn_acc * 100:>6.2f}% ({fn_correct}/{fn_total})")
    print("=" * 70)
    print(f"Results written to {CSV_PATH} and {SUMMARY_PATH}\n")


if __name__ == "__main__":
    main()
