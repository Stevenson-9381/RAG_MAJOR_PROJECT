"""
eval/compare.py — Compare new per-class eval results against eval/baseline.json.

Usage:
    python eval/compare.py <new_results.json> [baseline.json] [--markdown-out table.md]

Exits non-zero if:
  1. Any class accuracy drops by more than 2.0 percentage points vs baseline.
  2. Any question that passed in baseline now fails, naming the failing question(s).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def compare_results(new_data: Dict[str, Any], base_data: Dict[str, Any]) -> tuple[str, List[str]]:
    base_classes = base_data.get("per_class_accuracy", {})
    new_classes = new_data.get("per_class_accuracy", {})

    lines = [
        "| Class | Baseline | Current | Delta | Status |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    failures: List[str] = []

    all_classes = sorted(set(base_classes.keys()) | set(new_classes.keys()))
    for cls in all_classes:
        b_info = base_classes.get(cls, {})
        n_info = new_classes.get(cls, {})
        b_acc = float(b_info.get("accuracy_pct", 0.0))
        n_acc = float(n_info.get("accuracy_pct", 0.0))
        delta = round(n_acc - b_acc, 2)
        b_str = f"{b_info.get('passed', 0)}/{b_info.get('total', 0)} ({b_acc:.2f}%)"
        n_str = f"{n_info.get('passed', 0)}/{n_info.get('total', 0)} ({n_acc:.2f}%)"
        status = "PASS"
        if cls == "unanswerable_plausible":
            status = "baseline unreliable"
        elif cls in base_classes and cls in new_classes and delta < -2.0:
            status = "FAIL (>2pt drop)"
            failures.append(f"Class '{cls}' dropped by {abs(delta):.2f} points ({b_acc:.2f}% -> {n_acc:.2f}%)")
        lines.append(f"| `{cls}` | {b_str} | {n_str} | {delta:+.2f}% | {status} |")

    base_q_map = {q["id"]: q for q in base_data.get("per_question", [])}
    new_q_map = {q["id"]: q for q in new_data.get("per_question", [])}

    base_ids = set(base_q_map.keys())
    new_ids = set(new_q_map.keys())
    missing_ids = sorted(base_ids - new_ids)
    extra_ids = sorted(new_ids - base_ids)
    if missing_ids or extra_ids:
        failures.append(
            f"Question ID set mismatch between baseline and current: "
            f"missing_from_current={missing_ids}, extra_in_current={extra_ids}"
        )

    regressed: List[str] = []
    for qid, b_q in sorted(base_q_map.items()):
        if b_q.get("passed") and qid in new_q_map and not new_q_map[qid].get("passed"):
            q_cls = new_q_map[qid].get("class", b_q.get("class", "unknown"))
            q_text = new_q_map[qid].get("question", "")
            msg = f"Question ID {qid} [{q_cls}] regressed (passed in baseline, failed now): {q_text}"
            regressed.append(msg)
            failures.append(msg)

    table_md = "\n".join(lines)
    if missing_ids or extra_ids:
        table_md += f"\n\n**Question ID mismatch:** missing_from_current={missing_ids}, extra_in_current={extra_ids}"
    if regressed:
        table_md += "\n\n**Regressed questions:**\n" + "\n".join(f"- {r}" for r in regressed)
    return table_md, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare eval results against baseline.")
    parser.add_argument("new_results", help="Path to new eval results JSON.")
    parser.add_argument(
        "baseline",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "baseline.json"),
        help="Path to baseline.json.",
    )
    parser.add_argument("--markdown-out", default=None, help="Optional path to write markdown table.")
    args = parser.parse_args()

    with open(args.new_results, "r", encoding="utf-8") as f:
        new_data = json.load(f)
    with open(args.baseline, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    table_md, failures = compare_results(new_data, base_data)
    print("\n" + table_md + "\n")

    if args.markdown_out:
        Path(args.markdown_out).write_text(table_md + "\n", encoding="utf-8")

    if failures:
        print("COMPARISON FAILED:")
        for f_msg in failures:
            print(f"  - {f_msg}")
        return 1

    print("COMPARISON PASSED: no class dropped >2 points and no baseline-passing question regressed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
