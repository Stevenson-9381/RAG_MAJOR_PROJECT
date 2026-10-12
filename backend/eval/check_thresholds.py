"""
eval/check_thresholds.py — Automated Evaluation Quality Gate
────────────────────────────────────────────────────────────
Validates evaluation results against thresholds defined in eval/thresholds.json.
Prints a Markdown summary table, writes to $GITHUB_STEP_SUMMARY if present,
and exits with status code 1 if any threshold is violated.

Usage:
  python eval/check_thresholds.py [--group retrieval|llm] [--thresholds eval/thresholds.json]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_nested_value(data: Dict[str, Any], path: str) -> Any:
    """Traverse a dictionary using dot notation or direct key lookup."""
    if path in data:
        return data[path]

    parts = path.split(".")
    curr: Any = data
    for part in parts:
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        else:
            raise KeyError(f"Key '{part}' not found in nested dictionary for path '{path}'")
    return curr


def evaluate_metric(
    entry: Dict[str, Any], base_dir: Path
) -> Tuple[str, Any, float, str, str]:
    """
    Evaluates a single threshold entry.
    Returns (metric, value, threshold, direction, status).
    """
    metric_name = entry["metric"]
    result_file_rel = entry["result_file"]
    json_path = entry["json_path"]
    direction = entry.get("direction", "min").lower()
    threshold = float(entry["threshold"])

    result_file = base_dir / result_file_rel
    if not result_file.exists():
        raise FileNotFoundError(f"Result file not found: {result_file}")

    with open(result_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_value = get_nested_value(data, json_path)
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
    else:
        try:
            val = float(raw_value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Value '{raw_value}' for metric '{metric_name}' is not numeric") from exc

    if direction == "min":
        passed = val >= threshold
    elif direction == "max":
        passed = val <= threshold
    else:
        raise ValueError(f"Invalid direction '{direction}' for metric '{metric_name}'")

    status = "PASS" if passed else "FAIL"
    return (metric_name, val, threshold, direction, status)


def build_markdown_table(results: List[Tuple[str, Any, float, str, str]], group: Optional[str]) -> str:
    """Formats verification results into a GitHub-compatible markdown table."""
    title = f"### Evaluation Quality Gate Results ({group.upper() if group else 'ALL'})"
    lines = [
        title,
        "",
        "| Metric | Value | Threshold | Direction | Status |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for metric, val, thresh, direction, status in results:
        status_badge = "PASS" if status == "PASS" else "FAIL"
        val_str = f"{val:.4f}" if isinstance(val, float) and not val.is_integer() else f"{val}"
        thresh_str = f"{thresh:.4f}" if isinstance(thresh, float) and not thresh.is_integer() else f"{thresh}"
        dir_str = ">=" if direction == "min" else "<="
        lines.append(f"| {metric} | `{val_str}` | `{dir_str} {thresh_str}` | `{direction}` | {status_badge} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check evaluation thresholds.")
    parser.add_argument("--group", type=str, choices=["retrieval", "llm"], default=None, help="Evaluation group to check")
    parser.add_argument("--thresholds", type=str, default="eval/thresholds.json", help="Path to thresholds.json")
    parser.add_argument("--base-dir", type=str, default=".", help="Base directory for resolving relative paths")
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    thresholds_path = Path(args.thresholds)
    if not thresholds_path.is_absolute():
        thresholds_path = base_dir / thresholds_path

    if not thresholds_path.exists():
        print(f"Error: Thresholds file '{thresholds_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    with open(thresholds_path, "r", encoding="utf-8") as f:
        thresholds_data = json.load(f)

    if args.group:
        thresholds_data = [t for t in thresholds_data if t.get("group") == args.group]
        if not thresholds_data:
            print(f"No threshold entries found for group '{args.group}'.", file=sys.stderr)
            sys.exit(1)

    results = []
    has_failure = False

    for entry in thresholds_data:
        try:
            m_res = evaluate_metric(entry, base_dir)
            results.append(m_res)
            if m_res[4] == "FAIL":
                has_failure = True
        except Exception as e:
            results.append((entry["metric"], "ERROR", float(entry["threshold"]), entry.get("direction", "min"), f"FAIL ({e})"))
            has_failure = True

    table_md = build_markdown_table(results, args.group)
    print(table_md)

    step_summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        try:
            with open(step_summary_path, "a", encoding="utf-8") as f:
                f.write(table_md + "\n")
        except Exception as e:
            print(f"Warning: Could not append to GITHUB_STEP_SUMMARY: {e}", file=sys.stderr)

    if has_failure:
        print("[FAIL] Evaluation quality gate FAILED. One or more metrics did not satisfy required thresholds.", file=sys.stderr)
        sys.exit(1)
    else:
        print("[PASS] All evaluation quality gate thresholds PASSED.")
        sys.exit(0)


if __name__ == "__main__":
    main()
