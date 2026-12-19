"""
scripts/rewrite_latency_stats.py — Compute p50 / p95 from follow-up rewrite logs or JSON.

Usage:
    python scripts/rewrite_latency_stats.py <logfile_or_json>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def load_latencies(path: Path) -> List[float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            return [float(x) for x in data]
        return [float(x) for x in data.get("latencies_ms", [])]
    return [float(m.group(1)) for m in re.finditer(r"\[REWRITE\]\s+followup_rewrite\s+latency_ms=([0-9.]+)", text)]


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/rewrite_latency_stats.py <logfile_or_json>")
        return 1
    latencies = load_latencies(Path(sys.argv[1]))
    if not latencies:
        print("No rewrite latencies found.")
        return 1
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    print(f"count={len(latencies)} p50_ms={p50} p95_ms={p95}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
