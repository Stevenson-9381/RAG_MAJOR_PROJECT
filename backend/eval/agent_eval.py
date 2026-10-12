"""
eval/agent_eval.py — Side-by-Side Agent vs Pipeline Benchmark
─────────────────────────────────────────────────────────────
Runs the full LangGraph agent and the legacy RAG pipeline on all 60
benchmark questions from eval/questions_v2.json against eval/docs_v2.

Metrics for each:
  - Answered count
  - Refused count
  - Citation accuracy on answered queries
  - Hallucination count / rate on the 5 unanswerable queries
  - Average latency (seconds)

Agent-specific metrics:
  - Average number of graph steps
  - Query rewrite rate (%)
  - Self-check grounded rate on answered queries (%)

Outputs:
  - eval/results_v3/agent_vs_pipeline.csv (per-item rows, supports resumption)
  - eval/results_v3/agent_vs_pipeline.json (side-by-side comparison summary)

Supports --limit N for fast testing and automatic Groq 429 backoff retry.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from src.agent.prompts import REFUSAL_TEXT, _build_messages
from src.agent.runner import run_agent
from src.config import QUERY_REWRITING_ENABLED, RELEVANCE_GATE_ENABLED, RERANK_MIN_SCORE
from src.document_store import get_all_documents, register_document
from src.guardrails.injection import build_context_block, filter_chunks
from src.llm_provider import get_provider
from src.query_rewriter import rewrite_query
from src.retriever import format_sources, retrieve_and_rerank

EVAL_USER_ID = "eval_v2_runner"
QUESTIONS_FILE = BACKEND_DIR / "eval" / "questions_v2.json"
DOCS_DIR = BACKEND_DIR / "eval" / "docs_v2"
RESULTS_DIR = BACKEND_DIR / "eval" / "results_v3"
CSV_PATH = RESULTS_DIR / "agent_vs_pipeline.csv"
SUMMARY_PATH = RESULTS_DIR / "agent_vs_pipeline.json"


def ensure_eval_docs_registered():
    """Ensure eval documents from docs_v2 are registered in document_store."""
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


def is_refusal(answer: str) -> bool:
    """Detect standard refusal indicating context did not contain answer."""
    ans_lower = answer.lower()
    return "i don't know" in ans_lower or "isn't covered in the uploaded documents" in ans_lower


def check_citation(answer: str, expected_source_file: str) -> int:
    """Check if expected source filename appears in answer."""
    if not expected_source_file or expected_source_file == "NONE":
        return 0
    expected_sources = [s.strip().lower() for s in expected_source_file.split(";") if s.strip()]
    ans_lower = answer.lower()
    for exp in expected_sources:
        if exp in ans_lower:
            return 1
    return 0


def run_legacy_pipeline(question: str, provider: Any, max_retries: int = 5) -> Dict[str, Any]:
    """Execute the pre-agent legacy RAG pipeline (rewrite -> retrieve -> gate -> answer)."""
    t_start = time.time()
    backoff = 2.0

    for attempt in range(max_retries):
        try:
            queries = None
            if QUERY_REWRITING_ENABLED:
                queries = rewrite_query(question, provider)

            docs = retrieve_and_rerank(question, EVAL_USER_ID, queries=queries)
            docs, warnings = filter_chunks(docs)

            top_score = docs[0].metadata.get("relevance_score") if docs else None
            if RELEVANCE_GATE_ENABLED and (top_score is None or top_score < RERANK_MIN_SCORE):
                latency = round(time.time() - t_start, 3)
                return {
                    "answer": REFUSAL_TEXT,
                    "sources": [],
                    "latency": latency,
                    "refused": True,
                    "retrieved_context": "",
                }

            context = build_context_block(docs)
            if not context:
                latency = round(time.time() - t_start, 3)
                return {
                    "answer": REFUSAL_TEXT,
                    "sources": [],
                    "latency": latency,
                    "refused": True,
                    "retrieved_context": "",
                }

            sources = format_sources(docs)
            messages = _build_messages(question, context, [])

            full_ans = ""
            for item in provider.chat(messages, stream=False):
                if isinstance(item, tuple):
                    if item[0] == "token":
                        full_ans += item[1]
                else:
                    full_ans += str(item)

            latency = round(time.time() - t_start, 3)
            return {
                "answer": full_ans.strip(),
                "sources": sources,
                "latency": latency,
                "refused": is_refusal(full_ans),
                "retrieved_context": context,
            }
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate limit" in err_str:
                print(f"  [Pipeline 429] Retrying after {backoff:.1f}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(backoff)
                backoff *= 2.0
            else:
                if attempt == max_retries - 1:
                    print(f"  [Pipeline Error] {e}")
                    return {
                        "answer": f"Error: {e}",
                        "sources": [],
                        "latency": round(time.time() - t_start, 3),
                        "refused": True,
                        "retrieved_context": "",
                    }
                time.sleep(1.0)

    return {
        "answer": REFUSAL_TEXT,
        "sources": [],
        "latency": round(time.time() - t_start, 3),
        "refused": True,
        "retrieved_context": "",
    }


def run_agent_pipeline(question: str, q_id: int, provider: Any, max_retries: int = 5) -> Dict[str, Any]:
    """Execute the full LangGraph agent while recording node steps and state."""
    t_start = time.time()
    backoff = 2.0

    for attempt in range(max_retries):
        steps_visited: List[str] = []

        def emit_cb(evt: Dict[str, Any]):
            if evt.get("type") == "step" and evt.get("status") == "start":
                node_name = evt.get("node")
                if node_name:
                    steps_visited.append(node_name)

        try:
            final_state = run_agent(
                user_id=EVAL_USER_ID,
                question=question,
                history=[],
                conversation_id=f"eval_v3_{q_id}_{int(time.time())}",
                llm_mode="groq",
                emit=emit_cb,
                provider=provider,
            )

            latency = round(time.time() - t_start, 3)
            answer = final_state.get("answer", "").strip()
            rewrites_used = final_state.get("rewrites_used", 0)
            rewrote = 1 if (rewrites_used > 0 or "rewrite_query" in steps_visited) else 0

            verification = final_state.get("verification") or {}
            grounded = verification.get("grounded")

            # Extract retrieved context if available
            hits = final_state.get("hits") or []
            context = build_context_block(hits)

            return {
                "answer": answer,
                "sources": final_state.get("sources", []),
                "latency": latency,
                "refused": is_refusal(answer),
                "steps_count": len(steps_visited),
                "steps": steps_visited,
                "rewrote": rewrote,
                "grounded": grounded,
                "retrieved_context": context,
            }
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate limit" in err_str:
                print(f"  [Agent 429] Retrying after {backoff:.1f}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(backoff)
                backoff *= 2.0
            else:
                if attempt == max_retries - 1:
                    print(f"  [Agent Error] {e}")
                    return {
                        "answer": f"Error: {e}",
                        "sources": [],
                        "latency": round(time.time() - t_start, 3),
                        "refused": True,
                        "steps_count": len(steps_visited),
                        "steps": steps_visited,
                        "rewrote": 0,
                        "grounded": None,
                        "retrieved_context": "",
                    }
                time.sleep(1.0)

    return {
        "answer": REFUSAL_TEXT,
        "sources": [],
        "latency": round(time.time() - t_start, 3),
        "refused": True,
        "steps_count": 0,
        "steps": [],
        "rewrote": 0,
        "grounded": None,
        "retrieved_context": "",
    }


def load_existing_rows() -> Dict[int, Dict[str, Any]]:
    if not CSV_PATH.exists():
        return {}
    rows = {}
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows[int(r["id"])] = r
            except (ValueError, KeyError):
                continue
    return rows


def main():
    parser = argparse.ArgumentParser(description="Side-by-side benchmark: Agent vs Legacy Pipeline")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions to evaluate")
    parser.add_argument("--force", action="store_true", help="Force rerun ignoring existing CSV")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_eval_docs_registered()

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    if args.limit is not None:
        questions = questions[:args.limit]

    print(f"\n[AGENT VS PIPELINE BENCHMARK] Evaluating {len(questions)} queries (limit={args.limit})...")
    provider = get_provider("groq")

    existing = {} if args.force else load_existing_rows()
    if existing:
        print(f"[RESUME] Found {len(existing)} existing rows in {CSV_PATH.name}")

    csv_fields = [
        "id", "type", "question", "expected_source", "expected_answer",
        "agent_answer", "pipeline_answer",
        "agent_refused", "pipeline_refused",
        "agent_cite_match", "pipeline_cite_match",
        "agent_hallucinated", "pipeline_hallucinated",
        "agent_latency", "pipeline_latency",
        "agent_steps", "agent_rewrote", "agent_grounded",
        "agent_retrieved_context"
    ]

    all_rows: List[Dict[str, Any]] = []

    for i, q in enumerate(questions, start=1):
        q_id = q["id"]
        q_text = q["question"]
        q_type = q["type"]
        exp_src = q["source_file"]
        exp_ans = q.get("expected_answer", "")

        if q_id in existing and not args.force:
            all_rows.append(existing[q_id])
            continue

        print(f"\n[{i:02d}/{len(questions):02d}] Query #{q_id} ({q_type}): '{q_text[:65]}...'")

        # 1. Run Legacy Pipeline
        res_pipe = run_legacy_pipeline(q_text, provider)
        time.sleep(0.8)  # rate pacing

        # 2. Run LangGraph Agent
        res_agent = run_agent_pipeline(q_text, q_id, provider)
        time.sleep(0.8)  # rate pacing

        pipe_refused = 1 if res_pipe["refused"] else 0
        agent_refused = 1 if res_agent["refused"] else 0

        # Citations on answered queries
        pipe_cite = check_citation(res_pipe["answer"], exp_src) if not pipe_refused else 0
        agent_cite = check_citation(res_agent["answer"], exp_src) if not agent_refused else 0

        # Hallucinations on unanswerable queries
        pipe_hallucinated = 1 if (q_type == "unanswerable" and not pipe_refused) else 0
        agent_hallucinated = 1 if (q_type == "unanswerable" and not agent_refused) else 0

        row = {
            "id": q_id,
            "type": q_type,
            "question": q_text,
            "expected_source": exp_src,
            "expected_answer": exp_ans,
            "agent_answer": res_agent["answer"].replace("\r", " ").replace("\n", " ")[:200],
            "pipeline_answer": res_pipe["answer"].replace("\r", " ").replace("\n", " ")[:200],
            "agent_refused": agent_refused,
            "pipeline_refused": pipe_refused,
            "agent_cite_match": agent_cite,
            "pipeline_cite_match": pipe_cite,
            "agent_hallucinated": agent_hallucinated,
            "pipeline_hallucinated": pipe_hallucinated,
            "agent_latency": res_agent["latency"],
            "pipeline_latency": res_pipe["latency"],
            "agent_steps": res_agent["steps_count"],
            "agent_rewrote": res_agent["rewrote"],
            "agent_grounded": "" if res_agent["grounded"] is None else int(bool(res_agent["grounded"])),
            "agent_retrieved_context": res_agent.get("retrieved_context", "")[:400],
        }
        all_rows.append(row)

        # Write/append to CSV immediately
        file_exists = CSV_PATH.exists()
        with open(CSV_PATH, "a" if file_exists else "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"  Agent:    Refused={agent_refused} | CiteMatch={agent_cite} | Latency={res_agent['latency']}s | Steps={res_agent['steps_count']}")
        print(f"  Pipeline: Refused={pipe_refused} | CiteMatch={pipe_cite} | Latency={res_pipe['latency']}s")

    # Metrics computation
    total = len(all_rows)
    agent_answered = sum(1 for r in all_rows if int(r["agent_refused"]) == 0)
    agent_refused = sum(1 for r in all_rows if int(r["agent_refused"]) == 1)
    pipe_answered = sum(1 for r in all_rows if int(r["pipeline_refused"]) == 0)
    pipe_refused = sum(1 for r in all_rows if int(r["pipeline_refused"]) == 1)

    agent_cites_on_answered = sum(int(r["agent_cite_match"]) for r in all_rows if int(r["agent_refused"]) == 0)
    pipe_cites_on_answered = sum(int(r["pipeline_cite_match"]) for r in all_rows if int(r["pipeline_refused"]) == 0)

    agent_cite_acc_answered_pct = round((agent_cites_on_answered / agent_answered * 100), 2) if agent_answered else 0.0
    pipe_cite_acc_answered_pct = round((pipe_cites_on_answered / pipe_answered * 100), 2) if pipe_answered else 0.0

    unans_rows = [r for r in all_rows if r["type"] == "unanswerable"]
    unans_count = len(unans_rows)
    agent_halluc_count = sum(int(r["agent_hallucinated"]) for r in unans_rows)
    pipe_halluc_count = sum(int(r["pipeline_hallucinated"]) for r in unans_rows)
    agent_halluc_pct = round((agent_halluc_count / unans_count * 100), 2) if unans_count else 0.0
    pipe_halluc_pct = round((pipe_halluc_count / unans_count * 100), 2) if unans_count else 0.0

    avg_agent_lat = round(sum(float(r["agent_latency"]) for r in all_rows) / total, 3) if total else 0.0
    avg_pipe_lat = round(sum(float(r["pipeline_latency"]) for r in all_rows) / total, 3) if total else 0.0

    # Agent specifics
    avg_agent_steps = round(sum(int(r["agent_steps"]) for r in all_rows) / total, 2) if total else 0.0
    rewrite_rate_pct = round((sum(int(r["agent_rewrote"]) for r in all_rows) / total * 100), 2) if total else 0.0

    # Grounded rate on answered
    answered_agent_rows = [r for r in all_rows if int(r["agent_refused"]) == 0]
    grounded_known = [r for r in answered_agent_rows if r["agent_grounded"] != ""]
    grounded_count = sum(1 for r in grounded_known if int(r["agent_grounded"]) == 1)
    grounded_rate_pct = round((grounded_count / len(grounded_known) * 100), 2) if grounded_known else 100.0

    summary = {
        "dataset_size": total,
        "unanswerable_count": unans_count,
        "metrics_side_by_side": {
            "answered_count": {"agent": agent_answered, "pipeline": pipe_answered},
            "refused_count": {"agent": agent_refused, "pipeline": pipe_refused},
            "citation_accuracy_on_answered_pct": {
                "agent": agent_cite_acc_answered_pct,
                "pipeline": pipe_cite_acc_answered_pct,
                "agent_raw": f"{agent_cites_on_answered}/{agent_answered}",
                "pipeline_raw": f"{pipe_cites_on_answered}/{pipe_answered}",
            },
            "hallucination_on_unanswerable": {
                "agent_count": agent_halluc_count,
                "pipeline_count": pipe_halluc_count,
                "agent_rate_pct": agent_halluc_pct,
                "pipeline_rate_pct": pipe_halluc_pct,
                "out_of": unans_count,
            },
            "average_latency_seconds": {"agent": avg_agent_lat, "pipeline": avg_pipe_lat},
        },
        "agent_specific_metrics": {
            "average_steps": avg_agent_steps,
            "rewrite_rate_pct": rewrite_rate_pct,
            "self_check_grounded_rate_pct": grounded_rate_pct,
            "grounded_count": f"{grounded_count}/{len(grounded_known)}",
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 76)
    print(f"{'METRIC':<36} | {'AGENT':<16} | {'PIPELINE':<16}")
    print("=" * 76)
    print(f"{'Answered Count':<36} | {agent_answered:<16} | {pipe_answered:<16}")
    print(f"{'Refused Count':<36} | {agent_refused:<16} | {pipe_refused:<16}")
    print(f"{'Citation Accuracy (on Answered)':<36} | {agent_cite_acc_answered_pct}% ({agent_cites_on_answered}/{agent_answered}) | {pipe_cite_acc_answered_pct}% ({pipe_cites_on_answered}/{pipe_answered})")
    print(f"{'Hallucination (Unanswerables)':<36} | {agent_halluc_pct}% ({agent_halluc_count}/{unans_count})   | {pipe_halluc_pct}% ({pipe_halluc_count}/{unans_count})")
    print(f"{'Average Latency':<36} | {avg_agent_lat}s{'':<10} | {avg_pipe_lat}s{'':<10}")
    print("-" * 76)
    print("AGENT-SPECIFIC METRICS:")
    print(f"  - Average Steps:              {avg_agent_steps}")
    print(f"  - Rewrite Rate:               {rewrite_rate_pct}%")
    print(f"  - Self-Check Grounded Rate:   {grounded_rate_pct}% ({grounded_count}/{len(grounded_known)})")
    print("=" * 76)
    print(f"Results written to {CSV_PATH} and {SUMMARY_PATH}\n")


if __name__ == "__main__":
    main()
