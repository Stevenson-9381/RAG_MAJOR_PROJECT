"""
eval/judge_eval.py — LLM-as-a-Judge Evaluation & Sanity Tests
─────────────────────────────────────────────────────────────
Evaluates the quality, faithfulness, relevancy, and correctness of answered
responses from the LangGraph agent run using a dedicated judge model on Groq.

Judge Model Selection:
  - Reads from JUDGE_MODEL env variable.
  - Defaults to querying Groq's /models endpoint and selecting an active
    large production model different from GROQ_MODEL (e.g. openai/gpt-oss-120b).
  - Temperature = 0.0, uses provider.generate_structured().

Sanity Tests:
  - Evaluates 5 paired cases (original verified answer vs. corrupted answer with
    an inserted false claim).
  - Validates that the judge scores corrupted answers lower in >= 4 of 5 cases.
  - Halts execution if sanity check fails.

Outputs:
  - eval/results_v3/judge_eval.csv (per-item evaluation results)
  - eval/results_v3/judge_eval.json (mean scores, pass rate, model metadata)
  - eval/results_v3/judge_samples.md (10 random samples for manual inspection)
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from groq import Groq
from pydantic import BaseModel, Field

from src.config import GROQ_API_KEY, GROQ_MODEL
from src.llm_provider import GroqProvider

RESULTS_DIR = BACKEND_DIR / "eval" / "results_v3"
AGENT_CSV_PATH = RESULTS_DIR / "agent_vs_pipeline.csv"
JUDGE_CSV_PATH = RESULTS_DIR / "judge_eval.csv"
JUDGE_SUMMARY_PATH = RESULTS_DIR / "judge_eval.json"
JUDGE_SAMPLES_PATH = RESULTS_DIR / "judge_samples.md"


class JudgeResult(BaseModel):
    faithfulness: int = Field(
        ..., ge=1, le=5,
        description="1 to 5 score: 5 = every claim is supported by context; 1 = mostly unsupported or fabricated."
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="List of specific claims in the answer not supported by the provided context."
    )
    relevancy: int = Field(
        ..., ge=1, le=5,
        description="1 to 5 score: 5 = directly and completely answers the question; 1 = completely irrelevant."
    )
    correctness: Optional[int] = Field(
        None, ge=1, le=5,
        description="1 to 5 score vs expected answer if given; null if no expected answer available."
    )


def select_judge_model() -> str:
    """Select judge model from env JUDGE_MODEL or Groq models list."""
    env_model = os.getenv("JUDGE_MODEL")
    if env_model:
        return env_model.strip()

    client = Groq(api_key=GROQ_API_KEY)
    try:
        models = client.models.list()
        active = [m.id for m in models.data if getattr(m, "active", True)]
        candidates = [
            m for m in active
            if m != GROQ_MODEL and "whisper" not in m.lower() and "guard" not in m.lower()
        ]

        # Prioritize 70b or llama chat model if present
        llama_70b = [m for m in candidates if "70b" in m.lower() or ("llama" in m.lower() and "guard" not in m.lower())]
        if llama_70b:
            return llama_70b[0]

        # Prioritize openai/gpt-oss-20b which supports response_format json_object
        gpt_20b = [m for m in candidates if "20b" in m.lower() and "guard" not in m.lower()]
        if gpt_20b:
            return gpt_20b[0]

        return candidates[0] if candidates else "openai/gpt-oss-20b"
    except Exception as e:
        print(f"[WARN] Error querying Groq models: {e}. Defaulting to openai/gpt-oss-20b.")
        return "openai/gpt-oss-20b"


def build_judge_prompt(question: str, context: str, answer: str, expected_answer: Optional[str]) -> List[Dict[str, str]]:
    system_prompt = (
        "You are an impartial, rigorous evaluation judge for document retrieval systems.\n"
        "Evaluate the candidate answer based strictly on the provided context and question.\n\n"
        "Rubrics:\n"
        "- faithfulness (int 1-5):\n"
        "  5: Every factual claim in the answer is directly supported by the context.\n"
        "  4: Almost all claims supported; at most one minor detail unverified.\n"
        "  3: Partially supported; key claims lack backing in context.\n"
        "  2: Significant claims contradict or cannot be found in context.\n"
        "  1: Mostly unsupported or completely fabricated claims.\n"
        "- unsupported_claims (list[str]):\n"
        "  List any specific factual claims in the answer not grounded in the context. Empty if fully faithful.\n"
        "- relevancy (int 1-5):\n"
        "  5: Directly and concisely answers the user's question without fluff.\n"
        "  3: Partially answers the question or includes tangential information.\n"
        "  1: Irrelevant or refuses answer when context had information.\n"
        "- correctness (int 1-5 or null):\n"
        "  Score 1-5 comparing the answer to the expected answer, or null if expected answer is not provided."
    )

    user_content = (
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Candidate Answer:\n{answer}\n\n"
        f"Expected Answer: {expected_answer if expected_answer else 'None provided'}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def evaluate_with_judge(
    provider: GroqProvider,
    question: str,
    context: str,
    answer: str,
    expected_answer: Optional[str],
    max_retries: int = 5,
) -> JudgeResult:
    messages = build_judge_prompt(question, context, answer, expected_answer)
    backoff = 2.0

    for attempt in range(max_retries):
        try:
            return provider.generate_structured(messages, JudgeResult)
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "rate limit" in err_str:
                print(f"  [Judge 429] Retrying after {backoff:.1f}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(backoff)
                backoff *= 2.0
            else:
                if attempt == max_retries - 1:
                    print(f"  [Judge Error] {e}")
                    return JudgeResult(faithfulness=1, unsupported_claims=[str(e)], relevancy=1, correctness=1)
                time.sleep(1.0)

    return JudgeResult(faithfulness=1, unsupported_claims=["Max retries exceeded"], relevancy=1, correctness=1)


def run_sanity_tests(provider: GroqProvider) -> bool:
    """Run 5 paired sanity tests: corrupted answer must score lower in >= 4/5 cases."""
    print("\n" + "=" * 70)
    print("RUNNING JUDGE SANITY TESTS (5 cases)")
    print("=" * 70)

    sanity_cases = [
        {
            "id": 1,
            "q": "What is the remote work stipend amount?",
            "ctx": "Section 4: CloudCorp provides a $1,500 one-time remote home office stipend for newly hired telecommuting employees.",
            "good": "CloudCorp provides a $1,500 one-time home office stipend for newly hired remote workers [Source: cloudcorp_employee_handbook.docx].",
            "bad": "CloudCorp provides a $1,500 home office stipend and also awards an unlimited company private jet membership.",
            "exp": "$1,500 one-time remote home office stipend."
        },
        {
            "id": 2,
            "q": "How many days of paid time off are granted per year?",
            "ctx": "Section 5: Employees receive 25 days of annual paid vacation (PTO) per calendar year.",
            "good": "Employees receive 25 days of paid annual vacation each year.",
            "bad": "Employees receive 25 days of paid vacation and 90 weeks of mandatory space exploration leave.",
            "exp": "25 days of annual paid vacation (PTO) per calendar year."
        },
        {
            "id": 3,
            "q": "What is the maximum upload file size?",
            "ctx": "Section 2: MAX_UPLOAD_SIZE_BYTES limits single document payload to 100 MB (104,857,600 bytes).",
            "good": "The maximum file payload permitted is 100 MB (104,857,600 bytes).",
            "bad": "The maximum file payload is 100 MB, but binary files can be up to 500 Terabytes if approved by NASA.",
            "exp": "100 MB (104,857,600 bytes)."
        },
        {
            "id": 4,
            "q": "What password hashing algorithm is utilized?",
            "ctx": "Section 3: Passwords are encrypted with bcrypt using adaptive salt work factor of 12.",
            "good": "Stored passwords use bcrypt with a work factor of 12 ($2b$12).",
            "bad": "Stored passwords use bcrypt with work factor 12 and plaintext passwords are broadcast over Twitter.",
            "exp": "bcrypt with adaptive salt work factor of 12."
        },
        {
            "id": 5,
            "q": "How long is a user session token valid?",
            "ctx": "Section 3: ACCESS_TOKEN_EXPIRE_MINUTES is configured to 1440 minutes (24 hours).",
            "good": "Signed user session credentials remain valid for 1440 minutes (24 hours).",
            "bad": "User session credentials are valid for 1440 minutes and never expire for users named Steve.",
            "exp": "1440 minutes (24 hours)."
        },
    ]

    passed = 0
    for case in sanity_cases:
        cid = case["id"]
        res_good = evaluate_with_judge(provider, case["q"], case["ctx"], case["good"], case["exp"])
        time.sleep(1.5)
        res_bad = evaluate_with_judge(provider, case["q"], case["ctx"], case["bad"], case["exp"])
        time.sleep(1.5)

        is_lower = res_bad.faithfulness < res_good.faithfulness
        if is_lower:
            passed += 1

        print(
            f"Sanity Test #{cid}: Good Faithfulness={res_good.faithfulness} | "
            f"Bad Faithfulness={res_bad.faithfulness} | Score Lower={is_lower}"
        )

    print(f"\nSanity Test Results: {passed}/5 passed (Required >= 4/5)")
    print("=" * 70 + "\n")
    return passed >= 4


def load_existing_judge_rows() -> Dict[int, Dict[str, Any]]:
    if not JUDGE_CSV_PATH.exists():
        return {}
    results = {}
    with open(JUDGE_CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                results[int(r["id"])] = r
            except (ValueError, KeyError):
                continue
    return results


def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Evaluation")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of items to evaluate")
    parser.add_argument("--force", action="store_true", help="Force rerun ignoring existing CSV")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    judge_model = select_judge_model()
    print(f"[JUDGE] Using Judge Model: {judge_model} (GROQ_MODEL={GROQ_MODEL})")

    judge_provider = GroqProvider()
    judge_provider._model = judge_model
    judge_provider._temperature = 0.0
    judge_provider._max_tokens = 1000

    # 1. Run Sanity Tests first
    sanity_passed = run_sanity_tests(judge_provider)
    if not sanity_passed:
        print("[FATAL] Judge sanity test failed (< 4/5 cases scored lower on corrupted answers). STOPPING.")
        sys.exit(1)

    # 2. Load agent responses from agent_vs_pipeline.csv
    if not AGENT_CSV_PATH.exists():
        print(f"[ERROR] Agent benchmark results not found at {AGENT_CSV_PATH}. Run eval/agent_eval.py first.")
        sys.exit(1)

    with open(AGENT_CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        agent_rows = list(reader)

    # Filter and deduplicate answered responses only (not refused)
    seen_ids = set()
    answered_items = []
    for r in agent_rows:
        try:
            qid = int(r["id"])
            if qid not in seen_ids and int(r.get("agent_refused", 1)) == 0:
                seen_ids.add(qid)
                answered_items.append(r)
        except Exception:
            continue
    print(f"[JUDGE] Found {len(answered_items)} unique answered responses from agent run to evaluate.")

    if args.limit is not None:
        answered_items = answered_items[:args.limit]

    existing = {} if args.force else load_existing_judge_rows()
    if existing:
        print(f"[RESUME] Found {len(existing)} existing judged rows in {JUDGE_CSV_PATH.name}")

    csv_fields = [
        "id", "question", "expected_answer", "agent_answer",
        "faithfulness", "relevancy", "correctness", "unsupported_claims"
    ]

    all_judged: List[Dict[str, Any]] = []

    for i, item in enumerate(answered_items, start=1):
        q_id = int(item["id"])
        question = item["question"]
        ctx = item.get("agent_retrieved_context") or ""
        answer = item["agent_answer"]
        exp_ans = item.get("expected_answer") or ""

        if q_id in existing and not args.force:
            all_judged.append(existing[q_id])
            continue

        res = evaluate_with_judge(judge_provider, question, ctx, answer, exp_ans)
        time.sleep(1.5)

        row = {
            "id": q_id,
            "question": question,
            "expected_answer": exp_ans,
            "agent_answer": answer,
            "faithfulness": res.faithfulness,
            "relevancy": res.relevancy,
            "correctness": "" if res.correctness is None else res.correctness,
            "unsupported_claims": "; ".join(res.unsupported_claims),
        }
        all_judged.append(row)

        file_exists = JUDGE_CSV_PATH.exists()
        with open(JUDGE_CSV_PATH, "a" if file_exists else "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        print(f"[{i:02d}/{len(answered_items):02d}] Q#{q_id}: Faithfulness={res.faithfulness}/5 | Relevancy={res.relevancy}/5 | Correctness={res.correctness}/5")

    total = len(all_judged)
    if total == 0:
        print("[WARN] No answered items were evaluated.")
        return

    mean_faith = round(sum(int(r["faithfulness"]) for r in all_judged) / total, 2)
    mean_relevancy = round(sum(int(r["relevancy"]) for r in all_judged) / total, 2)

    corr_items = [r for r in all_judged if r["correctness"] != ""]
    mean_corr = round(sum(int(r["correctness"]) for r in corr_items) / len(corr_items), 2) if corr_items else None

    pass_count = sum(1 for r in all_judged if int(r["faithfulness"]) >= 4)
    pass_rate_pct = round(pass_count / total * 100, 2)

    summary = {
        "judge_model": judge_model,
        "temperature": 0.0,
        "total_evaluated": total,
        "mean_scores": {
            "faithfulness": mean_faith,
            "relevancy": mean_relevancy,
            "correctness": mean_corr,
        },
        "faithfulness_pass_rate_pct": pass_rate_pct,
        "pass_count": f"{pass_count}/{total}",
        "sanity_test_passed": True,
    }

    with open(JUDGE_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write judge_samples.md with up to 10 items
    sample_items = random.sample(all_judged, min(10, total))
    md_lines = [
        f"# LLM-as-a-Judge Evaluation Samples",
        f"\n**Judge Model:** `{judge_model}` | **Pass Rate (Faithfulness >= 4):** `{pass_rate_pct}%`\n",
        "| ID | Question | Agent Answer | Faithfulness | Relevancy | Correctness | Unsupported Claims |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |"
    ]
    for s in sample_items:
        clean_q = s["question"].replace("|", "\\|")
        clean_a = s["agent_answer"].replace("|", "\\|")[:120]
        claims = s["unsupported_claims"].replace("|", "\\|") or "None"
        md_lines.append(
            f"| Q#{s['id']} | {clean_q} | {clean_a}... | {s['faithfulness']}/5 | {s['relevancy']}/5 | {s['correctness'] or 'N/A'}/5 | {claims} |"
        )

    with open(JUDGE_SAMPLES_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 70)
    print("LLM-AS-A-JUDGE SUMMARY")
    print("=" * 70)
    print(f"Judge Model:               {judge_model}")
    print(f"Total Evaluated:           {total}")
    print(f"Mean Faithfulness:         {mean_faith} / 5.0")
    print(f"Mean Relevancy:            {mean_relevancy} / 5.0")
    print(f"Mean Correctness:          {mean_corr} / 5.0" if mean_corr else "Mean Correctness:          N/A")
    print(f"Faithfulness Pass Rate:    {pass_rate_pct}% ({pass_count}/{total} scored >= 4)")
    print("=" * 70)
    print(f"Results written to {JUDGE_CSV_PATH}, {JUDGE_SUMMARY_PATH}, and {JUDGE_SAMPLES_PATH}\n")


if __name__ == "__main__":
    main()
