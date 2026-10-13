"""
src/benchmark.py — Model Benchmarking (SQLAlchemy Core)
───────────────────────────────────────────────────────
Runs comparative benchmarks across models using the existing retrieval + reranking pipeline,
recording latencies and responses into the benchmark_runs table.
"""

import os
import uuid
import time
from datetime import datetime, timezone
from typing import List, Dict, Any

import httpx
from sqlalchemy import select, desc
from src.retriever import retrieve_and_rerank
from src.db.engine import transaction, get_connection
from src.db.schema import benchmark_runs


def init_benchmark_db() -> None:
    """Backward compatibility stub. Schema handled by migrations."""
    pass


# ─── Ollama Model Discovery ──────────────────────────────────────────────────

def list_ollama_models() -> List[str]:
    """
    Query Ollama's local API for all pulled models.
    """
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        resp = httpx.get(f"{host}/api/tags", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            models = [m["name"] for m in data.get("models", [])]
            print(f"[BENCHMARK] Found {len(models)} Ollama models: {models}")
            return models
        return []
    except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError) as e:
        print(f"[BENCHMARK] Cannot reach Ollama for model list: {e}")
        return []


# ─── System Prompt ────────────────────────────────────────────────────────────

BENCHMARK_SYSTEM_PROMPT = """\
You are a precise document Q&A assistant.
Use ONLY the provided context to answer. Be concise and factual.
If the answer is not in the context, say "I don't know — not in the documents."
"""


# ─── Benchmark Runner ────────────────────────────────────────────────────────

def run_benchmark(
    user_id: str,
    models: List[str],
    questions: List[str],
) -> Dict[str, Any]:
    """
    Run a benchmark: test each model on each question using the same retrieved context.
    """
    from src.llm_provider import OllamaProvider

    run_group_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    all_results = []
    model_stats: Dict[str, List[float]] = {m: [] for m in models}

    print("\n[BENCHMARK] ═══ Starting benchmark run ═══")
    print(f"[BENCHMARK] Run ID: {run_group_id[:8]}...")
    print(f"[BENCHMARK] Models: {models}")
    print(f"[BENCHMARK] Questions: {len(questions)}")
    print()

    for q_idx, question in enumerate(questions, 1):
        print(f"[BENCHMARK] ─── Question {q_idx}/{len(questions)}: \"{question[:60]}\" ───")

        try:
            docs = retrieve_and_rerank(question, user_id)
            context_parts = []
            for i, doc in enumerate(docs, 1):
                src = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", 0) + 1
                context_parts.append(f"[Source {i}: {src}, Page {page}]\n{doc.page_content}")
            context = "\n\n".join(context_parts)
        except FileNotFoundError:
            print("[BENCHMARK] ⚠ No documents found — skipping question")
            continue

        if not context:
            print("[BENCHMARK] ⚠ Empty context — skipping question")
            continue

        messages = [
            {"role": "system", "content": BENCHMARK_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Context (from your uploaded documents):\n"
                f"{'─'*40}\n{context}\n{'─'*40}\n\n"
                f"Question: {question}"
            )},
        ]

        for model in models:
            print(f"[BENCHMARK]   Model: {model} ... ", end="", flush=True)

            try:
                provider = OllamaProvider()
                provider._model = model

                t0 = time.time()
                answer = provider.chat(messages, stream=False)
                latency = time.time() - t0

                token_count = len(answer.split())

                result = {
                    "id": str(uuid.uuid4()),
                    "run_group_id": run_group_id,
                    "user_id": user_id,
                    "model": model,
                    "question": question,
                    "answer": answer,
                    "latency_seconds": round(latency, 2),
                    "token_count": token_count,
                    "created_at": now,
                }
                all_results.append(result)
                model_stats[model].append(latency)

                with transaction() as conn:
                    conn.execute(
                        benchmark_runs.insert().values(
                            id=result["id"],
                            run_group_id=run_group_id,
                            user_id=user_id,
                            model=model,
                            question=question,
                            answer=answer,
                            latency_seconds=latency,
                            token_count=token_count,
                            created_at=now,
                        )
                    )

                print(f"{latency:.1f}s, ~{token_count} tokens")

            except Exception as e:
                print(f"ERROR: {e}")
                all_results.append({
                    "id": str(uuid.uuid4()),
                    "run_group_id": run_group_id,
                    "user_id": user_id,
                    "model": model,
                    "question": question,
                    "answer": f"Error: {str(e)}",
                    "latency_seconds": 0,
                    "token_count": 0,
                    "created_at": now,
                })

    summary = {}
    for model, latencies in model_stats.items():
        if latencies:
            summary[model] = {
                "avg_latency": round(sum(latencies) / len(latencies), 2),
                "min_latency": round(min(latencies), 2),
                "max_latency": round(max(latencies), 2),
                "total_questions": len(latencies),
            }

    print("\n[BENCHMARK] ═══ Benchmark complete ═══")
    print("[BENCHMARK] Summary:")
    for model, stats in summary.items():
        print(f"[BENCHMARK]   {model}: avg {stats['avg_latency']}s "
              f"(min {stats['min_latency']}s, max {stats['max_latency']}s)")
    print()

    return {
        "run_group_id": run_group_id,
        "results": all_results,
        "summary": summary,
        "created_at": now,
    }


def get_benchmark_results(user_id: str) -> List[Dict[str, Any]]:
    """
    Get all past benchmark runs for this user, grouped by run_group_id.
    """
    with get_connection() as conn:
        rows = conn.execute(
            select(
                benchmark_runs.c.id,
                benchmark_runs.c.run_group_id,
                benchmark_runs.c.user_id,
                benchmark_runs.c.model,
                benchmark_runs.c.question,
                benchmark_runs.c.answer,
                benchmark_runs.c.latency_seconds,
                benchmark_runs.c.token_count,
                benchmark_runs.c.created_at,
            )
            .where(benchmark_runs.c.user_id == user_id)
            .order_by(benchmark_runs.c.created_at.desc())
        ).mappings().fetchall()

    if not rows:
        return []

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        r = dict(row)
        gid = r["run_group_id"]
        if gid not in groups:
            groups[gid] = []
        groups[gid].append(r)

    result = []
    for gid, results in groups.items():
        model_latencies: Dict[str, List[float]] = {}
        for r in results:
            model_latencies.setdefault(r["model"], []).append(r["latency_seconds"])

        summary = {}
        for model, lats in model_latencies.items():
            summary[model] = {
                "avg_latency": round(sum(lats) / len(lats), 2),
                "total_questions": len(lats),
            }

        result.append({
            "run_group_id": gid,
            "created_at": results[0]["created_at"],
            "models": list(model_latencies.keys()),
            "summary": summary,
            "results": results,
        })

    return result
