# eval/memory_benchmark.py
import os
import sys
import json
import time
import shutil
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

import psutil
from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from src.ingest import get_embedding_model, append_to_user_index, get_user_index_path
from src.retriever import _get_cross_encoder

RESULTS_FILE = BACKEND_DIR / "eval" / "results_v2" / "memory.json"


def get_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)


def run_memory_benchmark():
    print("\n" + "="*80)
    print("MEMORY BENCHMARK: 1 USER WARM-UP -> 10 SYNTHETIC USERS (2,000 CHUNKS EACH)")
    print("="*80)

    # 1. Baseline RSS
    rss_initial = get_rss_mb()
    print(f"[MEMORY] Initial Process RSS: {rss_initial:.2f} MB")

    # 2. Warm 1 user (load models + 1 user index)
    embedding_model = get_embedding_model()
    cross_encoder = _get_cross_encoder()

    warm_user = "mem_bench_warm_user"
    warm_chunks = [
        Document(page_content=f"Warmup document sentence {i} discussing cloud computing and storage.", metadata={"source": "warm.txt", "chunk_index": i})
        for i in range(50)
    ]
    append_to_user_index(warm_user, warm_chunks, embedding_model)

    rss_after_1_user = get_rss_mb()
    print(f"[MEMORY] Process RSS after warming 1 user + models: {rss_after_1_user:.2f} MB (Delta: +{rss_after_1_user - rss_initial:.2f} MB)")

    # 3. 10 synthetic users with ~2,000 chunks each
    synthetic_users = [f"synth_user_{i}" for i in range(10)]
    CHUNKS_PER_USER = 2000

    print(f"\n[MEMORY] Creating 10 synthetic users with {CHUNKS_PER_USER} chunks each (Total: 20,000 chunks)...")

    # Generate synthetic text blocks
    sample_text = (
        "Enterprise access control policies dictate that multi-factor authentication "
        "is strictly enforced for all administrative sessions and production data stores. "
        "Audit logs are retained in immutable storage for a minimum of 365 days.\n"
    )

    t0 = time.perf_counter()
    created_dirs = []

    # Pre-embed a batch of 100 prototype embeddings to reuse for speed while constructing real FAISS indices
    proto_texts = [f"{sample_text} [Variation {k}]" for k in range(100)]
    proto_embs = embedding_model.embed_documents(proto_texts)

    for u_idx, u_id in enumerate(synthetic_users):
        u_dir = BACKEND_DIR / "vectorstore" / u_id
        created_dirs.append(u_dir)
        u_chunks = []
        u_embs = []
        u_metas = []

        for c_idx in range(CHUNKS_PER_USER):
            text_var = proto_texts[c_idx % 100]
            emb_var = proto_embs[c_idx % 100]
            meta_var = {"source": f"doc_{c_idx // 200}.pdf", "page": (c_idx % 20) + 1, "chunk_index": c_idx}
            u_chunks.append(text_var)
            u_embs.append(emb_var)
            u_metas.append(meta_var)

        text_embeddings = list(zip(u_chunks, u_embs))
        vs = FAISS.from_embeddings(text_embeddings, embedding_model, metadatas=u_metas)
        u_index_path = str(get_user_index_path(u_id))
        os.makedirs(u_index_path, exist_ok=True)
        vs.save_local(u_index_path)

        current_rss = get_rss_mb()
        print(f"  User {u_idx+1}/10 ({u_id}): 2,000 chunks saved -> Current RSS: {current_rss:.2f} MB")

    elapsed = time.perf_counter() - t0
    rss_after_10_users = get_rss_mb()
    print(f"\n[MEMORY] Process RSS after 10 synthetic users (20,000 chunks total): {rss_after_10_users:.2f} MB")
    print(f"[MEMORY] Net Growth from 1-user warm state: +{rss_after_10_users - rss_after_1_user:.2f} MB")
    print(f"[MEMORY] Average RSS per 2,000-chunk user: {(rss_after_10_users - rss_after_1_user) / 10:.2f} MB/user")

    data = {
        "initial_rss_mb": rss_initial,
        "warm_1_user_rss_mb": rss_after_1_user,
        "ten_synthetic_users_rss_mb": rss_after_10_users,
        "delta_1_to_10_users_mb": round(rss_after_10_users - rss_after_1_user, 2),
        "mb_per_user_2000_chunks": round((rss_after_10_users - rss_after_1_user) / 10, 2),
        "chunks_per_user": CHUNKS_PER_USER,
        "total_synthetic_chunks": CHUNKS_PER_USER * 10,
        "time_elapsed_seconds": round(elapsed, 2)
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # Cleanup synthetic directories
    shutil.rmtree(f"vectorstore/{warm_user}", ignore_errors=True)
    for d in created_dirs:
        shutil.rmtree(d, ignore_errors=True)

    print(f"[MEMORY] Saved benchmark metrics to {RESULTS_FILE.resolve()}")
    return data


if __name__ == "__main__":
    run_memory_benchmark()
