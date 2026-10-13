# eval/ingestion_safety_eval.py
import os
import sys
import json
import time
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(str(BACKEND_DIR))

from langchain_community.vectorstores import FAISS
from src.ingest import run_ingestion, get_user_index_path, get_embedding_model

RESULTS_FILE = BACKEND_DIR / "eval" / "results_v2" / "ingestion_safety.json"


def run_ingestion_safety_eval():
    user_id = f"safety_eval_user_{uuid.uuid4().hex[:8]}"
    embedding_model = get_embedding_model()

    # Create 5 distinct temporary text files with varying sizes
    file_contents = [
        ("file_1.txt", "Section 1: Quantum computing architectures and qubits.\n" * 20),
        ("file_2.txt", "Section 2: Deep ocean hydrothermal vent ecosystems and benthic microbes.\n" * 30),
        ("file_3.txt", "Section 3: Aerospace hypersonic aerodynamics and thermal shielding.\n" * 25),
        ("file_4.txt", "Section 4: Renewable geothermal thermodynamics and closed-loop turbines.\n" * 35),
        ("file_5.txt", "Section 5: Autonomous vehicle computer vision and lidar point cloud fusion.\n" * 40),
    ]

    temp_paths = []
    expected_chunks_per_file = {}

    from src.ingest import load_document, enrich_metadata, chunk_documents

    for fname, content in file_contents:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        tmp.write(content)
        tmp.flush()
        tmp.close()
        temp_paths.append((tmp.name, fname))

        # Calculate exact chunks for this file
        raw = load_document(tmp.name)
        enriched = enrich_metadata(raw, fname)
        chunks = chunk_documents(enriched)
        expected_chunks_per_file[fname] = len(chunks)

    expected_total_chunks = sum(expected_chunks_per_file.values())
    print(f"[INGESTION SAFETY] 5 Files prepared. Expected chunks per file:")
    for fname, cnt in expected_chunks_per_file.items():
        print(f"  - {fname}: {cnt} chunks")
    print(f"Total Expected Chunks: {expected_total_chunks}")

    errors = []
    barrier = threading.Barrier(5)

    def worker(path, original_name):
        try:
            barrier.wait(timeout=10)
            t0 = time.perf_counter()
            count = run_ingestion(
                file_path=path,
                user_id=user_id,
                original_filename=original_name,
            )
            elapsed = time.perf_counter() - t0
            print(f"  [WORKER] Finished {original_name}: {count} chunks in {elapsed:.2f}s")
        except Exception as e:
            errors.append((original_name, str(e)))

    threads = []
    t_start = time.perf_counter()
    for path, fname in temp_paths:
        t = threading.Thread(target=worker, args=(path, fname))
        threads.append(t)
        t.start()

    for t in threads:
        t.join(timeout=120)

    total_time = time.perf_counter() - t_start

    # Verify results in FAISS index
    index_path = get_user_index_path(user_id)
    vs = FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)
    indexed_docs = list(vs.docstore._dict.values())
    actual_total_chunks = len(indexed_docs)

    chunks_by_file = {}
    for d in indexed_docs:
        src = d.metadata.get("source", "unknown")
        chunks_by_file[src] = chunks_by_file.get(src, 0) + 1

    print("\n[VERIFICATION]")
    print(f"Actual total chunks in index: {actual_total_chunks}")
    print(f"Expected total chunks:        {expected_total_chunks}")
    for fname, expected_cnt in expected_chunks_per_file.items():
        actual_cnt = chunks_by_file.get(fname, 0)
        status = "MATCH" if actual_cnt == expected_cnt else "MISMATCH"
        print(f"  - {fname}: {actual_cnt}/{expected_cnt} chunks [{status}]")

    is_safe = (actual_total_chunks == expected_total_chunks) and not errors
    print(f"\nIngestion Safety Result: {'PASSED (100% chunks preserved)' if is_safe else 'FAILED'}")

    result_data = {
        "user_id": user_id,
        "concurrent_files": 5,
        "elapsed_seconds": round(total_time, 2),
        "expected_total_chunks": expected_total_chunks,
        "actual_total_chunks": actual_total_chunks,
        "chunks_per_file": {
            fname: {
                "expected": expected_chunks_per_file[fname],
                "actual": chunks_by_file.get(fname, 0),
                "matched": chunks_by_file.get(fname, 0) == expected_chunks_per_file[fname]
            }
            for fname in expected_chunks_per_file
        },
        "errors": errors,
        "passed": is_safe
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)

    # Cleanup temp files and user vectorstore
    for p, _ in temp_paths:
        if os.path.exists(p):
            os.unlink(p)
    shutil.rmtree(f"vectorstore/{user_id}", ignore_errors=True)

    return is_safe


if __name__ == "__main__":
    success = run_ingestion_safety_eval()
    sys.exit(0 if success else 1)
