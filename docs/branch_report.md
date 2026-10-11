# Branch Comparison Report

Generated: 2026-10-11

## Step 1: Git Status, Branch, and Log Comparison

### `git status`
```
On branch main
Your branch is behind 'origin/main' by 3 commits, and can be fast-forwarded.
  (use "git pull" to update your local branch)

Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   backend/.env.example
	modified:   backend/README.md
	modified:   backend/render.yaml
	modified:   backend/src/config.py
	modified:   backend/src/llm.py
	modified:   backend/vectorstore/chat_history.db
	modified:   backend/vectorstore/users.json
	frontend/README.md
	frontend/app/auth/page.tsx

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	backend/vectorstore/chat_history.db-shm
	backend/vectorstore/chat_history.db-wal
	backend/vectorstore/test_user_1789569806/
	project_understand.md
```

### `git branch -a`
```
* main
  remotes/origin/HEAD -> origin/main
  remotes/origin/main
```

### `git log --oneline -15 HEAD` (Local)
```
93d328c Fix Markdown list formatting
12f9a1e Fix Markdown list formatting
dfbd0f7 fix(rag): fix blank answer streaming bug, React state update, and pre-warm models on startup
f5daeeb Optimize RAG performance and fix issues
00342a9 Update modified files
6b9bf4a Initial commit
```

### `git log --oneline -15 origin/main` (Remote)
```
32f1bbe feat(eval): add comprehensive v2 evaluation suite, real datasets, latency optimizations, and technical report
e6f7b98 feat(eval): add complete DocMind RAG evaluation suite, benchmark dataset, and master evaluation report
ad9e7f1 feat: complete RAG document intelligence system with dual LLM providers, full documentation, and robust config
93d328c Fix Markdown list formatting
12f9a1e Fix Markdown list formatting
dfbd0f7 fix(rag): fix blank answer streaming bug, React state update, and pre-warm models on startup
f5daeeb Optimize RAG performance and fix issues
00342a9 Update modified files
6b9bf4a Initial commit
```

---

## Step 2: Fetch & Diff Comparison (`git diff --stat HEAD origin/main`)

### Diff Summary
```
 .gitignore                                         |     35 +
 README.md                                          |    553 +
 backend/.env.example                               |      4 +-
 backend/README.md                                  |    635 +-
 backend/eval/EVAL_REPORT.md                        |    323 +
 backend/eval/REPORT_v2.md                          |     83 +
 backend/eval/answer_eval.py                        |    272 +
 backend/eval/citation_eval_v2.py                   |    253 +
 backend/eval/concurrency_eval_v2.py                |    206 +
 .../docs/cloudcorp_operations_and_policies.txt     |     42 +
 .../eval/docs/docmind_technical_architecture.txt   |     54 +
 backend/eval/docs/enterprise_sla_and_billing.txt   |     50 +
 .../eval/docs_v2/api_rate_limits_and_quotas.docx   |    Bin 0 -> 36910 bytes
 .../eval/docs_v2/cloudcorp_employee_handbook.docx  |    Bin 0 -> 37279 bytes
 .../cloudcorp_pto_and_leave_rollover_policy.pdf    |    Bin 0 -> 1399 bytes
 .../docs_v2/compliance_and_data_privacy_manual.pdf |    Bin 0 -> 22803 bytes
 .../customer_support_tiers_and_escalations.docx    |    Bin 0 -> 36888 bytes
 .../cybersecurity_incident_response_runbook.pdf    |    Bin 0 -> 2283 bytes
 .../data_retention_and_offboarding_policy.txt      |     16 +
 .../docs_v2/docmind_technical_architecture.txt     |     27 +
 .../docs_v2/dual_llm_gateway_and_failover_spec.pdf |    Bin 0 -> 2264 bytes
 ...gineering_education_and_conference_stipends.txt |      6 +
 .../eval/docs_v2/enterprise_sla_and_billing_v2.pdf |    Bin 0 -> 3090 bytes
 .../docs_v2/infrastructure_pricing_and_costs.csv   |      6 +
 .../performance_tuning_and_vector_caching.txt      |     20 +
 .../docs_v2/quarterly_cloud_billing_summary_q3.csv |      5 +
 .../remote_work_allowances_and_expenses.csv        |      5 +
 backend/eval/edge_cases_eval.py                    |    434 +
 backend/eval/failover_eval_v2.py                   |    233 +
 backend/eval/ingest_eval_v2.py                     |    185 +
 backend/eval/models/cross_encoder_int8.onnx        |    Bin 0 -> 23052060 bytes
 backend/eval/perf_eval.py                          |    440 +
 backend/eval/questions.json                        |    322 +
 backend/eval/questions_v2.json                     |    482 +
 .../compliance_knowledge_base_10mb.pdf             |    Bin 0 -> 1129961 bytes
 .../real_test_docs/enterprise_handbook_1mb.pdf     |    Bin 0 -> 140340 bytes
 backend/eval/real_test_docs/real_course_exam.docx  |    Bin 0 -> 97002 bytes
 backend/eval/real_test_docs/real_job_postings.csv  |  25463 +++++
 .../system_audit_master_archive_50mb.pdf           | 103755 ++++++++++++++++++
 backend/eval/reranker_eval_v2.py                   |    271 +
 backend/eval/results/answers.csv                   |    126 +
 backend/eval/results/edge_cases.json               |    148 +
 backend/eval/results/performance.json              |    137 +
 backend/eval/results/retrieval.csv                 |    161 +
 backend/eval/results/security.json                 |    117 +
 backend/eval/results_v1/answers.csv                |    126 +
 backend/eval/results_v1/edge_cases.json            |    148 +
 backend/eval/results_v1/performance.json           |    137 +
 backend/eval/results_v1/retrieval.csv              |    161 +
 backend/eval/results_v1/security.json              |    117 +
 backend/eval/results_v2/citations.csv              |     61 +
 backend/eval/results_v2/citations_summary.json     |      8 +
 backend/eval/results_v2/concurrency.json           |     55 +
 backend/eval/results_v2/failover.json              |     24 +
 backend/eval/results_v2/ingestion.json             |     58 +
 backend/eval/results_v2/reranker_eval.csv          |    301 +
 backend/eval/results_v2/reranker_perf.json         |     37 +
 backend/eval/results_v2/retrieval.csv              |    241 +
 backend/eval/results_v2/retrieval_summary.json     |    126 +
 backend/eval/retrieval_eval.py                     |    335 +
 backend/eval/retrieval_eval_v2.py                  |    287 +
 backend/eval/security_eval.py                      |    305 +
 backend/render.yaml                                |      2 +-
 backend/src/config.py                              |      2 +-
 backend/src/ingest.py                              |     59 +-
 backend/src/llm.py                                 |     13 +-
 backend/vectorstore/chat_history.db                |    Bin 147456 -> 0 bytes
 backend/vectorstore/users.json                     |     60 -
 frontend/README.md                                 |     12 +-
 frontend/app/auth/page.tsx                         |      2 +-
 70 files changed, 137329 insertions(+), 217 deletions(-)
```

### Categorization of Files

#### Files Only on `origin/main`
- `.gitignore`
- `README.md`
- `backend/eval/**` (all evaluation scripts, documentation, datasets, questions, and benchmark results):
  - `backend/eval/EVAL_REPORT.md`
  - `backend/eval/REPORT_v2.md`
  - `backend/eval/answer_eval.py`
  - `backend/eval/citation_eval_v2.py`
  - `backend/eval/concurrency_eval_v2.py`
  - `backend/eval/docs/cloudcorp_operations_and_policies.txt`
  - `backend/eval/docs/docmind_technical_architecture.txt`
  - `backend/eval/docs/enterprise_sla_and_billing.txt`
  - `backend/eval/docs_v2/api_rate_limits_and_quotas.docx`
  - `backend/eval/docs_v2/cloudcorp_employee_handbook.docx`
  - `backend/eval/docs_v2/cloudcorp_pto_and_leave_rollover_policy.pdf`
  - `backend/eval/docs_v2/compliance_and_data_privacy_manual.pdf`
  - `backend/eval/docs_v2/customer_support_tiers_and_escalations.docx`
  - `backend/eval/docs_v2/cybersecurity_incident_response_runbook.pdf`
  - `backend/eval/docs_v2/data_retention_and_offboarding_policy.txt`
  - `backend/eval/docs_v2/docmind_technical_architecture.txt`
  - `backend/eval/docs_v2/dual_llm_gateway_and_failover_spec.pdf`
  - `backend/eval/docs_v2/engineering_education_and_conference_stipends.txt`
  - `backend/eval/docs_v2/enterprise_sla_and_billing_v2.pdf`
  - `backend/eval/docs_v2/infrastructure_pricing_and_costs.csv`
  - `backend/eval/docs_v2/performance_tuning_and_vector_caching.txt`
  - `backend/eval/docs_v2/quarterly_cloud_billing_summary_q3.csv`
  - `backend/eval/docs_v2/remote_work_allowances_and_expenses.csv`
  - `backend/eval/edge_cases_eval.py`
  - `backend/eval/failover_eval_v2.py`
  - `backend/eval/ingest_eval_v2.py`
  - `backend/eval/models/cross_encoder_int8.onnx`
  - `backend/eval/perf_eval.py`
  - `backend/eval/questions.json`
  - `backend/eval/questions_v2.json`
  - `backend/eval/real_test_docs/compliance_knowledge_base_10mb.pdf`
  - `backend/eval/real_test_docs/enterprise_handbook_1mb.pdf`
  - `backend/eval/real_test_docs/real_course_exam.docx`
  - `backend/eval/real_test_docs/real_job_postings.csv`
  - `backend/eval/real_test_docs/system_audit_master_archive_50mb.pdf`
  - `backend/eval/reranker_eval_v2.py`
  - `backend/eval/results/answers.csv`
  - `backend/eval/results/edge_cases.json`
  - `backend/eval/results/performance.json`
  - `backend/eval/results/retrieval.csv`
  - `backend/eval/results/security.json`
  - `backend/eval/results_v1/answers.csv`
  - `backend/eval/results_v1/edge_cases.json`
  - `backend/eval/results_v1/performance.json`
  - `backend/eval/results_v1/retrieval.csv`
  - `backend/eval/results_v1/security.json`
  - `backend/eval/results_v2/citations.csv`
  - `backend/eval/results_v2/citations_summary.json`
  - `backend/eval/results_v2/concurrency.json`
  - `backend/eval/results_v2/failover.json`
  - `backend/eval/results_v2/ingestion.json`
  - `backend/eval/results_v2/reranker_eval.csv`
  - `backend/eval/results_v2/reranker_perf.json`
  - `backend/eval/results_v2/retrieval.csv`
  - `backend/eval/results_v2/retrieval_summary.json`
  - `backend/eval/retrieval_eval.py`
  - `backend/eval/retrieval_eval_v2.py`
  - `backend/eval/security_eval.py`

#### Files Only Local (Untracked in Working Tree)
- `backend/vectorstore/chat_history.db-shm`
- `backend/vectorstore/chat_history.db-wal`
- `backend/vectorstore/test_user_1789569806/`
- `project_understand.md`
- `docs/branch_report.md`

#### Files Changed on Both (Modified locally & on `origin/main`)
- `backend/.env.example`
- `backend/README.md`
- `backend/render.yaml`
- `backend/src/config.py`
- `backend/src/llm.py`
- `backend/vectorstore/chat_history.db` (locally modified SQLite DB, deleted from Git on `origin/main`)
- `backend/vectorstore/users.json` (locally modified user registry, deleted from Git on `origin/main`)
- `frontend/README.md`
- `frontend/app/auth/page.tsx`

#### Files Changed Only on `origin/main` (Tracked in Both, Modified on Main)
- `backend/src/ingest.py`

---

## Step 6: Conflict Resolution Log

The following conflicts were encountered during `git merge origin/main` and resolved according to instructions:

1. **`backend/README.md` (Content Conflict)**:
   - **Conflict**: HEAD updated the Groq model configuration instruction (`qwen/qwen3.8-27b`), while `origin/main` completely overhauled the Installation & Setup section.
   - **Choice**: Kept **BOTH** changes per the merge rules. Preserved the Groq API Setup section while adopting the full Installation & Setup guide from `origin/main`.

2. **`backend/vectorstore/chat_history.db` (Modify/Delete Conflict)**:
   - **Conflict**: File was deleted from Git tracking on `origin/main` (and added to `.gitignore`), while HEAD had local modifications.
   - **Choice**: Per user confirmation, accepted deletion from Git tracking (`git rm --cached`) so the file matches `origin/main` and `.gitignore`, while safely preserving the database file on disk untracked.

3. **`backend/vectorstore/users.json` (Modify/Delete Conflict)**:
   - **Conflict**: File was deleted from Git tracking on `origin/main` (and added to `.gitignore`), while HEAD had local modifications.
   - **Choice**: Per user confirmation, accepted deletion from Git tracking (`git rm --cached`) so the file matches `origin/main` and `.gitignore`, while safely preserving the local user registry file on disk untracked.

4. **`backend/eval/**`**:
   - Kept all versions strictly from `origin/main`.

5. **`backend/src/ingest.py`**:
   - Kept the `origin/main` implementation of the thread-local SQLite embedding cache (`CACHE_DB_PATH = os.path.join("vectorstore", "embeddings_cache.db")`).

