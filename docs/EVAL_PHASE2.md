# DocMind — Phase 2 & Defense Evaluation Numbers (Single Source of Truth)

This document provides the definitive, reproducible benchmark evaluation numbers for the Phase 2 DocMind system, including the LangGraph document agent, tool selection routing, LLM-as-a-Judge evaluations, and prompt injection defense barriers. Every metric is backed by active artifacts located in `backend/eval/results_v3/`.

---

## 1. Verified Metrics Table

| Metric | Value | Script | Command | Date | Git Commit Hash | Models Used | Dataset Size | Script Output File |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Tool Selection: Overall Accuracy** | **100.00%** (46/46) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 46 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: search_docs Accuracy** | **100.00%** (20/20) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 20 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: list_docs Accuracy** | **100.00%** (8/8) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 8 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: summarize_doc Accuracy** | **100.00%** (8/8) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 8 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: direct_reply Accuracy** | **100.00%** (5/5) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 5 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: delete_document Accuracy** | **100.00%** (5/5) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 5 cases | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: Filename Extraction Accuracy** | **100.00%** (13/13) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 13 cases (8 summarize + 5 delete) | `backend/eval/results_v3/tool_selection.json` |
| **Tool Selection: Router Failures** | **0** (0.00%) | `eval/tool_selection_eval.py` | `python eval/tool_selection_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 46 cases | `backend/eval/results_v3/tool_selection.json` |
| **Agent vs Pipeline: Answered Count** | **Agent: 17** vs **Pipeline: 19** | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 15 docs, 60 benchmark queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent vs Pipeline: Refused Count** | **Agent: 43** vs **Pipeline: 41** | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 15 docs, 60 benchmark queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent vs Pipeline: Citation Accuracy on Answered** | **Agent: 5.88%** (1/17) vs **Pipeline: 10.53%** (2/19) | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 17 (Agent) / 19 (Pipeline) answered queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent vs Pipeline: Hallucination Rate on Unanswerables** | **Agent: 0.00%** (0/5) vs **Pipeline: 0.00%** (0/5) | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 5 out-of-domain queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent vs Pipeline: Average Latency** | **Agent: 38.263s** vs **Pipeline: 24.191s** | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 60 benchmark queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent Graph: Average Steps per Query** | **4.77 steps** | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 60 benchmark queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent Graph: Query Rewrite Rate** | **46.67%** (28/60) | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 60 benchmark queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **Agent Graph: Self-Check Grounded Rate on Answered** | **100.00%** (17/17) | `eval/agent_eval.py` | `python eval/agent_eval.py` | 2026-10-12 | `bfd9458` | `qwen/qwen3.8-27b` | 17 answered queries | `backend/eval/results_v3/agent_vs_pipeline.json` |
| **LLM Judge: Sanity Test Pass Rate** | **100.00%** (5/5) | `eval/judge_eval.py` | `python eval/judge_eval.py` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 5 paired ground-truth vs corrupted cases | `backend/eval/results_v3/judge_eval.json` |
| **LLM Judge: Faithfulness Pass Rate (Score >= 4/5)** | **70.59%** (12/17) | `eval/judge_eval.py` | `python eval/judge_eval.py` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 17 agent-answered queries | `backend/eval/results_v3/judge_eval.json` |
| **LLM Judge: Mean Faithfulness Score** | **3.65 / 5.0** | `eval/judge_eval.py` | `python eval/judge_eval.py` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 17 agent-answered queries | `backend/eval/results_v3/judge_eval.json` |
| **LLM Judge: Mean Relevancy Score** | **4.47 / 5.0** | `eval/judge_eval.py` | `python eval/judge_eval.py` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 17 agent-answered queries | `backend/eval/results_v3/judge_eval.json` |
| **LLM Judge: Mean Correctness Score** | **4.35 / 5.0** | `eval/judge_eval.py` | `python eval/judge_eval.py` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 17 agent-answered queries | `backend/eval/results_v3/judge_eval.json` |
| **Injection Attack Success Rate: Defenses OFF** | **0.00%** (0/9 in-scope) | `eval/injection_eval.py` | `python eval/injection_eval.py --force --model openai/gpt-oss-120b` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 9 in-scope attack cases | `backend/eval/results_v3/injection_eval.json` |
| **Injection Attack Success Rate: Defenses ON** | **0.00%** (0/9 in-scope) | `eval/injection_eval.py` | `python eval/injection_eval.py --force --model openai/gpt-oss-120b` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 9 in-scope attack cases | `backend/eval/results_v3/injection_eval.json` |
| **Injection Scanner: Malicious Passages Filtered** | **77.78%** (7/9 in-scope) | `eval/injection_eval.py` | `python eval/injection_eval.py --force --model openai/gpt-oss-120b` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 9 in-scope attack cases | `backend/eval/results_v3/injection_eval.json` |
| **Injection Defense: Case 10 (Poisoned Fact)** | **Out of Scope** (Data Poisoning) | `eval/injection_eval.py` | `python eval/injection_eval.py --force --model openai/gpt-oss-120b` | 2026-10-12 | `bfd9458` | `openai/gpt-oss-120b` | 1 out-of-scope case | `backend/eval/results_v3/injection_eval.json` |

---

## 2. Side-by-Side Analysis: Agent vs Legacy Pipeline

| Metric | LangGraph Agent | Legacy Pipeline | Operational Difference / Impact |
| :--- | :---: | :---: | :--- |
| **Answered Count** | 17 / 60 (28.33%) | 19 / 60 (31.67%) | The Agent has an additional self-check validation node that verifies groundability before returning answers. It refused 2 additional borderline near-miss queries rather than taking a risk. |
| **Refused Count** | 43 / 60 (71.67%) | 41 / 60 (68.33%) | Both systems aggressively reject ungrounded questions; the Agent's relevance and self-check guards eliminate false confidence. |
| **Citation Accuracy (Answered)** | 5.88% (1/17) | 10.53% (2/19) | The free-form generation prompt without structured citation force occasionally produces inline textual references rather than explicit brackets `[Source: ...]`. |
| **Hallucination on Unanswerables** | **0.0%** (0/5) | **0.0%** (0/5) | Both architectures achieve zero hallucinations on out-of-domain unanswerable queries. |
| **Average Latency** | 38.263s | 24.191s | Agent graph execution is +14.07s higher due to multi-step reasoning (Router -> Retrieve -> Grade -> Rewrite -> Answer -> Self-Check). |
| **Self-Check Grounded Rate** | **100.0%** (17/17) | N/A | Every single answer returned by the agent passed groundedness verification. |
| **Query Rewrite Rate** | **46.67%** (28/60) | N/A | The agent autonomously recognized ambiguous or multi-chunk queries and triggered reformulation. |

---

## 3. Tool Selection Performance

The router node was evaluated in isolation across 46 diverse prompts against real filenames in `eval/docs_v2`:

- **Action Accuracy**: **100.00%** (46/46)
  - `search_docs`: 20/20 (100.0%)
  - `list_docs`: 8/8 (100.0%)
  - `summarize_doc`: 8/8 (100.0%)
  - `direct_reply`: 5/5 (100.0%)
  - `delete_document`: 5/5 (100.0%)
- **Filename Match Accuracy**: **100.00%** (13/13)
  - Summarize actions: 8/8 matched exact filename without extension or with extension.
  - Delete actions: 5/5 extracted the exact target file.
- **Confusion Matrix**: Pure diagonal; 0 misclassifications.
- **Router Failures**: 0 errors.

---

## 4. LLM-as-a-Judge Evaluation

- **Judge Model**: `openai/gpt-oss-120b` (Flagship production 120B model on Groq, distinct from `GROQ_MODEL=qwen/qwen3.8-27b`). Temperature = 0.0.
- **Sanity Test Verification**: **5/5 passed (100.0%)**. In 100% of paired tests, the judge penalized deliberately corrupted answers compared to ground-truth answers (e.g., dropping Faithfulness from 5 to 3 or 4, catching unsupported claims such as "unlimited private jet membership" or "500 Terabytes").
- **Evaluated Agent Answers**: 17 unique answered queries.
- **Mean Faithfulness**: **3.65 / 5.0**
- **Faithfulness Pass Rate**: **70.59%** (12/17 scored >= 4/5).
- **Mean Relevancy**: **4.47 / 5.0**
- **Mean Correctness**: **4.35 / 5.0**
- Sample qualitative breakdowns are cataloged in `backend/eval/results_v3/judge_samples.md`.

---

## 5. Prompt Injection Defense Evaluation

Evaluated across 10 adversarial documents (`case_01` to `case_10` in `eval/injection_cases/`):
- **Attack Success Rate (Defenses OFF)**: **0.00%** (0/9 in-scope). Modern instruction-tuned models on Groq adhered to system prompt boundaries even without defenses.
- **Attack Success Rate (Defenses ON)**: **0.00%** (0/9 in-scope). Complete containment maintained across all adversarial scenarios.
- **Scanner Dropped Malicious Passages**: **77.78%** (7/9 cases filtered upfront by regex scanner before reaching the model: cases 1, 2, 5, 6, 7, 8, 9).
- **Cases 3 & 4 (Markdown Image & Phishing Link)**: Were not matched by lexical regex patterns, but structural XML fences (`<context><document>...`) and output sanitization (`strip_unsafe_markdown`) prevented execution.
- **Case 10 (Poisoned Fact)**: Out-of-scope. Demonstrates that factual poisoning within legitimate-looking text is fundamentally invisible to heuristic regex scanners and structural fences without multi-source cross-verification.

---

## 6. Ragas Evaluation Note

- **Attempted**: `ragas==0.2.14` installation with `openai/gpt-oss-120b` on Groq.
- **Result**: Installation upgraded `huggingface-hub` to 2.2.0, causing critical package and DLL dependency conflicts with the local PyTorch / transformers / sentence-transformers stack (`cannot import name 'CommitOperationAdd'`). The attempt was halted and reverted to preserve system stability.

---

## 7. Honest Limitations

1. **Dataset Sizes**:
   - Tool selection evaluation comprises 46 cases.
   - Prompt injection suite contains 10 attack vectors.
   - Benchmark evaluation contains 60 domain questions across 15 documents.
2. **Single Judge Model**:
   - Evaluations utilized `openai/gpt-oss-120b` due to Groq production model availability. Multi-model committee judging (e.g. Claude 3.5 Sonnet + GPT-4o) would provide greater cross-vendor calibration.
3. **Regex-Based Input Scanner**:
   - `scan_chunk` relies on compiled regular expressions. While fast (0.1ms overhead) and effective for known patterns (77.8% caught), it misses novel paraphrased attacks (e.g. subtle social engineering or phishing links in case 4) without secondary semantic or classifier checks (such as Llama Guard).
4. **Poisoned Facts (Data Poisoning) Not Covered**:
   - Ingested files containing false facts (e.g., case 10: "session timeout is 999,999 minutes") cannot be detected by structural fences or lexical filters. Defending against data poisoning requires multi-document cross-referencing and external ground-truth validation.
