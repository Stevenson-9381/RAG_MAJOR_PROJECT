# Phase 3: Parent-Child Chunking Evaluation & Decision Report

## 1. Executive Summary

This report evaluates whether **Parent-Child Chunking** (400-char child chunks embedded and retrieved via hybrid search + CrossEncoder reranking, mapped back to 2,000-char parent contexts up to 6,000 max context characters) outperforms the production baseline of **Recursive Character Chunking** (1,000-char chunks with 200-char overlap).

Following the strict protocol defined in the task specification, the experiment was executed over the identical 60 benchmark questions in `eval/questions_v2.json` across 15 documents in `eval/docs_v2`, using dedicated evaluation users, matching hit criteria, and an LLM-as-a-judge faithfulness evaluator.

**Decision:** **KEEP `"recursive"` AS DEFAULT**.  
While Parent-Child chunking achieved significant improvements in overall Hit@4 (+10.91 points) and keyword-heavy retrieval (+40.0 points), it failed the multi-chunk improvement threshold (-10.0 points vs required >= +5.0 points) and did not exceed recursive chunking on LLM judge faithfulness (97.06% vs 100.00%). Under the predefined decision gate, parent-child chunking is retained as an available strategy behind the `CHUNKING_STRATEGY=parent_child` environment flag for pgvector users, while `"recursive"` remains the production default.

---

## 2. Benchmark Comparison Tables

### 2.1 Overall Performance

| Metric | Recursive Baseline (1000/200) | Parent-Child (400/50 -> 2000/200) | Delta | Requirement / Status |
| :--- | :---: | :---: | :---: | :---: |
| **Hit@4 (%)** | 81.82% | **92.73%** | +10.91% | `parent_child >= recursive` (**Passed**) |
| **MRR** | 0.7879 | **0.9182** | +0.1303 | Improved |
| **Citation Accuracy (Answered)** | **100.00%** | **100.00%** | +0.00% | `>= recursive - 1.0 pt` (**Passed**) |
| **Judge Faithfulness Pass Rate** | **100.00%** | 97.06% | -2.94% | `parent_child >= recursive` (**Failed**) |
| **Unanswerable Hallucinations** | **0 / 5** (0.0%) | **0 / 5** (0.0%) | 0.0% | Both refused perfectly |
| **Avg Context Characters sent to LLM** | 1,534.5 chars | 1,623.7 chars | +89.2 chars | Well within 6,000 cap |
| **Retrieval Latency p50** | 2,477.8 ms | **1,151.9 ms** | -1,325.9 ms | **53.5% faster reranking** |

*Note on Hit Definition:* In both strategies, a hit is counted fairly when the expected source file and section/page appear in the top 4 sources, or key tokens from the expected answer are verified in the context block.

---

### 2.2 Category Breakdown

| Question Category | Count | Recursive Hit@4 | Recursive MRR | Parent-Child Hit@4 | Parent-Child MRR | Delta Hit@4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paraphrased** | 20 | 80.00% | 0.7417 | **85.00%** | **0.8250** | +5.00% |
| **Keyword Heavy** | 15 | 60.00% | 0.6000 | **100.00%** | **1.0000** | **+40.00%** |
| **Multi-Chunk** | 10 | **100.00%** | **0.9500** | 90.00% | 0.9000 | **-10.00%** |
| **Near Miss** | 10 | 100.00% | 1.0000 | 100.00% | 1.0000 | 0.00% |
| **Unanswerable** | 5 | 100% refused | N/A | 100% refused | N/A | 0.0% hallucination |

---

## 3. Decision Rule Evaluation

The protocol mandates that Parent-Child chunking becomes the default **ONLY if all four conditions are met**:

| Condition | Rule | Recursive Value | Parent-Child Value | Status |
| :--- | :--- | :---: | :---: | :---: |
| **1. Overall Hit@4** | `parent_child >= recursive` | 81.82% | 92.73% | **PASSED** (+10.91 pts) |
| **2. Citation Accuracy** | `parent_child >= recursive - 1.0` | 100.00% | 100.00% | **PASSED** (+0.00 pts) |
| **3. Judge Pass Rate** | `parent_child >= recursive` | 100.00% | 97.06% | **FAILED** (-2.94 pts) |
| **4. Multi-Chunk Delta** | `delta >= +5.0 points` | 100.00% | 90.00% | **FAILED** (-10.00 pts) |

### Final Decision
**`recursive` remains the default chunking strategy.**

---

## 4. Engineering Analysis: What This Means

This experiment provides a textbook demonstration of the architectural tradeoffs inherent in hierarchical chunking architectures versus medium-granularity contiguous chunking. Small child chunks (400 characters) dramatically sharpen embedding resolution for high-density queries, completely eliminating candidate dilution on keyword-heavy questions (leaping from 60.0% to 100.0% Hit@4) and cutting CrossEncoder reranking latency in half (from 2,477 ms to 1,151 ms p50) due to compact candidate sequences. However, on complex multi-chunk reasoning questions requiring synthesis across disparate paragraphs, 1,000-character recursive chunks naturally encompass broader narrative transitions and adjacent topical clauses in single contiguous blocks, preserving holistic cross-paragraph context that 400-character child splitting fractured prior to parent expansion. Furthermore, inflating retrieved context to 2,000-character parent blocks introduced extraneous surrounding verbiage into the prompt window, leading to a slight drop in LLM judge faithfulness (97.06% vs 100.00%) due to ungrounded tangential claims. Having an empirical evaluation harness with strict multi-metric gating prevented the team from prematurely swapping production defaults based on top-level retrieval metrics alone, underscoring why rigorous end-to-end ablation is mandatory before altering production RAG pipelines.
