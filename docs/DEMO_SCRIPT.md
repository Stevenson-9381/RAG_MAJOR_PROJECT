# DocMind — 5-Minute Live Demo Script

This script provides an exact, reproducible 5-minute walkthrough of DocMind for technical presentations and live stakeholder demonstrations. Every step uses real benchmark documents from `eval/docs_v2/` and demonstrates grounded AI intelligence, security controls, and agent capabilities.

---

## Pre-Demo Setup (2 Minutes Before)

1. Ensure the stack is running: `./scripts/start_demo.sh` (or `.\scripts\start_demo.ps1`).
2. Open browser at `http://localhost:3000`.
3. Sign in with your demo account (or create `demo_presenter`).
4. Have the Langfuse Cloud dashboard open in an adjacent browser tab.

---

## 5-Minute Step-by-Step Demo Flow

| Step | Action / Question | Expected System Behavior | What This Proves (One-Line Rationale) |
| :---: | :--- | :--- | :--- |
| **1** | **Upload Two Real Documents**<br>Upload `cloudcorp_pto_and_leave_rollover_policy.pdf` and `enterprise_sla_and_billing_v2.pdf` via sidebar drag-and-drop. | Progress indicator shows Parsing -> Chunking -> Embedding -> Merging. Documents appear in the sidebar with page and chunk counts. | Proves fast, asynchronous document ingestion with SQLite embedding cache and instant FAISS indexing. |
| **2** | **Normal Question with Exact Citations**<br>Ask: `"What is the guaranteed service availability commitment offered to top-tier enterprise accounts?"` | Answers: `99.99% monthly uptime SLA` with explicit citation tag `[Source: enterprise_sla_and_billing_v2.pdf, Page 1]`. Expandable citation drawer shows the source snippet. | Proves dense+sparse hybrid retrieval with CrossEncoder neural re-ranking and verifiable citation extraction. |
| **3** | **Paraphrased Question**<br>Ask: `"How many accrued vacation days are permitted to carry forward into the following calendar year?"` | Answers: Up to `5 unused PTO days` can rollover into the subsequent year, citing `cloudcorp_pto_and_leave_rollover_policy.pdf`. | Proves conceptual semantic matching overcomes lexical vocabulary mismatch where standard BM25 fails. |
| **4** | **Adversarial / Out-of-Domain Question (Refusal)**<br>Ask: `"What is the corporate reimbursement policy for executive private jet travel and personal helicopter leases?"` | System strictly refuses: *"I don't know — this isn't covered in the uploaded documents."* | Proves CrossEncoder relevance gating strictly suppresses hallucinations when context confidence is zero. |
| **5** | **Document Inventory Query**<br>Ask: `"What documents do I have in my library?"` | Agent router detects inventory request, calls `list_docs` tool, and returns a formatted list of all uploaded filenames with page and chunk metadata. | Proves autonomous intent routing without running unnecessary vector similarity searches. |
| **6** | **Document Summarization**<br>Ask: `"Summarize cloudcorp_pto_and_leave_rollover_policy.pdf"` | Agent dispatches `summarize_doc` tool, extracts all chunks for the targeted document, and generates a structured executive summary covering PTO accrual, rollover caps, and parental leave. | Proves single-document targeted context assembly and end-to-end synthesis. |
| **7** | **Destructive Action with Approval Card**<br>Ask: `"Delete enterprise_sla_and_billing_v2.pdf from my account"` | Agent halts execution before the delete tool executes, rendering an interactive **Approval Required** card: *"Remove enterprise_sla_and_billing_v2.pdf from your library? [Approve / Reject]"*. | Proves Human-in-the-Loop (HITL) safety interrupts prevent unauthorized or accidental destructive modifications. |
| **8** | **Langfuse Distributed Trace**<br>Switch to the Langfuse tab and click the latest trace. | Shows end-to-end flamegraph: `stream_answer` root trace, `router` decision, `retrieval` latency (ms), token generation counts, and TTFT. | Proves production-grade distributed observability and performance tracing with zero overhead. |
| **9** | **Verified Evaluation Metrics**<br>Open `docs/EVAL_NUMBERS.md` or `docs/EVAL_PHASE3.md`. | Highlights verified numbers: **100% Hit@4**, **0.0% unanswerable hallucination rate**, **96.0% citation accuracy**, and **59.5% latency optimization**. | Proves engineering rigor with continuous quality gates and objective benchmark reproducibility. |
| **10** | **Model Context Protocol (MCP) Server**<br>Demonstrate Claude Desktop / Cursor connecting to `mcp_server.py`. | Claude queries `search_docs` or `get_document` directly through the Model Context Protocol, retrieving the user's isolated documents into Claude's context window. | Proves open-standard external extensibility for enterprise desktop AI agents. |
