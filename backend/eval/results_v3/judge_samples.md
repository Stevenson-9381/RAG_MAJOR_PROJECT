# LLM-as-a-Judge Evaluation Samples

**Judge Model:** `openai/gpt-oss-120b` | **Pass Rate (Faithfulness >= 4):** `70.59%`

| ID | Question | Agent Answer | Faithfulness | Relevancy | Correctness | Unsupported Claims |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Q#31 | What exact compliance standard code is referenced for sanitizing persistent vector stores (e.g. NIST SP 800-88 Rev 1)? | NIST SP 800-88 Rev 1... | 5/5 | 5/5 | 5/5 | None |
| Q#12 | What is the time window allowed for departing corporate subscribers to download their stored data post-cancellation? | - Departing enterprise customers have **30 calendar days** following contract termination to export their data. - This w... | 4/5 | 5/5 | 5/5 | This window allows for the export of indexed documents, vector embeddings, and convers |
| Q#37 | How do the maintenance window schedule, notification advance notice period, and monthly availability SLA percentage interact during planned infrastructure downtime? | Based on the provided documents, these elements interact as follows:  *   **Maintenance Schedule:** Scheduled weekly inf... | 5/5 | 2/5 | 2/5 | None |
| Q#9 | How quickly must staff escalate an observed credentials disclosure or potential infiltration to administrators? | Based on the provided documents, staff must escalate an observed credential leak or potential intrusion within **1 hour*... | 4/5 | 5/5 | 4/5 | Report the incident to `security-incident@cloud` (email address is incomplete compared to expected `security-incident@cloudcorp.com`) |
| Q#27 | What exact model identifier is specified under GROQ_MODEL in DocMind's primary configuration? | The exact model identifier specified for the primary cloud provider (Groq) is **qwen/qwen3.8-27b**.  *   **Source:** `du... | 5/5 | 5/5 | 5/5 | None |
| Q#24 | What is the exact name of the re-ranking model cross-encoder/ms-marco-MiniLM-L-6-v2? | The exact name of the re-ranking model is **cross-encoder/ms-marco-MiniLM-L-6-v2**.... | 1/5 | 5/5 | 5/5 | The exact name of the re-ranking model is cross-encoder/ms-marco-MiniLM-L-6-v2. |
| Q#25 | What numerical values are assigned to BM25_WEIGHT and FAISS_WEIGHT in the hybrid search configuration? | - BM25_WEIGHT = 0.4 - FAISS_WEIGHT = 0.6... | 1/5 | 5/5 | 5/5 | BM25_WEIGHT = 0.4; FAISS_WEIGHT = 0.6 |
| Q#34 | What exact bcrypt work factor salt iteration count ($2b$12) is enforced during user password hashing? | The enforced bcrypt work factor is **12** (represented as `$2b$12`).... | 5/5 | 5/5 | 5/5 | None |
| Q#38 | Explain the end-to-end data lifecycle for a terminating tenant, detailing the export grace window, secure archival duration, and final NIST purge execution. | Based on the provided documents, the end-to-end data lifecycle for a terminating tenant is as follows:  *   **Export Gra... | 5/5 | 2/5 | 2/5 | None |
| Q#1 | What financial assistance is allocated to newly hired telecommuting staff to help equip their home workstation? | *   Newly hired full-time telecommuting employees receive a **one-time remote home office stipend of $1,500**. *   This ... | 4/5 | 5/5 | 5/5 | The fund must be used within the first 60 days of employment |
