# GitHub Repository Setup & Quality Gate Configuration Guide

This guide details the manual configuration steps required in GitHub for repository [`stevejoy-9381/RAG_MAJOR_PROJECT`](https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT) to enable automated CI builds, evaluation quality gates, and branch protection.

---

## 1. Add Repository Secret: `GROQ_API_KEY`

The evaluation quality gate (`.github/workflows/eval_gate.yml`) includes an `llm-gate` job that benchmarks citation accuracy, tool selection routing, LLM judge faithfulness, and prompt injection defense.

1. Navigate to **Settings** > **Secrets and variables** > **Actions** in your GitHub repository:
   - URL: `https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/settings/secrets/actions`
2. Under the **Repository secrets** tab, click **New repository secret**.
3. Configure the secret:
   - **Name**: `GROQ_API_KEY`
   - **Secret**: `<Your-Groq-API-Key>` (starts with `gsk_...`)
4. Click **Add secret**.

> [!NOTE]
> The workflow is configured to skip cleanly on fork pull requests where secrets are inaccessible, preventing external PR failure while preserving evaluation gating for repository contributors.

---

## 2. Add Repository Variable: `GROQ_MODEL`

The evaluation gate allows changing the target production Groq model without editing workflow files.

1. In **Settings** > **Secrets and variables** > **Actions**, click the **Variables** tab:
   - URL: `https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/settings/variables/actions`
2. Click **New repository variable**.
3. Configure the variable:
   - **Name**: `GROQ_MODEL`
   - **Value**: `qwen/qwen3.8-27b` (or `llama-3.3-70b-versatile`)
4. Click **Add variable**.

---

## 3. Configure Branch Protection for `main`

To prevent regressions in retrieval quality and ensure all lint and unit tests pass before code is merged:

1. Navigate to **Settings** > **Branches** (or **Rules** > **Rulesets**):
   - URL: `https://github.com/stevejoy-9381/RAG_MAJOR_PROJECT/settings/branches`
2. Click **Add branch protection rule** (or create a new ruleset targeting the default branch `main`).
3. Set **Branch name pattern** to `main`.
4. Configure the protection rules:
   - Check **Require a pull request before merging**.
   - Check **Require status checks to pass before merging**.
   - Check **Require branches to be up to date before merging**.
5. In the **Status checks that are required** search box, select:
   - `backend` (enforces Ruff lint and `pytest -m "not live"`)
   - `frontend` (enforces ESLint and Next.js production build)
   - `retrieval-gate` (enforces Hit@4 >= 98% and MRR >= 0.9518 on 15 enterprise docs)
   - *(Optional)* `llm-gate` (checks citation accuracy, tool selection, judge pass rate, and prompt injection; keep optional if accepting external fork PRs)
6. Click **Save changes** (or **Create rule**).

---

## 4. Verification

Once configured, verify your setup:
1. Open a test Pull Request touching `backend/src/`.
2. Confirm the three mandatory status checks appear:
   - `CI / backend`
   - `CI / frontend`
   - `Evaluation Quality Gate / retrieval-gate`
3. Confirm that the PR merge button is disabled until all checks succeed.
