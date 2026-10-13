# DocMind — 10-Minute Pre-Demo Checklist

This checklist ensures flawless live presentations by catching common environmental failures (port collisions, API quota exhaustion, unseeded indices) before stepping on stage.

---

## ⏱️ Pre-Flight Verification (T-10 to T-0 Minutes)

### 1. Network & Port Availability (T-10 mins)
- [ ] **Check Port 8000**: Ensure no background zombie Python/Uvicorn process holds port 8000:
  ```powershell
  # Windows PowerShell
  Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
  # Linux / macOS
  lsof -i :8000
  ```
- [ ] **Check Port 3000**: Ensure no lingering Next.js or Node instance occupies port 3000:
  ```powershell
  Get-NetTCPConnection -LocalPort 3000 -ErrorAction SilentlyContinue
  ```
- [ ] **Internet Access**: Verify active internet connectivity for Groq API Cloud and Langfuse.

---

### 2. LLM Provider Health & Keys (T-8 mins)
- [ ] **Groq API Key**: Validate that `GROQ_API_KEY` is present in `backend/.env` and passes a ping test:
  ```bash
  python -c "import os, requests; from dotenv import load_dotenv; load_dotenv('backend/.env'); res = requests.post('https://api.groq.com/openai/v1/chat/completions', headers={'Authorization': f'Bearer {os.getenv(\"GROQ_API_KEY\")}'}, json={'model':'llama-3.1-8b-instant','messages':[{'role':'user','content':'ping'}],'max_tokens':1}); print('Groq Status:', res.status_code)"
  ```
- [ ] **Groq Model Name**: Confirm `GROQ_MODEL=qwen/qwen3.8-27b` (or active model) is configured.
- [ ] **Ollama Service (If Offline Mode is Included)**: If demonstrating offline mode, verify the local daemon:
  ```bash
  ollama list
  curl http://localhost:11434/api/tags
  ```

---

### 3. Agent & Feature Flag Alignment (T-6 mins)
- [ ] **Agent Flag**: Decide whether demonstrating the autonomous LangGraph agent:
  - For multi-step agent reasoning, tool selection, and HITL approval card: set `AGENT_ENABLED=true` in `backend/.env`.
  - For ultra-fast sub-second hybrid retrieval speed: set `AGENT_ENABLED=false`.
- [ ] **Answer Cache**: Ensure `ANSWER_CACHE_ENABLED=true` so repeated questions demonstrate instant sub-50ms playback.

---

### 4. Observability & Langfuse Dashboard (T-4 mins)
- [ ] **Langfuse Keys**: Ensure `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured in `backend/.env`.
- [ ] **Open Browser Tab**: Open [cloud.langfuse.com](https://cloud.langfuse.com) in advance so the trace dashboard is already loaded and ready to showcase immediately after answering a prompt.

---

### 5. Database Schema & Demo Seed Data (T-2 mins)
- [ ] **Alembic Migrations**: Verify database migrations are fully upgraded:
  ```bash
  cd backend && alembic upgrade head
  ```
- [ ] **Seed Demo Account**: Run the seeding script to ensure demo files from `eval/docs_v2/` are pre-indexed:
  ```bash
  python scripts/seed_demo.py --username demo_presenter
  ```

---

### 6. Emergency Contingency Plan (T-1 min)
- [ ] **Backup Screen Recording**: Have a pre-recorded MP4 video or local screen capture of the 5-minute demo ready on your desktop in case of unexpected conference Wi-Fi degradation.
- [ ] **Clean Browser Window**: Use a fresh incognito/private browser window to avoid stale cookies or browser extension interference.
