#!/usr/bin/env bash
# scripts/start_demo.sh — Start DocMind Backend and Frontend for Local Demo
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=========================================================="
echo "  🧠 DocMind — Starting Local Demo Environment"
echo "=========================================================="

# 1. Load backend .env if present
if [[ -f "${ROOT_DIR}/backend/.env" ]]; then
    # Load non-comment lines into environment
    export $(grep -v '^#' "${ROOT_DIR}/backend/.env" | xargs)
fi

# 2. Check required environment variables
MISSING_VARS=()
if [[ -z "${JWT_SECRET_KEY:-}" ]]; then
    MISSING_VARS+=("JWT_SECRET_KEY")
fi
if [[ -z "${GROQ_API_KEY:-}" ]]; then
    MISSING_VARS+=("GROQ_API_KEY")
fi

if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
    echo "❌ Error: Missing required environment variable(s): ${MISSING_VARS[*]}"
    echo "Please set them in your environment or in backend/.env before running."
    exit 1
fi

echo "✅ Environment variables verified."

# 3. Test Groq API Key connectivity with a minimal request
echo "📡 Verifying Groq API key connectivity..."
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" \
    https://api.groq.com/openai/v1/chat/completions \
    -H "Authorization: Bearer ${GROQ_API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{"model":"llama-3.1-8b-instant","messages":[{"role":"user","content":"hi"}],"max_tokens":1}' || echo "000")

if [[ "${HTTP_STATUS}" != "200" ]]; then
    echo "❌ Error: Groq API key validation failed (HTTP ${HTTP_STATUS})."
    echo "Please check your GROQ_API_KEY in backend/.env and ensure you have internet access."
    exit 1
fi
echo "✅ Groq API connection successful."

# 4. Run database migrations to ensure schema is at head
echo "🔄 Running Alembic database migrations..."
(
    cd "${ROOT_DIR}/backend"
    alembic upgrade head
)
echo "✅ Database migrations up to date."

# 5. Start Backend and Frontend processes
echo "🚀 Starting FastAPI Backend on http://localhost:8000..."
(
    cd "${ROOT_DIR}/backend"
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
) &
BACKEND_PID=$!

echo "🚀 Starting Next.js Frontend on http://localhost:3000..."
(
    cd "${ROOT_DIR}/frontend"
    npm run dev
) &
FRONTEND_PID=$!

cleanup() {
    echo ""
    echo "🛑 Shutting down demo servers..."
    kill "${BACKEND_PID}" "${FRONTEND_PID}" 2>/dev/null || true
    wait "${BACKEND_PID}" "${FRONTEND_PID}" 2>/dev/null || true
    echo "👋 Demo shutdown complete."
}

trap cleanup SIGINT SIGTERM EXIT

echo ""
echo "=========================================================="
echo "  🎉 DocMind is running!"
echo "  Frontend: http://localhost:3000"
echo "  Backend API: http://localhost:8000 (Docs: /docs)"
echo "  Press Ctrl+C to stop both servers."
echo "=========================================================="

wait
