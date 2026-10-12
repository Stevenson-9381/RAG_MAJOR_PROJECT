// lib/api.ts — Typed API client for the FastAPI backend
//
// DESIGN PRINCIPLES:
//   - Every function is typed end-to-end (request + response)
//   - Auth token is injected in one place (authHeaders())
//   - Streaming is handled with the browser's native fetch + ReadableStream API
//   - Errors are re-thrown with clear messages so components can display them

import type {
  TokenResponse, StatusResponse, DocumentLibrary,
  UploadResponse, Source, StreamEvent, StepEvent, VerificationEvent,
  ApprovalRequiredEvent,
  ConversationSummary, Conversation, LLMMode, BenchmarkGroup,
  AnalyticsSummary,
} from '@/types'

// NEXT_PUBLIC_ prefix exposes this to the browser bundle.
// Falls back to localhost for local development without .env.local.
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000'

// ── Helpers ──────────────────────────────────────────────────────────────────

function authHeaders(token: string): HeadersInit {
  return {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${token}`,
  }
}

async function extractErrorMessage(res: Response): Promise<string> {
  let message = `HTTP ${res.status}`
  const headerRetry = res.headers.get('Retry-After')
  try {
    const body = await res.json()
    if (res.status === 429) {
      const retryAfter = body.retry_after ?? headerRetry ?? 60
      return `Too many requests. Try again in ${retryAfter} seconds.`
    }
    return body.detail ?? message
  } catch {
    if (res.status === 429) {
      const retryAfter = headerRetry ?? 60
      return `Too many requests. Try again in ${retryAfter} seconds.`
    }
    return message
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const message = await extractErrorMessage(res)
    throw new Error(message)
  }
  return res.json() as Promise<T>
}

// ── Auth endpoints (no token required) ───────────────────────────────────────

export async function login(username: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${API_URL}/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  return handleResponse<TokenResponse>(res)
}

export async function register(username: string, password: string): Promise<TokenResponse> {
  const res = await fetch(`${API_URL}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  return handleResponse<TokenResponse>(res)
}

export async function verifyToken(token: string): Promise<boolean> {
  try {
    const res = await fetch(`${API_URL}/auth/me`, {
      headers: { 'Authorization': `Bearer ${token}` },
    })
    return res.ok
  } catch {
    return false
  }
}

// ── Status + documents ────────────────────────────────────────────────────────

export async function getStatus(token: string): Promise<StatusResponse> {
  const res = await fetch(`${API_URL}/status`, { headers: authHeaders(token) })
  return handleResponse<StatusResponse>(res)
}

export async function getDocuments(token: string): Promise<DocumentLibrary> {
  const res = await fetch(`${API_URL}/documents`, { headers: authHeaders(token) })
  return handleResponse<DocumentLibrary>(res)
}

export async function uploadDocument(
  file: File,
  token: string,
): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${API_URL}/upload`, {
    method: 'POST',
    headers: { 'Authorization': `Bearer ${token}` }, // NO Content-Type — let browser set multipart boundary
    body: form,
  })
  return handleResponse<UploadResponse>(res)
}

export async function deleteDocument(filename: string, token: string): Promise<void> {
  const res = await fetch(`${API_URL}/documents/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  })
  await handleResponse<unknown>(res)
}

// ── Conversation CRUD ─────────────────────────────────────────────────────────

export async function listConversations(token: string): Promise<ConversationSummary[]> {
  const res = await fetch(`${API_URL}/conversations`, {
    headers: authHeaders(token),
  })
  return handleResponse<ConversationSummary[]>(res)
}

export async function getConversation(id: string, token: string): Promise<Conversation> {
  const res = await fetch(`${API_URL}/conversations/${encodeURIComponent(id)}`, {
    headers: authHeaders(token),
  })
  return handleResponse<Conversation>(res)
}

export async function createConversation(token: string): Promise<{ id: string; status: string }> {
  const res = await fetch(`${API_URL}/conversations`, {
    method: 'POST',
    headers: authHeaders(token),
  })
  return handleResponse<{ id: string; status: string }>(res)
}

export async function deleteConversation(id: string, token: string): Promise<void> {
  const res = await fetch(`${API_URL}/conversations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    headers: authHeaders(token),
  })
  await handleResponse<unknown>(res)
}

export async function renameConversation(id: string, title: string, token: string): Promise<void> {
  const res = await fetch(`${API_URL}/conversations/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    headers: authHeaders(token),
    body: JSON.stringify({ title }),
  })
  await handleResponse<unknown>(res)
}

// ── Streaming answer ──────────────────────────────────────────────────────────
//
// HOW BROWSER STREAMING WORKS:
//   fetch() returns a Response whose .body is a ReadableStream<Uint8Array>.
//   We get a reader from it and loop: reader.read() returns { done, value }
//   where value is a Uint8Array chunk of raw bytes.
//
//   We decode bytes → string → split on '\n' → find lines starting with 'data: '
//   → parse the JSON payload → call the appropriate callback.
//
// WHY CALLBACKS INSTEAD OF async GENERATOR?
//   Callbacks integrate cleanly with React's setState:
//   onToken(t) → setCurrentAnswer(prev => prev + t)
//   An async generator would require a separate useEffect consumer.
//   Callbacks are simpler and more direct here.
//
// BUFFERING:
//   A TCP packet might arrive mid-line: "data: {"type":"tok\n"  (incomplete)
//   We keep a `buffer` string and only process complete lines (ending in \n).
//   Incomplete lines stay in the buffer until the next chunk arrives.

export async function streamAnswer(params: {
  question:        string
  conversationId?: string
  llmMode?:        LLMMode
  showThinking?:   boolean
  useAgent?:       boolean
  token:           string
  signal?:         AbortSignal
  onToken:         (token: string) => void
  onReasoning?:    (text: string) => void
  onStep?:         (step: StepEvent) => void
  onVerification?: (verification: VerificationEvent) => void
  onApproval?:     (approval: ApprovalRequiredEvent) => void
  onMetadata:      (sources: Source[], conversationId: string, provider: string) => void
  onError:         (message: string) => void
  onDone:          () => void
}): Promise<void> {
  const { question, conversationId, llmMode, showThinking, useAgent, token, signal, onToken, onReasoning, onStep, onVerification, onApproval, onMetadata, onError, onDone } = params

  let response: Response
  try {
    response = await fetch(`${API_URL}/stream`, {
      method:  'POST',
      headers: authHeaders(token),
      signal,
      body:    JSON.stringify({
        question,
        conversation_id: conversationId ?? undefined,
        llm_mode: llmMode ?? 'auto',
        show_thinking: showThinking ?? undefined,
        use_agent: useAgent ?? undefined,
      }),
    })
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      onError('Generation cancelled by user.')
    } else {
      onError('Cannot connect to the backend. Is the API running?')
    }
    onDone()
    return
  }


  if (!response.ok) {
    const msg = await extractErrorMessage(response)
    onError(msg)
    onDone()
    return
  }

  console.log('[STREAM] Connected to /stream endpoint, status:', response.status)

  const reader  = response.body!.getReader()
  const decoder = new TextDecoder()
  let   buffer  = ''
  let   tokenCount = 0

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      // Decode the Uint8Array chunk into a string fragment
      buffer += decoder.decode(value, { stream: true })

      // Process all complete lines (split on newline)
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''          // last element may be incomplete — keep in buffer

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed.startsWith('data: ')) continue

        const payload = trimmed.slice(6)  // strip "data: "
        if (payload === '[DONE]') {
          console.log(`[STREAM] Received [DONE] event. Total tokens parsed: ${tokenCount}`)
          onDone()
          return
        }

        try {
          const event = JSON.parse(payload) as StreamEvent
          console.log('[STREAM] Parsed event:', event.type)
          switch (event.type) {
            case 'token':
              tokenCount++
              onToken(event.content)
              break
            case 'reasoning':
              onReasoning?.(event.content)
              break
            case 'step':
              onStep?.(event)
              break
            case 'verification':
              onVerification?.(event)
              break
            case 'approval_required':
              onApproval?.(event)
              break
            case 'metadata':
              onMetadata(event.sources, event.conversation_id, event.provider)
              break
            case 'error':
              console.warn('[STREAM] Received error event:', event.content)
              onError(event.content)
              break
          }
        } catch {
          // Malformed JSON in stream — ignore and continue
        }
      }
    }
  } catch (err) {
    console.error('[STREAM] Stream reading error:', err)
    onError(err instanceof Error ? err.message : 'Stream interrupted')
  } finally {
    onDone()
  }
}

export async function approveAgentAction(params: {
  conversationId: string
  approved: boolean
  token: string
  signal?: AbortSignal
  onToken: (token: string) => void
  onStep?: (step: StepEvent) => void
  onMetadata?: (sources: Source[], conversationId: string, provider: string) => void
  onError: (message: string) => void
  onDone: () => void
}): Promise<void> {
  const { conversationId, approved, token, signal, onToken, onStep, onMetadata, onError, onDone } = params

  let response: Response
  try {
    response = await fetch(`${API_URL}/agent/approve`, {
      method: 'POST',
      headers: authHeaders(token),
      signal,
      body: JSON.stringify({
        conversation_id: conversationId,
        approved,
      }),
    })
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      onError('Action cancelled by user.')
    } else {
      onError('Cannot connect to the backend.')
    }
    onDone()
    return
  }

  if (!response.ok) {
    const msg = await extractErrorMessage(response)
    onError(msg)
    onDone()
    return
  }

  const reader = response.body!.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed.startsWith('data: ')) continue

        const payload = trimmed.slice(6)
        if (payload === '[DONE]') {
          onDone()
          return
        }

        try {
          const event = JSON.parse(payload) as StreamEvent
          switch (event.type) {
            case 'token':
              onToken(event.content)
              break
            case 'step':
              onStep?.(event)
              break
            case 'metadata':
              onMetadata?.(event.sources, event.conversation_id, event.provider)
              break
            case 'error':
              onError(event.content)
              break
          }
        } catch {}
      }
    }
  } catch (err) {
    console.error('[STREAM] Stream reading error:', err)
    onError(err instanceof Error ? err.message : 'Stream interrupted')
  } finally {
    onDone()
  }
}


// ── Legacy session management (kept for backward compat) ─────────────────────

export async function clearSession(sessionId: string, token: string): Promise<void> {
  try {
    await fetch(`${API_URL}/sessions/${sessionId}`, {
      method:  'DELETE',
      headers: authHeaders(token),
    })
  } catch {}  // Silently ignore — clearing session is best-effort
}

// ── Benchmark API ─────────────────────────────────────────────────────────────

export async function listBenchmarkModels(token: string): Promise<{ models: string[] }> {
  const res = await fetch(`${API_URL}/benchmark/models`, {
    headers: authHeaders(token),
  })
  return handleResponse<{ models: string[] }>(res)
}

export async function runBenchmark(
  models: string[],
  questions: string[],
  token: string,
): Promise<BenchmarkGroup> {
  const res = await fetch(`${API_URL}/benchmark/run`, {
    method: 'POST',
    headers: authHeaders(token),
    body: JSON.stringify({ models, questions }),
  })
  return handleResponse<BenchmarkGroup>(res)
}

export async function getBenchmarkResults(token: string): Promise<BenchmarkGroup[]> {
  const res = await fetch(`${API_URL}/benchmark/results`, {
    headers: authHeaders(token),
  })
  return handleResponse<BenchmarkGroup[]>(res)
}

// ── Analytics API ─────────────────────────────────────────────────────────────

export async function getAnalyticsSummary(token: string): Promise<AnalyticsSummary> {
  const res = await fetch(`${API_URL}/analytics/summary`, {
    headers: authHeaders(token),
  })
  return handleResponse<AnalyticsSummary>(res)
}

