// lib/api.ts — Typed API client for the FastAPI backend
//
// DESIGN PRINCIPLES:
//   - Every request uses apiFetch() with credentials: 'include' for httpOnly cookie auth
//   - X-CSRF-Token is automatically injected on all state-changing requests
//   - Module variable csrfToken stores stateless CSRF tokens in memory only
//   - 401 Unauthorized redirects to /auth; 429 Too Many Requests throws friendly error

import type {
  User, TokenResponse, StatusResponse, DocumentLibrary,
  UploadResponse, Source, StreamEvent, StepEvent, VerificationEvent,
  ApprovalRequiredEvent,
  ConversationSummary, Conversation, LLMMode, BenchmarkGroup,
  AnalyticsSummary,
} from '@/types'
import { auth } from './auth'

// NEXT_PUBLIC_ prefix exposes this to the browser bundle.
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000'

// In-memory CSRF token storage (never written to localStorage/cookies)
let csrfToken: string | null = null

export function setCsrfToken(token: string | null): void {
  csrfToken = token
}

export function getCsrfToken(): string | null {
  return csrfToken
}

// ── Helpers ──────────────────────────────────────────────────────────────────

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

export async function apiFetch(
  path: string,
  options: RequestInit = {},
): Promise<Response> {
  const url = path.startsWith('http://') || path.startsWith('https://')
    ? path
    : `${API_URL}${path.startsWith('/') ? path : `/${path}`}`

  const method = (options.method ?? 'GET').toUpperCase()
  const headers = new Headers(options.headers || {})

  // Attach X-CSRF-Token header on state-changing requests when in memory
  if (!['GET', 'HEAD', 'OPTIONS'].includes(method) && csrfToken) {
    if (!headers.has('X-CSRF-Token')) {
      headers.set('X-CSRF-Token', csrfToken)
    }
  }

  // Set default JSON Content-Type when body is present and not FormData
  if (options.body && !(options.body instanceof FormData)) {
    if (!headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json')
    }
  }

  const mergedOptions: RequestInit = {
    ...options,
    credentials: 'include',
    headers,
  }

  const res = await fetch(url, mergedOptions)

  if (res.status === 401) {
    auth.clear()
    csrfToken = null
    if (typeof window !== 'undefined' && !window.location.pathname.startsWith('/auth')) {
      window.location.href = '/auth'
    }
    const message = await extractErrorMessage(res)
    throw new Error(message)
  }

  if (res.status === 429) {
    const message = await extractErrorMessage(res)
    throw new Error(message)
  }

  return res
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const message = await extractErrorMessage(res)
    throw new Error(message)
  }
  return res.json() as Promise<T>
}

// ── Auth endpoints ───────────────────────────────────────────────────────────

export async function login(username: string, password: string): Promise<TokenResponse> {
  const res = await apiFetch('/auth/login', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  })
  const data = await handleResponse<TokenResponse>(res)
  if (data.csrf_token) {
    csrfToken = data.csrf_token
  }
  return data
}

export async function register(username: string, password: string): Promise<TokenResponse> {
  const res = await apiFetch('/auth/register', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  })
  const data = await handleResponse<TokenResponse>(res)
  if (data.csrf_token) {
    csrfToken = data.csrf_token
  }
  return data
}

export async function logout(): Promise<void> {
  try {
    await apiFetch('/auth/logout', { method: 'POST' })
  } catch {}
  csrfToken = null
  auth.clear()
}

export async function getMe(): Promise<User> {
  const res = await apiFetch('/auth/me')
  const data = await handleResponse<User>(res)
  if (data.csrf_token) {
    csrfToken = data.csrf_token
  }
  return data
}

export async function verifyToken(): Promise<boolean> {
  try {
    await getMe()
    return true
  } catch {
    return false
  }
}

// ── Status + documents ────────────────────────────────────────────────────────

export async function getStatus(): Promise<StatusResponse> {
  const res = await apiFetch('/status')
  return handleResponse<StatusResponse>(res)
}

export async function getDocuments(): Promise<DocumentLibrary> {
  const res = await apiFetch('/documents')
  return handleResponse<DocumentLibrary>(res)
}

export async function uploadDocument(file: File, analyzeImages: boolean = true): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  form.append('analyze_images', String(analyzeImages))
  const res = await apiFetch('/upload', {
    method: 'POST',
    body: form,
  })
  return handleResponse<UploadResponse>(res)
}

export async function deleteDocument(filename: string): Promise<void> {
  const res = await apiFetch(`/documents/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  })
  await handleResponse<unknown>(res)
}

// ── Conversation CRUD ─────────────────────────────────────────────────────────

export async function listConversations(): Promise<ConversationSummary[]> {
  const res = await apiFetch('/conversations')
  return handleResponse<ConversationSummary[]>(res)
}

export async function getConversation(id: string): Promise<Conversation> {
  const res = await apiFetch(`/conversations/${encodeURIComponent(id)}`)
  return handleResponse<Conversation>(res)
}

export async function createConversation(): Promise<{ id: string; status: string }> {
  const res = await apiFetch('/conversations', {
    method: 'POST',
  })
  return handleResponse<{ id: string; status: string }>(res)
}

export async function deleteConversation(id: string): Promise<void> {
  const res = await apiFetch(`/conversations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
  await handleResponse<unknown>(res)
}

export async function renameConversation(id: string, title: string): Promise<void> {
  const res = await apiFetch(`/conversations/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  })
  await handleResponse<unknown>(res)
}

// ── Streaming answer ──────────────────────────────────────────────────────────

export async function streamAnswer(params: {
  question:        string
  conversationId?: string
  llmMode?:        LLMMode
  showThinking?:   boolean
  useAgent?:       boolean
  useCache?:       boolean
  signal?:         AbortSignal
  onToken:         (token: string) => void
  onReasoning?:    (text: string) => void
  onStep?:         (step: StepEvent) => void
  onVerification?: (verification: VerificationEvent) => void
  onApproval?:     (approval: ApprovalRequiredEvent) => void
  onWarning?:      (warning: string) => void
  onMetadata:      (sources: Source[], conversationId: string, provider: string, warnings?: string[], cached?: boolean, refusalReason?: import('@/types').RefusalReason | null, debug?: import('@/types').RetrievalDebug | null, guardrail?: import('@/types').Message['guardrail'], citations?: import('@/types').CitationItem[], searchQuery?: string | null, rewrite?: boolean) => void
  onError:         (message: string) => void
  onDone:          () => void
}): Promise<void> {
  const { question, conversationId, llmMode, showThinking, useAgent, useCache, signal, onToken, onReasoning, onStep, onVerification, onApproval, onWarning, onMetadata, onError, onDone } = params

  let response: Response
  try {
    response = await apiFetch('/stream', {
      method:  'POST',
      signal,
      body:    JSON.stringify({
        question,
        conversation_id: conversationId ?? undefined,
        llm_mode: llmMode ?? 'auto',
        show_thinking: showThinking ?? undefined,
        use_agent: useAgent ?? undefined,
        use_cache: useCache ?? undefined,
      }),
    })
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      onError('Generation cancelled by user.')
    } else {
      onError(err instanceof Error ? err.message : 'Cannot connect to the backend. Is the API running?')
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

      buffer += decoder.decode(value, { stream: true })

      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed.startsWith('data: ')) continue

        const payload = trimmed.slice(6)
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
            case 'warning':
              onWarning?.(event.content)
              break
            case 'metadata':
              onMetadata(event.sources, event.conversation_id, event.provider, event.warnings, event.cached, event.refusal_reason, event.debug, event.guardrail, event.citations, event.search_query, event.rewrite)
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
  signal?: AbortSignal
  onToken: (token: string) => void
  onStep?: (step: StepEvent) => void
  onMetadata?: (sources: Source[], conversationId: string, provider: string) => void
  onError: (message: string) => void
  onDone: () => void
}): Promise<void> {
  const { conversationId, approved, signal, onToken, onStep, onMetadata, onError, onDone } = params

  let response: Response
  try {
    response = await apiFetch('/agent/approve', {
      method: 'POST',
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
      onError(err instanceof Error ? err.message : 'Cannot connect to the backend.')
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

// ── Legacy session management ────────────────────────────────────────────────

export async function clearSession(sessionId: string): Promise<void> {
  try {
    await apiFetch(`/sessions/${sessionId}`, {
      method: 'DELETE',
    })
  } catch {}
}

// ── Benchmark API ─────────────────────────────────────────────────────────────

export async function listBenchmarkModels(): Promise<{ models: string[] }> {
  const res = await apiFetch('/benchmark/models')
  return handleResponse<{ models: string[] }>(res)
}

export async function runBenchmark(
  models: string[],
  questions: string[],
): Promise<BenchmarkGroup> {
  const res = await apiFetch('/benchmark/run', {
    method: 'POST',
    body: JSON.stringify({ models, questions }),
  })
  return handleResponse<BenchmarkGroup>(res)
}

export async function getBenchmarkResults(): Promise<BenchmarkGroup[]> {
  const res = await apiFetch('/benchmark/results')
  return handleResponse<BenchmarkGroup[]>(res)
}

// ── Analytics API ─────────────────────────────────────────────────────────────

export async function getAnalyticsSummary(): Promise<AnalyticsSummary> {
  const res = await apiFetch('/analytics/summary')
  return handleResponse<AnalyticsSummary>(res)
}
