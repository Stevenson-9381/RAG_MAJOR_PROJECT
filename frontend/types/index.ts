// types/index.ts — Shared TypeScript types for the entire frontend
// These mirror the Pydantic response models in the FastAPI backend.

export interface User {
  user_id: string
  username: string
  email: string
  created_at: string
  csrf_token?: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  username: string
  user_id: string
  message: string
  csrf_token?: string
}

export interface Source {
  file: string
  page: number
  total_pages: number | string
  chunk_index: number | string
  upload_time: string
  preview: string
  relevance_score?: number    // CrossEncoder reranking score (when reranking is enabled)
  type?: string               // e.g. "image_description"
}

export type LLMMode = 'auto' | 'online' | 'offline'

export interface StepEvent {
  type: 'step'
  node: string
  status: 'start' | 'end' | 'error' | 'info'
  detail?: string
}

export interface VerificationEvent {
  type: 'verification'
  grounded: boolean | null
  unsupported_claims: string[]
}

export type RefusalReason =
  | 'no_retrieval'
  | 'gate_rejected'
  | 'guardrail_blocked'
  | 'not_in_document'

export interface RetrievalDebug {
  top_score?: number | null
  gate_threshold?: number | null
  chunks_before_guardrail?: number
  chunks_after_guardrail?: number
}

export interface CitationItem {
  filename: string
  doc_id?: string | null
  page?: number | null
  chunk_id?: string | null
  quote?: string | null
  score?: number | null
  confidence?: 'high' | 'medium' | 'low' | null
  char_start?: number | null
  char_end?: number | null
  valid?: boolean
}

export interface Message {
  id: string                  // client-generated UUID for React key prop
  role: 'user' | 'assistant'
  content: string
  reasoning?: string          // model thinking process tokens
  sources: Source[]
  citations?: CitationItem[]
  search_query?: string | null
  rewrite?: boolean
  isStreaming?: boolean       // true while the assistant is still typing
  error?: boolean             // true if the response was an error
  timestamp: Date
  provider?: string           // which LLM provider answered (assistant only)
  cached?: boolean            // true if answer was served from answer_cache
  model?: string              // model used to generate the answer
  steps?: string[]            // list of agent node names executed
  verification?: { grounded: boolean | null; unsupported_claims: string[] }
  approval?: {
    action: string
    filename: string
    message: string
    resolved?: boolean
  }
  warnings?: string[]
  refusal_reason?: RefusalReason | null
  guardrail?: {
    rule_id: string
    matched_span: string
    chunk_id: string
    score?: number | null
    action: string
  } | null
  debug?: RetrievalDebug | null
}


export interface DocumentInfo {
  filename: string
  uploaded_at: string
  pages: number
  chunks: number
  size_kb: number
  images_described?: number
}

export interface DocumentLibrary {
  total_documents: number
  total_pages: number
  total_chunks: number
  documents: DocumentInfo[]
}

export interface StatusResponse {
  ready: boolean
  username: string
  total_documents: number
  total_pages: number
  total_chunks: number
  documents: DocumentInfo[]
  active_sessions: number
  multimodal_enabled?: boolean
  vision_model?: string
}

export interface UploadResponse {
  status: string
  file: string
  pages: number
  chunks: number
  was_duplicate: boolean
  message: string
  total_documents: number
  images_found?: number
  images_described?: number
  images_skipped?: number
  images_failed?: number
  vision_calls?: number
  vision_cache_hits?: number
}

// ── Conversation types ────────────────────────────────────────────────────────

/** Matches backend list_conversations() response shape */
export interface ConversationSummary {
  id: string
  title: string
  updated_at: string
  message_count: number
  last_message_preview: string
}

/** Full conversation with messages, from GET /conversations/{id} */
export interface Conversation {
  id: string
  title: string
  created_at: string
  updated_at: string
  messages: ConversationMessage[]
}

/** Backend message shape (differs from frontend Message — mapped on load) */
export interface ConversationMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources: Source[] | null
  llm_provider_used: string | null
  cached?: boolean | null
  model?: string | null
  created_at: string
}

export interface ApprovalRequiredEvent {
  type: 'approval_required'
  thread_id: string
  action: string
  filename: string
  message: string
}

// ── SSE event types streamed from POST /stream ────────────────────────────────

export type StreamEvent =
  | { type: 'token';     content: string }
  | { type: 'reasoning'; content: string }
  | { type: 'metadata';  sources: Source[]; citations?: CitationItem[]; search_query?: string | null; rewrite?: boolean; conversation_id: string; provider: string; cached?: boolean; warnings?: string[]; refusal_reason?: RefusalReason | null; guardrail?: Message['guardrail']; debug?: RetrievalDebug | null }
  | { type: 'warning';   content: string }
  | { type: 'error';     content: string }
  | StepEvent
  | VerificationEvent
  | ApprovalRequiredEvent


// ── Benchmark types ──────────────────────────────────────────────────────────

export interface BenchmarkItem {
  id: string
  run_group_id: string
  user_id: string
  model: string
  question: string
  answer: string
  latency_seconds: number
  token_count: number
  created_at: string
}

export interface ModelSummary {
  avg_latency: number
  min_latency?: number
  max_latency?: number
  total_questions: number
}

export interface BenchmarkGroup {
  run_group_id: string
  created_at: string
  models: string[]
  summary: Record<string, ModelSummary>
  results: BenchmarkItem[]
}

// ── Analytics types ──────────────────────────────────────────────────────────

export interface TopQuestion {
  question: string
  count: number
}

export interface MostCitedDoc {
  document: string
  citations: number
  unique_pages_cited: number
}

export interface TimelineDataPoint {
  date: string
  questions: number
}

export interface ProviderSplit {
  offline: number
  online: number
  other: number
  total: number
}

export interface AnalyticsSummary {
  total_conversations: number
  total_answers: number
  avg_latency_seconds: number
  top_questions: TopQuestion[]
  most_cited_documents: MostCitedDoc[]
  usage_over_time: TimelineDataPoint[]
  provider_split: ProviderSplit
}


