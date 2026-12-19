'use client'

/* eslint-disable react/prop-types */

import { useState, useEffect } from 'react'
import { Brain, User, Cpu, Zap, Volume2, Square } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { CitationItem, Message, RefusalReason } from '@/types'
import DocumentViewerModal from './DocumentViewerModal'

const REFUSAL_REASON_LABELS: Record<RefusalReason, string> = {
  no_retrieval: 'No matching sections were retrieved from your documents',
  gate_rejected: "Retrieved text didn't look relevant enough",
  guardrail_blocked: 'Retrieved context was blocked by the safety guardrail',
  not_in_document: "The document doesn't state this",
}
import SourcePanel from './SourcePanel'
import { clsx } from 'clsx'
import { speakText, stopSpeech, isTTSSupported } from '@/lib/speech'

interface Props {
  message: Message
  onRetry?: () => void
  onApprove?: (messageId: string, approved: boolean) => void
}

function formatTime(date: Date): string {
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

/** Strip reasoning/thinking preamble text so only the final answer is shown */
function stripReasoningText(text: string): string {
  if (!text) return text

  // 1. Remove explicit <think>...</think> blocks
  let cleaned = text.replace(/<think>[\s\S]*?<\/think>/gi, '')
  cleaned = cleaned.replace(/<think>[\s\S]*$/gi, '')

  // 2. Check for "Final Answer:" or "Final Response:" marker
  const finalMatch = cleaned.match(/(?:Final Answer|Final Response):\s*/i)
  if (finalMatch && finalMatch.index !== undefined) {
    const preMatchText = cleaned.slice(0, finalMatch.index).trim()
    const thinkingKeywords = [
      "here's a thinking process",
      "analyze user input",
      "scan context",
      "thinking process",
      "thought process",
      "self-correction",
      "extract relevant information",
    ]
    if (thinkingKeywords.some(kw => preMatchText.toLowerCase().includes(kw))) {
      cleaned = cleaned.slice(finalMatch.index + finalMatch[0].length)
    }
  }

  // 3. Remove standalone "Here's a thinking process:" header at start if no "Final Answer:" tag
  const thinkingHeaderMatch = cleaned.match(
    /^(?:Here's a thinking process|Thinking Process|Thought Process):\s*/i
  )
  if (thinkingHeaderMatch && !finalMatch) {
    const parts = cleaned.split(/\n\s*\n/)
    if (parts.length > 1) {
      cleaned = parts.slice(1).join('\n\n')
    }
  }

  return cleaned.trim()
}

/** Pre-format content so every Markdown list item is guaranteed to start on a new line */
function formatMarkdownListItems(content: string): string {
  if (!content) return content
  // 1. Ensure list items starting with bullet/number + bold (e.g. " - **" or "\n- **") after non-newline content have a preceding newline
  let formatted = content.replace(/([^\n])\s+([-\*\+]|\d+\.)\s+(\*\*)/g, '$1\n$2 $3')
  // 2. Ensure list items starting with bullet/number + letter/number (e.g. " - Item 1 - Item 2") after non-newline content have a preceding newline if preceded by punctuation or letters
  formatted = formatted.replace(/([:\.\?!A-Za-z0-9\)])\s+([-\*\+]|\d+\.)\s+([A-Z0-9])/g, '$1\n$2 $3')
  return formatted
}

function processMessageContent(content: string): string {
  const cleanText = stripReasoningText(content)
  return formatMarkdownListItems(cleanText)
}

/** Provider badge shown on assistant messages */
function ProviderBadge({ provider }: { provider: string }) {
  const isOllama = provider === 'ollama'
  return (
    <span className={clsx(
      'inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-full',
      isOllama
        ? 'bg-emerald-50 text-emerald-600'
        : 'bg-violet-50 text-violet-600',
    )}>
      {isOllama
        ? <Cpu className="w-2.5 h-2.5" />
        : <Zap className="w-2.5 h-2.5" />}
      {provider}
    </span>
  )
}

export default function ChatMessage({ message, onRetry, onApprove }: Props) {
  const isUser = message.role === 'user'
  const [speaking, setSpeaking] = useState(false)
  const [activeCitation, setActiveCitation] = useState<CitationItem | null>(null)
  const ttsAvailable = isTTSSupported()

  useEffect(() => {
    return () => {
      if (speaking) stopSpeech()
    }
  }, [speaking])

  function handleToggleSpeech() {
    if (speaking) {
      stopSpeech()
      setSpeaking(false)
    } else {
      setSpeaking(true)
      speakText(
        message.content,
        () => setSpeaking(false),
        () => setSpeaking(false)
      )
    }
  }

  return (
    <div className={clsx(
      'flex gap-3 message-enter',
      isUser ? 'flex-row-reverse' : 'flex-row'
    )}>
      {/* Avatar */}
      <div className={clsx(
        'w-8 h-8 rounded-full flex items-center justify-center shrink-0 mt-0.5',
        isUser
          ? 'bg-indigo-600 text-white'
          : 'bg-white border-2 border-slate-200 text-indigo-600'
      )}>
        {isUser
          ? <User  className="w-4 h-4" />
          : <Brain className="w-4 h-4" />}
      </div>

      {/* Bubble + sources */}
      <div className={clsx(
        'flex flex-col max-w-[75%]',
        isUser ? 'items-end' : 'items-start'
      )}>
        <div className={clsx(
          'px-4 py-3 rounded-2xl text-sm leading-relaxed',
          isUser
            ? 'bg-indigo-600 text-white rounded-tr-sm'
            : clsx(
                'bg-white border border-slate-200 text-slate-800 rounded-tl-sm shadow-sm',
                message.error && 'border-red-200 bg-red-50 text-red-700',
              )
        )}>
          {/* Message content */}
          {isUser ? (
            <span>{message.content || '…'}</span>
          ) : (
            <>
              {message.steps && message.steps.length > 0 && (
                <details className="mb-2.5 text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-lg p-2">
                  <summary className="cursor-pointer font-medium text-slate-600 hover:text-slate-800 select-none flex items-center gap-1.5">
                    <span>Steps:</span>
                    <span className="font-mono text-slate-500">{message.steps.join(' → ')}</span>
                  </summary>
                </details>
              )}
              {message.reasoning && (
                <details className="mb-3 text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-lg p-2.5">
                  <summary className="cursor-pointer font-medium text-slate-600 hover:text-slate-800 select-none">
                    Thinking
                  </summary>
                  <div className="mt-2 text-xs text-slate-500 whitespace-pre-wrap break-words border-t border-slate-200 pt-2 font-mono">
                    {message.reasoning}
                  </div>
                </details>
              )}
              <div className={clsx(
                'prose-assistant',
                message.isStreaming && !message.error && 'streaming-cursor',
              )}>
                {message.content ? (
                  <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    pre: ({ children }) => (
                      <pre className="bg-slate-800 text-slate-100 rounded-lg p-3 overflow-x-auto text-xs my-2 font-mono">
                        {children}
                      </pre>
                    ),
                    code: ({ children, className }) => {
                      const isBlock = className?.includes('language-')
                      if (isBlock) {
                        return <code className="text-xs">{children}</code>
                      }
                      return (
                        <code className="bg-slate-100 text-indigo-700 px-1 py-0.5 rounded text-xs font-mono">
                          {children}
                        </code>
                      )
                    },
                    table: ({ children }) => (
                      <div className="overflow-x-auto my-2">
                        <table className="text-xs border-collapse w-full">
                          {children}
                        </table>
                      </div>
                    ),
                    th: ({ children }) => (
                      <th className="border border-slate-200 bg-slate-50 px-2 py-1 text-left text-xs font-semibold">
                        {children}
                      </th>
                    ),
                    td: ({ children }) => (
                      <td className="border border-slate-200 px-2 py-1 text-xs">
                        {children}
                      </td>
                    ),
                    img: () => null,
                    a: ({ children, href }) => {
                      const isHttp = typeof href === 'string' && /^https?:\/\//i.test(href)
                      if (!isHttp) {
                        return <span>{children}</span>
                      }
                      return (
                        <a
                          href={href}
                          target="_blank"
                          rel="noopener noreferrer nofollow"
                          className="text-indigo-600 hover:text-indigo-800 underline"
                        >
                          {children}
                        </a>
                      )
                    },
                  }}
                >
                  {processMessageContent(message.content)}
                </ReactMarkdown>
              ) : (
                message.isStreaming ? '' : '…'
              )}
            </div>
          </>
          )}
        </div>

        {/* Searched for: <search_query> */}
        {!isUser && !message.isStreaming && message.search_query && (
          <div className="w-full max-w-lg mt-1 text-[11px] text-slate-500">
            Searched for: <span className="font-mono text-slate-700">{message.search_query}</span>
          </div>
        )}

        {/* Numbered citations under the answer */}
        {!isUser && !message.isStreaming && message.citations && message.citations.length > 0 && (
          <div className="w-full max-w-lg mt-1.5 flex flex-wrap gap-1.5">
            {message.citations.map((cit, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => setActiveCitation(cit)}
                className="inline-flex items-center gap-1.5 px-2 py-1 text-[11px] rounded-md bg-indigo-50 hover:bg-indigo-100 text-indigo-800 border border-indigo-200 transition-colors cursor-pointer"
                title={cit.quote || cit.filename}
              >
                <span className="font-semibold">[{idx + 1}]</span>
                <span className="truncate max-w-[140px]">{cit.doc_id || cit.filename}</span>
                <span className="text-indigo-600">p.{cit.page ?? 1}</span>
                {cit.confidence && (
                  <span className="px-1 py-0.2 rounded bg-white text-[10px] font-mono border border-indigo-200">
                    {cit.confidence}
                  </span>
                )}
              </button>
            ))}
          </div>
        )}

        <DocumentViewerModal citation={activeCitation} onClose={() => setActiveCitation(null)} />

        {/* Refusal reason + "why" tooltip */}
        {!isUser && !message.isStreaming && message.refusal_reason && (
          <div className="w-full max-w-lg mt-1.5 flex flex-wrap items-center gap-2 px-2.5 py-1.5 text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded-lg">
            <span>{REFUSAL_REASON_LABELS[message.refusal_reason]}</span>
            <span className="font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-slate-200 text-slate-700">
              {message.refusal_reason}
            </span>
            <span
              className="ml-auto text-[11px] underline decoration-dotted text-slate-500 cursor-help"
              title={
                message.guardrail?.rule_id
                  ? `Rule: ${message.guardrail.rule_id} (${message.guardrail.action}, chunk=${message.guardrail.chunk_id})`
                  : REFUSAL_REASON_LABELS[message.refusal_reason]
              }
            >
              why
            </span>
          </div>
        )}

        {/* Warnings note under the answer */}
        {!isUser && message.warnings && message.warnings.length > 0 && (
          <div className="w-full max-w-lg mt-1.5 space-y-1">
            {message.warnings.map((warningText, idx) => (
              <div
                key={idx}
                className="flex items-center gap-1.5 px-2.5 py-1 text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg shadow-xs"
              >
                <span className="text-amber-500 font-bold select-none">⚠</span>
                <span>{warningText}</span>
              </div>
            ))}
          </div>
        )}

        {/* Approval Card for Human-In-The-Loop actions */}
        {message.approval && (
          <div className="w-full max-w-lg mt-2 p-3.5 bg-amber-50/80 border border-amber-200 rounded-xl shadow-xs">
            <div className="flex items-center gap-1.5 mb-1.5">
              <span className="text-xs font-semibold text-amber-800">
                Action Requires Confirmation
              </span>
            </div>
            <p className="text-xs text-slate-700 font-medium mb-3">
              {message.approval.message}
            </p>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={message.approval.resolved}
                onClick={() => onApprove?.(message.id, true)}
                className={clsx(
                  "px-3 py-1.5 text-xs font-semibold rounded-lg transition-all",
                  message.approval.resolved
                    ? "bg-slate-200 text-slate-400 cursor-not-allowed"
                    : "bg-red-600 hover:bg-red-700 active:scale-95 text-white shadow-xs cursor-pointer"
                )}
              >
                Approve
              </button>
              <button
                type="button"
                disabled={message.approval.resolved}
                onClick={() => onApprove?.(message.id, false)}
                className={clsx(
                  "px-3 py-1.5 text-xs font-medium rounded-lg transition-all border",
                  message.approval.resolved
                    ? "bg-slate-100 text-slate-400 border-slate-200 cursor-not-allowed"
                    : "bg-white hover:bg-slate-50 active:scale-95 text-slate-700 border-slate-300 shadow-xs cursor-pointer"
                )}
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        {/* Source panel (assistant only, after streaming completes) */}
        {!isUser && !message.isStreaming && message.sources && message.sources.length > 0 && (
          <div className="w-full max-w-lg mt-1">
            <SourcePanel sources={message.sources} />
          </div>
        )}

        {/* Timestamp + provider badge + verification badge + read aloud + retry button */}
        <div className="flex items-center gap-2 mt-1 px-1">
          <span className="text-xs text-slate-400">
            {formatTime(message.timestamp)}
          </span>
          {!isUser && message.provider && !message.isStreaming && (
            <ProviderBadge provider={message.provider} />
          )}
          {!isUser && message.verification && message.verification.grounded !== null && message.verification.grounded !== undefined && (
            <span className={clsx(
              'inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-full',
              message.verification.grounded
                ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                : 'bg-amber-50 text-amber-700 border border-amber-200',
            )}>
              {message.verification.grounded ? '✓ verified' : '⚠️ check sources'}
            </span>
          )}
          {!isUser && message.cached && !message.isStreaming && (
            <span className="inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
              ⚡ cached
            </span>
          )}
          {!isUser && !message.isStreaming && onRetry && (message.error || message.cached) && (
            <button
              onClick={onRetry}
              className={clsx(
                "text-xs font-medium hover:underline flex items-center gap-1",
                message.error
                  ? "text-red-600 hover:text-red-700"
                  : "text-slate-500 hover:text-indigo-600"
              )}
              title={message.cached ? "Regenerate without cache" : "Retry"}
            >
              🔄 Retry
            </button>
          )}
          {!isUser && !message.isStreaming && message.content && ttsAvailable && !message.error && (
            <button
              onClick={handleToggleSpeech}
              className={clsx(
                "p-1 rounded-md transition-colors text-xs flex items-center gap-1",
                speaking
                  ? "bg-indigo-100 text-indigo-700 font-medium"
                  : "text-slate-400 hover:text-slate-600 hover:bg-slate-100"
              )}
              title={speaking ? "Stop reading aloud" : "Read message aloud"}
            >
              {speaking ? (
                <>
                  <Square className="w-3 h-3 fill-indigo-600" />
                  <span className="text-[10px]">Stop</span>
                </>
              ) : (
                <Volume2 className="w-3.5 h-3.5" />
              )}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
