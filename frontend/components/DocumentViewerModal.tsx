'use client'

import { useEffect, useRef, useState } from 'react'
import { X } from 'lucide-react'
import type { CitationItem } from '@/types'

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Props {
  citation: CitationItem | null
  onClose: () => void
}

interface DocChunk {
  chunk_id?: string | null
  char_start: number
  char_end: number
  text: string
}

export default function DocumentViewerModal({ citation, onClose }: Props) {
  const [chunks, setChunks] = useState<DocChunk[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const markRef = useRef<HTMLElement>(null)

  useEffect(() => {
    if (!citation) return
    const docId = citation.doc_id || citation.filename
    const page = citation.page ?? 1
    setLoading(true)
    setError(null)
    fetch(`${BASE_URL}/documents/${encodeURIComponent(docId)}/content?page=${page}`, {
      credentials: 'include',
    })
      .then(async res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then(data => setChunks(data.chunks || []))
      .catch(err => setError(err.message || 'Failed to load document'))
      .finally(() => setLoading(false))
  }, [citation])

  useEffect(() => {
    if (!loading && markRef.current) {
      markRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [loading, chunks])

  if (!citation) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
      <div className="bg-white rounded-xl shadow-xl max-w-2xl w-full max-h-[80vh] flex flex-col overflow-hidden">
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 bg-slate-50">
          <div className="text-xs font-semibold text-slate-800 truncate">
            {citation.doc_id || citation.filename} — Page {citation.page ?? 1}
            {citation.confidence && (
              <span className="ml-2 px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-700 font-mono text-[10px]">
                {citation.confidence}
              </span>
            )}
          </div>
          <button onClick={onClose} className="p-1 rounded hover:bg-slate-200 text-slate-500">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 overflow-y-auto text-xs leading-relaxed text-slate-700 whitespace-pre-wrap font-mono space-y-3">
          {loading && <p className="text-slate-400">Loading page...</p>}
          {error && <p className="text-red-600">Error: {error}</p>}
          {!loading && !error && chunks.map((ch, idx) => {
            const isTarget =
              (citation.chunk_id && ch.chunk_id === citation.chunk_id) ||
              (citation.char_start != null && ch.char_start === citation.char_start && ch.char_end === citation.char_end)
            if (!isTarget) {
              return <div key={idx}>{ch.text}</div>
            }
            const relStart = 0
            const relEnd = citation.char_end != null && citation.char_start != null
              ? Math.min(ch.text.length, Math.max(0, citation.char_end - citation.char_start))
              : ch.text.length
            return (
              <div key={idx}>
                <mark ref={markRef} className="bg-yellow-200 text-slate-900 px-0.5 rounded">
                  {ch.text.slice(relStart, relEnd)}
                </mark>
                {ch.text.slice(relEnd)}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
