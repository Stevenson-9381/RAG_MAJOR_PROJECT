"""
src/agent/nodes.py — LangGraph Node Definitions
────────────────────────────────────────────────
Individual node functions for the document agent.
Each node emits step start/end events via config['configurable']['emit']
and records an observability span via Langfuse.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from src import document_store
from src.agent.prompts import (
    REFUSAL_TEXT,
    RelevanceGrade,
    RouterDecision,
    Verification,
    _build_messages,
    build_router_system_prompt,
)
from src.agent.state import AgentState
from src.config import RERANK_MIN_SCORE
from src.llm_provider import get_provider
from src.logger import get_logger
from src.observability import span
from src.query_rewriter import rewrite_query
from src.retriever import format_sources, retrieve_and_rerank
from src.relevance_gate import evaluate_relevance_gate
from src.guardrails.injection import build_context_block, filter_chunks
from src.tools.schemas import SummarizeInput
from src.tools.service import list_docs, summarize_doc

logger = get_logger("AGENT_NODES")


def _get_emit_and_provider(config: Any, state: AgentState):
    """Extract emit function and active provider from config/state."""
    cfg = config.get("configurable", {}) if config and isinstance(config, dict) else {}
    emit = cfg.get("emit", lambda x: None)
    provider = cfg.get("provider")
    if provider is None:
        provider = get_provider(state.get("llm_mode"))
    return emit, provider


# ─── 1. Router Node ──────────────────────────────────────────────────────────

def router_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Route user request to search_docs, list_docs, summarize_doc, or direct_reply."""
    with span("router", input={"question": state.get("question")}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "router", "status": "start"})

        # Fetch available document filenames for this user
        user_id = state["user_id"]
        try:
            user_docs = document_store.get_all_documents(user_id)
            filenames = [d["filename"] for d in user_docs]
        except Exception:
            filenames = []

        prompt = build_router_system_prompt(filenames)
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": state["question"]},
        ]

        action = "search_docs"
        action_args = {}
        try:
            decision: RouterDecision = provider.generate_structured(messages, RouterDecision)
            action = decision.action
            action_args = {"filename": decision.filename, "reason": decision.reason}
        except Exception as e:
            logger.warning(f"Router decision failed: {e}. Defaulting to search_docs.")
            action = "search_docs"
            action_args = {"reason": "fallback_on_error"}

        emit({"type": "step", "node": "router", "status": "end", "detail": f"Routed to {action}"})
        sp.update(
            output={"action": action, "action_args": action_args},
            metadata={"decision": action},
        )
        return {"action": action, "action_args": action_args}


# ─── 2. Retrieve Node ────────────────────────────────────────────────────────

def retrieve_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute hybrid retrieval + CrossEncoder reranking."""
    with span("retrieve", input={"question": state.get("question")}) as sp:
        emit, _ = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "retrieve", "status": "start"})

        queries = None
        if state.get("rewritten_queries"):
            queries = [state["question"]] + state["rewritten_queries"]

        try:
            docs = retrieve_and_rerank(state["question"], state["user_id"], queries=queries)
        except Exception as e:
            logger.warning(f"Retrieval error: {e}")
            docs = []

        chunks_before = len(docs)
        docs, warnings = filter_chunks(docs)
        chunks_after = len(docs)
        top_score = docs[0].metadata.get("relevance_score") if docs else None
        debug_info = {
            "top_score": top_score,
            "gate_threshold": RERANK_MIN_SCORE,
            "chunks_before_guardrail": chunks_before,
            "chunks_after_guardrail": chunks_after,
        }
        existing_warnings = list(state.get("warnings") or [])
        existing_warnings.extend(warnings)

        sources = format_sources(docs)
        emit({"type": "step", "node": "retrieve", "status": "end", "detail": f"Retrieved {len(docs)} chunks"})
        sp.update(
            output={"hit_count": len(docs), "sources_count": len(sources)},
            metadata={"hit_count": len(docs)},
        )
        return {"hits": docs, "sources": sources, "warnings": existing_warnings, "debug": debug_info}


# ─── 3. Grade Documents Node ─────────────────────────────────────────────────

def grade_documents_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Grade relevance of retrieved chunks via score threshold and optional LLM grader."""
    hits = state.get("hits") or []
    top_score = hits[0].metadata.get("relevance_score") if hits else None
    with span("grade_documents", input={"hits_count": len(hits), "top_score": top_score}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "grade_documents", "status": "start"})

        gate_res = evaluate_relevance_gate(state["question"], hits, threshold=RERANK_MIN_SCORE)
        gate_passed = gate_res.passed
        if gate_res.used_fallback:
            hits = gate_res.selected_docs
        llm_grader_enabled = os.getenv("AGENT_LLM_GRADER", "false").lower() in ("true", "1", "yes")
        relevant = gate_passed

        if llm_grader_enabled and gate_passed and hits:
            chunks_text = build_context_block(hits[:3])
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a relevance grader. Evaluate if the retrieved document chunks are relevant "
                        "to answering the user's question. Return relevant=true if relevant, else false."
                    ),
                },
                {"role": "user", "content": f"Question: {state['question']}\n\nChunks:\n{chunks_text}"},
            ]
            try:
                grade_res: RelevanceGrade = provider.generate_structured(messages, RelevanceGrade)
                relevant = gate_passed and grade_res.relevant
            except Exception as e:
                logger.warning(f"LLM grader failed: {e}. Falling back to deterministic gate.")
                relevant = gate_passed

        emit({
            "type": "step",
            "node": "grade_documents",
            "status": "end",
            "detail": f"Relevant: {relevant} (score={top_score})",
        })
        sp.update(
            output={"relevant": relevant, "top_score": top_score},
            metadata={"top_score": top_score if top_score is not None else 0.0},
        )
        return {"relevant": relevant}


# ─── 4. Rewrite Query Node ───────────────────────────────────────────────────

def rewrite_query_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Expand query with alternative phrasings."""
    with span("rewrite_query", input={"question": state.get("question")}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "rewrite_query", "status": "start"})

        all_rewrites = rewrite_query(state["question"], provider)
        alternatives = [q for q in all_rewrites if q.strip().lower() != state["question"].strip().lower()]
        rewrites_used = state.get("rewrites_used", 0) + 1

        emit({
            "type": "step",
            "node": "rewrite_query",
            "status": "end",
            "detail": f"Generated {len(alternatives)} query rewrites",
        })
        sp.update(output={"rewrites": alternatives, "rewrites_used": rewrites_used})
        return {"rewritten_queries": alternatives, "rewrites_used": rewrites_used}


# ─── 5. Answer Node ──────────────────────────────────────────────────────────

def answer_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generate and stream final answer tokens."""
    with span("answer", input={"question": state.get("question"), "hits_count": len(state.get("hits", []))}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "answer", "status": "start"})

        hits = state.get("hits", [])
        history = state.get("history", [])
        from src.routing import choose_model
        from src.config import GROQ_MODEL_FAST, GROQ_MODEL
        route = choose_model(provider.name, state.get("question", ""), hits, len(history))
        model_override = GROQ_MODEL_FAST if (route == "fast" and GROQ_MODEL_FAST) else None
        active_model = model_override or (getattr(provider, "model", None) if isinstance(getattr(provider, "model", None), str) else GROQ_MODEL)

        context = build_context_block(hits)
        messages = _build_messages(state["question"], context, history)

        chat_kwargs = {"stream": True, "yield_reasoning": True}
        if model_override:
            chat_kwargs["model"] = model_override
        try:
            chat_iter = provider.chat(messages, **chat_kwargs)
        except TypeError:
            chat_kwargs.pop("model", None)
            chat_iter = provider.chat(messages, **chat_kwargs)

        full_answer = ""
        for item in chat_iter:
            if isinstance(item, tuple):
                event_type, text = item
                if event_type == "reasoning":
                    emit({"type": "reasoning", "content": text})
                else:
                    full_answer += text
                    emit({"type": "token", "content": text})
            else:
                full_answer += item
                emit({"type": "token", "content": item})

        refusal_reason = "not_in_document" if "i don't know" in full_answer.lower() else None
        emit({"type": "step", "node": "answer", "status": "end", "detail": f"Answer length: {len(full_answer)} chars"})
        sp.update(output=full_answer, metadata={"model": active_model, "route": route})
        return {"answer": full_answer, "model_used": active_model, "refusal_reason": refusal_reason}


# ─── 6. Self-Check Node ──────────────────────────────────────────────────────

def self_check_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verify factual grounding of generated answer against retrieved chunks."""
    with span("self_check", input={"answer": state.get("answer", "")}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "self_check", "status": "start"})

        chunks_text = build_context_block(state.get("hits", [])[:4])
        verify_messages = [
            {
                "role": "system",
                "content": (
                    "You are a factual grounding verifier. Verify whether every factual statement in the answer "
                    "is supported by the retrieved document chunks. Return grounded=true if fully grounded, "
                    "otherwise grounded=false and list unsupported claims."
                ),
            },
            {"role": "user", "content": f"Chunks:\n{chunks_text}\n\nAnswer:\n{state['answer']}"},
        ]

        try:
            res: Verification = provider.generate_structured(verify_messages, Verification)
            v_dict = {"grounded": res.grounded, "unsupported_claims": res.unsupported_claims}
        except Exception as e:
            logger.warning(f"Verification call failed: {e}")
            v_dict = {"grounded": None, "unsupported_claims": []}

        emit({
            "type": "verification",
            "grounded": v_dict["grounded"],
            "unsupported_claims": v_dict["unsupported_claims"],
        })
        emit({"type": "step", "node": "self_check", "status": "end", "detail": f"Grounded: {v_dict['grounded']}"})
        sp.update(output=v_dict)
        return {"verification": v_dict}


# ─── 7. Refuse Node ──────────────────────────────────────────────────────────

def refuse_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Emit deterministic refusal when document context is irrelevant."""
    with span("refuse", input={"question": state.get("question")}) as sp:
        emit, _ = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "refuse", "status": "start"})

        debug_info = state.get("debug") or {}
        chunks_before = debug_info.get("chunks_before_guardrail", 0)
        chunks_after = debug_info.get("chunks_after_guardrail", 0)
        if chunks_before == 0:
            reason = "no_retrieval"
        elif chunks_after == 0:
            reason = "guardrail_blocked"
        else:
            reason = "gate_rejected"

        emit({"type": "token", "content": REFUSAL_TEXT})
        emit({"type": "step", "node": "refuse", "status": "end", "detail": f"Emitted refusal ({reason})"})
        sp.update(output=REFUSAL_TEXT, metadata={"refusal_reason": reason})
        return {"answer": REFUSAL_TEXT, "sources": [], "hits": [], "refusal_reason": reason}


# ─── 8. List Docs Node ───────────────────────────────────────────────────────

def list_docs_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """List all documents registered in user library as formatted markdown."""
    with span("list_docs_node", input={"user_id": state.get("user_id")}) as sp:
        emit, _ = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "list_docs_node", "status": "start"})

        docs_out = list_docs(state["user_id"])
        if not docs_out.documents:
            answer = "Your document library is currently empty. Please upload a file to begin asking questions."
        else:
            lines = [f"You have {docs_out.total} document(s) in your library:\n"]
            for d in docs_out.documents:
                lines.append(f"- **{d.filename}** ({d.pages} pages, {d.chunks} chunks, {d.size_kb:.1f} KB)")
            answer = "\n".join(lines)

        emit({"type": "token", "content": answer})
        emit({"type": "step", "node": "list_docs_node", "status": "end", "detail": f"Listed {docs_out.total} docs"})
        sp.update(output=answer)
        return {"answer": answer, "sources": []}


# ─── 9. Summarize Node ───────────────────────────────────────────────────────

def summarize_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Summarize named document or provide library filenames if not found."""
    with span("summarize_node", input={"action_args": state.get("action_args")}) as sp:
        emit, _ = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "summarize_node", "status": "start"})

        docs_out = list_docs(state["user_id"])
        all_filenames = [d.filename for d in docs_out.documents]
        requested_file = (state.get("action_args") or {}).get("filename")

        matched_name = None
        if requested_file:
            for f in all_filenames:
                if f.lower() == requested_file.strip().lower():
                    matched_name = f
                    break

        if not matched_name:
            if all_filenames:
                avail = ", ".join(f"'{f}'" for f in all_filenames)
                answer = f"I couldn't find '{requested_file}' in your library. Available documents are: {avail}."
            else:
                answer = "Your document library is empty. Please upload a file first to summarize."
            emit({"type": "token", "content": answer})
            emit({"type": "step", "node": "summarize_node", "status": "end", "detail": "Filename not found"})
            sp.update(output=answer)
            return {"answer": answer, "sources": []}

        try:
            sum_out = summarize_doc(state["user_id"], SummarizeInput(filename=matched_name))
            answer = sum_out.summary
        except Exception as e:
            logger.warning(f"Error in summarize_doc: {e}")
            answer = f"Could not summarize '{matched_name}': {e}"

        emit({"type": "token", "content": answer})
        emit({"type": "step", "node": "summarize_node", "status": "end", "detail": f"Summarized '{matched_name}'"})
        sp.update(output=answer)
        return {"answer": answer, "sources": [{"file": matched_name, "page": 1, "preview": answer[:300]}]}


# ─── 10. Direct Reply Node ───────────────────────────────────────────────────

def direct_reply_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generate friendly short response for greetings without making document claims."""
    with span("direct_reply_node", input={"question": state.get("question")}) as sp:
        emit, provider = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "direct_reply_node", "status": "start"})

        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a polite, helpful document assistant. Provide a brief, friendly reply "
                    "(maximum 2 sentences). Do NOT make any claims about documents or facts."
                ),
            },
            {"role": "user", "content": state["question"]},
        ]

        try:
            reply = provider.chat(prompt, stream=False)
            if isinstance(reply, tuple):
                reply = reply[0]
            answer = str(reply).strip()
        except Exception as e:
            logger.warning(f"Direct reply generation error: {e}")
            answer = "Hello! How can I help you with your documents today?"

        emit({"type": "token", "content": answer})
        emit({"type": "step", "node": "direct_reply_node", "status": "end", "detail": "Direct reply sent"})
        sp.update(output=answer)
        return {"answer": answer, "sources": []}


# ─── 11. Confirm Delete Node (Human In The Loop) ─────────────────────────────

def confirm_delete_node(state: AgentState, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Validate document existence, interrupt for human approval, and execute
    deletion from registry and FAISS index only when approved.
    """
    from langgraph.types import interrupt

    with span("confirm_delete_node", input={"action_args": state.get("action_args")}) as sp:
        emit, _ = _get_emit_and_provider(config, state)
        emit({"type": "step", "node": "confirm_delete", "status": "start"})

        user_id = state["user_id"]
        user_docs = document_store.get_all_documents(user_id)
        all_filenames = [d["filename"] for d in user_docs]
        requested_file = (state.get("action_args") or {}).get("filename")

        matched_name = None
        if requested_file:
            for f in all_filenames:
                if f.lower() == requested_file.strip().lower():
                    matched_name = f
                    break

        if not matched_name:
            if all_filenames:
                avail = ", ".join(f"'{f}'" for f in all_filenames)
                answer = f"I couldn't find '{requested_file}' in your library. Available documents are: {avail}."
            else:
                answer = "Your document library is empty. There are no documents to delete."
            emit({"type": "token", "content": answer})
            emit({"type": "step", "node": "confirm_delete", "status": "end", "detail": "Filename not found"})
            sp.update(output=answer)
            return {"answer": answer, "sources": []}

        # Step 5: Call interrupt with approval payload
        approval_result = interrupt({
            "type": "approval",
            "action": "delete_document",
            "filename": matched_name,
            "message": f"Delete {matched_name}? This cannot be undone.",
        })

        is_approved = bool(
            approval_result
            and isinstance(approval_result, dict)
            and approval_result.get("approved") is True
        )

        if is_approved:
            document_store.remove_document(user_id, matched_name)
            from src.ingest import remove_document_from_index
            remove_document_from_index(user_id, matched_name)
            from src.retriever import invalidate_user_cache
            invalidate_user_cache(user_id)
            from src.db import bump_library_version
            bump_library_version(user_id)
            answer = f"Deleted {matched_name}."
        else:
            answer = "Okay, nothing was deleted."

        emit({"type": "token", "content": answer})
        emit({"type": "step", "node": "confirm_delete", "status": "end", "detail": f"Decision: {'approved' if is_approved else 'rejected'}"})
        sp.update(output=answer)
        return {"answer": answer, "sources": []}

