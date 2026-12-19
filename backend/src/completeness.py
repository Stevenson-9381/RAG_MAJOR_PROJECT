"""
src/completeness.py — Question Decomposition, Sub-Answer Grounding & Quote Verification
─────────────────────────────────────────────────────────────────────────────────────
Implements Step 4 completeness guarantees:
  a) Question decomposition into required sub-questions (1 LLM call).
  b) Structured generation per sub-answer:
     {sub_question, answerable, answer, supporting_quote, chunk_id}
  c) Completeness check: if any sub-answer is missing, run 1 targeted retrieval
     for that sub-question and re-generate.
  d) Verbatim quote verification against the cited/sent chunks.
  e) Retry once with expanded retrieval before returning not_in_document.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.agent.prompts import REFUSAL_TEXT
from src.config import FAST_UTILITY_MODEL
from src.guardrails.injection import build_context_block, filter_chunks
from src.logger import get_logger
from src.query_rewriter import rewrite_query
from src.retriever import expand_neighbor_chunks, retrieve_and_rerank

logger = get_logger("COMPLETENESS")


class DecomposedQuestions(BaseModel):
    sub_questions: List[str] = Field(..., min_length=1, max_length=5)


class SubAnswer(BaseModel):
    sub_question: str
    answerable: bool
    answer: str
    supporting_quote: str = ""
    chunk_id: str = ""
    directly_answers_question: bool = True
    entities_in_question_covered_by_quote: bool = True


class SubAnswersPayload(BaseModel):
    items: List[SubAnswer]


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def verify_quote(supporting_quote: str, chunks: List[Any], chunk_id: str = "") -> bool:
    """Verify that `supporting_quote` exists verbatim (whitespace-normalized) in chunks."""
    q_norm = _norm_ws(supporting_quote)
    if len(q_norm) < 8:
        return False

    for idx, doc in enumerate(chunks):
        content_norm = _norm_ws(getattr(doc, "page_content", "") or "")
        if q_norm in content_norm:
            return True
    return False


_WH_WORDS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how"}


def is_multipart_question(question: str) -> bool:
    """Cheap heuristic: True only if question has 'and', commas/semicolons, or 2+ wh-words."""
    low = (question or "").lower()
    if " and " in low or "," in low or ";" in low:
        return True
    wh_count = sum(1 for w in re.findall(r"\b[a-z]+\b", low) if w in _WH_WORDS)
    return wh_count >= 2


def decompose_question(question: str, provider: Any) -> List[str]:
    """Split a multi-part question into required sub-questions via 1 LLM call."""
    if not is_multipart_question(question):
        return [question]

    messages = [
        {
            "role": "system",
            "content": (
                "Split the user's question into the minimal list of atomic sub-questions "
                "required to answer it completely. If the question asks only one thing, "
                "return a single-element list containing the question."
            ),
        },
        {"role": "user", "content": question},
    ]
    use_model = FAST_UTILITY_MODEL if getattr(provider, "name", "").lower() == "groq" else None
    try:
        res = provider.generate_structured(messages, DecomposedQuestions, model=use_model)
    except TypeError:
        res = provider.generate_structured(messages, DecomposedQuestions)
    if not isinstance(res, DecomposedQuestions) or not res.sub_questions:
        raise ValueError("Invalid decomposition result")
    return [sq.strip() for sq in res.sub_questions if sq.strip()] or [question]


def _generate_sub_answers(
    sub_questions: List[str],
    chunks: List[Any],
    provider: Any,
) -> List[SubAnswer]:
    """Generate structured SubAnswer items grounded in `chunks`."""
    numbered_chunks = []
    for i, d in enumerate(chunks, 1):
        meta = getattr(d, "metadata", {}) or {}
        cid = str(meta.get("chunk_id") or f"chunk_{i}")
        numbered_chunks.append(f"[chunk_id={cid}]\n{d.page_content}")
    ctx = "\n\n".join(numbered_chunks)

    sub_list = "\n".join(f"- {sq}" for sq in sub_questions)
    messages = [
        {
            "role": "system",
            "content": (
                "Answer each sub-question strictly using ONLY the provided chunks. "
                "For each sub-question, set answerable=true only if the chunks explicitly contain "
                "the answer, provide a concise answer, copy an exact verbatim supporting_quote from "
                "one of the chunks, and set chunk_id to that chunk's chunk_id. "
                "Set directly_answers_question=true only if the quote directly answers what was asked, "
                "and entities_in_question_covered_by_quote=true only if all named entities/locations/codes "
                "in the sub-question (e.g. a city, region, or model) are covered by the quote. "
                "If not covered, set answerable=false, answer='not_in_document', supporting_quote=''."
            ),
        },
        {
            "role": "user",
            "content": f"Chunks:\n{ctx}\n\nSub-questions:\n{sub_list}",
        },
    ]
    res = provider.generate_structured(messages, SubAnswersPayload)
    if not isinstance(res, SubAnswersPayload) or not res.items:
        raise ValueError("Invalid sub-answers result")

    verified: List[SubAnswer] = []
    for item in res.items:
        quote_ok = verify_quote(item.supporting_quote, chunks, item.chunk_id) if item.answerable else False
        if not (item.answerable and item.directly_answers_question and item.entities_in_question_covered_by_quote and quote_ok):
            verified.append(
                SubAnswer(
                    sub_question=item.sub_question,
                    answerable=False,
                    answer="not_in_document",
                    supporting_quote="",
                    chunk_id="",
                    directly_answers_question=item.directly_answers_question,
                    entities_in_question_covered_by_quote=item.entities_in_question_covered_by_quote,
                )
            )
        else:
            verified.append(item)
    return verified


def answer_with_completeness(
    question: str,
    user_id: str,
    initial_docs: List[Any],
    provider: Any,
) -> Optional[Dict[str, Any]]:
    """
    Run decomposition + structured sub-answers + targeted sub-retrieval + verbatim quote
    verification. Returns None if structured output is unavailable (e.g. unit test mocks)
    so callers can fall back to standard provider.chat().
    """
    try:
        sub_questions = decompose_question(question, provider)
        working_docs = expand_neighbor_chunks(initial_docs, user_id)
        sub_answers = _generate_sub_answers(sub_questions, working_docs, provider)
    except Exception:
        return None

    # Targeted retrieval once for any missing sub-question
    updated_answers: List[SubAnswer] = []
    for sa in sub_answers:
        if sa.answerable:
            updated_answers.append(sa)
            continue
        try:
            sub_docs = retrieve_and_rerank(sa.sub_question, user_id)
            sub_docs, _ = filter_chunks(sub_docs)
            sub_docs = expand_neighbor_chunks(sub_docs, user_id)
            if sub_docs:
                retry_res = _generate_sub_answers([sa.sub_question], sub_docs, provider)
                if retry_res and retry_res[0].answerable:
                    updated_answers.append(retry_res[0])
                    for sd in sub_docs:
                        if sd not in working_docs:
                            working_docs.append(sd)
                    continue
        except Exception:
            pass
        updated_answers.append(sa)

    # Retry once with expanded rewrite retrieval if ALL sub-questions are still unanswerable
    if all(not sa.answerable for sa in updated_answers):
        try:
            rw = rewrite_query(question, provider)
            if len(rw) > 1:
                exp_docs = retrieve_and_rerank(question, user_id, queries=rw)
                exp_docs, _ = filter_chunks(exp_docs)
                exp_docs = expand_neighbor_chunks(exp_docs, user_id)
                if exp_docs:
                    retry_all = _generate_sub_answers(sub_questions, exp_docs, provider)
                    if any(sa.answerable for sa in retry_all):
                        updated_answers = retry_all
                        working_docs = exp_docs
        except Exception:
            pass

    answered_items = [sa for sa in updated_answers if sa.answerable]
    if not answered_items:
        return {
            "answer": REFUSAL_TEXT,
            "refusal_reason": "not_in_document",
            "sub_answers": [sa.model_dump() for sa in updated_answers],
            "complete": False,
            "docs": working_docs,
        }

    if len(updated_answers) == 1:
        final_text = answered_items[0].answer
    else:
        lines = []
        for sa in updated_answers:
            if sa.answerable:
                lines.append(f"- **{sa.sub_question}**: {sa.answer}")
            else:
                lines.append(f"- **{sa.sub_question}**: Not stated in the uploaded documents.")
        final_text = "\n".join(lines)

    return {
        "answer": final_text,
        "refusal_reason": None,
        "sub_answers": [sa.model_dump() for sa in updated_answers],
        "complete": all(sa.answerable for sa in updated_answers),
        "docs": working_docs,
    }
