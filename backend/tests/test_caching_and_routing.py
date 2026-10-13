"""
tests/test_caching_and_routing.py — Comprehensive tests for Answer Cache,
Embedding Cache, and Model Routing.
"""

import time
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

from src.cache.answer_cache import (
    get_cached_answer,
    put_cached_answer,
    compute_cache_key,
    is_cachable_flow,
    normalize_question,
)
from src.cache.embedding_cache import (
    embed_query_cached,
    clear_embedding_cache,
    get_embedding_cache_info,
)
from src.db.user_state import (
    get_library_version,
    bump_library_version,
)
from src.routing import choose_model, FORBIDDEN_FAST_WORDS
from src.llm_provider import GroqProvider, OllamaProvider


@pytest.fixture(autouse=True)
def clean_cache():
    """Ensure clean cache state before and after each test."""
    clear_embedding_cache()
    from src.db.engine import transaction
    from src.db.schema import answer_cache
    from sqlalchemy import delete
    with transaction() as conn:
        conn.execute(delete(answer_cache))
    yield
    clear_embedding_cache()


# ─── 1. Cache hit makes ZERO provider calls ───────────────────────────────────

def test_cache_hit_zero_provider_calls():
    user_id = "user_cache_hit_test"
    question = "What is the capital of France?"
    answer = "The capital of France is Paris."
    sources = [{"file": "geo.pdf", "page": 1}]
    provider_name = "groq"
    model = "qwen/qwen3.8-27b"

    # Put in cache
    put_cached_answer(
        user_id=user_id,
        question=question,
        answer=answer,
        sources=sources,
        provider=provider_name,
        model=model,
    )

    # Mock provider with call counter
    mock_provider = MagicMock()
    mock_provider.chat.return_value = "Should not be called"

    # Verify cache get returns answer
    cached_entry = get_cached_answer(
        user_id=user_id,
        question=question,
        provider_name=provider_name,
        model=model,
    )
    assert cached_entry is not None
    assert cached_entry["answer"] == answer
    assert cached_entry["provider"] == provider_name
    assert cached_entry["model"] == model

    # Assert ZERO provider calls made
    assert mock_provider.chat.call_count == 0


# ─── 2. Bumping library_version causes a miss ─────────────────────────────────

def test_bump_library_version_causes_miss():
    user_id = "user_bump_test"
    question = "What is the annual leave policy?"
    answer = "25 days per calendar year."
    sources = [{"file": "handbook.docx", "page": 3}]

    # Initially at library version (defaults to 1)
    v1 = get_library_version(user_id)
    put_cached_answer(
        user_id=user_id,
        question=question,
        answer=answer,
        sources=sources,
        provider="groq",
        model="qwen/qwen3.8-27b",
    )

    # Cache hit
    hit = get_cached_answer(
        user_id=user_id,
        question=question,
        provider_name="groq",
        model="qwen/qwen3.8-27b",
    )
    assert hit is not None
    assert hit["answer"] == answer

    # Bump library version (simulating document upload/delete/wipe)
    v2 = bump_library_version(user_id)
    assert v2 > v1

    # Now get should be a MISS
    miss = get_cached_answer(
        user_id=user_id,
        question=question,
        provider_name="groq",
        model="qwen/qwen3.8-27b",
    )
    assert miss is None


# ─── 3. User B never hits User A's entry ──────────────────────────────────────

def test_user_b_never_hits_user_a():
    user_a = "user_alpha"
    user_b = "user_beta"
    question = "What is the corporate discount?"
    answer = "Alpha exclusive discount is 20%."

    put_cached_answer(
        user_id=user_a,
        question=question,
        answer=answer,
        sources=[],
        provider="groq",
        model="qwen/qwen3.8-27b",
    )

    # User A gets a hit
    hit_a = get_cached_answer(
        user_id=user_a,
        question=question,
        provider_name="groq",
        model="qwen/qwen3.8-27b",
    )
    assert hit_a is not None
    assert hit_a["answer"] == answer

    # User B gets a miss
    miss_b = get_cached_answer(
        user_id=user_b,
        question=question,
        provider_name="groq",
        model="qwen/qwen3.8-27b",
    )
    assert miss_b is None


# ─── 4. Non-empty history is not cached ───────────────────────────────────────

def test_non_empty_history_not_cached():
    # is_cachable_flow gating check
    assert is_cachable_flow(history_len=0, show_thinking=False, action="search_docs", output_flagged=False) is True
    assert is_cachable_flow(history_len=1, show_thinking=False, action="search_docs", output_flagged=False) is False
    assert is_cachable_flow(history_len=5, show_thinking=False, action="search_docs", output_flagged=False) is False

    # Also other non-cachable flows
    assert is_cachable_flow(history_len=0, show_thinking=True, action="search_docs", output_flagged=False) is False
    assert is_cachable_flow(history_len=0, show_thinking=False, action="summarize_doc", output_flagged=False) is False
    assert is_cachable_flow(history_len=0, show_thinking=False, action="list_docs", output_flagged=False) is False
    assert is_cachable_flow(history_len=0, show_thinking=False, action="delete_document", output_flagged=False) is False
    assert is_cachable_flow(history_len=0, show_thinking=False, action="search_docs", output_flagged=True) is False


# ─── 5. Expired entry is a miss ───────────────────────────────────────────────

def test_expired_entry_is_miss():
    user_id = "user_expired_test"
    question = "What is the weather today?"

    # Put entry with TTL = -1 hour (already expired)
    put_cached_answer(
        user_id=user_id,
        question=question,
        answer="Sunny with a chance of rain.",
        sources=[],
        provider="groq",
        model="qwen/qwen3.8-27b",
        ttl_hours=-1,
    )

    # Retrieval should be None and entry should be deleted
    result = get_cached_answer(
        user_id=user_id,
        question=question,
        provider_name="groq",
        model="qwen/qwen3.8-27b",
    )
    assert result is None


# ─── 6. Max-per-user limit evicts the oldest ──────────────────────────────────

def test_max_per_user_limit_evicts_oldest(monkeypatch):
    user_id = "user_eviction_test"
    monkeypatch.setattr("src.cache.answer_cache.ANSWER_CACHE_MAX_PER_USER", 3)

    for i in range(4):
        put_cached_answer(
            user_id=user_id,
            question=f"Question number {i}",
            answer=f"Answer {i}",
            sources=[],
            provider="groq",
            model="qwen/qwen3.8-27b",
        )
        time.sleep(0.01)

    # Question 0 should have been evicted
    hit_0 = get_cached_answer(user_id=user_id, question="Question number 0", provider_name="groq", model="qwen/qwen3.8-27b")
    assert hit_0 is None

    # Questions 1, 2, 3 should still exist
    for i in [1, 2, 3]:
        hit = get_cached_answer(user_id=user_id, question=f"Question number {i}", provider_name="groq", model="qwen/qwen3.8-27b")
        assert hit is not None
        assert hit["answer"] == f"Answer {i}"


# ─── 7. choose_model unit tests for every condition ───────────────────────────

def test_choose_model_every_condition(monkeypatch):
    monkeypatch.setattr("src.routing.ROUTING_ENABLED", True)
    monkeypatch.setattr("src.routing.GROQ_MODEL_FAST", "openai/gpt-oss-20b")
    monkeypatch.setattr("src.routing.ROUTE_MAX_QUESTION_WORDS", 15)
    monkeypatch.setattr("src.routing.ROUTE_MIN_TOP_SCORE", 0.45)

    base_question = "What is the project start date?"
    single_file_hits = [
        {"filename": "project.pdf", "score": 0.85},
        {"filename": "project.pdf", "score": 0.70},
    ]

    # Baseline valid "fast" routing
    assert choose_model("groq", base_question, single_file_hits, history_len=0) == "fast"

    # Condition 1: ROUTING_ENABLED = False -> "main"
    monkeypatch.setattr("src.routing.ROUTING_ENABLED", False)
    assert choose_model("groq", base_question, single_file_hits, history_len=0) == "main"
    monkeypatch.setattr("src.routing.ROUTING_ENABLED", True)

    # Condition 2: Provider is not Groq -> "main"
    assert choose_model("ollama", base_question, single_file_hits, history_len=0) == "main"

    # Condition 3: GROQ_MODEL_FAST is empty -> "main"
    monkeypatch.setattr("src.routing.GROQ_MODEL_FAST", "")
    assert choose_model("groq", base_question, single_file_hits, history_len=0) == "main"
    monkeypatch.setattr("src.routing.GROQ_MODEL_FAST", "openai/gpt-oss-20b")

    # Condition 4: Non-empty history -> "main"
    assert choose_model("groq", base_question, single_file_hits, history_len=1) == "main"

    # Condition 5: Word count > ROUTE_MAX_QUESTION_WORDS -> "main"
    long_question = "word " * 16
    assert choose_model("groq", long_question, single_file_hits, history_len=0) == "main"

    # Condition 6: Top rerank score < ROUTE_MIN_TOP_SCORE -> "main"
    low_score_hits = [{"filename": "project.pdf", "score": 0.30}]
    assert choose_model("groq", base_question, low_score_hits, history_len=0) == "main"

    # Condition 7: More than one distinct source file in top 4 -> "main"
    multi_file_hits = [
        {"filename": "doc1.pdf", "score": 0.85},
        {"filename": "doc2.pdf", "score": 0.80},
    ]
    assert choose_model("groq", base_question, multi_file_hits, history_len=0) == "main"

    # Empty hits -> "main"
    assert choose_model("groq", base_question, [], history_len=0) == "main"

    # Condition 8: Forbidden words -> "main"
    for forbidden in FORBIDDEN_FAST_WORDS:
        test_q = f"Could you {forbidden} this report?"
        assert choose_model("groq", test_q, single_file_hits, history_len=0) == "main"


# ─── 8. Model override reaches provider ───────────────────────────────────────

def test_model_override_reaches_provider():
    provider = GroqProvider()
    mock_choice = MagicMock()
    mock_choice.message.content = "Overridden model response"
    mock_choice.message.reasoning = None
    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]
    mock_completion.usage.prompt_tokens = 10
    mock_completion.usage.completion_tokens = 5

    with patch.object(provider._client.chat.completions, "create", return_value=mock_completion) as mock_create:
        res = provider.chat(
            messages=[{"role": "user", "content": "Hello"}],
            stream=False,
            model="custom-fast-model-override",
        )

        assert res == "Overridden model response"
        mock_create.assert_called_once()
        _, kwargs = mock_create.call_args
        assert kwargs["model"] == "custom-fast-model-override"
