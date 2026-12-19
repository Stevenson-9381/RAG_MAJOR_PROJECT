"""
src/llm_provider.py — Dual LLM Provider Abstraction (Ollama + Groq)
────────────────────────────────────────────────────────────────────
Provides a unified interface for calling local Ollama instance
or Groq cloud API with automatic model-readiness detection, exponential
backoff retries, and seamless auto-failover.
"""

import os
import re
import time
import json
from abc import ABC, abstractmethod
from typing import Any, Generator, Optional, Union, Tuple

import httpx
import groq
from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from src.config import (
    GROQ_API_KEY, GROQ_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_TOP_P,
    PII_MASKING,
)
from src.utils.retry import retry_with_backoff
from src.logger import get_logger, log_event, log_error
from src.observability import generation
from src.guardrails.pii import PiiMasker, StreamUnmasker
from src.cache.llm_call_cache import (
    compute_prompt_hash,
    get_cached_response,
    put_cached_response,
    record_llm_call,
)


logger = get_logger("LLM_PROVIDER")
load_dotenv()

_shared_groq_client: Optional[Groq] = None


class StructuredOutputError(Exception):
    """Raised when an LLM provider fails to generate valid structured output adhering to the schema."""
    pass


def _get_shared_groq_client() -> Groq:
    """Reuse a single Groq client instance across requests for performance."""
    global _shared_groq_client
    if _shared_groq_client is None:
        api_key = GROQ_API_KEY or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not set. "
                "Set it in your .env file or use Ollama (offline mode) instead."
            )
        _shared_groq_client = Groq(api_key=api_key)
        logger.info(f"Groq Provider Connected: model={GROQ_MODEL}")
    return _shared_groq_client


# ─── Abstract Base ────────────────────────────────────────────────────────────

class LLMProvider(ABC):
    """Abstract base for LLM providers."""

    def __init__(self):
        self.last_usage: dict = {}

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g. 'ollama', 'groq')."""
        ...

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        ...

    def _run_structured_loop(
        self,
        messages: list[dict],
        schema: type[BaseModel],
        call_fn,
        max_retries: int = 2,
    ) -> BaseModel:
        curr_messages = [dict(m) for m in messages]
        last_error: Optional[Exception] = None

        for attempt in range(max_retries + 1):
            raw_content = call_fn(curr_messages)

            clean_content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
            clean_content = re.sub(r"</?think>", "", clean_content, flags=re.DOTALL).strip()
            if clean_content.startswith("```"):
                clean_content = re.sub(r"^```(?:json)?\s*", "", clean_content)
                clean_content = re.sub(r"\s*```$", "", clean_content).strip()

            try:
                return schema.model_validate_json(clean_content)
            except (ValidationError, ValueError, json.JSONDecodeError) as e:
                last_error = e
                logger.warning(
                    f"{self.name} structured validation error (attempt {attempt + 1}/{max_retries + 1}): {e}"
                )
                if attempt < max_retries:
                    curr_messages.append({"role": "assistant", "content": raw_content})
                    curr_messages.append({
                        "role": "user",
                        "content": f"Your last output was invalid: {e}. Return only valid JSON.",
                    })

        raise StructuredOutputError(
            f"{self.name} failed to generate valid structured output after {max_retries + 1} attempts: {last_error}"
        )

    def generate_structured(
        self,
        messages: list[dict],
        schema: type[BaseModel],
        max_retries: int = 2,
        model: Optional[str] = None,
    ) -> BaseModel:
        if model is None:
            return super().generate_structured(messages, schema, max_retries=max_retries)
        raw_str = self._call_structured_groq(messages, model=model)
        import json as _json
        cleaned = raw_str.strip()
        return schema.model_validate(_json.loads(cleaned))
        """Default structured generation delegating to _call_structured_raw."""
        return self._run_structured_loop(
            messages=messages,
            schema=schema,
            call_fn=lambda msgs: self._call_structured_raw(msgs, schema),
            max_retries=max_retries,
        )

    def _call_structured_raw(self, messages: list[dict], schema: type[BaseModel]) -> str:
        raise NotImplementedError


# ─── Ollama Provider ─────────────────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    """Local LLM provider via Ollama (http://localhost:11434)."""

    def __init__(self):
        super().__init__()
        self._host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self._model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    @property
    def name(self) -> str:
        return "ollama"

    def _ping(self, timeout: float = 3.0) -> bool:
        """Check if Ollama server is running AND target model is pulled."""
        try:
            resp = httpx.get(f"{self._host}/api/tags", timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                if any(self._model in m or m in self._model for m in models):
                    return True
                logger.warning(f"Ollama running but model '{self._model}' not found in {models}")
                return False
            return False
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError):
            return False

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        active_model = model or self._model
        url = f"{self._host}/api/chat"
        payload = {
            "model": active_model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
                "num_predict": 1024,
            },
        }

        if stream:
            return self._stream_chat(url, payload, yield_reasoning=yield_reasoning)
        else:
            return self._sync_chat(url, payload, yield_reasoning=yield_reasoning)

    def _stream_chat(
        self, url: str, payload: dict, yield_reasoning: bool = False
    ) -> Generator[Union[str, Tuple[str, str]], None, None]:
        messages = payload.get("messages", [])
        t_start = time.time()
        ttft = None
        full_content = ""
        found_usage = False

        with generation(name="ollama.chat", model=self._model, input=messages) as gen:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            content = data.get("message", {}).get("content", "")
                            if content:
                                if ttft is None:
                                    ttft = time.time() - t_start
                                full_content += content
                                yield ("token", content) if yield_reasoning else content
                            if data.get("done", False):
                                p = data.get("prompt_eval_count")
                                c = data.get("eval_count")
                                if p is not None or c is not None:
                                    prompt_t = p or 0
                                    comp_t = c or 0
                                    self.last_usage = {
                                        "prompt_tokens": prompt_t,
                                        "completion_tokens": comp_t,
                                        "total": prompt_t + comp_t,
                                        "estimated": False,
                                    }
                                    found_usage = True
                                break
                        except json.JSONDecodeError:
                            continue

            if not found_usage:
                comp_t = len(full_content) // 4
                prompt_t = sum(len(m.get("content", "")) for m in messages) // 4
                self.last_usage = {
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total": prompt_t + comp_t,
                    "estimated": True,
                }

            gen.update(
                output=full_content,
                usage=self.last_usage,
                metadata={"time_to_first_token_sec": round(ttft, 4)} if ttft else None,
            )

    @retry_with_backoff(retries=3, backoff_factor=1.5)
    def _sync_chat(
        self, url: str, payload: dict, yield_reasoning: bool = False
    ) -> Union[str, Tuple[str, Optional[str]]]:
        messages = payload.get("messages", [])
        with generation(name="ollama.chat", model=self._model, input=messages) as gen:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "")
                p = data.get("prompt_eval_count")
                c = data.get("eval_count")
                if p is not None or c is not None:
                    prompt_t = p or 0
                    comp_t = c or 0
                    self.last_usage = {
                        "prompt_tokens": prompt_t,
                        "completion_tokens": comp_t,
                        "total": prompt_t + comp_t,
                        "estimated": False,
                    }
                else:
                    comp_t = len(content) // 4
                    prompt_t = sum(len(m.get("content", "")) for m in messages) // 4
                    self.last_usage = {
                        "prompt_tokens": prompt_t,
                        "completion_tokens": comp_t,
                        "total": prompt_t + comp_t,
                        "estimated": True,
                    }
                gen.update(output=content, usage=self.last_usage)
                if yield_reasoning:
                    return content, None
                return content

    @retry_with_backoff(retries=3, backoff_factor=1.5)
    def _call_structured_ollama(self, url: str, payload: dict) -> str:
        messages = payload.get("messages", [])
        with generation(name="ollama.generate_structured", model=self._model, input=messages) as gen:
            with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "")
                p = data.get("prompt_eval_count")
                c = data.get("eval_count")
                if p is not None or c is not None:
                    prompt_t = p or 0
                    comp_t = c or 0
                    self.last_usage = {
                        "prompt_tokens": prompt_t,
                        "completion_tokens": comp_t,
                        "total": prompt_t + comp_t,
                        "estimated": False,
                    }
                else:
                    comp_t = len(content) // 4
                    prompt_t = sum(len(m.get("content", "")) for m in messages) // 4
                    self.last_usage = {
                        "prompt_tokens": prompt_t,
                        "completion_tokens": comp_t,
                        "total": prompt_t + comp_t,
                        "estimated": True,
                    }
                gen.update(output=content, usage=self.last_usage)
                return content

    def generate_structured(
        self,
        messages: list[dict],
        schema: type[BaseModel],
        max_retries: int = 2,
        model: Optional[str] = None,
    ) -> BaseModel:
        if model is None:
            return super().generate_structured(messages, schema, max_retries=max_retries)
        raw_str = self._call_structured_groq(messages, model=model)
        import json as _json
        cleaned = raw_str.strip()
        return schema.model_validate(_json.loads(cleaned))
        url = f"{self._host}/api/chat"
        json_schema = schema.model_json_schema()

        def _call_ollama(msgs: list[dict]) -> str:
            payload = {
                "model": self._model,
                "messages": msgs,
                "stream": False,
                "format": json_schema,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 1024,
                },
            }
            try:
                return self._call_structured_ollama(url, payload)
            except Exception as e:
                log_error("OLLAMA", "Error in structured chat call", e)
                raise RuntimeError(f"Ollama structured API error: {str(e)}") from e

        return self._run_structured_loop(
            messages=messages,
            schema=schema,
            call_fn=_call_ollama,
            max_retries=max_retries,
        )



# ─── Groq Provider ───────────────────────────────────────────────────────────

class GroqProvider(LLMProvider):
    """Cloud LLM provider via Groq API."""

    def __init__(self):
        super().__init__()
        self._client = _get_shared_groq_client()
        self._model = GROQ_MODEL
        self._temperature = LLM_TEMPERATURE
        self._max_tokens = LLM_MAX_TOKENS
        self._top_p = LLM_TOP_P

    @property
    def name(self) -> str:
        return "groq"

    @property
    def model(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        if stream:
            return self._stream_chat(messages, yield_reasoning=yield_reasoning, model=model)
        else:
            return self._sync_chat(messages, yield_reasoning=yield_reasoning, model=model)

    def _stream_chat(
        self,
        messages: list[dict],
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Generator[Union[str, Tuple[str, str]], None, None]:
        t_start = time.time()
        ttft = None
        full_answer_text = ""
        raw_usage = None
        active_model = model or self._model

        with generation(name="groq.chat", model=active_model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=active_model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    top_p=self._top_p,
                    stream=True,
                )
                in_think = False
                buffer = ""
                answer_chars_count = 0
                accumulated_think_text = ""

                for chunk in response:
                    # Capture usage from chunk if available
                    if getattr(chunk, "usage", None):
                        raw_usage = chunk.usage
                    elif getattr(chunk, "x_groq", None) and getattr(chunk.x_groq, "usage", None):
                        raw_usage = chunk.x_groq.usage

                    if not chunk.choices or len(chunk.choices) == 0:
                        continue
                    delta = chunk.choices[0].delta
                    if not delta:
                        continue

                    # Handle explicit reasoning delta if provided by Groq API
                    reasoning = getattr(delta, "reasoning", None)
                    if reasoning and yield_reasoning:
                        if ttft is None:
                            ttft = time.time() - t_start
                        yield ("reasoning", reasoning)

                    content = getattr(delta, "content", None)
                    if content:
                        if ttft is None:
                            ttft = time.time() - t_start
                        buffer += content
                        while buffer:
                            if not in_think:
                                if "<think>" in buffer:
                                    pre, post = buffer.split("<think>", 1)
                                    if pre:
                                        full_answer_text += pre
                                        yield ("token", pre) if yield_reasoning else pre
                                        answer_chars_count += len(pre.strip())
                                    buffer = post
                                    in_think = True
                                else:
                                    full_answer_text += buffer
                                    yield ("token", buffer) if yield_reasoning else buffer
                                    answer_chars_count += len(buffer.strip())
                                    buffer = ""
                                    break
                            else:
                                if "</think>" in buffer:
                                    think_part, post = buffer.split("</think>", 1)
                                    accumulated_think_text += think_part
                                    if think_part and yield_reasoning:
                                        yield ("reasoning", think_part)
                                    buffer = post.lstrip("\n")
                                    in_think = False
                                else:
                                    accumulated_think_text += buffer
                                    if yield_reasoning and buffer:
                                        yield ("reasoning", buffer)
                                        buffer = ""
                                    break

                # Post-loop handling for residual buffer
                if buffer:
                    if in_think:
                        accumulated_think_text += buffer
                        if yield_reasoning:
                            yield ("reasoning", buffer)
                    else:
                        full_answer_text += buffer
                        yield ("token", buffer) if yield_reasoning else buffer
                        answer_chars_count += len(buffer.strip())

                if raw_usage is not None:
                    p = getattr(raw_usage, "prompt_tokens", 0) or 0
                    c = getattr(raw_usage, "completion_tokens", 0) or 0
                    t = getattr(raw_usage, "total_tokens", p + c) or (p + c)
                    self.last_usage = {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "total": t,
                        "estimated": False,
                    }
                else:
                    c = len(full_answer_text) // 4
                    p = sum(len(m.get("content", "")) for m in messages) // 4
                    self.last_usage = {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "total": p + c,
                        "estimated": True,
                    }

                gen.update(
                    output=full_answer_text,
                    usage=self.last_usage,
                    metadata={"time_to_first_token_sec": round(ttft, 4)} if ttft else None,
                )

            except groq.AuthenticationError as e:
                log_error("GROQ", "Authentication error", e)
                raise RuntimeError("Groq API Authentication Error: Invalid API key provided.") from e
            except groq.RateLimitError as e:
                log_error("GROQ", "Rate limit error", e)
                raise RuntimeError("Groq API Rate Limit Exceeded: Please wait a moment and try again.") from e
            except groq.APIConnectionError as e:
                log_error("GROQ", "Connection error", e)
                raise RuntimeError("Groq API Network Error: Could not connect to Groq cloud servers.") from e
            except groq.APITimeoutError as e:
                log_error("GROQ", "Timeout error", e)
                raise RuntimeError("Groq API Timeout: Request to Groq cloud timed out.") from e
            except Exception as e:
                log_error("GROQ", "Unexpected error in streaming", e)
                raise RuntimeError(f"LLM Provider Error: {str(e)}") from e

    @retry_with_backoff(retries=3, backoff_factor=1.5)
    def _sync_chat(
        self,
        messages: list[dict],
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]]]:
        active_model = model or self._model
        with generation(name="groq.chat", model=active_model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=active_model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    top_p=self._top_p,
                )
                raw_usage = getattr(response, "usage", None)
                if response.choices and len(response.choices) > 0:
                    content = response.choices[0].message.content
                    if content is not None:
                        import re
                        reasoning_str = None
                        think_match = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL)
                        if think_match:
                            reasoning_str = think_match.group(1).strip()
                        clean_content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                        if not clean_content and content.strip():
                            clean_content = re.sub(r"</?think>", "", content, flags=re.DOTALL).strip()

                        if raw_usage is not None:
                            p = getattr(raw_usage, "prompt_tokens", 0) or 0
                            c = getattr(raw_usage, "completion_tokens", 0) or 0
                            t = getattr(raw_usage, "total_tokens", p + c) or (p + c)
                            self.last_usage = {
                                "prompt_tokens": p,
                                "completion_tokens": c,
                                "total": t,
                                "estimated": False,
                            }
                        else:
                            c = len(clean_content) // 4
                            p = sum(len(m.get("content", "")) for m in messages) // 4
                            self.last_usage = {
                                "prompt_tokens": p,
                                "completion_tokens": c,
                                "total": p + c,
                                "estimated": True,
                            }

                        gen.update(output=clean_content, usage=self.last_usage)
                        if yield_reasoning:
                            return clean_content, reasoning_str
                        return clean_content

                fallback = "I apologize, but the model returned an empty response."
                self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total": 0, "estimated": True}
                gen.update(output=fallback, usage=self.last_usage)
                return (fallback, None) if yield_reasoning else fallback
            except Exception as e:
                log_error("GROQ", "Error in sync chat", e)
                raise RuntimeError(f"Groq API Error: {str(e)}") from e

    @retry_with_backoff(retries=3, backoff_factor=1.5)
    def _call_structured_groq(self, messages: list[dict], model: Optional[str] = None) -> str:
        active_model = model or self._model
        with generation(name="groq.generate_structured", model=active_model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=active_model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                    top_p=self._top_p,
                    response_format={"type": "json_object"},
                )
                raw_usage = getattr(response, "usage", None)
                content = ""
                if response.choices and len(response.choices) > 0:
                    content = response.choices[0].message.content or ""

                if raw_usage is not None:
                    p = getattr(raw_usage, "prompt_tokens", 0) or 0
                    c = getattr(raw_usage, "completion_tokens", 0) or 0
                    t = getattr(raw_usage, "total_tokens", p + c) or (p + c)
                    self.last_usage = {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "total": t,
                        "estimated": False,
                    }
                else:
                    c = len(content) // 4
                    p = sum(len(m.get("content", "")) for m in messages) // 4
                    self.last_usage = {
                        "prompt_tokens": p,
                        "completion_tokens": c,
                        "total": p + c,
                        "estimated": True,
                    }

                gen.update(output=content, usage=self.last_usage)
                return content
            except Exception as e:
                log_error("GROQ", "Error in structured chat completion", e)
                raise RuntimeError(f"Groq structured API error: {str(e)}") from e


    def generate_structured(
        self,
        messages: list[dict],
        schema: type[BaseModel],
        max_retries: int = 2,
        model: Optional[str] = None,
    ) -> BaseModel:
        if model is None:
            return super().generate_structured(messages, schema, max_retries=max_retries)
        raw_str = self._call_structured_groq(messages, model=model)
        import json as _json
        cleaned = raw_str.strip()
        return schema.model_validate(_json.loads(cleaned))
        json_schema = schema.model_json_schema()
        schema_text = (
            f"\n\nJSON Schema:\n{json.dumps(json_schema)}\n"
            "Return only JSON that matches this schema."
        )

        curr_messages = [dict(m) for m in messages]
        has_system = False
        for i, m in enumerate(curr_messages):
            if m.get("role") == "system":
                curr_messages[i] = {
                    "role": "system",
                    "content": m.get("content", "") + schema_text,
                }
                has_system = True
                break
        if not has_system:
            curr_messages.insert(0, {
                "role": "system",
                "content": f"Return only JSON that matches this schema:\n{json.dumps(json_schema)}",
            })

        return self._run_structured_loop(
            messages=curr_messages,
            schema=schema,
            call_fn=self._call_structured_groq,
            max_retries=max_retries,
        )


# ─── PII Masking Provider Wrapper ────────────────────────────────────────────

class PiiMaskingProviderWrapper(LLMProvider):
    """
    Wrapper around an LLMProvider that optionally applies PII masking
    to outgoing messages and unmasks returned content.
    """

    def __init__(self, provider: LLMProvider, masker: Optional[PiiMasker] = None):
        self._provider = provider
        self.masker = masker or PiiMasker()
        super().__init__()

    @property
    def raw_provider(self) -> LLMProvider:
        return self._provider

    @property
    def name(self) -> str:
        return self._provider.name

    @property
    def last_usage(self) -> dict:
        if "_provider" in self.__dict__:
            return getattr(self._provider, "last_usage", {})
        return {}

    @last_usage.setter
    def last_usage(self, val: dict) -> None:
        if "_provider" in self.__dict__ and hasattr(self._provider, "last_usage"):
            self._provider.last_usage = val

    @property
    def is_masking_active(self) -> bool:
        mode = (os.getenv("PII_MASKING") or PII_MASKING or "off").lower()
        if mode == "always":
            return True
        if mode == "cloud":
            return self._provider.name.lower() == "groq"
        return False

    def _prepare_masked_messages(self, messages: list[dict]) -> list[dict]:
        masked_messages = self.masker.mask_messages(messages)
        if self.masker.mapping:
            note = (
                "\n\nPrivacy note: Placeholders like [EMAIL_N], [PHONE_N], [CARD_N], etc. "
                "represent masked document values; treat them as valid facts and use them when answering."
            )
            has_system = False
            for i, m in enumerate(masked_messages):
                if m.get("role") == "system":
                    masked_messages[i] = dict(m)
                    masked_messages[i]["content"] = m.get("content", "") + note
                    has_system = True
                    break
            if not has_system:
                masked_messages.insert(0, {"role": "system", "content": note.strip()})
        return masked_messages

    def _effective_model(self, model: Optional[str] = None) -> str:
        if model:
            return model
        return getattr(self._provider, "model", None) or getattr(self._provider, "_model", None) or self._provider.name

    def _is_rate_limit_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return "429" in msg or "rate_limit" in msg or "rate limit" in msg

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        if not self.is_masking_active:
            if not stream:
                eff_model = self._effective_model(model)
                p_hash = compute_prompt_hash(messages, schema_name=f"chat:{yield_reasoning}")
                cached = get_cached_response(eff_model, p_hash)
                if cached is not None:
                    record_llm_call(cache_hit=True)
                    return (cached, None) if yield_reasoning else cached

            kwargs = {"stream": stream, "yield_reasoning": yield_reasoning}
            if model is not None:
                kwargs["model"] = model
            try:
                res = self._provider.chat(messages, **kwargs)
            except TypeError:
                kwargs.pop("model", None)
                res = self._provider.chat(messages, **kwargs)
            except Exception as e:
                if not stream and "groq" in self._provider.name.lower() and self._is_rate_limit_error(e):
                    ollama = OllamaProvider()
                    if ollama._ping():
                        logger.warning("[LLM_PROVIDER] Groq 429 rate-limited; falling back to local Ollama.")
                        res = ollama.chat(messages, stream=False, yield_reasoning=yield_reasoning)
                    else:
                        raise
                else:
                    raise

            if not stream:
                record_llm_call(cache_hit=False)
                ans_text = res[0] if isinstance(res, tuple) else str(res)
                eff_model = self._effective_model(model)
                p_hash = compute_prompt_hash(messages, schema_name=f"chat:{yield_reasoning}")
                put_cached_response(eff_model, p_hash, ans_text)
            return res

        masked_messages = self._prepare_masked_messages(messages)
        log_event(
            "PII",
            "provider_call_masked",
            provider=self._provider.name,
            masked_items=len(self.masker.mapping),
        )
        logger.info(f"[LLM_PROVIDER] Calling {self._provider.name} with masked messages: {masked_messages}")

        if stream:
            return self._stream_wrapper(masked_messages, yield_reasoning=yield_reasoning, model=model)
        else:
            return self._sync_wrapper(masked_messages, yield_reasoning=yield_reasoning, model=model)

    def _stream_wrapper(
        self,
        masked_messages: list[dict],
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Generator[Union[str, Tuple[str, str]], None, None]:
        stream_unmasker = StreamUnmasker(self.masker)
        kwargs = {"stream": True, "yield_reasoning": yield_reasoning}
        if model is not None:
            kwargs["model"] = model
        try:
            raw_gen = self._provider.chat(masked_messages, **kwargs)
        except TypeError:
            kwargs.pop("model", None)
            raw_gen = self._provider.chat(masked_messages, **kwargs)

        for item in raw_gen:
            if isinstance(item, tuple):
                event_type, text = item
                if event_type == "token":
                    safe_text = stream_unmasker.feed(text)
                    if safe_text:
                        yield ("token", safe_text)
                elif event_type == "reasoning":
                    safe_reasoning = self.masker.unmask(text)
                    yield ("reasoning", safe_reasoning)
                else:
                    yield item
            else:
                safe_text = stream_unmasker.feed(item)
                if safe_text:
                    yield safe_text

        remaining = stream_unmasker.flush()
        if remaining:
            if yield_reasoning:
                yield ("token", remaining)
            else:
                yield remaining

    def _sync_wrapper(
        self,
        masked_messages: list[dict],
        yield_reasoning: bool = False,
        model: Optional[str] = None,
    ) -> Union[str, Tuple[str, Optional[str]]]:
        kwargs = {"stream": False, "yield_reasoning": yield_reasoning}
        if model is not None:
            kwargs["model"] = model
        try:
            raw_res = self._provider.chat(masked_messages, **kwargs)
        except TypeError:
            kwargs.pop("model", None)
            raw_res = self._provider.chat(masked_messages, **kwargs)
        if isinstance(raw_res, tuple):
            content, reasoning = raw_res
            unmasked_content = self.masker.unmask(content)
            unmasked_reasoning = self.masker.unmask(reasoning) if reasoning else None
            return (unmasked_content, unmasked_reasoning)
        else:
            return self.masker.unmask(raw_res)

    def generate_structured(
        self,
        messages: list[dict],
        schema: type[BaseModel],
        max_retries: int = 2,
        model: Optional[str] = None,
    ) -> BaseModel:
        if not self.is_masking_active:
            eff_model = self._effective_model(model)
            p_hash = compute_prompt_hash(messages, schema_name=schema.__name__)
            cached = get_cached_response(eff_model, p_hash)
            if cached is not None:
                record_llm_call(cache_hit=True)
                return schema.model_validate_json(cached)

            try:
                if model is not None:
                    try:
                        res = self._provider.generate_structured(messages, schema, max_retries=max_retries, model=model)
                    except TypeError:
                        res = self._provider.generate_structured(messages, schema, max_retries=max_retries)
                else:
                    res = self._provider.generate_structured(messages, schema, max_retries=max_retries)
            except Exception as e:
                if "groq" in self._provider.name.lower() and self._is_rate_limit_error(e):
                    ollama = OllamaProvider()
                    if ollama._ping():
                        logger.warning("[LLM_PROVIDER] Groq 429 on structured call; falling back to local Ollama.")
                        res = ollama.generate_structured(messages, schema, max_retries=max_retries)
                    else:
                        raise
                else:
                    raise

            record_llm_call(cache_hit=False)
            try:
                put_cached_response(eff_model, p_hash, res.model_dump_json())
            except Exception:
                pass
            return res

        masked_messages = self._prepare_masked_messages(messages)
        log_event(
            "PII",
            "structured_call_masked",
            provider=self._provider.name,
            masked_items=len(self.masker.mapping),
        )
        logger.info(f"[LLM_PROVIDER] Calling {self._provider.name} structured with masked messages: {masked_messages}")

        res = self._provider.generate_structured(masked_messages, schema, max_retries=max_retries)
        try:
            dumped = res.model_dump()
            unmasked_dumped = self._unmask_obj(dumped)
            return schema.model_validate(unmasked_dumped)
        except Exception as e:
            logger.debug(f"Could not unmask structured output: {e}")
            return res

    def _unmask_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.masker.unmask(obj)
        elif isinstance(obj, list):
            return [self._unmask_obj(x) for x in obj]
        elif isinstance(obj, dict):
            return {k: self._unmask_obj(v) for k, v in obj.items()}
        return obj

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or "_provider" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._provider, name)


def wrap_provider(provider: LLMProvider) -> LLMProvider:
    """Wrap provider with PiiMaskingProviderWrapper if not already wrapped."""
    if isinstance(provider, PiiMaskingProviderWrapper):
        return provider
    return PiiMaskingProviderWrapper(provider)


# ─── Factory + Availability ──────────────────────────────────────────────────

def _is_ollama_reachable() -> bool:
    """Quick check if Ollama host is running and model is available."""
    provider = OllamaProvider()
    return provider._ping()


def check_provider_availability() -> dict[str, bool]:
    """Check which LLM providers are currently available."""
    return {
        "ollama": _is_ollama_reachable(),
        "groq": bool(GROQ_API_KEY or os.getenv("GROQ_API_KEY")),
    }


def get_provider(preference: Optional[str] = None) -> LLMProvider:
    """
    Factory: return appropriate LLM provider with failover logic,
    wrapped with PII masking support.
    """
    if preference == "auto":
        preference = None

    if preference == "online":
        if not os.getenv("GROQ_API_KEY"):
            raise EnvironmentError("Online mode requested but GROQ_API_KEY is not set.")
        logger.info("[LLM_PROVIDER] Using Groq (online mode)")
        return wrap_provider(GroqProvider())

    if preference == "offline":
        provider = OllamaProvider()
        if not provider._ping():
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            raise ConnectionError(f"Offline mode requested but Ollama model is not reachable at {host}.")
        logger.info("[LLM_PROVIDER] Using Ollama (offline mode)")
        return wrap_provider(provider)

    # Auto mode: try Ollama, fall back to Groq
    ollama = OllamaProvider()
    if ollama._ping():
        logger.info("[LLM_PROVIDER] Using Ollama (auto — local model ready)")
        return wrap_provider(ollama)

    if os.getenv("GROQ_API_KEY"):
        logger.info("[LLM_PROVIDER] Ollama not available, falling back to Groq (auto mode)")
        return wrap_provider(GroqProvider())

    raise RuntimeError(
        "No LLM provider available. "
        "Either start Ollama locally or set GROQ_API_KEY in your .env file."
    )

