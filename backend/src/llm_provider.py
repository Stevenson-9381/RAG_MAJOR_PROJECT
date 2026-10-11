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
from typing import Generator, Optional, Union, Tuple

import httpx
import groq
from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from src.config import (
    GROQ_API_KEY, GROQ_MODEL, MODEL_NAME,
    LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_TOP_P,
)
from src.utils.retry import retry_with_backoff
from src.logger import get_logger, log_event, log_error
from src.observability import generation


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
    ) -> BaseModel:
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
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        url = f"{self._host}/api/chat"
        payload = {
            "model": self._model,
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
    ) -> BaseModel:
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

    def chat(
        self,
        messages: list[dict],
        stream: bool = True,
        yield_reasoning: bool = False,
    ) -> Union[str, Tuple[str, Optional[str]], Generator[Union[str, Tuple[str, str]], None, None]]:
        if stream:
            return self._stream_chat(messages, yield_reasoning=yield_reasoning)
        else:
            return self._sync_chat(messages, yield_reasoning=yield_reasoning)

    def _stream_chat(
        self,
        messages: list[dict],
        yield_reasoning: bool = False,
    ) -> Generator[Union[str, Tuple[str, str]], None, None]:
        t_start = time.time()
        ttft = None
        full_answer_text = ""
        raw_usage = None

        with generation(name="groq.chat", model=self._model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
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
    ) -> Union[str, Tuple[str, Optional[str]]]:
        with generation(name="groq.chat", model=self._model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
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
    def _call_structured_groq(self, messages: list[dict]) -> str:
        with generation(name="groq.generate_structured", model=self._model, input=messages) as gen:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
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
    ) -> BaseModel:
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
    Factory: return appropriate LLM provider with failover logic.
    """
    if preference == "auto":
        preference = None

    if preference == "online":
        if not os.getenv("GROQ_API_KEY"):
            raise EnvironmentError("Online mode requested but GROQ_API_KEY is not set.")
        logger.info("[LLM_PROVIDER] Using Groq (online mode)")
        return GroqProvider()

    if preference == "offline":
        provider = OllamaProvider()
        if not provider._ping():
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            raise ConnectionError(f"Offline mode requested but Ollama model is not reachable at {host}.")
        logger.info("[LLM_PROVIDER] Using Ollama (offline mode)")
        return provider

    # Auto mode: try Ollama, fall back to Groq
    ollama = OllamaProvider()
    if ollama._ping():
        logger.info("[LLM_PROVIDER] Using Ollama (auto — local model ready)")
        return ollama

    if os.getenv("GROQ_API_KEY"):
        logger.info("[LLM_PROVIDER] Ollama not available, falling back to Groq (auto mode)")
        return GroqProvider()

    raise RuntimeError(
        "No LLM provider available. "
        "Either start Ollama locally or set GROQ_API_KEY in your .env file."
    )
