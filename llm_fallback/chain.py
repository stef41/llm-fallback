"""Core fallback chain with circuit breaker and routing."""

import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Callable, Dict, Any


class AllProvidersFailed(Exception):
    """All providers in the chain failed."""
    def __init__(self, errors):
        self.errors = errors
        msgs = ["{}: {}".format(p, e) for p, e in errors]
        super().__init__("All providers failed: " + "; ".join(msgs))


@dataclass
class Provider:
    """LLM provider configuration."""
    name: str
    model: str
    api_key: str = ""
    base_url: Optional[str] = None
    timeout: int = 30
    weight: float = 1.0


@dataclass
class FallbackResponse:
    """Response from the fallback chain."""
    content: str
    provider: str
    model: str
    latency_ms: float
    attempts: int
    usage: Optional[Dict[str, int]] = None
    raw: Any = None


class CircuitBreaker:
    """Per-provider circuit breaker."""

    def __init__(self, failure_threshold=3, recovery_timeout=60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._failures = {}  # provider -> consecutive failure count
        self._open_since = {}  # provider -> timestamp when opened
        self._lock = threading.Lock()

    def is_available(self, provider_name):
        with self._lock:
            if provider_name not in self._open_since:
                return True
            elapsed = time.time() - self._open_since[provider_name]
            if elapsed >= self.recovery_timeout:
                # Half-open: allow one try
                return True
            return False

    def record_success(self, provider_name):
        with self._lock:
            self._failures[provider_name] = 0
            self._open_since.pop(provider_name, None)

    def record_failure(self, provider_name):
        with self._lock:
            self._failures[provider_name] = self._failures.get(provider_name, 0) + 1
            if self._failures[provider_name] >= self.failure_threshold:
                self._open_since[provider_name] = time.time()


class LatencyTracker:
    """Track per-provider latency for routing."""

    def __init__(self, window=20):
        self._latencies = {}  # provider -> list of recent latencies
        self._window = window
        self._lock = threading.Lock()

    def record(self, provider_name, latency_ms):
        with self._lock:
            if provider_name not in self._latencies:
                self._latencies[provider_name] = []
            self._latencies[provider_name].append(latency_ms)
            if len(self._latencies[provider_name]) > self._window:
                self._latencies[provider_name] = self._latencies[provider_name][-self._window:]

    def avg(self, provider_name):
        with self._lock:
            data = self._latencies.get(provider_name, [])
            return sum(data) / len(data) if data else float("inf")

    def rank(self):
        """Return provider names sorted by average latency."""
        with self._lock:
            avgs = {}
            for name, data in self._latencies.items():
                avgs[name] = sum(data) / len(data) if data else float("inf")
            return sorted(avgs.keys(), key=lambda n: avgs[n])


def _call_openai(provider, messages, **kwargs):
    """Call OpenAI-compatible API."""
    try:
        import openai
    except ImportError:
        raise ImportError("openai package required for OpenAI provider: pip install openai")

    client_kwargs = {}
    if provider.api_key:
        client_kwargs["api_key"] = provider.api_key
    if provider.base_url:
        client_kwargs["base_url"] = provider.base_url
    client_kwargs["timeout"] = provider.timeout

    client = openai.OpenAI(**client_kwargs)

    call_kwargs = {"model": provider.model, "messages": messages}
    for k in ("temperature", "max_tokens", "top_p", "stop"):
        if k in kwargs:
            call_kwargs[k] = kwargs[k]

    response = client.chat.completions.create(**call_kwargs)
    content = response.choices[0].message.content if response.choices else ""
    usage = None
    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return content, usage, response


def _call_anthropic(provider, messages, **kwargs):
    """Call Anthropic API."""
    try:
        import anthropic
    except ImportError:
        raise ImportError("anthropic package required: pip install anthropic")

    client = anthropic.Anthropic(api_key=provider.api_key)

    # Separate system message
    system = ""
    chat_messages = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            chat_messages.append(m)

    call_kwargs = {
        "model": provider.model,
        "messages": chat_messages,
        "max_tokens": kwargs.get("max_tokens", 1024),
    }
    if system:
        call_kwargs["system"] = system
    if "temperature" in kwargs:
        call_kwargs["temperature"] = kwargs["temperature"]

    response = client.messages.create(**call_kwargs)
    content = response.content[0].text if response.content else ""
    usage = {
        "prompt_tokens": response.usage.input_tokens,
        "completion_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
    }
    return content, usage, response


def _call_google(provider, messages, **kwargs):
    """Call Google Gemini API."""
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError("google-generativeai package required: pip install google-generativeai")

    genai.configure(api_key=provider.api_key)
    model = genai.GenerativeModel(provider.model)

    # Convert messages to Gemini format
    parts = []
    for m in messages:
        if m["role"] in ("user", "system"):
            parts.append(m["content"])

    response = model.generate_content("\n".join(parts))
    content = response.text
    return content, None, response


PROVIDER_CALLERS = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "google": _call_google,
}


class FallbackChain:
    """LLM provider chain with automatic failover."""

    def __init__(self, providers, strategy="ordered", circuit_breaker=True,
                 failure_threshold=3, recovery_timeout=60, timeout=30,
                 on_failover=None, on_success=None):
        self.providers = providers
        self.strategy = strategy
        self.timeout = timeout
        self.on_failover = on_failover
        self.on_success = on_success

        self._cb = CircuitBreaker(failure_threshold, recovery_timeout) if circuit_breaker else None
        self._latency = LatencyTracker() if strategy == "latency" else None

    def _get_provider_order(self):
        """Get providers in execution order based on strategy."""
        if self.strategy == "latency" and self._latency:
            ranked = self._latency.rank()
            ranked_set = set(ranked)
            # Put ranked first, then unranked
            ordered = [p for p in self.providers if p.name in ranked_set]
            ordered.sort(key=lambda p: self._latency.avg(p.name))
            unranked = [p for p in self.providers if p.name not in ranked_set]
            return ordered + unranked
        return list(self.providers)

    def chat(self, prompt=None, messages=None, **kwargs):
        """Send a chat request with automatic failover.

        Args:
            prompt: Simple string prompt (converted to user message)
            messages: List of message dicts
            **kwargs: temperature, max_tokens, etc.

        Returns:
            FallbackResponse
        """
        if prompt and not messages:
            messages = [{"role": "user", "content": prompt}]

        if not messages:
            raise ValueError("Either prompt or messages is required")

        errors = []
        attempt = 0
        providers = self._get_provider_order()

        for i, provider in enumerate(providers):
            # Circuit breaker check
            if self._cb and not self._cb.is_available(provider.name):
                continue

            attempt += 1
            start = time.time()

            try:
                caller = PROVIDER_CALLERS.get(provider.name)
                if not caller:
                    # Try openai-compatible as fallback
                    caller = _call_openai

                content, usage, raw = caller(provider, messages, **kwargs)
                latency = (time.time() - start) * 1000

                if self._cb:
                    self._cb.record_success(provider.name)
                if self._latency:
                    self._latency.record(provider.name, latency)

                response = FallbackResponse(
                    content=content,
                    provider=provider.name,
                    model=provider.model,
                    latency_ms=round(latency, 1),
                    attempts=attempt,
                    usage=usage,
                    raw=raw,
                )

                if self.on_success:
                    try:
                        self.on_success(response)
                    except Exception:
                        pass

                return response

            except Exception as e:
                latency = (time.time() - start) * 1000
                errors.append((provider.name, str(e)))

                if self._cb:
                    self._cb.record_failure(provider.name)

                # Failover callback
                if self.on_failover and i < len(providers) - 1:
                    next_provider = providers[i + 1] if i + 1 < len(providers) else None
                    try:
                        self.on_failover(
                            provider.name,
                            next_provider.name if next_provider else "none",
                            str(e)
                        )
                    except Exception:
                        pass

        raise AllProvidersFailed(errors)
