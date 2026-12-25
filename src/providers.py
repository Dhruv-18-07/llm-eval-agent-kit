"""LLM provider abstractions: deterministic offline provider and OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """Raised when an external LLM provider call fails."""


@dataclass
class ProviderResponse:
    """Normalized response returned by any LLM provider."""

    text: str
    provider: str
    model: str
    latency_ms: float
    usage: dict[str, int] = field(default_factory=dict)


class BaseLLMProvider:
    """Minimal interface shared by offline and HTTP-backed LLM providers."""

    name: str = "base"
    model: str = "unknown"

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ProviderResponse:
        raise NotImplementedError

    def synthesize_grounded_answer(
        self,
        query: str,
        retrieved_docs: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        seed: int | None = None,
    ) -> ProviderResponse:
        """Synthesize a final grounded answer from retrieved passages and tool results."""
        context_lines = [
            f"[{doc['doc_id']}] {doc['title']}: {doc['content']}"
            for doc in retrieved_docs
        ]
        tool_lines = [
            f"Tool `{item['tool']}` ({item['status']}): {item['output']}"
            for item in tool_outputs
        ]
        prompt = (
            f"User query: {query}\n\n"
            f"Retrieved context:\n"
            f"{chr(10).join(context_lines) if context_lines else '(none)'}\n\n"
            f"Tool outputs:\n"
            f"{chr(10).join(tool_lines) if tool_lines else '(none)'}\n\n"
            "Provide a concise, grounded answer. Cite retrieved document IDs in brackets "
            "like [doc_id]. If neither context nor tool outputs contain the answer, abstain."
        )
        return self.complete(
            prompt=prompt,
            system_prompt="You are a concise, grounded AI assistant that never invents facts.",
            temperature=0.0,
            seed=seed,
        )


def _tokenize_simple(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class OfflineProvider(BaseLLMProvider):
    """Deterministic, zero-key provider for local runs, CI, and reproducible benchmarks."""

    def __init__(self, model: str = "offline-deterministic-v1") -> None:
        self.name = "offline"
        self.model = model

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ProviderResponse:
        start = time.perf_counter()
        cleaned = " ".join(prompt.split())
        preview = cleaned[:200] + ("..." if len(cleaned) > 200 else "")
        latency_ms = (time.perf_counter() - start) * 1000.0
        prompt_tokens = len(prompt.split()) + len(system_prompt.split())
        completion_tokens = len(preview.split())
        return ProviderResponse(
            text=preview,
            provider=self.name,
            model=self.model,
            latency_ms=round(latency_ms, 3),
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )

    def synthesize_grounded_answer(
        self,
        query: str,
        retrieved_docs: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        seed: int | None = None,
    ) -> ProviderResponse:
        start = time.perf_counter()
        answer_parts: list[str] = []

        if tool_outputs:
            for item in tool_outputs:
                if item["status"] == "ok":
                    output = item["output"]
                    if item["tool"] == "calculator":
                        answer_parts.append(
                            f"Calculated result: {output['formatted']} "
                            f"(expression: {output['expression']})."
                        )
                    elif item["tool"] == "kv_lookup":
                        entry = output["entry"]
                        answer_parts.append(
                            f"{output['key']} = {entry['value']} "
                            f"({entry['description']}; owner: {entry['owner']})."
                        )
                    else:
                        answer_parts.append(f"{item['tool']} result: {output}")
                else:
                    answer_parts.append(
                        f"Tool `{item['tool']}` failed: {item['error']}."
                    )

        if not answer_parts and retrieved_docs:
            query_terms = _tokenize_simple(query)
            top_doc = retrieved_docs[0]
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", top_doc["content"].strip())
                if s.strip()
            ]
            scored_sentences = sorted(
                sentences,
                key=lambda s: len(query_terms & _tokenize_simple(s)),
                reverse=True,
            )
            selected = scored_sentences[:3] if scored_sentences else [top_doc["content"]]
            # Preserve original document sentence order for readability.
            ordered = [s for s in sentences if s in selected]
            text = " ".join(ordered)
            answer_parts.append(f"{text} [{top_doc['doc_id']}]")

        if not answer_parts:
            final_text = (
                "Insufficient context in the knowledge base or tools to answer reliably."
            )
        else:
            final_text = " ".join(answer_parts)

        latency_ms = (time.perf_counter() - start) * 1000.0
        prompt_tokens = len(query.split()) + sum(
            len(d.get("content", "").split()) for d in retrieved_docs
        )
        completion_tokens = len(final_text.split())
        return ProviderResponse(
            text=final_text,
            provider=self.name,
            model=self.model,
            latency_ms=round(latency_ms, 3),
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Standard-library HTTP client for OpenAI-compatible chat completion APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.name = "openai_compatible"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> ProviderResponse:
        if not self.api_key:
            raise ProviderError(
                "OPENAI_API_KEY is required when using OpenAICompatibleProvider."
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if seed is not None:
            payload["seed"] = seed

        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"HTTP {exc.code} from {self.base_url}: {detail[:300]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Network error contacting {self.base_url}: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        parsed = json.loads(raw_body)
        try:
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected response schema: {parsed}") from exc

        usage_raw = parsed.get("usage", {})
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return ProviderResponse(
            text=str(content).strip(),
            provider=self.name,
            model=str(parsed.get("model", self.model)),
            latency_ms=round(latency_ms, 3),
            usage=usage,
        )


def build_provider(
    provider_name: str = "offline",
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> BaseLLMProvider:
    """Instantiate a configured provider by short name."""
    normalized = provider_name.strip().lower()
    if normalized == "offline":
        return OfflineProvider(model=model or "offline-deterministic-v1")
    if normalized in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
    raise ValueError(
        f"Unsupported provider '{provider_name}'. Expected 'offline' or 'openai'."
    )
