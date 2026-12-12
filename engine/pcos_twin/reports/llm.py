"""LLM provider adapters (Ollama, OpenAI-compatible, Anthropic).

Configuration comes from environment variables only; keys are never written to disk:
  PCOS_TWIN_LLM_PROVIDER  ollama (default) | openai | anthropic | none
  PCOS_TWIN_LLM_MODEL     model name (default llama3.2:3b for Ollama)
  OLLAMA_HOST             default http://localhost:11434
  OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1)
  ANTHROPIC_API_KEY
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import httpx

DEFAULT_MODELS = {"ollama": "llama3.2:3b", "openai": "gpt-4o-mini", "anthropic": "claude-3-5-haiku-latest"}


class LLMUnavailable(RuntimeError):
    pass


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, max_tokens: int = 900) -> str: ...


@dataclass
class OllamaProvider:
    model: str
    host: str = "http://localhost:11434"
    timeout: float = 180.0
    name: str = "ollama"

    def complete(self, system: str, user: str, max_tokens: int = 900) -> str:
        try:
            r = httpx.post(f"{self.host}/api/chat", timeout=self.timeout, json={
                "model": self.model, "stream": False,
                "options": {"temperature": 0.1, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Ollama not reachable at {self.host}: {exc}") from exc
        if r.status_code != 200:
            raise LLMUnavailable(f"Ollama error {r.status_code}: {r.text[:200]}")
        return r.json()["message"]["content"]


@dataclass
class OpenAIProvider:
    model: str
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    timeout: float = 120.0
    name: str = "openai"

    def complete(self, system: str, user: str, max_tokens: int = 900) -> str:
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", timeout=self.timeout,
                           headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"model": self.model, "temperature": 0.1, "max_tokens": max_tokens,
                                 "messages": [{"role": "system", "content": system},
                                              {"role": "user", "content": user}]})
        except httpx.HTTPError as exc:
            raise LLMUnavailable(str(exc)) from exc
        if r.status_code != 200:
            raise LLMUnavailable(f"OpenAI-compatible error {r.status_code}: {r.text[:200]}")
        return r.json()["choices"][0]["message"]["content"]


@dataclass
class AnthropicProvider:
    model: str
    api_key: str
    timeout: float = 120.0
    name: str = "anthropic"

    def complete(self, system: str, user: str, max_tokens: int = 900) -> str:
        try:
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=self.timeout,
                           headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                           json={"model": self.model, "max_tokens": max_tokens, "temperature": 0.1,
                                 "system": system, "messages": [{"role": "user", "content": user}]})
        except httpx.HTTPError as exc:
            raise LLMUnavailable(str(exc)) from exc
        if r.status_code != 200:
            raise LLMUnavailable(f"Anthropic error {r.status_code}: {r.text[:200]}")
        return "".join(block.get("text", "") for block in r.json().get("content", []))


def get_provider(name: str | None = None, model: str | None = None) -> Provider | None:
    name = (name or os.environ.get("PCOS_TWIN_LLM_PROVIDER", "ollama")).lower()
    model = model or os.environ.get("PCOS_TWIN_LLM_MODEL") or DEFAULT_MODELS.get(name, "")
    if name == "none":
        return None
    if name == "ollama":
        return OllamaProvider(model=model, host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    if name == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMUnavailable("OPENAI_API_KEY is not set")
        return OpenAIProvider(model=model, api_key=key,
                              base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    if name == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not set")
        return AnthropicProvider(model=model, api_key=key)
    raise LLMUnavailable(f"unknown provider {name!r}")
