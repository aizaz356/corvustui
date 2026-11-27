"""OpenAI-compatible chat completions: OpenAI, Groq, vLLM and others."""
from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from ..errors import ProviderError
from .base import Message, Provider, ProviderInfo, raise_for_status, sse_events


class OpenAICompatProvider(Provider):
    kind = "openai_compat"

    # -- URL helpers ---------------------------------------------------
    def api_base(self) -> str:
        return (self.cfg.base_url or "").rstrip("/")

    def endpoint(self, path: str) -> str:
        return self.api_base() + path

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        # Provider-specific headers (e.g. OpenRouter attribution).
        for key, value in (self.cfg.extra.get("headers") or {}).items():
            headers[str(key)] = str(value)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def payload(self, messages: list[Message], model: str) -> dict:
        body: dict = {
            "model": model,
            "messages": [m.to_dict() for m in messages],
            "stream": True,
        }
        if self.cfg.max_tokens:
            body["max_tokens"] = self.cfg.max_tokens
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        body.update(self.cfg.extra.get("body", {}))
        return body

    # -- streaming -----------------------------------------------------
    async def stream(
        self, messages: list[Message], model: str | None = None
    ) -> AsyncIterator[str]:
        self.require_key()
        model = model or self.cfg.default_model
        url = self.endpoint("/chat/completions")
        try:
            async with self.client() as client:
                async with client.stream(
                    "POST", url, headers=self.headers(), json=self.payload(messages, model)
                ) as resp:
                    await raise_for_status(resp, self.name)
                    async for event in sse_events(resp):
                        for choice in event.get("choices") or []:
                            delta = choice.get("delta") or {}
                            text = delta.get("content")
                            if text:
                                yield text
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach {url}: {exc}", provider=self.name, retryable=True
            ) from exc

    # -- discovery -----------------------------------------------------
    async def list_models(self) -> list[str]:
        url = self.endpoint("/models")
        try:
            async with self.client(timeout=min(15.0, self.cfg.timeout)) as client:
                resp = await client.get(url, headers=self.headers())
                if resp.status_code == 404:
                    return list(self.cfg.models)
                await raise_for_status(resp, self.name)
                data = resp.json()
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach {url}: {exc}", provider=self.name, retryable=True
            ) from exc
        items = data.get("data") if isinstance(data, dict) else None
        models = []
        for item in items or []:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
            elif isinstance(item, str):
                models.append(item)
        return sorted(set(models)) or list(self.cfg.models)

    async def health(self) -> ProviderInfo:
        info = await super().health()
        if not info.ok:
            return info
        if info.models and self.cfg.default_model not in info.models:
            info.detail += f"; '{self.cfg.default_model}' not listed"
        return info
