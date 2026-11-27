"""Ollama provider: OpenAI-compatible chat plus native discovery/health."""
from __future__ import annotations

import time
from collections.abc import AsyncIterator

import httpx

from ..errors import ProviderError
from .base import Message, ProviderInfo, raise_for_status
from .openai_compat import OpenAICompatProvider


class OllamaProvider(OpenAICompatProvider):
    kind = "ollama"

    def native_base(self) -> str:
        base = (self.cfg.base_url or "http://localhost:11434").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base

    def api_base(self) -> str:
        return self.native_base() + "/v1"

    async def stream(
        self, messages: list[Message], model: str | None = None
    ) -> AsyncIterator[str]:
        model = model or self.cfg.default_model
        try:
            async for chunk in super().stream(messages, model):
                yield chunk
        except ProviderError as exc:
            if exc.status == 404:
                raise ProviderError(
                    f"model '{model}' is not available in Ollama. "
                    f"Run: ollama pull {model}",
                    provider=self.name,
                    status=404,
                ) from exc
            raise

    async def list_models(self) -> list[str]:
        url = self.native_base() + "/api/tags"
        try:
            async with self.client(timeout=min(15.0, self.cfg.timeout)) as client:
                resp = await client.get(url)
                await raise_for_status(resp, self.name)
                data = resp.json()
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach Ollama at {url} - is it running? ({exc})",
                provider=self.name,
                retryable=True,
            ) from exc
        models = []
        for item in (data.get("models") or []) if isinstance(data, dict) else []:
            name = item.get("name") or item.get("model")
            if name:
                models.append(str(name))
        return sorted(set(models))

    async def health(self) -> ProviderInfo:
        started = time.perf_counter()
        model = self.cfg.default_model
        try:
            models = await self.list_models()
        except ProviderError as exc:
            return ProviderInfo(
                self.name, self.kind, model, self.cfg.base_url or "", False,
                str(exc), [], (time.perf_counter() - started) * 1000,
            )
        latency = (time.perf_counter() - started) * 1000
        detail = f"{len(models)} model(s) available"
        if model not in models:
            detail = f"running, but '{model}' is not pulled (ollama pull {model})"
        return ProviderInfo(self.name, self.kind, model, self.cfg.base_url or "",
                            True, detail, models, latency)
