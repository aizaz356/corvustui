"""Anthropic Messages API provider (streaming)."""
from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from ..errors import ProviderError
from .base import (
    Message,
    Provider,
    ProviderInfo,
    raise_for_status,
    sse_events,
)

API_VERSION = "2023-06-01"


def _merge_roles(messages: list[Message]) -> list[dict]:
    """Anthropic requires alternating user/assistant turns."""
    out: list[dict] = []
    for msg in messages:
        if msg.role not in ("user", "assistant"):
            continue
        if out and out[-1]["role"] == msg.role:
            out[-1]["content"] += "\n\n" + msg.content
        else:
            out.append({"role": msg.role, "content": msg.content})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(conversation continues)"})
    return out


class AnthropicProvider(Provider):
    kind = "anthropic"

    def api_base(self) -> str:
        return (self.cfg.base_url or "https://api.anthropic.com").rstrip("/")

    def headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }

    def payload(self, messages: list[Message], model: str) -> dict:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body: dict = {
            "model": model,
            "max_tokens": self.cfg.max_tokens,
            "messages": _merge_roles(messages),
            "stream": True,
        }
        if system:
            body["system"] = system
        if self.cfg.temperature is not None:
            body["temperature"] = min(max(self.cfg.temperature, 0.0), 1.0)
        body.update(self.cfg.extra.get("body", {}))
        return body

    async def stream(
        self, messages: list[Message], model: str | None = None
    ) -> AsyncIterator[str]:
        self.require_key()
        model = model or self.cfg.default_model
        url = self.api_base() + "/v1/messages"
        try:
            async with self.client() as client:
                async with client.stream(
                    "POST", url, headers=self.headers(), json=self.payload(messages, model)
                ) as resp:
                    await raise_for_status(resp, self.name)
                    async for event in sse_events(resp):
                        etype = event.get("type")
                        if etype == "content_block_delta":
                            delta = event.get("delta") or {}
                            if delta.get("type") == "text_delta" and delta.get("text"):
                                yield delta["text"]
                        elif etype == "error":
                            err = event.get("error") or {}
                            raise ProviderError(
                                str(err.get("message") or err), provider=self.name
                            )
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach Anthropic: {exc}", provider=self.name, retryable=True
            ) from exc

    async def list_models(self) -> list[str]:
        if not self.api_key:
            return list(self.cfg.models)
        url = self.api_base() + "/v1/models?limit=100"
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
                f"cannot reach Anthropic: {exc}", provider=self.name, retryable=True
            ) from exc
        models = [str(i["id"]) for i in (data.get("data") or []) if i.get("id")]
        return sorted(set(models)) or list(self.cfg.models)

    async def health(self) -> ProviderInfo:
        if not self.api_key:
            return ProviderInfo(
                self.name, self.kind, self.cfg.default_model, self.api_base(), False,
                f"missing {self.cfg.api_key_env}", [],
            )
        return await super().health()
