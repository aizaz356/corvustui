"""Google Gemini (Generative Language API) provider with SSE streaming."""
from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from ..errors import ProviderError
from .base import Message, Provider, ProviderInfo, raise_for_status, sse_events


def _contents(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for msg in messages:
        if msg.role == "system":
            continue
        role = "model" if msg.role == "assistant" else "user"
        if out and out[-1]["role"] == role:
            out[-1]["parts"][0]["text"] += "\n\n" + msg.content
        else:
            out.append({"role": role, "parts": [{"text": msg.content}]})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "parts": [{"text": "(conversation continues)"}]})
    return out


class GeminiProvider(Provider):
    kind = "gemini"

    def api_base(self) -> str:
        return (self.cfg.base_url or "https://generativelanguage.googleapis.com").rstrip("/")

    def headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "content-type": "application/json"}

    def payload(self, messages: list[Message]) -> dict:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body: dict = {"contents": _contents(messages)}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        body["generationConfig"] = {
            "temperature": self.cfg.temperature,
            "maxOutputTokens": self.cfg.max_tokens,
        }
        body.update(self.cfg.extra.get("body", {}))
        return body

    async def stream(
        self, messages: list[Message], model: str | None = None
    ) -> AsyncIterator[str]:
        self.require_key()
        model = model or self.cfg.default_model
        url = (
            f"{self.api_base()}/v1beta/models/{model}:streamGenerateContent?alt=sse"
        )
        try:
            async with self.client() as client:
                async with client.stream(
                    "POST", url, headers=self.headers(), json=self.payload(messages)
                ) as resp:
                    await raise_for_status(resp, self.name)
                    async for event in sse_events(resp):
                        for candidate in event.get("candidates") or []:
                            for part in (candidate.get("content") or {}).get("parts", []):
                                if part.get("text"):
                                    yield part["text"]
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach Gemini: {exc}", provider=self.name, retryable=True
            ) from exc

    async def list_models(self) -> list[str]:
        if not self.api_key:
            return list(self.cfg.models)
        url = self.api_base() + "/v1beta/models?pageSize=200"
        try:
            async with self.client(timeout=min(15.0, self.cfg.timeout)) as client:
                resp = await client.get(url, headers=self.headers())
                await raise_for_status(resp, self.name)
                data = resp.json()
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cannot reach Gemini: {exc}", provider=self.name, retryable=True
            ) from exc
        models = []
        for item in data.get("models") or []:
            name = str(item.get("name", "")).removeprefix("models/")
            if name and "generateContent" in (item.get("supportedGenerationMethods") or []):
                models.append(name)
        return sorted(set(models)) or list(self.cfg.models)

    async def health(self) -> ProviderInfo:
        if not self.api_key:
            return ProviderInfo(
                self.name, self.kind, self.cfg.default_model, self.api_base(), False,
                f"missing {self.cfg.api_key_env}", [],
            )
        return await super().health()
