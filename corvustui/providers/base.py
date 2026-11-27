"""Provider abstraction: one interface for local and cloud LLMs."""
from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import ProviderCfg
from ..errors import ProviderError


@dataclass(slots=True)
class Message:
    """A single chat message in the normalised conversation format."""

    role: str  # system | user | assistant
    content: str
    name: str | None = None

    def to_dict(self) -> dict[str, str]:
        out = {"role": self.role, "content": self.content}
        if self.name:
            out["name"] = self.name
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=str(data.get("role", "user")),
            content=str(data.get("content", "")),
            name=data.get("name"),
        )


@dataclass(slots=True)
class ProviderInfo:
    name: str
    kind: str
    model: str
    base_url: str
    ok: bool
    detail: str = ""
    models: list[str] = field(default_factory=list)
    latency_ms: float | None = None

    def line(self) -> str:
        mark = "OK" if self.ok else "FAIL"
        latency = f" ({self.latency_ms:.0f} ms)" if self.latency_ms is not None else ""
        return f"{self.name:<11} {mark:<4} {self.model:<34}{latency} {self.detail}".rstrip()


async def sse_events(resp: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """Yield decoded JSON objects from a Server-Sent-Events response."""
    async for raw in resp.aiter_lines():
        line = raw.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            if data == "[DONE]":
                return
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def _error_text(body: bytes) -> str:
    text = body.decode(errors="replace").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:500]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)[:500]
        if isinstance(err, str):
            return err[:500]
        if "message" in parsed:
            return str(parsed["message"])[:500]
    return text[:500]


async def raise_for_status(resp: httpx.Response, provider: str = "") -> None:
    """Raise a :class:`ProviderError` with a useful message for HTTP errors."""
    if resp.status_code < 400:
        return
    body = await resp.aread()
    detail = _error_text(body)
    retryable = resp.status_code in (408, 409, 425, 429) or resp.status_code >= 500
    hint = ""
    if resp.status_code == 401:
        hint = " (check the API key environment variable)"
    elif resp.status_code == 404:
        hint = " (check the model name and base URL)"
    elif resp.status_code == 429:
        hint = " (rate limited - retry later or switch provider)"
    raise ProviderError(
        f"HTTP {resp.status_code}: {detail}{hint}",
        provider=provider,
        status=resp.status_code,
        retryable=retryable,
    )


def _timeout(cfg: ProviderCfg, connect: float = 10.0) -> httpx.Timeout:
    return httpx.Timeout(cfg.timeout, connect=min(connect, cfg.timeout))


class Provider(ABC):
    """Base class for every LLM backend."""

    kind = "base"

    def __init__(self, name: str, cfg: ProviderCfg) -> None:
        self.name = name
        self.cfg = cfg

    # -- helpers -------------------------------------------------------
    @property
    def api_key(self) -> str:
        return self.cfg.api_key

    def require_key(self) -> None:
        if self.cfg.api_key_env and not self.api_key and not self.cfg.base_url_is_local:
            raise ProviderError(
                f"missing API key: set the {self.cfg.api_key_env} environment variable",
                provider=self.name,
            )

    def client(self, timeout: float | None = None) -> httpx.AsyncClient:
        if timeout is not None:
            t = httpx.Timeout(timeout, connect=min(10.0, timeout))
        else:
            t = _timeout(self.cfg)
        return httpx.AsyncClient(timeout=t)

    # -- contract ------------------------------------------------------
    @abstractmethod
    def stream(
        self, messages: list[Message], model: str | None = None
    ) -> AsyncIterator[str]:
        """Yield text chunks as they arrive."""

    async def complete(self, messages: list[Message], model: str | None = None) -> str:
        chunks = [chunk async for chunk in self.stream(messages, model)]
        return "".join(chunks)

    async def list_models(self) -> list[str]:
        """Discover models served by this provider (empty when unsupported)."""
        return list(self.cfg.models)

    async def health(self) -> ProviderInfo:
        """Cheap reachability check used by the UI and ``corvus doctor``."""
        started = time.perf_counter()
        model = self.cfg.default_model
        try:
            models = await self.list_models()
            latency = (time.perf_counter() - started) * 1000
            detail = f"{len(models)} model(s)" if models else "reachable"
            if models and model not in models:
                detail += f"; '{model}' not listed"
            return ProviderInfo(self.name, self.kind, model, self.cfg.base_url or "",
                                True, detail, models, latency)
        except ProviderError as exc:
            latency = (time.perf_counter() - started) * 1000
            return ProviderInfo(self.name, self.kind, model, self.cfg.base_url or "",
                                False, str(exc), [], latency)
        except Exception as exc:  # noqa: BLE001 - health must never raise
            latency = (time.perf_counter() - started) * 1000
            return ProviderInfo(self.name, self.kind, model, self.cfg.base_url or "",
                                False, f"{type(exc).__name__}: {exc}", [], latency)


async def gather_health(providers: list[Provider]) -> list[ProviderInfo]:
    """Run health checks concurrently."""
    if not providers:
        return []
    return list(await asyncio.gather(*(p.health() for p in providers)))
