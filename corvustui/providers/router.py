"""Unified provider router with health checks, discovery and fallback."""
from __future__ import annotations

from collections.abc import AsyncIterator

from ..config import Config
from ..errors import ConfigError, ProviderError
from .anthropic_provider import AnthropicProvider
from .base import Message, Provider, ProviderInfo, gather_health
from .gemini_provider import GeminiProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

PROVIDER_CLASSES: dict[str, type[Provider]] = {
    "openai_compat": OpenAICompatProvider,
    "ollama": OllamaProvider,
    "anthropic": AnthropicProvider,
    "gemini": GeminiProvider,
}


class Router:
    """Unified access to local and cloud providers.

    ``stream`` walks the configured fallback chain when a provider fails
    *before* producing any tokens.  Once tokens have been emitted a failure is
    surfaced instead of silently restarting, which would duplicate output.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.providers: dict[str, Provider] = {}
        for name, provider_cfg in cfg.providers.items():
            if not provider_cfg.enabled:
                continue
            cls = PROVIDER_CLASSES.get(provider_cfg.kind)
            if cls is None:
                raise ConfigError(
                    f"provider '{name}' has unknown kind '{provider_cfg.kind}' "
                    f"(expected one of {', '.join(PROVIDER_CLASSES)})"
                )
            self.providers[name] = cls(name, provider_cfg)
        if not self.providers:
            raise ConfigError("no enabled providers available")
        self.name = cfg.default_provider if cfg.default_provider in self.providers \
            else next(iter(self.providers))
        self.model = self.providers[self.name].cfg.default_model
        self.last_provider = self.name
        self.last_model = self.model

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    @property
    def provider(self) -> Provider:
        return self.providers[self.name]

    @property
    def provider_cfg(self):
        return self.cfg.providers[self.name]

    def provider_names(self) -> list[str]:
        return list(self.providers)

    def has(self, name: str) -> bool:
        return name in self.providers

    def use(self, name: str, model: str | None = None) -> tuple[str, str]:
        if name not in self.providers:
            raise ConfigError(
                f"unknown provider '{name}' (available: {', '.join(self.providers)})"
            )
        self.name = name
        self.model = model or self.cfg.providers[name].default_model
        self.last_provider, self.last_model = self.name, self.model
        return self.name, self.model

    def set_model(self, model: str) -> tuple[str, str]:
        self.model = model
        return self.name, self.model

    def _chain(self, primary: str | None) -> list[str]:
        start = primary or self.name
        if start not in self.providers:
            raise ConfigError(f"unknown provider '{start}'")
        chain = [start]
        for fallback in self.cfg.providers[start].fallbacks:
            if fallback in self.providers and fallback not in chain:
                chain.append(fallback)
        return chain

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    async def stream(
        self,
        messages: list[Message],
        provider: str | None = None,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        primary = provider or self.name
        chain = self._chain(primary)
        errors: list[str] = []
        for name in chain:
            prov = self.providers[name]
            use_model = model if (name == primary and model) else prov.cfg.default_model
            emitted = False
            self.last_provider, self.last_model = name, use_model
            try:
                async for token in prov.stream(messages, use_model):
                    emitted = True
                    yield token
                return
            except ProviderError as exc:
                errors.append(str(exc))
                if emitted:
                    raise
                continue
            except Exception as exc:  # noqa: BLE001 - normalise unknown failures
                errors.append(f"[{name}] {type(exc).__name__}: {exc}")
                if emitted:
                    raise ProviderError(str(exc), provider=name) from exc
                continue
        raise ProviderError(
            "all providers failed -> " + " | ".join(errors), provider=primary
        )

    async def complete(
        self,
        messages: list[Message],
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        return "".join([t async for t in self.stream(messages, provider, model)])

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    async def health_all(self) -> list[ProviderInfo]:
        return await gather_health(list(self.providers.values()))

    async def health(self, name: str | None = None) -> ProviderInfo:
        prov = self.providers.get(name or self.name)
        if prov is None:
            raise ConfigError(f"unknown provider '{name}'")
        return await prov.health()

    async def list_models(self, name: str | None = None) -> list[str]:
        key = name or self.name
        prov = self.providers.get(key)
        if prov is None:
            raise ConfigError(f"unknown provider '{key}'")
        default = self.cfg.providers[key].default_model \
            if key in self.cfg.providers else prov.cfg.default_model
        models = await prov.list_models()
        if default not in models:
            models = [default, *models]
        return models

    def describe(self) -> str:
        return f"{self.name}:{self.model}"

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"Router(active={self.name!r}, model={self.model!r}, providers={list(self.providers)!r})"
