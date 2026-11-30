"""Configuration models and loading.

The whole application is configuration driven: providers, agent limits, safety
policy, memory and UI behaviour all live in a single YAML file validated with
Pydantic.  API keys are *never* stored in the YAML - only the name of the
environment variable that holds them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import ConfigError

PACKAGE_DIR = Path(__file__).resolve().parent
DATA = PACKAGE_DIR / "data"

#: Built-in provider presets.  A provider entry in config.yaml only needs to
#: override the fields it wants to change.
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "ollama": {
        "kind": "ollama",
        "base_url": "http://localhost:11434",
        "default_model": "llama3.2:3b",
    },
    "vllm": {
        "kind": "openai_compat",
        "base_url": "http://localhost:8000/v1",
        "default_model": "meta-llama/Llama-3.1-8B-Instruct",
    },
    "openai": {
        "kind": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "groq": {
        "kind": "openai_compat",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
    },
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "default_model": "claude-sonnet-4-5",
    },
    "gemini": {
        "kind": "gemini",
        "base_url": "https://generativelanguage.googleapis.com",
        "api_key_env": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
    },
    "openrouter": {
        "kind": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "openai/gpt-4o-mini",
        # OpenRouter uses these optional headers for attribution/rankings.
        "extra": {
            "headers": {
                "HTTP-Referer": "https://github.com/corvustui",
                "X-Title": "CorvusTUI",
            }
        },
    },
}


def home_dir() -> Path:
    """Return the CorvusTUI state directory (``~/.corvustui`` by default)."""
    return Path(os.environ.get("CORVUS_HOME", "~/.corvustui")).expanduser().resolve()


# Kept for backwards compatibility with older imports.
HOME = home_dir()


def _expand(value: str | None) -> str | None:
    return os.path.expandvars(value) if isinstance(value, str) else value


class ProviderCfg(BaseModel):
    """One LLM provider endpoint."""

    kind: Literal["openai_compat", "ollama", "anthropic", "gemini"] = "openai_compat"
    base_url: str | None = None
    api_key_env: str | None = None
    default_model: str
    models: list[str] = Field(default_factory=list)
    timeout: float = 120.0
    max_tokens: int = 4096
    temperature: float = 0.2
    fallbacks: list[str] = Field(default_factory=list)
    enabled: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url", mode="before")
    @classmethod
    def _expand_url(cls, v: Any) -> Any:
        return _expand(v)

    @property
    def api_key(self) -> str:
        """The resolved API key (empty string when not configured)."""
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    @property
    def needs_key(self) -> bool:
        return bool(self.api_key_env) and not self.base_url_is_local

    @property
    def base_url_is_local(self) -> bool:
        url = (self.base_url or "").lower()
        return any(h in url for h in ("localhost", "127.0.0.1", "0.0.0.0", "::1"))


class AgentCfg(BaseModel):
    max_iterations: int = Field(default=8, ge=1, le=50)
    context_budget_tokens: int = Field(default=6000, ge=512)
    keep_last_messages: int = Field(default=6, ge=2)
    request_timeout: float = Field(default=120.0, gt=0)
    tool_timeout: float = Field(default=60.0, gt=0)
    max_tool_failures: int = Field(default=3, ge=1)
    max_observation_chars: int = Field(default=6000, ge=50)
    summarize: bool = True


class SafetyCfg(BaseModel):
    mode: Literal["enforce", "audit", "off"] = "enforce"
    workspace_only: bool = True
    auto_approve_safe: bool = True
    #: Extra command prefixes that are always safe (e.g. ``"make test"``).
    allow: list[str] = Field(default_factory=list)
    #: Extra regular expressions that are always denied.
    deny: list[str] = Field(default_factory=list)
    #: Extra regular expressions that always require confirmation.
    confirm: list[str] = Field(default_factory=list)
    audit: bool = True
    audit_log: str = "audit.jsonl"


class MemoryCfg(BaseModel):
    enabled: bool = True
    backend: Literal["auto", "chroma", "jsonl"] = "auto"
    top_k: int = Field(default=3, ge=1, le=20)
    auto_store: bool = True
    min_query_chars: int = 12


class SearchCfg(BaseModel):
    """Web search tool configuration (Tavily per the project proposal).

    ``auto`` prefers Tavily when ``TAVILY_API_KEY`` is set and otherwise falls
    back to DuckDuckGo so the tool still works without a key.
    """

    backend: Literal["auto", "tavily", "duckduckgo", "bing", "google"] = "auto"
    max_results: int = Field(default=5, ge=1, le=10)
    tavily_api_key_env: str = "TAVILY_API_KEY"
    tavily_search_depth: Literal["basic", "advanced"] = "basic"

    @property
    def tavily_key(self) -> str:
        return os.environ.get(self.tavily_api_key_env, "") if self.tavily_api_key_env else ""

    def effective_backend(self) -> str:
        """Resolve ``auto`` to the backend that will actually be used."""
        if self.backend != "auto":
            return self.backend
        return "tavily" if self.tavily_key else "duckduckgo"

    def describe(self) -> str:
        backend = self.effective_backend()
        if backend == "tavily" and not self.tavily_key:
            return "tavily (missing key)"
        return backend


class UICfg(BaseModel):
    theme: str = "textual-dark"
    show_thoughts: bool = True
    show_observations: bool = True
    stream_markdown: bool = True
    sidebar: bool = True


class Config(BaseModel):
    """Root configuration object."""

    default_provider: str = "ollama"
    providers: dict[str, ProviderCfg] = Field(default_factory=dict)
    workspace: str = "."
    agent: AgentCfg = Field(default_factory=AgentCfg)
    safety: SafetyCfg = Field(default_factory=SafetyCfg)
    memory: MemoryCfg = Field(default_factory=MemoryCfg)
    search: SearchCfg = Field(default_factory=SearchCfg)
    ui: UICfg = Field(default_factory=UICfg)

    @model_validator(mode="before")
    @classmethod
    def _merge_presets(cls, data: Any) -> Any:
        if data is None:
            data = {}
        data = dict(data)
        raw = data.get("providers")
        if raw is None:
            data["providers"] = {name: dict(p) for name, p in PROVIDER_PRESETS.items()}
            return data
        merged: dict[str, Any] = {}
        for name, entry in raw.items():
            preset = dict(PROVIDER_PRESETS.get(name, {}))
            if isinstance(entry, BaseModel):
                entry = entry.model_dump(exclude_none=True)
            if isinstance(entry, str):
                entry = {"default_model": entry}
            entry = dict(entry or {})
            preset.update(entry)
            if "default_model" not in preset:
                raise ValueError(f"provider '{name}' has no default_model")
            merged[name] = preset
        data["providers"] = merged
        return data

    @model_validator(mode="after")
    def _check_default(self) -> Config:
        enabled = [n for n, p in self.providers.items() if p.enabled]
        if not enabled:
            raise ValueError("no enabled providers configured")
        if self.default_provider not in self.providers:
            object.__setattr__(self, "default_provider", enabled[0])
        return self

    # ------------------------------------------------------------------
    # Convenience accessors (also keep older code working)
    # ------------------------------------------------------------------
    @property
    def max_iterations(self) -> int:
        return self.agent.max_iterations

    @property
    def context_budget_tokens(self) -> int:
        return self.agent.context_budget_tokens

    @property
    def auto_memory(self) -> bool:
        return self.memory.enabled and self.memory.auto_store

    def provider(self, name: str) -> ProviderCfg:
        try:
            return self.providers[name]
        except KeyError as exc:
            raise ConfigError(
                f"unknown provider '{name}' (available: {', '.join(self.providers)})"
            ) from exc

    def enabled_providers(self) -> list[str]:
        return [n for n, p in self.providers.items() if p.enabled]


CONFIG_SEARCH_PATHS = (
    Path("config.yaml"),
    Path("corvus.yaml"),
)


def find_config(path: str | os.PathLike[str] | None = None) -> Path | None:
    """Locate the configuration file using an explicit path or search order."""
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    env = os.environ.get("CORVUS_CONFIG")
    if env:
        candidates.append(Path(env))
    candidates.extend(CONFIG_SEARCH_PATHS)
    candidates.append(home_dir() / "config.yaml")
    for candidate in candidates:
        if candidate.expanduser().is_file():
            return candidate.expanduser().resolve()
    return None


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load and validate configuration, falling back to built-in defaults."""
    found = find_config(path)
    if path and found is None:
        raise ConfigError(f"config file not found: {path}")
    data: dict[str, Any] = {}
    if found is not None:
        try:
            loaded = yaml.safe_load(found.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {found}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"{found} must contain a YAML mapping")
        data = loaded
    try:
        cfg = Config(**data)
    except Exception as exc:  # pydantic ValidationError and friends
        raise ConfigError(f"invalid configuration: {exc}") from exc
    if found is not None:
        # Remember where it came from so `/config` can show it.
        object.__setattr__(cfg, "_source", str(found))
    return cfg


def save_config(cfg: Config, path: str | os.PathLike[str] | None = None) -> Path:
    """Write a configuration file (defaults to ``~/.corvustui/config.yaml``)."""
    target = Path(path).expanduser() if path else home_dir() / "config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.model_dump(exclude={"workspace"}, exclude_none=True)
    target.write_text(
        "# CorvusTUI configuration. API keys live in environment variables.\n"
        + yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return target


def load_yaml_dir(name: str) -> dict[str, dict[str, Any]]:
    """Load every ``*.yaml`` in a package data directory plus user overrides.

    User files in ``~/.corvustui/<name>/`` win over the packaged defaults.
    """
    out: dict[str, dict[str, Any]] = {}
    for base in (DATA / name, home_dir() / name):
        if not base.is_dir():
            continue
        for file in sorted(base.glob("*.yaml")):
            try:
                data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError as exc:
                raise ConfigError(f"invalid YAML in {file}: {exc}") from exc
            if not isinstance(data, dict):
                continue
            key = data.get("name", file.stem)
            out[key] = data
    return out
