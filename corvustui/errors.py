"""Structured exception hierarchy for CorvusTUI.

Every failure the user can reasonably encounter is mapped onto one of these
types so the UI, the CLI and the agent loop can react consistently.
"""
from __future__ import annotations


class CorvusError(Exception):
    """Base class for all CorvusTUI errors."""


class ConfigError(CorvusError):
    """Invalid or missing configuration."""


class ProviderError(CorvusError):
    """An LLM provider could not serve a request."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status = status
        self.retryable = retryable

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        prefix = f"[{self.provider}] " if self.provider else ""
        return f"{prefix}{super().__str__()}"


class ToolError(CorvusError):
    """A tool could not complete the requested operation."""


class SafetyError(CorvusError):
    """An operation was refused by the safety layer."""


class MemoryError_(CorvusError):
    """Long-term memory backend failed."""


class SessionError(CorvusError):
    """Session could not be saved, loaded or exported."""
