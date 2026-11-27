"""Context management: token counting, truncation, summarisation, sliding window."""
from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ..providers.base import Message

try:  # optional: exact counting when tiktoken is installed
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:  # noqa: BLE001 - network-free fallback
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens exactly when possible, otherwise estimate (~4 chars/token)."""
    if not text:
        return 0
    if _ENCODING is not None:
        try:
            return len(_ENCODING.encode(text))
        except Exception:  # noqa: BLE001
            pass
    return max(1, math.ceil(len(text) / 4))


def total_tokens(messages: list[Message]) -> int:
    return sum(count_tokens(m.content) + 4 for m in messages)


Summarizer = Callable[[list[Message]], Awaitable[str]]


@dataclass(slots=True)
class ContextStats:
    tokens: int
    budget: int

    @property
    def ratio(self) -> float:
        return self.tokens / self.budget if self.budget else 0.0

    def line(self) -> str:
        return f"{self.tokens}/{self.budget} tokens ({self.ratio:.0%})"


class ContextManager:
    """Keeps the conversation inside the model's context budget.

    Strategy: pin the system prompt, truncate oversized messages, summarise
    older turns when a summariser is available, then fall back to a sliding
    window of the most recent turns.
    """

    def __init__(
        self,
        budget: int = 6000,
        summarizer: Summarizer | None = None,
        keep_last: int = 6,
        max_message_chars: int = 12000,
    ) -> None:
        self.budget = max(32, budget)
        self.summarizer = summarizer
        self.keep_last = max(2, keep_last)
        self.max_message_chars = max_message_chars

    # ------------------------------------------------------------------
    def _truncate_messages(self, messages: list[Message]) -> list[Message]:
        out: list[Message] = []
        for msg in messages:
            if len(msg.content) > self.max_message_chars:
                content = (
                    msg.content[: self.max_message_chars]
                    + f"\n... [truncated {len(msg.content) - self.max_message_chars} chars]"
                )
                out.append(Message(msg.role, content, msg.name))
            else:
                out.append(msg)
        return out

    async def fit(self, messages: list[Message]) -> list[Message]:
        """Return a message list that fits the token budget."""
        if not messages:
            return []
        messages = self._truncate_messages(messages)
        if total_tokens(messages) <= self.budget:
            return messages

        system = messages[0] if messages[0].role == "system" else None
        rest = messages[1:] if system else messages[:]

        # Shrink an oversized system prompt (very large tool lists).
        if system is not None and count_tokens(system.content) > self.budget * 0.6:
            limit = max(1000, int(self.budget * 0.6) * 4)
            system = Message("system", system.content[:limit] + "\n... [system prompt truncated]")

        old, recent = rest[: -self.keep_last], rest[-self.keep_last:]
        if old and self.summarizer is not None:
            try:
                summary = await self.summarizer(old)
                if summary.strip():
                    rest = [
                        Message("user", f"[Summary of earlier conversation]\n{summary.strip()}"),
                        Message("assistant", "Understood. I have the earlier context."),
                    ] + recent
                else:
                    rest = recent
            except Exception:  # noqa: BLE001 - summarisation must not break the run
                rest = recent
        elif old:
            rest = recent

        # Sliding window: drop the oldest turns until it fits.
        while total_tokens(([system] if system else []) + rest) > self.budget and len(rest) > 1:
            rest.pop(0)

        # Providers expect a user turn to start the conversation.
        while rest and rest[0].role != "user":
            rest.pop(0)

        out = ([system] if system else []) + rest
        if total_tokens(out) > self.budget and system is not None:
            # Last resort: keep only the system prompt and newest user turn.
            tail = [m for m in rest if m.role == "user"][-1:]
            out = [system] + tail
        return out

    def stats(self, messages: list[Message]) -> ContextStats:
        return ContextStats(total_tokens(messages), self.budget)
