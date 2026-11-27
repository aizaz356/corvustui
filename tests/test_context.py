from __future__ import annotations

import asyncio

from corvustui.agent.context import ContextManager, count_tokens, total_tokens
from corvustui.providers.base import Message


def test_token_counting_positive():
    assert count_tokens("") == 0
    assert count_tokens("hello world") > 0
    assert total_tokens([Message("user", "hi")]) > count_tokens("hi")


def test_fit_keeps_small_conversation():
    async def go():
        manager = ContextManager(1000)
        messages = [Message("system", "sys"), Message("user", "hello")]
        assert await manager.fit(messages) == messages

    asyncio.run(go())


def test_fit_prunes_to_budget_without_summarizer():
    async def go():
        manager = ContextManager(200, None, keep_last=2)
        messages = [Message("system", "s")] + [
            Message("user" if i % 2 == 0 else "assistant", "word " * 60)
            for i in range(12)
        ]
        out = await manager.fit(messages)
        assert total_tokens(out) <= 200
        assert out[0].role == "system"
        assert out[1].role == "user"

    asyncio.run(go())


def test_fit_uses_summarizer():
    calls = []

    async def summarizer(messages):
        calls.append(messages)
        return "Earlier: the user set up a Flask app."

    async def go():
        manager = ContextManager(300, summarizer, keep_last=2)
        messages = [Message("system", "s")] + [
            Message("user" if i % 2 == 0 else "assistant", "word " * 80)
            for i in range(10)
        ]
        out = await manager.fit(messages)
        assert calls
        joined = "\n".join(m.content for m in out)
        assert "Earlier: the user set up a Flask app." in joined
        assert total_tokens(out) <= 300

    asyncio.run(go())


def test_summarizer_failure_falls_back():
    async def summarizer(messages):
        raise RuntimeError("model down")

    async def go():
        manager = ContextManager(200, summarizer, keep_last=2)
        messages = [Message("system", "s")] + [
            Message("user" if i % 2 == 0 else "assistant", "word " * 80)
            for i in range(10)
        ]
        out = await manager.fit(messages)
        assert out[0].role == "system"
        assert total_tokens(out) <= 200

    asyncio.run(go())


def test_long_messages_are_truncated():
    async def go():
        manager = ContextManager(5000, None, keep_last=4, max_message_chars=100)
        out = await manager.fit([Message("system", "s"), Message("user", "x" * 1000)])
        assert "truncated" in out[-1].content
        assert len(out[-1].content) < 1000

    asyncio.run(go())


def test_stats():
    manager = ContextManager(1000)
    stats = manager.stats([Message("system", "s"), Message("user", "hello")])
    assert stats.budget == 1000
    assert 0 < stats.ratio < 1
    assert "tokens" in stats.line()


def test_leading_assistant_is_removed():
    async def go():
        manager = ContextManager(60, None, keep_last=2)
        messages = [Message("system", "s"), Message("assistant", "old " * 50),
                    Message("user", "new")]
        out = await manager.fit(messages)
        assert out[1].role == "user"

    asyncio.run(go())
