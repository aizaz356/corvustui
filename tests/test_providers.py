from __future__ import annotations

import asyncio

import httpx
import pytest

from corvustui.config import Config, ProviderCfg
from corvustui.errors import ConfigError, ProviderError
from corvustui.providers.anthropic_provider import AnthropicProvider, _merge_roles
from corvustui.providers.base import (
    Message,
    Provider,
    ProviderInfo,
    raise_for_status,
    sse_events,
)
from corvustui.providers.gemini_provider import GeminiProvider, _contents
from corvustui.providers.ollama import OllamaProvider
from corvustui.providers.openai_compat import OpenAICompatProvider
from corvustui.providers.router import Router


def make_provider(cls, **overrides):
    cfg = ProviderCfg(default_model="test-model", **overrides)
    return cls("test", cfg)


def test_message_roundtrip():
    message = Message("user", "hello", name="aizaz")
    data = message.to_dict()
    assert data == {"role": "user", "content": "hello", "name": "aizaz"}
    assert Message.from_dict(data) == message


def test_sse_events_parses_data_lines():
    async def go():
        response = httpx.Response(
            200,
            content=b'data: {"a": 1}\n\ndata: {"b": 2}\n\ndata: [DONE]\n\n',
        )
        events = [event async for event in sse_events(response)]
        assert events == [{"a": 1}, {"b": 2}]

    asyncio.run(go())


def test_sse_events_ignores_comments_and_bad_json():
    async def go():
        response = httpx.Response(200, content=b": ping\ndata: not-json\n\ndata: {\"ok\": true}\n\n")
        events = [event async for event in sse_events(response)]
        assert events == [{"ok": True}]

    asyncio.run(go())


def test_raise_for_status_builds_useful_error():
    async def go():
        response = httpx.Response(429, json={"error": {"message": "slow down"}})
        with pytest.raises(ProviderError) as info:
            await raise_for_status(response, "groq")
        assert info.value.status == 429
        assert info.value.retryable is True
        assert "slow down" in str(info.value)

    asyncio.run(go())


def test_openai_payload():
    provider = make_provider(OpenAICompatProvider, base_url="https://api.test/v1",
                             max_tokens=123, temperature=0.1)
    payload = provider.payload([Message("user", "hi")], "m")
    assert payload["model"] == "m"
    assert payload["stream"] is True
    assert payload["max_tokens"] == 123
    assert payload["temperature"] == 0.1
    assert payload["messages"] == [{"role": "user", "content": "hi"}]


def test_openai_extra_headers():
    provider = make_provider(
        OpenAICompatProvider,
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        extra={"headers": {"HTTP-Referer": "https://example.test", "X-Title": "Test"}},
    )
    headers = provider.headers()
    assert headers["HTTP-Referer"] == "https://example.test"
    assert headers["X-Title"] == "Test"
    assert "Authorization" not in headers


def test_openai_stream(monkeypatch):
    sse = (
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    provider = make_provider(OpenAICompatProvider, base_url="https://api.test/v1",
                             api_key_env="TEST_KEY")
    monkeypatch.setenv("TEST_KEY", "k")
    monkeypatch.setattr(provider, "client",
                        lambda timeout=None: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        chunks = [chunk async for chunk in provider.stream([Message("user", "hi")])]
        assert "".join(chunks) == "Hello world"

    asyncio.run(go())


def test_missing_api_key_raises():
    provider = make_provider(OpenAICompatProvider, base_url="https://api.test/v1",
                             api_key_env="MISSING_KEY")

    async def go():
        with pytest.raises(ProviderError) as info:
            async for _ in provider.stream([Message("user", "hi")]):
                pass
        assert "MISSING_KEY" in str(info.value)

    asyncio.run(go())


def test_openai_list_models(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})

    provider = make_provider(OpenAICompatProvider, base_url="https://api.test/v1")
    monkeypatch.setattr(provider, "client",
                        lambda timeout=None: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert asyncio.run(provider.list_models()) == ["a", "b"]


def test_anthropic_merges_roles_and_separates_system():
    messages = [
        Message("system", "be nice"),
        Message("user", "one"),
        Message("user", "two"),
        Message("assistant", "reply"),
    ]
    merged = _merge_roles(messages)
    assert merged[0] == {"role": "user", "content": "one\n\ntwo"}
    assert merged[1]["role"] == "assistant"
    provider = make_provider(AnthropicProvider, base_url="https://api.anthropic.com")
    payload = provider.payload(messages, "claude")
    assert payload["system"] == "be nice"
    assert "system" not in payload["messages"][0]


def test_anthropic_stream(monkeypatch):
    sse = (
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi"}}\n\n'
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"!"}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    provider = make_provider(AnthropicProvider, base_url="https://api.anthropic.com",
                             api_key_env="ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(provider, "client",
                        lambda timeout=None: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        chunks = [chunk async for chunk in provider.stream([Message("user", "hi")])]
        assert "".join(chunks) == "Hi!"

    asyncio.run(go())


def test_gemini_contents_and_stream(monkeypatch):
    messages = [Message("system", "sys"), Message("user", "one"), Message("assistant", "two")]
    contents = _contents(messages)
    assert contents == [
        {"role": "user", "parts": [{"text": "one"}]},
        {"role": "model", "parts": [{"text": "two"}]},
    ]
    sse = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":" Gemini"}]}}]}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert "streamGenerateContent" in request.url.path or "streamGenerateContent" in str(request.url)
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    provider = make_provider(GeminiProvider, base_url="https://generativelanguage.googleapis.com",
                             api_key_env="GEMINI_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(provider, "client",
                        lambda timeout=None: httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        chunks = [chunk async for chunk in provider.stream(messages)]
        assert "".join(chunks) == "Hello Gemini"

    asyncio.run(go())


def test_ollama_native_base_strips_v1():
    provider = make_provider(OllamaProvider, base_url="http://localhost:11434/v1")
    assert provider.native_base() == "http://localhost:11434"
    assert provider.api_base() == "http://localhost:11434/v1"


def test_ollama_list_models(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}, {"name": "qwen"}]})

    provider = make_provider(OllamaProvider, base_url="http://localhost:11434")
    monkeypatch.setattr(provider, "client",
                        lambda timeout=None: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assert asyncio.run(provider.list_models()) == ["llama3.2:3b", "qwen"]


class FakeProvider(Provider):
    kind = "fake"

    def __init__(self, name, reply="ok", fail=False, emit_before_fail=False):
        super().__init__(name, ProviderCfg(default_model=f"{name}-model"))
        self.reply = reply
        self.fail = fail
        self.emit_before_fail = emit_before_fail

    async def stream(self, messages, model=None):
        if self.emit_before_fail:
            yield "partial"
        if self.fail:
            raise ProviderError("boom", provider=self.name)
        for char in self.reply:
            yield char


def test_router_selection_and_unknown_provider():
    cfg = Config(providers={"a": {"default_model": "a1"}, "b": {"default_model": "b1"}},
                 default_provider="a")
    router = Router(cfg)
    assert router.use("b") == ("b", "b1")
    assert router.set_model("b2") == ("b", "b2")
    with pytest.raises(ConfigError):
        router.use("nope")


def test_router_fallback_before_tokens():
    cfg = Config(providers={"a": {"default_model": "a1", "fallbacks": ["b"]},
                            "b": {"default_model": "b1"}},
                 default_provider="a")
    router = Router(cfg)
    router.providers["a"] = FakeProvider("a", fail=True)
    router.providers["b"] = FakeProvider("b", reply="from-b")

    async def go():
        text = await router.complete([Message("user", "hi")])
        assert text == "from-b"
        assert router.last_provider == "b"

    asyncio.run(go())


def test_router_does_not_retry_after_partial_output():
    cfg = Config(providers={"a": {"default_model": "a1", "fallbacks": ["b"]},
                            "b": {"default_model": "b1"}},
                 default_provider="a")
    router = Router(cfg)
    router.providers["a"] = FakeProvider("a", fail=True, emit_before_fail=True)
    router.providers["b"] = FakeProvider("b", reply="from-b")

    async def go():
        with pytest.raises(ProviderError):
            await router.complete([Message("user", "hi")])

    asyncio.run(go())


def test_router_all_providers_fail():
    cfg = Config(providers={"a": {"default_model": "a1"}}, default_provider="a")
    router = Router(cfg)
    router.providers["a"] = FakeProvider("a", fail=True)

    async def go():
        with pytest.raises(ProviderError) as info:
            await router.complete([Message("user", "hi")])
        assert "all providers failed" in str(info.value)

    asyncio.run(go())


def test_router_health_all():
    cfg = Config(providers={"a": {"default_model": "a1"}, "b": {"default_model": "b1"}},
                 default_provider="a")
    router = Router(cfg)

    class Healthy(FakeProvider):
        async def health(self):
            return ProviderInfo(self.name, self.kind, self.cfg.default_model, "", True, "ok")

    router.providers["a"] = Healthy("a")
    router.providers["b"] = Healthy("b")

    async def go():
        infos = await router.health_all()
        assert {i.name for i in infos} == {"a", "b"}
        assert all(i.ok for i in infos)

    asyncio.run(go())


def test_router_list_models_includes_default(monkeypatch):
    cfg = Config(providers={"a": {"default_model": "a1"}}, default_provider="a")
    router = Router(cfg)

    class Models(FakeProvider):
        async def list_models(self):
            return ["other"]

    router.providers["a"] = Models("a")

    async def go():
        assert await router.list_models() == ["a1", "other"]

    asyncio.run(go())
