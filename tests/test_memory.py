from __future__ import annotations

from corvustui.config import MemoryCfg
from corvustui.memory import MemoryStore


def store(tmp_path, **kwargs) -> MemoryStore:
    return MemoryStore(tmp_path / "memory", MemoryCfg(backend="jsonl", **kwargs))


def test_add_and_query(tmp_path):
    memory = store(tmp_path)
    assert memory.add("The project codename is Nightjar.", {"src": "chat"})
    results = memory.query("what is the project codename?")
    assert results and "Nightjar" in results[0]
    assert memory.count() == 1


def test_duplicate_is_ignored(tmp_path):
    memory = store(tmp_path)
    assert memory.add("same fact")
    assert not memory.add("same fact")
    assert memory.count() == 1


def test_empty_is_ignored(tmp_path):
    memory = store(tmp_path)
    assert not memory.add("   ")
    assert memory.count() == 0


def test_ranking_prefers_relevant_memory(tmp_path):
    memory = store(tmp_path)
    memory.add("Python asyncio uses an event loop and coroutines.")
    memory.add("Cooking pasta requires boiling salted water.")
    memory.add("The deployment target is a Linux server.")
    results = memory.query("how do asyncio coroutines work in python?")
    assert "asyncio" in results[0]


def test_query_without_match_returns_empty(tmp_path):
    memory = store(tmp_path)
    memory.add("Python asyncio uses an event loop.")
    assert memory.query("quantum chromodynamics") == []


def test_clear(tmp_path):
    memory = store(tmp_path)
    memory.add("one")
    memory.add("two")
    assert memory.count() == 2
    memory.clear()
    assert memory.count() == 0
    assert memory.query("one") == []


def test_disabled_memory(tmp_path):
    memory = MemoryStore(tmp_path / "memory", MemoryCfg(enabled=False, backend="jsonl"))
    assert not memory.add("x")
    assert memory.query("x") == []


def test_stats(tmp_path):
    memory = store(tmp_path)
    memory.add("a fact")
    assert "1 memories" in memory.stats()
    assert "jsonl" in memory.stats()


def test_persistence_across_instances(tmp_path):
    first = store(tmp_path)
    first.add("persistent fact about corvus")
    second = store(tmp_path)
    assert second.count() == 1
    assert "persistent" in second.query("corvus fact")[0]
