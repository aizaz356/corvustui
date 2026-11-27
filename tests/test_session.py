from __future__ import annotations

import json

import pytest

from corvustui import session
from corvustui.errors import SessionError
from corvustui.providers.base import Message
from corvustui.session import SessionStore


def test_save_load_roundtrip(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    history = [Message("user", "hello"), Message("assistant", "hi")]
    name = store.save(history, {"provider": "ollama", "model": "m", "persona": "coder"},
                      "demo", title="Demo session")
    loaded, meta = store.load(name)
    assert [m.to_dict() for m in loaded] == [m.to_dict() for m in history]
    assert meta.provider == "ollama"
    assert meta.title == "Demo session"
    assert meta.persona == "coder"
    assert meta.messages == 2


def test_list_and_latest(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    store.save([Message("user", "a")], {}, "one")
    store.save([Message("user", "b")], {}, "two")
    names = store.names()
    assert set(names) == {"one", "two"}
    assert store.latest() in names
    lines = [m.line() for m in store.list()]
    assert all("msgs" in line for line in lines)


def test_delete(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    store.save([Message("user", "a")], {}, "one")
    assert store.delete("one")
    assert not store.delete("one")
    with pytest.raises(SessionError):
        store.load("one")


def test_invalid_name_is_cleaned(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    name = store.save([Message("user", "a")], {}, "../../etc/passwd")
    assert "/" not in name and ".." not in name
    assert (tmp_path / "sessions" / f"{name}.json").is_file()


def test_export_markdown_and_json(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    store.save([Message("user", "hello"), Message("assistant", "**hi**")], {}, "demo",
               title="Demo")
    md = store.export("demo", "md")
    text = md.read_text(encoding="utf-8")
    assert "# CorvusTUI session: Demo" in text
    assert "## User" in text
    assert "**hi**" in text
    data = store.export("demo", "json")
    payload = json.loads(data.read_text(encoding="utf-8"))
    assert payload["meta"]["name"] == "demo"


def test_export_bad_format(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    store.save([Message("user", "x")], {}, "demo")
    with pytest.raises(SessionError):
        store.export("demo", "pdf")


def test_created_timestamp_is_preserved(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    store.save([Message("user", "a")], {}, "demo")
    first = store.load("demo")[1]
    store.save([Message("user", "a"), Message("assistant", "b")], {}, "demo")
    second = store.load("demo")[1]
    assert second.created == first.created
    assert second.updated >= first.updated
    assert second.messages == 2


def test_module_level_helpers_use_corvus_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("CORVUS_HOME", str(home))
    name = session.save([Message("user", "hello")], {"provider": "ollama"})
    assert name in session.list_sessions()
    loaded, meta = session.load(name)
    assert loaded[0].content == "hello"
    assert meta.provider == "ollama"
    path = session.export(name, "md")
    assert path.is_file()
