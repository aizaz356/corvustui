from __future__ import annotations

import asyncio

import pytest

from corvustui.errors import ToolError
from corvustui.tools import impl
from corvustui.tools.registry import BuiltinTools, open_tools
from corvustui.tools.spec import ToolSpec


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    impl.configure(tmp_path)
    yield tmp_path


def test_write_read_roundtrip(workspace):
    message = impl.write_file("a.txt", "hello\nworld")
    assert "Created" in message
    assert impl.read_file("a.txt") == "hello\nworld"
    impl.write_file("a.txt", "updated")
    assert impl.read_file("a.txt") == "updated"


def test_read_missing_file(workspace):
    with pytest.raises(ToolError):
        impl.read_file("missing.txt")


def test_read_binary_refused(workspace):
    (workspace / "bin.dat").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolError):
        impl.read_file("bin.dat")


def test_path_escape_refused(workspace):
    with pytest.raises(ToolError):
        impl.read_file("/etc/passwd")
    with pytest.raises(ToolError):
        impl.write_file("../outside.txt", "x")


def test_list_dir(workspace):
    impl.write_file("a.txt", "a")
    (workspace / "sub").mkdir()
    listing = impl.list_dir(".")
    assert "a.txt" in listing
    assert "sub/" in listing


def test_list_dir_recursive(workspace):
    impl.write_file("src/main.py", "print(1)")
    impl.write_file("README.md", "# x")
    listing = impl.list_dir(".", recursive=True)
    assert "src/main.py" in listing
    assert "README.md" in listing


def test_append_file(workspace):
    impl.write_file("log.txt", "one\n")
    impl.append_file("log.txt", "two\n")
    assert impl.read_file("log.txt") == "one\ntwo\n"


def test_make_move_delete(workspace):
    impl.make_dir("docs/nested")
    assert (workspace / "docs" / "nested").is_dir()
    impl.write_file("old.txt", "x")
    impl.move_file("old.txt", "docs/new.txt")
    assert not (workspace / "old.txt").exists()
    assert (workspace / "docs" / "new.txt").read_text() == "x"
    impl.delete_file("docs/new.txt")
    assert not (workspace / "docs" / "new.txt").exists()


def test_delete_directory_refused(workspace):
    impl.make_dir("d")
    with pytest.raises(ToolError):
        impl.delete_file("d")


def test_search_files(workspace):
    impl.write_file("a.py", "x = 1  # TODO fix\n")
    impl.write_file("b.py", "print('ok')\n")
    result = impl.search_files("TODO")
    assert "a.py:1" in result
    assert "b.py" not in result


def test_search_files_bad_regex(workspace):
    with pytest.raises(ToolError):
        impl.search_files("[")


def test_search_files_limit(workspace):
    impl.write_file("a.txt", "\n".join("match" for _ in range(20)))
    result = impl.search_files("match", max_results=5)
    assert "stopped at 5 matches" in result


def test_shell_run(workspace):
    result = impl.shell_run("echo hello")
    assert "[exit 0]" in result
    assert "hello" in result


def test_shell_run_disabled(workspace, monkeypatch):
    monkeypatch.setenv("CORVUS_SHELL_DISABLED", "1")
    with pytest.raises(ToolError):
        impl.shell_run("echo hello")


def test_workspace_info(workspace):
    impl.write_file("a.txt", "12345")
    info = impl.workspace_info()
    assert "files: 1" in info
    assert "not a git repository" in info


def test_truncation(workspace):
    impl.configure(workspace, max_output=40)
    impl.write_file("long.txt", "x" * 200)
    result = impl.read_file("long.txt")
    assert "truncated" in result
    assert len(result) < 200


def test_spec_validation():
    spec = ToolSpec("read_file", "read", {
        "type": "object",
        "properties": {"path": {"type": "string"}, "max": {"type": "integer"}},
        "required": ["path"],
    })
    assert spec.validate({"path": "a"}) == []
    assert "missing required argument 'path'" in spec.validate({})[0]
    assert "must be string" in spec.validate({"path": 1})[0]
    assert "must be integer" in spec.validate({"path": "a", "max": "x"})[0]
    assert spec.validate("not a dict") == ["arguments must be a JSON object"]


def test_spec_enum_and_example():
    spec = ToolSpec("x", "d", {"type": "object", "properties": {
        "mode": {"type": "string", "enum": ["a", "b"]},
    }, "required": ["mode"]})
    assert "one of" in spec.validate({"mode": "c"})[0]
    assert spec.example() == {"mode": "..."}
    assert "mode:string" in spec.prompt_line()


def test_builtin_registry(workspace):
    async def go():
        tools = await BuiltinTools(str(workspace)).start()
        assert "read_file" in tools.names
        await tools.call("write_file", {"path": "x.txt", "content": "hi"})
        assert await tools.call("read_file", {"path": "x.txt"}) == "hi"
        with pytest.raises(ToolError):
            await tools.call("read_file", {})
        with pytest.raises(ToolError):
            await tools.call("nope", {})
        assert tools.tools[0]["name"] == "read_file"
        await tools.stop()

    asyncio.run(go())


def test_open_tools_fallback(workspace, monkeypatch):
    monkeypatch.setenv("CORVUS_NO_MCP", "1")

    async def go():
        tools = await open_tools(str(workspace))
        assert tools.backend == "builtin"
        await tools.stop()

    asyncio.run(go())


def test_unknown_arguments_are_ignored(workspace):
    async def go():
        tools = await BuiltinTools(str(workspace)).start()
        await tools.call("write_file", {"path": "x.txt", "content": "hi", "noise": 1})
        assert (workspace / "x.txt").read_text() == "hi"

    asyncio.run(go())


# ----------------------------------------------------------------------
# Web search backends
# ----------------------------------------------------------------------
def test_web_search_tavily(monkeypatch):
    impl.configure_search("tavily", 3)
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    seen: dict = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"results": [
                {"title": "Example", "url": "https://example.test", "content": "snippet"},
            ]}

    def fake_post(url, json=None, timeout=None):
        seen.update(url=url, body=json)
        return Response()

    monkeypatch.setattr(impl.httpx, "post", fake_post)
    out = impl.web_search("hello", 2)
    assert "Example" in out and "https://example.test" in out
    assert seen["url"] == "https://api.tavily.com/search"
    assert seen["body"]["api_key"] == "tvly-test"
    assert seen["body"]["max_results"] == 2


def test_web_search_tavily_needs_key(monkeypatch):
    impl.configure_search("tavily")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ToolError, match="TAVILY_API_KEY"):
        impl.web_search("hello")


def test_web_search_auto_falls_back_to_ddg(monkeypatch):
    impl.configure_search("auto")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(impl, "_ddg_search", lambda q, n, b: f"{b}:{q}")
    assert impl.web_search("hello") == "duckduckgo:hello"


def test_web_search_auto_falls_back_when_tavily_errors(monkeypatch):
    impl.configure_search("auto")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")

    def boom(query, limit):
        raise ToolError("network down")

    monkeypatch.setattr(impl, "_tavily_search", boom)
    monkeypatch.setattr(impl, "_ddg_search", lambda q, n, b: f"{b}:{q}")
    assert impl.web_search("hello") == "duckduckgo:hello"


def test_search_info_reflects_backend(monkeypatch):
    impl.configure_search("duckduckgo", 4)
    info = impl.search_info()
    assert info["backend"] == "duckduckgo"
    assert info["max_results"] == 4
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    impl.configure_search("auto")
    assert impl.search_info()["backend"] == "tavily"


def test_open_tools_applies_search_config(workspace, monkeypatch):
    monkeypatch.setenv("CORVUS_NO_MCP", "1")

    class Search:
        backend = "duckduckgo"
        max_results = 4
        tavily_api_key_env = "TAVILY_API_KEY"
        tavily_search_depth = "basic"

    async def go():
        tools = await open_tools(str(workspace), search=Search())
        assert impl.search_info()["backend"] == "duckduckgo"
        await tools.stop()

    asyncio.run(go())
