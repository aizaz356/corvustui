"""MCP integration: schema consistency, server registration and client transport."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from corvustui import mcp_server
from corvustui.errors import ToolError
from corvustui.tools import impl
from corvustui.tools.registry import MCPTools, open_tools
from corvustui.tools.spec import ToolSpec


def test_specs_and_dispatch_are_consistent():
    spec_names = [spec.name for spec in impl.TOOL_SPECS]
    assert len(spec_names) == len(set(spec_names))
    assert set(spec_names) == set(impl.DISPATCH)
    for spec in impl.TOOL_SPECS:
        assert spec.required == list(spec.parameters.get("required") or [])
        assert spec.prompt_line().startswith(f"- {spec.name}(")


def test_from_mcp_accepts_both_schema_spellings():
    old = SimpleNamespace(
        name="read_file",
        description="read",
        inputSchema={"type": "object", "properties": {"path": {"type": "string"}},
                     "required": ["path"]},
    )
    new = SimpleNamespace(
        name="read_file",
        description="read",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}},
                      "required": ["path"]},
    )
    assert ToolSpec.from_mcp(old).required == ["path"]
    assert ToolSpec.from_mcp(new).required == ["path"]


def test_mcp_server_registers_every_tool():
    async def go():
        tools = await mcp_server.mcp.list_tools()
        assert {tool.name for tool in tools} == {spec.name for spec in impl.TOOL_SPECS}

    asyncio.run(go())


def test_mcp_server_wrappers_use_configured_workspace(tmp_path):
    impl.configure(tmp_path)
    assert "Created" in mcp_server.write_file("wrapped.txt", "hello")
    assert mcp_server.read_file("wrapped.txt") == "hello"
    assert "wrapped.txt" in mcp_server.list_dir(".")
    assert "files: 1" in mcp_server.workspace_info()


def test_mcp_client_end_to_end(tmp_path):
    async def go():
        tools = MCPTools(str(tmp_path))
        try:
            await tools.start()
            assert tools.backend == "mcp"
            assert {"read_file", "write_file", "shell_run"} <= tools.names
            await tools.call("write_file", {"path": "e2e.txt", "content": "over mcp"})
            assert await tools.call("read_file", {"path": "e2e.txt"}) == "over mcp"
            with pytest.raises(ToolError):
                await tools.call("read_file", {})
        finally:
            await tools.stop()

    asyncio.run(go())


def test_open_tools_falls_back_when_mcp_start_fails(tmp_path, monkeypatch):
    monkeypatch.delenv("CORVUS_NO_MCP", raising=False)

    async def broken_start(self):
        raise RuntimeError("mcp unavailable")

    monkeypatch.setattr(MCPTools, "start", broken_start)

    async def go():
        tools = await open_tools(str(tmp_path))
        try:
            assert tools.backend == "builtin"
            assert "mcp unavailable" in tools.fallback_reason
        finally:
            await tools.stop()

    asyncio.run(go())
