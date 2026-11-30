"""Tool registries: FastMCP client with an in-process fallback.

The fallback keeps CorvusTUI usable even when the MCP subprocess cannot be
spawned (missing optional dependency, restricted environment, tests), while
the primary path demonstrates real MCP tool execution.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from ..errors import ToolError
from . import impl
from .spec import ToolSpec


class ToolRegistry:
    """Common interface used by the agent loop."""

    backend = "none"

    def __init__(self, workspace: str, max_output: int = 8000, search: Any = None) -> None:
        self.workspace = str(Path(workspace).expanduser().resolve())
        self.max_output = max_output
        self.search = search
        self.specs: list[ToolSpec] = []
        self.started = False

    @property
    def names(self) -> set[str]:
        return {s.name for s in self.specs}

    @property
    def tools(self) -> list[dict[str, Any]]:
        """Backwards-compatible dict view (older UI/tests)."""
        return [s.to_dict() for s in self.specs]

    def spec(self, name: str) -> ToolSpec | None:
        return next((s for s in self.specs if s.name == name), None)

    async def start(self) -> ToolRegistry:
        raise NotImplementedError

    async def call(self, name: str, args: dict[str, Any]) -> str:
        raise NotImplementedError

    async def stop(self) -> None:
        self.started = False

    def describe(self) -> str:
        return f"{self.backend} ({len(self.specs)} tools)"


class BuiltinTools(ToolRegistry):
    """Direct in-process execution of the workspace tools."""

    backend = "builtin"

    async def start(self) -> BuiltinTools:
        impl.configure(self.workspace, self.max_output)
        if self.search is not None:
            impl.configure_search(
                getattr(self.search, "backend", "auto"),
                getattr(self.search, "max_results", 5),
                getattr(self.search, "tavily_api_key_env", "TAVILY_API_KEY"),
                getattr(self.search, "tavily_search_depth", "basic"),
            )
        self.specs = list(impl.TOOL_SPECS)
        self.started = True
        return self

    async def call(self, name: str, args: dict[str, Any]) -> str:
        spec = self.spec(name)
        if spec is None:
            raise ToolError(f"unknown tool '{name}' (available: {', '.join(sorted(self.names))})")
        errors = spec.validate(args)
        if errors:
            raise ToolError("; ".join(errors))
        function = impl.DISPATCH.get(name)
        if function is None:
            raise ToolError(f"tool '{name}' has no implementation")
        allowed = set(spec.param_names)
        clean = {k: v for k, v in (args or {}).items() if k in allowed}
        try:
            return await asyncio.to_thread(function, **clean)
        except ToolError:
            raise
        except TypeError as exc:
            raise ToolError(f"bad arguments for {name}: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - tool errors are observations
            raise ToolError(f"{name} failed: {type(exc).__name__}: {exc}") from exc


class MCPTools(ToolRegistry):
    """MCP client backed by the FastMCP stdio transport."""

    backend = "mcp"

    def __init__(self, workspace: str, max_output: int = 8000, search: Any = None) -> None:
        super().__init__(workspace, max_output, search)
        self._client: Any = None

    async def start(self) -> MCPTools:
        from fastmcp import Client
        from fastmcp.client.transports import PythonStdioTransport

        script = Path(__file__).resolve().parent.parent / "mcp_server.py"
        env = {
            **os.environ,
            "CORVUS_WORKSPACE": self.workspace,
            "CORVUS_MAX_OUTPUT": str(self.max_output),
            "CORVUS_SEARCH_BACKEND": getattr(self.search, "backend", "auto") or "auto",
            "CORVUS_SEARCH_MAX_RESULTS": str(getattr(self.search, "max_results", 5) or 5),
            "CORVUS_SEARCH_KEY_ENV": getattr(self.search, "tavily_api_key_env", "TAVILY_API_KEY")
            or "TAVILY_API_KEY",
            "CORVUS_SEARCH_DEPTH": getattr(self.search, "tavily_search_depth", "basic") or "basic",
            "FASTMCP_SHOW_SERVER_BANNER": "false",
            "FASTMCP_LOG_LEVEL": "ERROR",
        }
        transport = PythonStdioTransport(script, env=env, cwd=self.workspace)
        self._client = Client(transport)
        await self._client.__aenter__()
        raw_tools = await self._client.list_tools()
        self.specs = [ToolSpec.from_mcp(t) for t in raw_tools]
        self.started = True
        return self

    async def call(self, name: str, args: dict[str, Any]) -> str:
        if self._client is None:
            raise ToolError("MCP client is not connected")
        spec = self.spec(name)
        if spec is None:
            raise ToolError(f"unknown tool '{name}'")
        errors = spec.validate(args)
        if errors:
            raise ToolError("; ".join(errors))
        allowed = set(spec.param_names)
        clean = {k: v for k, v in (args or {}).items() if k in allowed}
        try:
            result = await self._client.call_tool(name, clean)
        except Exception as exc:  # noqa: BLE001 - fastmcp raises its own errors
            raise ToolError(f"{name} failed: {exc}") from exc
        texts = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text:
                texts.append(text)
        return "\n".join(texts).strip() or "(no output)"

    async def stop(self) -> None:
        if self._client is not None:
            try:
                await self._client.__aexit__(None, None, None)
            except asyncio.CancelledError:
                raise
            except BaseException:  # noqa: BLE001 - ExceptionGroup on failed startup
                pass
            self._client = None
        await super().stop()


async def open_tools(
    workspace: str,
    *,
    prefer_mcp: bool = True,
    max_output: int = 8000,
    search: Any = None,
) -> ToolRegistry:
    """Return a started tool registry, preferring MCP with a builtin fallback."""
    if prefer_mcp and os.environ.get("CORVUS_NO_MCP") != "1":
        mcp = MCPTools(workspace, max_output, search)
        try:
            return await mcp.start()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - ExceptionGroup on startup
            await mcp.stop()
            builtin = BuiltinTools(workspace, max_output, search)
            await builtin.start()
            builtin.fallback_reason = f"{type(exc).__name__}: {exc}"  # type: ignore[attr-defined]
            return builtin
    builtin = BuiltinTools(workspace, max_output, search)
    return await builtin.start()
