"""CorvusTUI MCP tool server (FastMCP, stdio).

Run standalone with ``corvus-mcp`` or let :class:`corvustui.tools.MCPTools`
spawn it automatically.  Every tool is jailed to ``CORVUS_WORKSPACE``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fastmcp import FastMCP

if __package__ in (None, ""):
    # ``PythonStdioTransport`` executes this file directly, so relative
    # imports are unavailable.  Put the project root on sys.path instead.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from corvustui.tools import impl
else:
    from .tools import impl

mcp = FastMCP("corvus-tools")


def _configure() -> None:
    workspace = os.environ.get("CORVUS_WORKSPACE", ".")
    max_output = int(os.environ.get("CORVUS_MAX_OUTPUT", "8000"))
    impl.configure(Path(workspace), max_output)
    impl.configure_search(
        os.environ.get("CORVUS_SEARCH_BACKEND", "auto"),
        int(os.environ.get("CORVUS_SEARCH_MAX_RESULTS", "5")),
        os.environ.get("CORVUS_SEARCH_KEY_ENV", "TAVILY_API_KEY"),
        os.environ.get("CORVUS_SEARCH_DEPTH", "basic"),
    )


_configure()


@mcp.tool
def read_file(path: str, max_chars: int = 0) -> str:
    """Read a UTF-8 text file inside the workspace."""
    return impl.read_file(path, max_chars)


@mcp.tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file inside the workspace."""
    return impl.write_file(path, content)


@mcp.tool
def append_file(path: str, content: str) -> str:
    """Append text to a file inside the workspace."""
    return impl.append_file(path, content)


@mcp.tool
def list_dir(path: str = ".", recursive: bool = False) -> str:
    """List files and folders in a workspace directory."""
    return impl.list_dir(path, recursive)


@mcp.tool
def make_dir(path: str) -> str:
    """Create a directory (with parents) inside the workspace."""
    return impl.make_dir(path)


@mcp.tool
def delete_file(path: str) -> str:
    """Delete a single file inside the workspace."""
    return impl.delete_file(path)


@mcp.tool
def move_file(src: str, dst: str) -> str:
    """Move or rename a file inside the workspace."""
    return impl.move_file(src, dst)


@mcp.tool
def search_files(pattern: str, path: str = ".", glob: str = "*", max_results: int = 50) -> str:
    """Search file contents with a regular expression."""
    return impl.search_files(pattern, path, glob, max_results)


@mcp.tool
def shell_run(command: str, timeout: int = 30) -> str:
    """Run a shell command in the workspace (guarded by the safety layer)."""
    return impl.shell_run(command, timeout)


@mcp.tool
def web_search(query: str, max_results: int = 0) -> str:
    """Search the web with Tavily (or DuckDuckGo fallback) and return ranked results."""
    return impl.web_search(query, max_results)


@mcp.tool
def fetch_url(url: str, max_chars: int = 6000) -> str:
    """Fetch a public HTTP(S) page and return readable text."""
    return impl.fetch_url(url, max_chars)


@mcp.tool
def workspace_info() -> str:
    """Show workspace root, file count, size and git status."""
    return impl.workspace_info()


def main() -> None:
    mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
