"""Workspace-jailed tool implementations.

These functions are deliberately free of FastMCP imports so they can be used
both by the MCP server (``corvustui.mcp_server``) and directly by the
in-process fallback registry.
"""
from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from ..errors import ToolError
from .spec import ToolSpec

WORKSPACE: Path = Path.cwd().resolve()
MAX_OUTPUT: int = 8000
SEARCH_BACKEND: str = "auto"
SEARCH_MAX_RESULTS: int = 5
SEARCH_API_KEY_ENV: str = "TAVILY_API_KEY"
SEARCH_DEPTH: str = "basic"
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".idea"}


def configure(workspace: str | os.PathLike[str], max_output: int | None = None) -> None:
    global WORKSPACE, MAX_OUTPUT
    WORKSPACE = Path(workspace).expanduser().resolve()
    if max_output is not None:
        MAX_OUTPUT = max(40, int(max_output))


def configure_search(
    backend: str = "auto",
    max_results: int = 5,
    api_key_env: str = "TAVILY_API_KEY",
    depth: str = "basic",
) -> None:
    """Select the web search backend used by :func:`web_search`."""
    global SEARCH_BACKEND, SEARCH_MAX_RESULTS, SEARCH_API_KEY_ENV, SEARCH_DEPTH
    SEARCH_BACKEND = (backend or "auto").lower()
    SEARCH_MAX_RESULTS = max(1, min(int(max_results or 5), 10))
    SEARCH_API_KEY_ENV = api_key_env or "TAVILY_API_KEY"
    SEARCH_DEPTH = depth if depth in ("basic", "advanced") else "basic"


def search_info() -> dict[str, Any]:
    """Describe the active search backend (used by the UI and doctor)."""
    configured = SEARCH_BACKEND
    effective = configured if configured != "auto" else (
        "tavily" if os.environ.get(SEARCH_API_KEY_ENV) else "duckduckgo"
    )
    return {
        "configured": configured,
        "backend": effective,
        "max_results": SEARCH_MAX_RESULTS,
        "tavily_key": bool(os.environ.get(SEARCH_API_KEY_ENV)),
        "api_key_env": SEARCH_API_KEY_ENV,
    }


def _truncate(text: str, limit: int | None = None) -> str:
    limit = limit or MAX_OUTPUT
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


def _safe(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path must be a non-empty string")
    raw = Path(path).expanduser()
    full = raw.resolve() if raw.is_absolute() else (WORKSPACE / raw).resolve()
    try:
        full.relative_to(WORKSPACE)
    except ValueError as exc:
        raise ToolError(f"path escapes the workspace: {path}") from exc
    return full


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(WORKSPACE)) or "."
    except ValueError:
        return str(path)


# ----------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------
def read_file(path: str, max_chars: int = 0) -> str:
    """Read a UTF-8 text file inside the workspace."""
    target = _safe(path)
    if not target.is_file():
        raise ToolError(f"not a file: {path}")
    data = target.read_bytes()
    if b"\x00" in data[:2048]:
        raise ToolError(f"{path} looks binary; refusing to read it as text")
    text = data.decode("utf-8", errors="replace")
    return _truncate(text, max_chars or None)


def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file inside the workspace."""
    target = _safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    target.write_text(content, encoding="utf-8")
    action = "Updated" if existed else "Created"
    return f"{action} {_rel(target)} ({len(content)} chars, {len(content.splitlines())} lines)"


def append_file(path: str, content: str) -> str:
    """Append text to a file inside the workspace."""
    target = _safe(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(content)
    return f"Appended {len(content)} chars to {_rel(target)}"


def list_dir(path: str = ".", recursive: bool = False) -> str:
    """List files and folders in a workspace directory."""
    target = _safe(path)
    if not target.is_dir():
        raise ToolError(f"not a directory: {path}")
    lines: list[str] = []
    if recursive:
        count = 0
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            root_path = Path(root)
            for directory in dirs:
                lines.append(f"{_rel(root_path / directory)}/")
            for filename in sorted(files):
                full = root_path / filename
                lines.append(f"{_rel(full)}  ({full.stat().st_size} B)")
                count += 1
                if count >= 500:
                    lines.append("... [listing truncated at 500 entries]")
                    return "\n".join(lines)
        return "\n".join(lines) or "(empty directory)"
    for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if entry.name in SKIP_DIRS:
            continue
        if entry.is_dir():
            lines.append(f"{entry.name}/")
        else:
            lines.append(f"{entry.name}  ({entry.stat().st_size} B)")
    return "\n".join(lines) or "(empty directory)"


def make_dir(path: str) -> str:
    """Create a directory (and parents) inside the workspace."""
    target = _safe(path)
    target.mkdir(parents=True, exist_ok=True)
    return f"Directory ready: {_rel(target)}"


def delete_file(path: str) -> str:
    """Delete a single file inside the workspace."""
    target = _safe(path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory; delete its files individually")
    if not target.exists():
        raise ToolError(f"no such file: {path}")
    target.unlink()
    return f"Deleted {_rel(target)}"


def move_file(src: str, dst: str) -> str:
    """Move or rename a file inside the workspace."""
    source, destination = _safe(src), _safe(dst)
    if not source.exists():
        raise ToolError(f"no such file: {src}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    return f"Moved {_rel(source)} -> {_rel(destination)}"


def search_files(pattern: str, path: str = ".", glob: str = "*", max_results: int = 50) -> str:
    """Search file contents with a regular expression inside the workspace."""
    target = _safe(path)
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc
    max_results = max(1, min(int(max_results), 500))
    hits: list[str] = []
    files = [target] if target.is_file() else target.rglob(glob)
    for file in files:
        if not file.is_file() or any(part in SKIP_DIRS for part in file.parts):
            continue
        try:
            if file.stat().st_size > 2_000_000:
                continue
            text = file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "\x00" in text[:2048]:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                hits.append(f"{_rel(file)}:{number}: {line.strip()[:300]}")
                if len(hits) >= max_results:
                    hits.append(f"... [stopped at {max_results} matches]")
                    return "\n".join(hits)
    return "\n".join(hits) or f"No matches for {pattern!r}"


# ----------------------------------------------------------------------
# Shell
# ----------------------------------------------------------------------
def shell_run(command: str, timeout: int = 30) -> str:
    """Run a shell command in the workspace (guarded by the safety layer)."""
    if os.environ.get("CORVUS_SHELL_DISABLED") == "1":
        raise ToolError("shell execution is disabled (CORVUS_SHELL_DISABLED=1)")
    timeout = max(1, min(int(timeout or 30), 300))
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout}s") from exc
    output = (result.stdout + result.stderr).strip()
    return _truncate(f"[exit {result.returncode}]\n{output or '(no output)'}")


# ----------------------------------------------------------------------
# Web
# ----------------------------------------------------------------------
def _tavily_search(query: str, max_results: int) -> str:
    key = os.environ.get(SEARCH_API_KEY_ENV, "")
    if not key:
        raise ToolError(
            f"Tavily search needs ${SEARCH_API_KEY_ENV} "
            "(set it or switch the search backend to duckduckgo)"
        )
    try:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": key,
                "query": query,
                "max_results": max_results,
                "search_depth": SEARCH_DEPTH,
                "include_answer": False,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as exc:
        raise ToolError(
            f"tavily search failed: HTTP {exc.response.status_code}"
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise ToolError(f"tavily search failed: {exc}") from exc

    results = data.get("results") or []
    if not results:
        raise ToolError("tavily search returned no results")
    blocks = []
    for item in results[:max_results]:
        blocks.append(
            f"{item.get('title', '(untitled)')}\n{item.get('url', '')}\n"
            f"{str(item.get('content', ''))[:500]}"
        )
    return _truncate("\n\n".join(blocks))


def _ddg_search(query: str, max_results: int, backend: str) -> str:
    try:
        from ddgs import DDGS
    except Exception as exc:  # noqa: BLE001 - optional dependency
        raise ToolError(f"web search failed: {exc}") from exc

    order = [backend] if backend in ("duckduckgo", "bing", "google") else []
    order += [b for b in ("duckduckgo", "bing", "google", "auto") if b not in order]
    results = []
    last_error = None
    for name in order:
        try:
            results = DDGS().text(query, max_results=max_results, backend=name)
            if results:
                break
        except Exception as exc:  # noqa: BLE001 - try the next backend
            last_error = exc
    if not results:
        raise ToolError(f"web search failed: {last_error or 'no results'}")

    blocks: list[str] = []
    for item in results:
        blocks.append(
            f"{item.get('title', '(untitled)')}\n{item.get('href', '')}\n"
            f"{str(item.get('body', ''))[:500]}"
        )
    return _truncate("\n\n".join(blocks))


def web_search(query: str, max_results: int = 0) -> str:
    """Search the web with Tavily (default) or DuckDuckGo."""
    query = (query or "").strip()
    if not query:
        raise ToolError("query must not be empty")
    limit = max(1, min(int(max_results or SEARCH_MAX_RESULTS), SEARCH_MAX_RESULTS))
    configured = SEARCH_BACKEND
    backend = configured if configured != "auto" else (
        "tavily" if os.environ.get(SEARCH_API_KEY_ENV) else "duckduckgo"
    )

    if backend == "tavily":
        try:
            return _tavily_search(query, limit)
        except ToolError:
            # In auto mode a missing key or network error should not disable
            # web search entirely; fall back to DuckDuckGo.
            if configured != "auto":
                raise
            return _ddg_search(query, limit, "duckduckgo")
    return _ddg_search(query, limit, backend)


def fetch_url(url: str, max_chars: int = 6000) -> str:
    """Fetch a public HTTP(S) page and return readable text."""
    if not re.match(r"^https?://", url, re.I):
        raise ToolError("only http:// and https:// URLs are supported")
    try:
        resp = httpx.get(
            url,
            timeout=30,
            follow_redirects=True,
            headers={"User-Agent": "CorvusTUI/0.1 (+https://github.com)"},
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ToolError(f"fetch failed: {exc}") from exc
    content_type = resp.headers.get("content-type", "")
    text = resp.text
    if "html" in content_type or text.lstrip().startswith("<"):
        text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = html.unescape(text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return _truncate(text, max_chars or None)


# ----------------------------------------------------------------------
# Workspace metadata
# ----------------------------------------------------------------------
def workspace_info() -> str:
    """Show the workspace root, file count, size and git presence."""
    files = 0
    size = 0
    for root, dirs, names in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            files += 1
            try:
                size += (Path(root) / name).stat().st_size
            except OSError:
                pass
    git = "git repository" if (WORKSPACE / ".git").exists() else "not a git repository"
    return (f"workspace: {WORKSPACE}\nfiles: {files}\nsize: {size / 1024:.1f} KiB\n{git}")


# ----------------------------------------------------------------------
# Specs
# ----------------------------------------------------------------------
def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or []}


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec("read_file", "Read a UTF-8 text file inside the workspace.",
            _schema({"path": {"type": "string", "description": "file path"},
                    "max_chars": {"type": "integer", "description": "optional character limit"}},
                    ["path"])),
    ToolSpec("write_file", "Create or overwrite a text file inside the workspace.",
            _schema({"path": {"type": "string"}, "content": {"type": "string"}},
                    ["path", "content"])),
    ToolSpec("append_file", "Append text to a file inside the workspace.",
            _schema({"path": {"type": "string"}, "content": {"type": "string"}},
                    ["path", "content"])),
    ToolSpec("list_dir", "List files and folders in a workspace directory.",
            _schema({"path": {"type": "string", "description": "default: ."},
                    "recursive": {"type": "boolean", "description": "walk subdirectories"}})),
    ToolSpec("make_dir", "Create a directory (with parents) inside the workspace.",
            _schema({"path": {"type": "string"}}, ["path"])),
    ToolSpec("delete_file", "Delete a single file inside the workspace.",
            _schema({"path": {"type": "string"}}, ["path"])),
    ToolSpec("move_file", "Move or rename a file inside the workspace.",
            _schema({"src": {"type": "string"}, "dst": {"type": "string"}}, ["src", "dst"])),
    ToolSpec("search_files", "Search file contents with a regular expression.",
            _schema({"pattern": {"type": "string"},
                    "path": {"type": "string", "description": "default: ."},
                      "glob": {"type": "string", "description": "default: *"},
                    "max_results": {"type": "integer", "description": "default: 50"}},
                    ["pattern"])),
    ToolSpec("shell_run", "Run a shell command in the workspace. Requires approval for risky commands.",
            _schema({"command": {"type": "string"},
                    "timeout": {"type": "integer", "description": "seconds, default 30"}},
                    ["command"])),
    ToolSpec("web_search", "Search the web (Tavily, or DuckDuckGo fallback) and return ranked results with sources.",
            _schema({"query": {"type": "string"},
                    "max_results": {"type": "integer", "description": "default: 5"}},
                    ["query"])),
    ToolSpec("fetch_url", "Fetch a public HTTP(S) page and return readable text.",
            _schema({"url": {"type": "string"},
                    "max_chars": {"type": "integer", "description": "default: 6000"}},
                    ["url"])),
    ToolSpec("workspace_info", "Show workspace root, file count, size and git status.",
            _schema({})),
]

DISPATCH = {
    "read_file": read_file,
    "write_file": write_file,
    "append_file": append_file,
    "list_dir": list_dir,
    "make_dir": make_dir,
    "delete_file": delete_file,
    "move_file": move_file,
    "search_files": search_files,
    "shell_run": shell_run,
    "web_search": web_search,
    "fetch_url": fetch_url,
    "workspace_info": workspace_info,
}
