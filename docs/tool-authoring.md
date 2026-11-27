# Tool authoring

A CorvusTUI tool is a Python function plus a JSON schema. The same schema drives
model prompting, argument validation, the MCP server and the builtin fallback.

## 1. Implement the function

Add a function to `corvustui/tools/impl.py`. Keep it synchronous unless it truly
needs async; the registries run synchronous tools in a worker thread so the UI
stays responsive.

Rules:

- Accept only JSON-serialisable arguments.
- Return a string (the observation the model will read).
- Raise `ToolError` for expected failures with a helpful message.
- Resolve every path through `_safe(path)` so the workspace jail is enforced.
- Truncate large output with `_truncate(...)`.
- Never print to stdout/stderr; the MCP stdio transport uses stdout for protocol
  messages.

Example — count lines in a file:

```python
from ..errors import ToolError
from .spec import ToolSpec

def count_lines(path: str) -> str:
    """Count non-empty lines in a workspace file."""
    target = _safe(path)
    if not target.is_file():
        raise ToolError(f"not a file: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = sum(1 for line in text.splitlines() if line.strip())
    return f"{_rel(target)}: {lines} non-empty lines"
```

## 2. Describe it with a schema

Add a `ToolSpec` to `TOOL_SPECS`. The schema's `required` list is the single
source of truth; `ToolSpec.__post_init__` copies it into `spec.required`, and
validation rejects missing or wrongly typed arguments before execution.

```python
TOOL_SPECS: list[ToolSpec] = [
    # ... existing tools ...
    ToolSpec(
        "count_lines",
        "Count non-empty lines in a text file.",
        _schema({"path": {"type": "string", "description": "file path"}}, ["path"]),
    ),
]
```

Supported schema keywords: `type` (`string`, `integer`, `number`, `boolean`,
`array`, `object`), `properties`, `required`, `enum`, `default` and
`description`. Extra arguments from the model are ignored; missing required
arguments produce a corrective observation with an example.

`spec.prompt_line()` renders the compact tool list shown to the model:

```text
- count_lines(path:string) - Count non-empty lines in a text file.
```

Optional arguments are marked with `?`.

## 3. Register the dispatch

```python
DISPATCH = {
    # ... existing tools ...
    "count_lines": count_lines,
}
```

`tests/test_mcp.py::test_specs_and_dispatch_are_consistent` checks that every
spec has an implementation and vice versa.

## 4. Expose it over MCP

Add a thin wrapper in `corvustui/mcp_server.py`:

```python
@mcp.tool
def count_lines(path: str) -> str:
    """Count non-empty lines in a text file."""
    return impl.count_lines(path)
```

The wrapper must delegate to `impl`; do not duplicate logic. FastMCP generates
the MCP input schema from the signature and docstring.

## 5. Teach the safety layer

Classify the tool in `corvustui/safety.py`:

- Read-only tools → add to `SAFE_TOOLS`.
- Mutating tools → add to `CONFIRM_TOOLS` with a short reason.
- Path-based tools → add the argument names to `PATH_TOOLS` so the workspace jail
  applies.
- Shell-like tools → route through `check_command`.

Unknown tools require confirmation in `enforce` mode, so a missing classification
fails safe. Example:

```python
PATH_TOOLS = {
    # ...
    "count_lines": ("path",),
}

SAFE_TOOLS = {
    # ...
    "count_lines",
}
```

## 6. Test it

Add tests to `tests/test_tools.py` and, if the wrapper matters, to
`tests/test_mcp.py`:

```python
def test_count_lines(workspace):
    impl.write_file("a.txt", "one\n\n two \n")
    assert impl.count_lines("a.txt") == "a.txt: 2 non-empty lines"
    with pytest.raises(ToolError):
        impl.count_lines("missing.txt")
```

The autouse fixture configures the workspace and clears provider keys, so tests
never touch your real files or audit log.

## 7. Checklist

- [ ] Function lives in `tools/impl.py` and uses `_safe` for paths.
- [ ] `ToolSpec` added with an accurate description and `required` list.
- [ ] Name added to `DISPATCH`.
- [ ] MCP wrapper added to `mcp_server.py`.
- [ ] Safety classification updated (`SAFE_TOOLS`, `CONFIRM_TOOLS`, `PATH_TOOLS`).
- [ ] Tests cover success, expected errors and path escapes.
- [ ] `pytest -q` and `ruff check .` pass.

## Notes on output size

The agent truncates observations to `agent.max_observation_chars`. Tools should
still truncate very large results themselves (`_truncate`) so the MCP transport
does not carry megabytes of text. For listings, cap entries and append a clear
`... [truncated]` marker.
