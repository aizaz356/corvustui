"""Backwards-compatible import shim for the tool registry."""
from .tools.registry import BuiltinTools, MCPTools, ToolRegistry, open_tools
from .tools.spec import ToolSpec

__all__ = ["BuiltinTools", "MCPTools", "ToolRegistry", "ToolSpec", "open_tools"]
