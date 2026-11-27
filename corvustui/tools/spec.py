"""Tool specifications and JSON-schema validation.

Tools are described once with a JSON schema so the same description can be
sent to the model, validated before execution and exposed over MCP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    required: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # The JSON schema is the single source of truth.  Callers may pass a
        # schema with a ``required`` list and omit the separate argument.
        if not self.required and isinstance(self.parameters, dict):
            self.required = list(self.parameters.get("required") or [])

    @property
    def properties(self) -> dict[str, Any]:
        return self.parameters.get("properties", {}) if self.parameters else {}

    @property
    def param_names(self) -> list[str]:
        return list(self.properties)

    def example(self) -> dict[str, Any]:
        example: dict[str, Any] = {}
        for name in self.required or self.param_names[:1]:
            prop = self.properties.get(name, {})
            kind = prop.get("type", "string")
            example[name] = prop.get("default", {
                "string": "...",
                "integer": 0,
                "number": 0,
                "boolean": False,
                "array": [],
                "object": {},
            }.get(kind, "..."))
        return example

    def prompt_line(self) -> str:
        params = []
        for name, prop in self.properties.items():
            marker = "" if name in self.required else "?"
            params.append(f"{name}{marker}:{prop.get('type', 'any')}")
        return f"- {self.name}({', '.join(params)}) - {self.description}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolSpec:
        schema = data.get("parameters") or data.get("inputSchema") or {}
        return cls(
            name=str(data["name"]),
            description=str(data.get("description") or "").strip(),
            parameters=schema if isinstance(schema, dict) else {},
            required=list(schema.get("required") or data.get("required") or []),
        )

    @classmethod
    def from_mcp(cls, tool: Any) -> ToolSpec:
        # MCP SDK v2 renamed ``inputSchema`` to ``input_schema``; support both.
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
        return cls(
            name=str(tool.name),
            description=str(getattr(tool, "description", "") or "").strip(),
            parameters=schema,
            required=list(schema.get("required") or []),
        )

    # ------------------------------------------------------------------
    def validate(self, args: Any) -> list[str]:
        """Return a list of human-readable validation errors (empty = valid)."""
        if not isinstance(args, dict):
            return ["arguments must be a JSON object"]
        errors: list[str] = []
        for name in self.required:
            if name not in args or args[name] in (None, ""):
                errors.append(f"missing required argument '{name}'")
        for name, value in args.items():
            prop = self.properties.get(name)
            if prop is None:
                continue  # tolerate extra keys; some models add harmless noise
            expected = prop.get("type")
            pytype = _TYPE_MAP.get(expected)
            if pytype and not isinstance(value, pytype):
                # bool is a subclass of int: reject it for numeric fields
                if not (expected in ("integer", "number") and isinstance(value, bool)):
                    errors.append(
                        f"argument '{name}' must be {expected}, got {type(value).__name__}"
                    )
                    continue
            enum = prop.get("enum")
            if enum and value not in enum:
                errors.append(f"argument '{name}' must be one of {enum}")
        return errors
