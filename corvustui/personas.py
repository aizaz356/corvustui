"""YAML personas and skills: behaviour configured without code changes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import load_yaml_dir
from .errors import ConfigError


@dataclass(slots=True)
class Persona:
    name: str
    system: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "system": self.system, "description": self.description}


@dataclass(slots=True)
class Skill:
    name: str
    description: str = ""
    instructions: str = ""
    persona: str | None = None
    tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "instructions": self.instructions,
            "persona": self.persona,
            "tools": list(self.tools),
        }


class PersonaEngine:
    """Loads and validates personas and skills from package + user YAML."""

    def __init__(self, personas: dict[str, Persona], skills: dict[str, Skill]) -> None:
        self.personas = personas
        self.skills = skills

    @classmethod
    def load(cls) -> PersonaEngine:
        personas: dict[str, Persona] = {}
        skills: dict[str, Skill] = {}
        for name, raw in load_yaml_dir("personas").items():
            system = str(raw.get("system") or "").strip()
            if not system:
                raise ConfigError(f"persona '{name}' is missing a system prompt")
            personas[name] = Persona(
                name=name, system=system, description=str(raw.get("description") or "")
            )
        for name, raw in load_yaml_dir("skills").items():
            instructions = str(raw.get("instructions") or "").strip()
            if not instructions:
                raise ConfigError(f"skill '{name}' is missing instructions")
            skills[name] = Skill(
                name=name,
                description=str(raw.get("description") or ""),
                instructions=instructions,
                persona=raw.get("persona"),
                tools=[str(t) for t in (raw.get("tools") or [])],
            )
        if not personas:
            personas["default"] = Persona(
                "default", "You are Corvus, a precise and friendly terminal AI assistant."
            )
        return cls(personas, skills)

    @property
    def persona_names(self) -> list[str]:
        return sorted(self.personas)

    @property
    def skill_names(self) -> list[str]:
        return sorted(self.skills)

    def persona_dict(self) -> dict[str, dict[str, Any]]:
        return {name: persona.to_dict() for name, persona in self.personas.items()}

    def skill_dict(self) -> dict[str, dict[str, Any]]:
        return {name: skill.to_dict() for name, skill in self.skills.items()}

    def get_persona(self, name: str) -> Persona:
        try:
            return self.personas[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown persona '{name}' (available: {', '.join(self.persona_names)})"
            ) from exc

    def get_skill(self, name: str) -> Skill:
        try:
            return self.skills[name]
        except KeyError as exc:
            raise KeyError(
                f"unknown skill '{name}' (available: {', '.join(self.skill_names)})"
            ) from exc
