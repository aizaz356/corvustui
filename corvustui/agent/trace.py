"""Inspectable execution traces for every agent run."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TraceStep:
    index: int
    kind: str  # thought | action | final | error
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    decision: str = ""
    reason: str = ""
    error: str = ""
    duration: float = 0.0
    tokens: int = 0

    def summary(self) -> str:
        if self.kind == "final":
            return "final answer"
        if self.kind == "action":
            decision = f" [{self.decision}]" if self.decision else ""
            return f"{self.tool}{decision} ({self.duration:.2f}s)"
        return self.kind


@dataclass(slots=True)
class RunTrace:
    user: str
    provider: str = ""
    model: str = ""
    persona: str = "default"
    skill: str | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    steps: list[TraceStep] = field(default_factory=list)
    answer: str = ""
    error: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def duration(self) -> float:
        return (self.ended or time.time()) - self.started

    def add(self, step: TraceStep) -> TraceStep:
        self.steps.append(step)
        return step

    def finish(self, answer: str = "", error: str = "") -> RunTrace:
        self.ended = time.time()
        self.answer = answer or self.answer
        self.error = error or self.error
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user": self.user,
            "provider": self.provider,
            "model": self.model,
            "persona": self.persona,
            "skill": self.skill,
            "started": self.started,
            "ended": self.ended,
            "duration": self.duration,
            "answer": self.answer,
            "error": self.error,
            "steps": [asdict(s) for s in self.steps],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Trace {self.id}",
            "",
            f"- **User:** {self.user}",
            f"- **Provider:** {self.provider}:{self.model}",
            f"- **Persona / skill:** {self.persona} / {self.skill or '-'}",
            f"- **Duration:** {self.duration:.2f}s",
            "",
        ]
        for step in self.steps:
            lines.append(f"## Step {step.index} - {step.kind}")
            if step.thought:
                lines.append(f"**Thought:** {step.thought}")
            if step.tool:
                lines.append(f"**Tool:** `{step.tool}` {json.dumps(step.args, ensure_ascii=False)}")
            if step.decision:
                lines.append(f"**Safety:** {step.decision} ({step.reason})")
            if step.observation:
                lines.append("**Observation:**\n```\n" + step.observation[:2000] + "\n```")
            if step.error:
                lines.append(f"**Error:** {step.error}")
            lines.append("")
        lines.append("## Final answer")
        lines.append(self.answer or "(none)")
        return "\n".join(lines)

    def save(self, directory: Path | str) -> Path:
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
