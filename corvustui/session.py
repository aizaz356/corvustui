"""Named session persistence: save, restore, list, export and delete."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import home_dir
from .errors import SessionError
from .providers.base import Message

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _clean_name(name: str | None) -> str:
    if not name:
        return time.strftime("session-%Y%m%d-%H%M%S")
    cleaned = _SAFE_NAME.sub("-", name.strip()).strip("-.")
    if not cleaned or cleaned in (".", ".."):
        raise SessionError(f"invalid session name: {name!r}")
    return cleaned[:80]


@dataclass(slots=True)
class SessionMeta:
    name: str = ""
    title: str = ""
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    provider: str = ""
    model: str = ""
    persona: str = "default"
    skill: str | None = None
    workspace: str = ""
    messages: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionMeta:
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in allowed})

    def line(self) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.updated))
        title = f" - {self.title}" if self.title else ""
        return f"{self.name:<32} {when}  {self.messages:>3} msgs  {self.provider}{title}"


class SessionStore:
    """Stores sessions as JSON files under ``~/.corvustui/sessions``."""

    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory).expanduser() if directory else home_dir() / "sessions"
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.directory / f"{_clean_name(name)}.json"

    def save(
        self,
        history: list[Message],
        meta: dict[str, Any] | None = None,
        name: str | None = None,
        *,
        title: str | None = None,
    ) -> str:
        clean = _clean_name(name)
        path = self.directory / f"{clean}.json"
        existing: dict[str, Any] = {}
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8")).get("meta", {})
            except (json.JSONDecodeError, OSError):
                existing = {}
        now = time.time()
        payload_meta = {
            "name": clean,
            "title": title or (meta or {}).get("title") or existing.get("title", ""),
            "created": existing.get("created", now),
            "updated": now,
            "messages": len(history),
            **{k: v for k, v in (meta or {}).items() if k not in ("name", "created", "updated")},
        }
        payload = {
            "meta": payload_meta,
            "history": [m.to_dict() for m in history],
        }
        tmp = path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            raise SessionError(f"could not save session: {exc}") from exc
        return clean

    def load(self, name: str) -> tuple[list[Message], SessionMeta]:
        path = self._path(name)
        if not path.is_file():
            raise SessionError(f"session not found: {name}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise SessionError(f"could not read session '{name}': {exc}") from exc
        history = [Message.from_dict(m) for m in data.get("history", [])]
        meta = SessionMeta.from_dict(data.get("meta", {}))
        meta.name = meta.name or path.stem
        return history, meta

    def list(self) -> list[SessionMeta]:
        sessions: list[SessionMeta] = []
        for path in self.directory.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            meta = SessionMeta.from_dict(data.get("meta", {}))
            meta.name = meta.name or path.stem
            meta.messages = meta.messages or len(data.get("history", []))
            sessions.append(meta)
        return sorted(sessions, key=lambda m: m.updated, reverse=True)

    def names(self) -> list[str]:
        return [m.name for m in self.list()]

    def delete(self, name: str) -> bool:
        path = self._path(name)
        if not path.is_file():
            return False
        try:
            path.unlink()
        except OSError as exc:
            raise SessionError(f"could not delete session: {exc}") from exc
        return True

    def latest(self) -> str | None:
        sessions = self.list()
        return sessions[0].name if sessions else None

    def export(self, name: str, fmt: str = "md") -> Path:
        history, meta = self.load(name)
        if fmt not in ("md", "markdown", "json", "txt"):
            raise SessionError(f"unsupported export format: {fmt}")
        if fmt in ("json", "txt"):
            target = self.directory / f"{meta.name}.export.json"
            target.write_text(
                json.dumps({"meta": meta.to_dict(), "history": [m.to_dict() for m in history]},
                           indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return target
        lines = [
            f"# CorvusTUI session: {meta.title or meta.name}",
            "",
            f"- Saved: {time.strftime('%Y-%m-%d %H:%M', time.localtime(meta.updated))}",
            f"- Provider: {meta.provider}:{meta.model}",
            f"- Persona: {meta.persona} | Skill: {meta.skill or '-'}",
            f"- Messages: {len(history)}",
            "",
        ]
        for message in history:
            label = {"user": "User", "assistant": "Assistant", "system": "System"}.get(
                message.role, message.role.title()
            )
            lines.append(f"## {label}")
            lines.append("")
            lines.append(message.content)
            lines.append("")
        target = self.directory / f"{meta.name}.md"
        target.write_text("\n".join(lines), encoding="utf-8")
        return target


# ----------------------------------------------------------------------
# Module-level helpers (used by the UI and by older code)
# ----------------------------------------------------------------------
def store() -> SessionStore:
    """Return a store rooted at the current CorvusTUI home directory."""
    return SessionStore()


def _store() -> SessionStore:  # backwards-compatible private alias
    return store()


def save(history: list[Message], meta: dict[str, Any] | None = None,
         name: str | None = None) -> str:
    return _store().save(history, meta, name)


def load(name: str) -> tuple[list[Message], SessionMeta]:
    return _store().load(name)


def list_sessions() -> list[str]:
    return _store().names()


def export(name: str, fmt: str = "md") -> Path:
    return _store().export(name, fmt)
