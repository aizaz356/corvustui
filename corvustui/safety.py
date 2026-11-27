"""Pre-execution safety layer: risk classification, confirmation and audit.

Every tool call is classified as ``safe``, ``confirm`` or ``deny``.  Safe calls
run immediately, confirm calls wait for the user, deny calls are blocked and
logged.  All decisions are written to an append-only JSONL audit log.
"""
from __future__ import annotations

import difflib
import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import SafetyCfg, home_dir

SAFE = "safe"
CONFIRM = "confirm"
DENY = "deny"

#: Catastrophic command patterns.  These are denied regardless of config.
DENY_RULES: list[tuple[str, str]] = [
    (r"\brm\s+(?:-\w+\s+)*-\w*[rR]\w*\s+(?:-\w+\s+)*(?:/\*?|~/?|\$HOME/?)(?:\s|$)",
     "recursive delete of root or home directory"),
    (r"\brm\s+(?:-\w+\s+)*-\w*[rR]\w*\s+/\s", "recursive delete of the filesystem root"),
    (r"\bmkfs(?:\.\w+)?\b", "formatting a filesystem"),
    (r"\bdd\b[^;|&]*\bof=/dev/", "raw write to a block device"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "fork bomb"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "power control"),
    (r"\binit\s+[06]\b", "power control"),
    (r">\s*/dev/(?:sd|nvme|disk|hd)", "overwriting a disk device"),
    (r"\bchmod\s+-R\s+\d+\s+/(?:\s|$)", "recursive chmod on the filesystem root"),
    (r"\bchown\s+-R\b[^;|&]*\s/(?:\s|$)", "recursive chown on the filesystem root"),
    (r">\s*/etc/(?:passwd|shadow|sudoers)", "overwriting a system authentication file"),
    (r"\b(?:shred|wipefs)\b[^;|&]*\s/dev/", "destroying a block device"),
]

#: Destructive-but-recoverable patterns that require explicit confirmation.
CONFIRM_RULES: list[tuple[str, str]] = [
    (r"\bsudo\b", "uses elevated privileges"),
    (r"\brm\b", "deletes files"),
    (r"\b(?:mv|cp)\b", "moves or copies files"),
    (r"\b(?:chmod|chown|chattr)\b", "changes permissions or ownership"),
    (r"\b(?:curl|wget)\b[^|]*\|\s*(?:sh|bash|zsh|python|perl)", "pipes a download into an interpreter"),
    (r"\b(?:pip|pip3|apt|apt-get|dnf|yum|pacman|brew|npm|pnpm|yarn|cargo|gem)\s+"
     r"(?:install|remove|uninstall|upgrade|update|add)\b", "changes installed packages"),
    (r"\bgit\s+(?:push|reset|clean|checkout|rebase|merge|stash\s+drop)\b", "modifies git state"),
    (r"\b(?:kill|pkill|killall)\b", "terminates processes"),
    (r"\bfind\b[^;|&]*-delete\b", "deletes files found by find"),
    (r"\b(?:truncate|shred)\b", "destroys file contents"),
    (r"\bsystemctl\b", "controls system services"),
    (r"\bdocker\b", "controls containers"),
    (r"\b(?:curl|wget)\b", "fetches from the network"),
    (r"\bpython[0-9.]*\s+-c\b", "executes inline Python"),
    (r"\b(?:eval|exec)\b", "evaluates dynamic code"),
    (r"\b(?:base64|xxd)\b[^|]*\|\s*(?:sh|bash|python)", "decodes and executes data"),
    (r"\b(?:nc|netcat|ncat|telnet)\b", "opens a raw network connection"),
    (r"(?:/etc/(?:shadow|sudoers|passwd)|\.ssh/|\.aws/|\.gnupg/|id_rsa|id_ed25519|\.env\b)",
     "accesses sensitive credentials or system files"),
]

#: First tokens that are read-only and safe to run without confirmation.
SAFE_COMMANDS = {
    "ls", "cat", "pwd", "echo", "grep", "egrep", "fgrep", "head", "tail", "wc",
    "whoami", "id", "date", "tree", "which", "whereis", "uname", "df", "du",
    "stat", "file", "diff", "sort", "uniq", "cut", "tr", "basename", "dirname",
    "realpath", "readlink", "printenv", "locale", "cal", "free", "uptime",
    "hostname", "nproc", "lscpu", "lsblk", "find", "rg", "fd", "bat", "less",
}

SAFE_PREFIXES = (
    "git status", "git log", "git diff", "git show", "git branch",
    "git remote", "git tag", "git blame", "git rev-parse",
    "python --version", "python3 --version", "node --version",
    "npm --version", "pip --version", "pip3 --version", "cargo --version",
    "go version", "java -version", "rustc --version",
)

SHELL_META = re.compile(r"[;&|><`]|\$\(|\|\|")

PATH_TOOLS = {
    "read_file": ("path",),
    "write_file": ("path",),
    "append_file": ("path",),
    "list_dir": ("path",),
    "make_dir": ("path",),
    "delete_file": ("path",),
    "move_file": ("src", "dst"),
    "search_files": ("path",),
}

CONFIRM_TOOLS = {
    "write_file": "writes a file",
    "append_file": "appends to a file",
    "delete_file": "deletes a file",
    "move_file": "moves or renames a file",
}

SAFE_TOOLS = {
    "read_file", "list_dir", "search_files", "workspace_info", "web_search",
    "fetch_url", "make_dir",
}


@dataclass(slots=True)
class Decision:
    level: str  # safe | confirm | deny
    reason: str = ""
    rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.level == SAFE

    @property
    def blocked(self) -> bool:
        return self.level == DENY

    @property
    def needs_approval(self) -> bool:
        return self.level == CONFIRM


@dataclass(slots=True)
class AuditEntry:
    timestamp: str
    session: str
    tool: str
    args: dict[str, Any]
    decision: str
    reason: str = ""
    approved: bool | None = None
    executed: bool = False
    error: str = ""


class AuditLog:
    """Append-only JSONL audit trail with a small in-memory tail."""

    def __init__(self, path: Path | str, enabled: bool = True) -> None:
        self.path = Path(path).expanduser()
        self.enabled = enabled
        self._lock = threading.Lock()
        self._tail: list[AuditEntry] = []
        self._max_tail = 500
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: AuditEntry) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._tail.append(entry)
            if len(self._tail) > self._max_tail:
                self._tail = self._tail[-self._max_tail:]
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
            except OSError:
                pass

    def entries(self, limit: int = 50) -> list[AuditEntry]:
        if self._tail:
            return self._tail[-limit:]
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        out = []
        for line in lines:
            try:
                out.append(AuditEntry(**json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                continue
        return out

    def summary(self, limit: int = 10) -> str:
        entries = self.entries(limit)
        if not entries:
            return "No audited tool calls yet."
        lines = []
        for entry in entries:
            approval = "" if entry.approved is None else (" approved" if entry.approved else " denied")
            lines.append(
                f"{entry.timestamp[11:19]}  {entry.decision:<7} {entry.tool}{approval}"
                + (f"  ({entry.reason})" if entry.reason else "")
            )
        return "\n".join(lines)


def _redact(args: dict[str, Any]) -> dict[str, Any]:
    secret_keys = ("key", "token", "secret", "password", "passwd", "auth")
    out = {}
    for key, value in (args or {}).items():
        if any(word in key.lower() for word in secret_keys):
            out[key] = "***"
        elif isinstance(value, str) and len(value) > 500:
            out[key] = value[:500] + "..."
        else:
            out[key] = value
    return out


class SafetyGuard:
    """Policy engine evaluated before every tool call."""

    def __init__(
        self,
        cfg: SafetyCfg | None = None,
        workspace: str = ".",
        *,
        audit: AuditLog | None = None,
        session_id: str = "local",
    ) -> None:
        self.cfg = cfg or SafetyCfg()
        self.workspace = Path(workspace).expanduser().resolve()
        self.session_id = session_id
        self.audit = audit or AuditLog(
            home_dir() / (self.cfg.audit_log or "audit.jsonl"), enabled=self.cfg.audit
        )

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def _inside_workspace(self, path: str) -> bool:
        try:
            raw = Path(path).expanduser()
            full = raw.resolve() if raw.is_absolute() else (self.workspace / raw).resolve()
            full.relative_to(self.workspace)
            return True
        except (ValueError, OSError):
            return False

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def check(self, tool: str, args: dict[str, Any] | None = None) -> Decision:
        decision = self._check(tool, args or {})
        if (
            decision.level == SAFE
            and self.cfg.mode != "off"
            and not self.cfg.auto_approve_safe
        ):
            return Decision(CONFIRM, "auto-approve-safe is disabled", "policy")
        return decision

    def _check(self, tool: str, args: dict[str, Any]) -> Decision:
        if self.cfg.mode == "off":
            return Decision(SAFE, "safety layer disabled")

        # Workspace jail applies even in audit mode.
        for key in PATH_TOOLS.get(tool, ()):
            value = args.get(key)
            if isinstance(value, str) and value and self.cfg.workspace_only:
                if not self._inside_workspace(value):
                    return Decision(DENY, f"path '{value}' escapes the workspace", "workspace")

        if tool == "shell_run":
            return self.check_command(str(args.get("command", "")))

        if tool in CONFIRM_TOOLS:
            return Decision(CONFIRM, CONFIRM_TOOLS[tool], "tool")

        if tool in SAFE_TOOLS:
            return Decision(SAFE, "read-only tool", "tool")

        # Unknown tools are deny-by-default in enforce mode.
        if self.cfg.mode == "enforce":
            return Decision(CONFIRM, f"unknown tool '{tool}' requires approval", "unknown")
        return Decision(SAFE, "audit mode")

    def check_command(self, command: str) -> Decision:
        cmd = (command or "").strip()
        if not cmd:
            return Decision(DENY, "empty command", "empty")
        for pattern, reason in DENY_RULES:
            if re.search(pattern, cmd):
                return Decision(DENY, reason, pattern)
        for pattern in self.cfg.deny:
            if re.search(pattern, cmd):
                return Decision(DENY, "matches configured deny rule", pattern)
        for pattern, reason in CONFIRM_RULES:
            if re.search(pattern, cmd):
                return Decision(CONFIRM, reason, pattern)
        for pattern in self.cfg.confirm:
            if re.search(pattern, cmd):
                return Decision(CONFIRM, "matches configured confirm rule", pattern)
        for prefix in self.cfg.allow:
            if cmd == prefix or cmd.startswith(prefix + " "):
                return Decision(SAFE, "matches configured allow rule", prefix)
        if SHELL_META.search(cmd):
            return Decision(CONFIRM, "uses shell operators (pipe/redirect/chain)", "shell-meta")
        first = cmd.split()[0]
        if first in SAFE_COMMANDS:
            return Decision(SAFE, "read-only command", first)
        if any(cmd == prefix or cmd.startswith(prefix + " ") for prefix in SAFE_PREFIXES):
            return Decision(SAFE, "read-only command", "prefix")
        return Decision(CONFIRM, "command is not on the read-only allowlist", "default")

    # ------------------------------------------------------------------
    # Presentation & auditing
    # ------------------------------------------------------------------
    def preview(self, tool: str, args: dict[str, Any] | None = None) -> str:
        args = args or {}
        if tool == "shell_run":
            return f"$ {args.get('command', '')}"
        if tool in ("write_file", "append_file"):
            path = str(args.get("path", ""))
            new = str(args.get("content", ""))
            target = (self.workspace / path).resolve() if not Path(path).is_absolute() else Path(path)
            old = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            if tool == "append_file":
                new = old + new
            diff = difflib.unified_diff(
                old.splitlines(), new.splitlines(),
                fromfile=f"a/{path}", tofile=f"b/{path}", lineterm="",
            )
            return "\n".join(diff) or "(no changes)"
        if tool == "delete_file":
            return f"delete {args.get('path', '')}"
        if tool == "move_file":
            return f"mv {args.get('src', '')} -> {args.get('dst', '')}"
        return json.dumps(args, indent=2, ensure_ascii=False, default=str)

    def log(
        self,
        tool: str,
        args: dict[str, Any],
        decision: Decision,
        *,
        approved: bool | None = None,
        executed: bool = False,
        error: str = "",
    ) -> None:
        self.audit.record(
            AuditEntry(
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                session=self.session_id,
                tool=tool,
                args=_redact(args),
                decision=decision.level,
                reason=decision.reason,
                approved=approved,
                executed=executed,
                error=error,
            )
        )

    def audit_summary(self, limit: int = 10) -> str:
        return self.audit.summary(limit)
