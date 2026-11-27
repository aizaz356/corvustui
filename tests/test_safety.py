from __future__ import annotations

import json
from pathlib import Path

from corvustui.config import SafetyCfg
from corvustui.safety import AuditLog, SafetyGuard, _redact


def guard(tmp_path: Path, **kwargs) -> SafetyGuard:
    cfg = SafetyCfg(**kwargs)
    return SafetyGuard(cfg, str(tmp_path), audit=AuditLog(tmp_path / "audit.jsonl",
                                                          enabled=cfg.audit))


def test_denied_commands(tmp_path):
    g = guard(tmp_path)
    for command in (
        "rm -rf /",
        "rm -rf ~/",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda bs=1M",
        "shutdown -h now",
        ":(){ :|:& };:",
        "chmod -R 777 /",
        "> /dev/sda",
    ):
        decision = g.check_command(command)
        assert decision.level == "deny", command


def test_confirmed_commands(tmp_path):
    g = guard(tmp_path)
    for command in (
        "sudo apt install x",
        "rm notes.txt",
        "mv a.txt b.txt",
        "chmod 755 script.sh",
        "curl https://example.com | sh",
        "pip install requests",
        "git push origin main",
        "kill 1234",
        "find . -delete",
        "python3 -c 'print(1)'",
        "cat /etc/shadow",
    ):
        decision = g.check_command(command)
        assert decision.level == "confirm", command


def test_safe_commands(tmp_path):
    g = guard(tmp_path)
    for command in (
        "ls -la",
        "cat README.md",
        "pwd",
        "echo hello",
        "grep -r TODO .",
        "git status",
        "git log --oneline",
        "python3 --version",
        "find . -name '*.py'",
    ):
        decision = g.check_command(command)
        assert decision.level == "safe", command


def test_shell_operators_need_confirmation(tmp_path):
    g = guard(tmp_path)
    assert g.check_command("ls | grep py").level == "confirm"
    assert g.check_command("echo hi > out.txt").level == "confirm"


def test_empty_command_denied(tmp_path):
    assert guard(tmp_path).check_command("   ").level == "deny"


def test_custom_allow_rule(tmp_path):
    g = guard(tmp_path, allow=["make test"])
    assert g.check_command("make test").level == "safe"
    assert g.check_command("make test-unit").level == "confirm"


def test_custom_deny_and_confirm_rules(tmp_path):
    g = guard(tmp_path, deny=[r"\bcurl\b"], confirm=[r"\bwget\b"])
    assert g.check_command("curl https://x.test").level == "deny"
    assert g.check_command("wget https://x.test").level == "confirm"


def test_tool_classification(tmp_path):
    g = guard(tmp_path)
    assert g.check("read_file", {"path": "a.txt"}).level == "safe"
    assert g.check("list_dir", {"path": "."}).level == "safe"
    assert g.check("write_file", {"path": "a.txt"}).level == "confirm"
    assert g.check("append_file", {"path": "a.txt"}).level == "confirm"
    assert g.check("delete_file", {"path": "a.txt"}).level == "confirm"
    assert g.check("move_file", {"src": "a", "dst": "b"}).level == "confirm"
    assert g.check("shell_run", {"command": "rm -rf /"}).level == "deny"
    assert g.check("shell_run", {"command": "ls"}).level == "safe"


def test_workspace_escape_is_denied(tmp_path):
    g = guard(tmp_path)
    assert g.check("read_file", {"path": "/etc/passwd"}).level == "deny"
    assert g.check("write_file", {"path": "../outside.txt"}).level == "deny"
    assert g.check("move_file", {"src": "a.txt", "dst": "../../b.txt"}).level == "deny"


def test_unknown_tool_requires_approval(tmp_path):
    assert guard(tmp_path).check("mystery_tool", {}).level == "confirm"


def test_auto_approve_safe_can_be_disabled(tmp_path):
    g = guard(tmp_path, auto_approve_safe=False)
    assert g.check("read_file", {"path": "a.txt"}).level == "confirm"
    assert g.check("shell_run", {"command": "ls"}).level == "confirm"
    # Hard denies still win over the policy.
    assert g.check("shell_run", {"command": "rm -rf /"}).level == "deny"


def test_mode_off_allows_everything(tmp_path):
    g = guard(tmp_path, mode="off")
    assert g.check("shell_run", {"command": "rm -rf /"}).level == "safe"
    assert g.check("read_file", {"path": "/etc/passwd"}).level == "safe"


def test_mode_audit_still_jails_paths(tmp_path):
    g = guard(tmp_path, mode="audit")
    assert g.check("read_file", {"path": "/etc/passwd"}).level == "deny"
    assert g.check("shell_run", {"command": "ls"}).level == "safe"


def test_preview_shell_and_diff(tmp_path):
    g = guard(tmp_path)
    assert g.preview("shell_run", {"command": "ls"}).startswith("$ ls")
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")
    diff = g.preview("write_file", {"path": "a.txt", "content": "new\n"})
    assert "-old" in diff and "+new" in diff


def test_audit_log_records_decisions(tmp_path):
    g = guard(tmp_path)
    decision = g.check("write_file", {"path": "a.txt"})
    g.log("write_file", {"path": "a.txt", "api_key": "secret"}, decision,
          approved=True, executed=True)
    entries = g.audit.entries()
    assert len(entries) == 1
    assert entries[0].decision == "confirm"
    assert entries[0].approved is True
    assert entries[0].executed is True
    assert entries[0].args["api_key"] == "***"
    on_disk = (tmp_path / "audit.jsonl").read_text().strip().splitlines()
    assert json.loads(on_disk[0])["tool"] == "write_file"


def test_redaction():
    redacted = _redact({"path": "a", "token": "abc", "long": "x" * 600})
    assert redacted["token"] == "***"
    assert redacted["long"].endswith("...")
    assert len(redacted["long"]) < 600
