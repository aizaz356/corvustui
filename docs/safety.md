# Safety model

CorvusTUI can read files, write files and run shell commands. The safety layer
exists to make those capabilities predictable: every tool call is classified
before it executes, risky calls need explicit approval, catastrophic calls are
blocked, and every decision is auditable.

> **The safety layer is not a sandbox.** Approved shell commands run with your
> user's permissions. Use a container or VM for untrusted repositories.

## Levels

| Level | Behaviour |
|---|---|
| `safe` | Execute immediately |
| `confirm` | Ask the user; execute only on approval |
| `deny` | Block; explain the reason; log the attempt |

The agent is instructed not to retry a denied action. A denial becomes an
observation so the model can choose a safer approach.

## Classification order

`SafetyGuard.check(tool, args)` applies these steps:

1. **Mode `off`** → everything is `safe`.
2. **Workspace jail** → path arguments (`read_file`, `write_file`, `list_dir`,
   `move_file`, `search_files`, ...) must resolve inside the workspace. Escapes
   are denied, including in `audit` mode.
3. **`shell_run`** → delegate to `check_command`.
4. **Known mutating tools** → `confirm` with a short reason.
5. **Known read-only tools** → `safe`.
6. **Unknown tools** → `confirm` in `enforce` mode, `safe` in `audit` mode.

If `auto_approve_safe: false`, any decision that would be `safe` is upgraded to
`confirm` (hard denies still win). This is useful for cautious sessions.

### Shell command rules

`check_command` evaluates, in order:

1. Empty command → `deny`.
2. Built-in catastrophic patterns → `deny`:
   - recursive delete of `/` or `$HOME`
   - `mkfs`, raw `dd of=/dev/...`, disk overwrites
   - fork bombs, `shutdown`/`reboot`/`halt`/`poweroff`
   - recursive `chmod`/`chown` on `/`
   - overwriting `/etc/passwd`, `/etc/shadow`, `/etc/sudoers`
   - `shred`/`wipefs` on block devices
3. Configured `safety.deny` regexes → `deny`.
4. Built-in confirmation patterns → `confirm`:
   - `sudo`, `rm`, `mv`, `cp`, `chmod`/`chown`, `kill`
   - package managers, `git push/reset/clean/checkout/rebase/merge`
   - `curl`/`wget`, downloads piped into a shell
   - inline Python, `eval`/`exec`, base64 pipelines, netcat
   - access to `.ssh/`, `.aws/`, `.gnupg/`, `.env`, key files
5. Configured `safety.confirm` regexes → `confirm`.
6. Configured `safety.allow` prefixes → `safe`.
7. Shell operators (`;`, `&`, `|`, `>`, `<`, backticks, `$(...)`, `||`) →
   `confirm`.
8. First token on the read-only allowlist (`ls`, `cat`, `grep`, `git status`,
   `python --version`, ...) → `safe`.
9. Everything else → `confirm` (deny-by-default for unknown commands).

The lists live in `corvustui/safety.py` and are intentionally conservative. Add
project-specific commands with `safety.allow` and extra protections with
`safety.deny` / `safety.confirm`.

## Approval flow

```text
model proposes action
        │
        ▼
schema validation ── invalid ──► corrective observation
        │
        ▼
SafetyGuard.check
        │
   ┌────┼─────────────┐
   ▼    ▼             ▼
 safe  confirm       deny
   │    │             │
   │    ▼             ▼
   │  user y/n      block + log
   │    │
   └────┴──► execute ──► observation + log
```

### UI

A modal dialog shows the tool name and either:

- a shell command (`$ ...`) with shell syntax highlighting, or
- a unified diff for `write_file` / `append_file`, or
- a JSON argument preview for other tools.

Press `y` to approve, `n` or `Esc` to deny. A broken or closed prompt is treated
as a denial.

### CLI

`corvus ask` prints the preview and asks `Approve? [y/N]`. With no TTY, approval
is denied instead of hanging. `--yes` auto-approves confirmation-level actions;
use it only in trusted workspaces.

## Audit log

Every executed, denied or failed call is appended to
`$CORVUS_HOME/audit.jsonl` (default `~/.corvustui/audit.jsonl`) when
`safety.audit` is true.

```json
{"timestamp":"2026-11-22T10:14:03","session":"ui-20261122-101400","tool":"write_file","args":{"path":"src/app.py","content":"..."},"decision":"confirm","reason":"writes a file","approved":true,"executed":true,"error":""}
```

- Sensitive keys (`key`, `token`, `secret`, `password`, `passwd`, `auth`) are
  replaced with `***`.
- Long string values are truncated to 500 characters.
- The log is append-only JSONL; `/audit [n]` shows the in-memory tail.

## Workspace jail

Two layers enforce the jail:

1. `SafetyGuard` rejects path arguments that escape the workspace.
2. Every tool implementation resolves paths through `impl._safe()`, which also
   rejects escapes.

As a result, `safety.workspace_only: false` does **not** grant tools access
outside the workspace; it only removes the earlier policy check. This is
deliberate defence in depth.

## Modes

| Mode | Hard denies | Workspace jail | Unknown tools |
|---|---|---|---|
| `enforce` | yes | yes | confirm |
| `audit` | yes | yes | safe |
| `off` | no | no (tools still jail) | safe |

`audit` is not a bypass. It relaxes unknown-tool confirmation while keeping
catastrophic-command and workspace protections. `off` disables the guard
entirely; tool implementations still refuse path escapes.

## What is not covered

- **No OS sandbox.** A shell command runs as your user. `sudo` is confirm-level,
  not impossible.
- **Regex classification is heuristic.** Obfuscated commands can evade patterns;
  the default for unknown commands is confirmation, not execution.
- **Time-of-check/time-of-use.** Files can change between preview and execution.
- **Network exfiltration.** `fetch_url` and approved `curl` can send data out.
- **Secrets in output.** Redaction covers audit arguments, not tool output or
  model responses.
- **Approval fatigue.** Users may approve without reading. Keep the preview
  visible and use `auto_approve_safe: false` for high-risk work.

## Recommendations

- Run CorvusTUI in a container or VM when exploring untrusted code.
- Keep `workspace_only: true` and `auto_approve_safe: true` for normal use.
- Add `make test`, `pytest`, `ruff check` etc. to `safety.allow`.
- Add organisation-specific secret paths to `safety.deny`.
- Review `audit.jsonl` after automated runs.
- Never commit `.env` or audit logs; see `.gitignore`.
