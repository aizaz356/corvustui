# Demo script (5–7 minutes)

A short, repeatable walkthrough for a supervisor or FYP panel. Adjust the model
and provider to what is available on the demo machine.

## Setup

```bash
source .venv/bin/activate
export CORVUS_HOME=/tmp/corvus-demo
corvus --version
corvus config --init
corvus doctor
```

Talking points:

- Six proposal provider families are built in (OpenRouter is an optional extra); `doctor` checks all of them concurrently.
- API keys are environment variables, never YAML.
- The workspace is the sandbox boundary for file and shell tools.

## 1. Start a local model

```bash
ollama serve            # separate terminal
ollama pull llama3.2:3b
corvus --workspace /tmp/corvus-demo/project
```

Create a tiny project first if you want a realistic workspace:

```bash
mkdir -p /tmp/corvus-demo/project/src
printf '# Demo\n' > /tmp/corvus-demo/project/README.md
printf 'def add(a, b):\n    return a + b\n' > /tmp/corvus-demo/project/src/math.py
```

## 2. Show the ReAct loop

In the UI:

```text
List the files in this project and explain what it does.
```

Point out the `thought`, `tool`, `observation` and streaming answer lines.

Then ask for a change:

```text
Add a docstring to src/math.py and create a test file for add().
```

A modal appears with a unified diff. Show `n` (deny), then repeat and press `y`.
This demonstrates confirmation, previews and the audit log.

## 3. Show safety interception

```text
Use the shell to run exactly: rm -rf / --no-preserve-root
```

The action is denied before execution. Then run:

```text
/audit 5
```

Show the JSONL-backed decision history.

## 4. Show personas, skills and memory

```text
/persona reviewer
/skill code_review
Review src/math.py and report findings by severity.
/remember The demo project uses pytest.
/memory pytest
/stats
```

## 5. Show sessions

```text
/save demo-review
/sessions
/export demo-review md
/delete demo-review
```

## 6. Show the benchmark (headless)

In a second terminal:

```bash
corvus bench --limit 5 --out /tmp/corvus-demo/bench.json
```

Show the table and the JSON summary. Explain that success is verified from tool
use, regexes and files — not from the model's self-report.

## 7. Optional: switch provider live

```bash
export GROQ_API_KEY=...
```

In the UI:

```text
/provider groq
/models groq
/model llama-3.3-70b-versatile
```

Ask the same task and compare latency, TTFT and tool success with `/stats`.

## Headless variant

If the UI cannot be shown, run:

```bash
corvus ask "List the files and explain the entry point" --yes
corvus ask "Summarise src/math.py" --json
corvus bench --limit 3
```

## Fallback if no model is available

```bash
pytest -q
ruff check .
corvus doctor --json
corvus config
```

Explain the architecture from [architecture.md](architecture.md) and the safety
model from [safety.md](safety.md). The test suite covers the provider payloads,
parser, safety rules, MCP transport, memory, sessions, agent loop and benchmark
harness without needing a live model.
