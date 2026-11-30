# Usage guide

## 1. Install

```bash
cd corvustui
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`.[dev]` adds pytest and ruff. `.[full]` adds `tiktoken` for exact token counts;
without it CorvusTUI estimates tokens from character length.

Check the installation:

```bash
corvus --version
corvus doctor
```

## 2. Choose a provider

### Ollama (local, no API key)

```bash
ollama serve
ollama pull llama3.2:3b
corvus
```

The default config points at `http://localhost:11434` with `llama3.2:3b`.

### vLLM or another OpenAI-compatible server

```yaml
providers:
  vllm:
    kind: openai_compat
    base_url: http://localhost:8000/v1
    default_model: meta-llama/Llama-3.1-8B-Instruct
default_provider: vllm
```

Start vLLM with its OpenAI-compatible server, then run `corvus`.

### OpenAI / Groq

```bash
export OPENAI_API_KEY=...
corvus --provider openai --model gpt-4o-mini

export GROQ_API_KEY=...
corvus --provider groq --model llama-3.3-70b-versatile
```

### Anthropic

```bash
export ANTHROPIC_API_KEY=...
corvus --provider anthropic --model claude-sonnet-4-5
```

### Gemini

```bash
export GEMINI_API_KEY=...
corvus --provider gemini --model gemini-2.5-flash
```

### OpenRouter (optional extra)

OpenRouter is not one of the six providers in the proposal, but it is included
as an optional extra. It exposes many vendors' models behind one
OpenAI-compatible API and one key. The preset is already configured:

```bash
export OPENROUTER_API_KEY=...
corvus --provider openrouter --model openai/gpt-4o-mini
corvus --provider openrouter --model anthropic/claude-sonnet-4.5
```

Use `/models openrouter` in the UI (or `corvus doctor --json`) to see the live
model list. OpenRouter model IDs use the `vendor/model` form.

### Add a custom provider

Any OpenAI-compatible endpoint works:

```yaml
providers:
  my-server:
    kind: openai_compat
    base_url: https://llm.example.com/v1
    api_key_env: MY_SERVER_KEY
    default_model: my-model
    temperature: 0.2
    max_tokens: 4096
    timeout: 120
    fallbacks: [groq]
```

API keys are read from the environment variable named by `api_key_env`. They are
never written to the YAML.

## 3. Configuration

CorvusTUI searches for configuration in this order:

1. `--config PATH`
2. `$CORVUS_CONFIG`
3. `./config.yaml`
4. `./corvus.yaml`
5. `~/.corvustui/config.yaml`
6. Built-in defaults

Create a user config:

```bash
corvus config --init
corvus config                 # print the active configuration
```

Important options:

```yaml
agent:
  max_iterations: 8            # hard cap on ReAct steps
  context_budget_tokens: 6000  # prompt + history budget
  keep_last_messages: 6        # turns kept verbatim before summarising
  request_timeout: 120         # seconds per model request
  tool_timeout: 60             # seconds per tool call
  max_tool_failures: 3         # consecutive failures before stopping
  max_observation_chars: 6000  # tool output cap sent back to the model
  summarize: true

safety:
  mode: enforce                # enforce | audit | off
  workspace_only: true
  auto_approve_safe: true
  allow: []                    # extra safe command prefixes
  deny: []                     # extra deny regexes
  confirm: []                  # extra confirm regexes
  audit: true
  audit_log: audit.jsonl

memory:
  enabled: true
  backend: auto                # auto | chroma | jsonl
  top_k: 3
  auto_store: true
  min_query_chars: 12

search:
  backend: auto                # auto | tavily | duckduckgo | bing | google
  max_results: 5
  tavily_api_key_env: TAVILY_API_KEY
  tavily_search_depth: basic   # basic | advanced

ui:
  theme: textual-dark
  show_thoughts: true
  show_observations: true
  stream_markdown: true
```

### Environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | OpenAI provider |
| `GROQ_API_KEY` | Groq provider |
| `ANTHROPIC_API_KEY` | Anthropic provider |
| `GEMINI_API_KEY` | Gemini provider |
| `OPENROUTER_API_KEY` | OpenRouter provider |
| `TAVILY_API_KEY` | `web_search` tool |
| `CORVUS_HOME` | State directory (default `~/.corvustui`) |
| `CORVUS_CONFIG` | Config file path |
| `CORVUS_NO_MCP` | `1` forces the in-process tool fallback |
| `CORVUS_SHELL_DISABLED` | `1` disables `shell_run` entirely |

Use `.env.example` as a checklist; load it with your shell or a tool such as
`direnv`. CorvusTUI itself does not read `.env` files.

### Web search

The proposal specifies **Tavily** for LLM-ready web search. Set the key and the
`auto` backend will use Tavily:

```bash
export TAVILY_API_KEY=tvly-...
```

```yaml
search:
  backend: tavily        # auto | tavily | duckduckgo | bing | google
  max_results: 5
```

- `auto` (default) uses Tavily when `TAVILY_API_KEY` is set, otherwise
  DuckDuckGo, so the tool still works offline / without a key.
- `duckduckgo`, `bing` and `google` need no key.
- Override per run with `corvus --search-backend tavily`.
- In the UI use `/search` (menu) or `/search tavily`.

## 4. Terminal UI

```bash
corvus --workspace ~/projects/myapp
corvus --provider groq --persona coder --skill tests
```

Type a request and press Enter. As soon as the question is submitted an animated
`Thinking...` bar appears above the status line; it disappears when the first
token, thought, tool call or observation arrives. Run `/setup` to open a menu for
the provider, model, persona, skill and web search backend. While the agent works
you will see:

- `thought` lines — the model's reasoning
- `tool` lines — the action and arguments
- `observation` lines — the tool result
- `safety` lines — confirm/deny decisions
- a streaming Markdown answer

Risky operations open a modal with a shell preview or unified diff. Press `y` to
approve or `n`/`Esc` to deny. `Ctrl+C` quits, `Ctrl+L` clears, `F1` shows help.

### Commands

| Command | Example | Purpose |
|---|---|---|
| `/setup` | `/setup` | menu for provider, model, persona, skill and web search |
| `/provider` | `/provider groq` | pick or switch provider |
| `/providers` | `/providers` | concurrent health checks |
| `/models` | `/models ollama` | discover models |
| `/model` | `/model` | pick a model from the discovered list |
| `/search` | `/search tavily` | pick the web search backend |
| `/persona` | `/persona reviewer` | switch persona |
| `/skill` | `/skill debug` | activate a skill (`off` to clear) |
| `/save` | `/save refactor-auth` | save the session |
| `/load` | `/load refactor-auth` | restore a session |
| `/sessions` | `/sessions` | list sessions |
| `/export` | `/export refactor-auth md` | export Markdown or JSON |
| `/delete` | `/delete refactor-auth` | delete a session |
| `/remember` | `/remember We use pytest` | store a fact |
| `/memory` | `/memory auth flow` | search memory |
| `/forget` | `/forget` | wipe memory |
| `/stats` | `/stats` | latency, TTFT, TPS, tool success |
| `/trace` | `/trace` | last run's step-by-step trace |
| `/audit` | `/audit 20` | recent safety decisions |
| `/tools` | `/tools` | available tools and backend |
| `/config` | `/config` | active configuration |
| `/clear` | `/clear` | clear the conversation |
| `/quit` | `/quit` | exit |

## 5. Headless CLI

### One-shot ask

```bash
corvus ask "List the files and explain the entry point" --yes
corvus ask "Review src/app.py for bugs" --persona reviewer --yes
corvus ask "Summarise the repo" --json > summary.json
corvus ask "Draft release notes" --save release-notes
```

- `--yes` auto-approves confirmation prompts. Use it only in trusted workspaces.
- Without a TTY, confirmation prompts are denied rather than hanging.
- `--json` prints the answer, provider, model, metrics and trace as JSON.
- `--save NAME` stores the conversation as a session.

### Doctor

```bash
corvus doctor
corvus doctor --json
```

Checks every configured provider, reports missing API keys and workspace
problems. Exit code is `0` if at least one provider is healthy.

### Benchmark

```bash
corvus bench --limit 5
corvus bench --out results.json
corvus bench --interactive          # ask before confirm-level actions
```

See [evaluation.md](evaluation.md).

### MCP server standalone

```bash
CORVUS_WORKSPACE=~/myproject corvus-mcp
```

This runs the FastMCP stdio server. It is normally spawned automatically by the
agent; run it directly only when integrating another MCP client.

## 6. Personas and skills

Built-in personas: `default`, `coder`, `reviewer`, `devops`, `researcher`,
`tutor`.

Built-in skills: `code_review`, `debug`, `project_setup`, `refactor`,
`release_notes`, `research`, `summarize_repo`, `tests`.

Add your own by creating YAML files in `~/.corvustui/personas/` or
`~/.corvustui/skills/`. User files override packaged files with the same name.

```yaml
# ~/.corvustui/personas/reviewer.yaml
name: reviewer
description: Strict code reviewer
system: |
  You are Corvus in code-review mode. Read files before commenting.
  Report findings by severity with file and line references.
```

```yaml
# ~/.corvustui/skills/tests.yaml
name: tests
description: Write focused tests
instructions: |
  1. Read the module and identify public behaviour.
  2. Cover happy path, boundaries, invalid input and errors.
  3. Run the tests and report the exact command and result.
```

## 7. Sessions and memory

State is stored under `$CORVUS_HOME` (default `~/.corvustui`):

```text
~/.corvustui/
├── config.yaml
├── audit.jsonl
├── metrics.jsonl
├── memory/
│   ├── memory.jsonl
│   └── chroma/            # when ChromaDB is available
├── sessions/
│   └── <name>.json
├── traces/
│   └── <timestamp>.json
└── bench-results/
```

Sessions are plain JSON and can be exported to Markdown. Memory is deduplicated
by content hash and scored by relevance plus recency in the JSONL backend.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `cannot reach Ollama ... is it running?` | Start `ollama serve`; check `base_url` |
| `HTTP 401` / `missing ..._API_KEY` | Export the key named by `api_key_env` |
| UI shows `MCP unavailable ...` | The builtin fallback is active; check the reason, or force it with `--no-mcp` |
| `pytest` cannot import `corvustui` | Activate the venv or `pip install -e .` |
| `.venv/bin/pip: bad interpreter` after moving the project | Recreate the venv, or use `python -m pip` |
| Chroma downloads a model on first run | Expected; offline machines fall back to JSONL |
| Approval prompt never appears in CI | Use `--yes`, or run interactively |
| Web search says Tavily key missing | `export TAVILY_API_KEY=...` |
| Model ignores the protocol | Use a stronger model, lower temperature, or `/provider` to switch |

For deeper internals see [architecture.md](architecture.md).
