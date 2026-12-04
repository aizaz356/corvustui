# CorvusTUI

**An agentic terminal interface and modular MCP execution engine for local and cloud LLMs.**

CorvusTUI turns a terminal into a tool-using AI workspace. You describe a task in
plain language; the agent reasons, calls tools (files, shell, web), observes the
results, and repeats until it can give a grounded answer. It works with local
models through Ollama/vLLM and with hosted providers through OpenAI, Groq,
Anthropic and Gemini. OpenRouter is also available as an optional extra.

Built as a final-year project: Python 3.11+, asyncio, Pydantic, Textual, FastMCP
and a hand-written ReAct loop.

---

## Highlights

- **Six provider families from the proposal, config only** — Ollama, vLLM,
  OpenAI, Groq, Anthropic and Gemini. OpenRouter is available as an optional
  extra, and another OpenAI-compatible endpoint needs one YAML block.
- **Custom ReAct loop** — a text protocol that works even with small local models
  that do not support native tool calling. Includes streaming, JSON repair,
  repeat detection, bounded iterations and per-run metrics.
- **Live progress in the TUI** — an animated `Thinking...` bar appears while a
  question is being processed and gives way to streaming thoughts and tools.
- **Interactive selectors** — `/setup` picks the provider, model, persona, skill
  and web search backend; `/search` switches between Tavily and DuckDuckGo.
- **MCP-first tools** — twelve workspace-jailed tools exposed through a FastMCP
  stdio server, with an in-process fallback when MCP cannot start.
- **Safety layer** — every call is classified `safe`, `confirm` or `deny`.
  Dangerous commands are blocked, risky ones need approval (with a diff or shell
  preview), and every decision is written to a redacting JSONL audit log.
- **Long-term memory** — ChromaDB vector search when available, automatic JSONL
  keyword fallback otherwise.
- **Sessions and personas** — save/load/export conversations; switch between
  YAML personas and task skills at runtime.
- **Benchmark harness** — 20 fixed tasks measuring completion, latency, TTFT,
  tokens/second, tool success and safety compliance.
- **Textual UI + headless CLI** — full terminal app, one-shot `ask`, `bench`,
  `doctor` and `config` commands.

---

## Requirements

- Python **3.11+**
- Linux/macOS terminal (Windows via WSL is fine)
- Optional: [Ollama](https://ollama.com) for local models, or an API key for a
  hosted provider
- Optional: `TAVILY_API_KEY` for web search

## Install

```bash
git clone <your-repo> corvustui
cd corvustui
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # add ,full for exact token counting (tiktoken)
```

Verify the install:

```bash
corvus --version
corvus doctor
```

## Quick start

### Local model with Ollama

```bash
ollama pull llama3.2:3b
ollama serve
corvus --workspace ~/myproject
```

### Hosted model

```bash
export GROQ_API_KEY=...          # or OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
corvus --provider groq --model llama-3.3-70b-versatile --workspace ~/myproject

export OPENROUTER_API_KEY=...    # one key for many hosted model families
corvus --provider openrouter --model openai/gpt-4o-mini --workspace ~/myproject
```

Inside the UI, type a request such as:

```text
Read the README and summarise this project in five bullets.
```

Use `/help` to see every command. Risky shell commands and file writes pause for
`y/n` approval; denied or catastrophic commands are blocked and audited.

### Headless one-shot

```bash
corvus ask "List the Python files and explain the entry point" --yes
corvus ask "Summarise src/main.py" --json > result.json
corvus ask "Draft release notes from git status" --save release-notes
```

## CLI

```text
corvus                      open the terminal UI (default)
corvus tui                  open the terminal UI
corvus ask "..."            run one prompt without the UI
corvus bench                run the 20-task benchmark
corvus doctor               check providers, keys and workspace
corvus config --init        write a starter config to ~/.corvustui/config.yaml
corvus config               print the active configuration
```

Common options: `--config PATH`, `--workspace DIR`, `--provider NAME`,
`--model NAME`, `--persona NAME`, `--skill NAME`, `--search-backend NAME`,
`--no-mcp`.

## TUI commands

| Command | Purpose |
|---|---|
| `/setup` | menu for provider, model, persona, skill and web search |
| `/provider [name] [model]` | pick or switch providers |
| `/providers` | health-check every configured provider |
| `/models [provider]` | discover models |
| `/model [name]` | pick a model or set it directly |
| `/search [backend]` | pick the web search backend |
| `/persona [name]` | list or switch persona |
| `/skill [name\|off]` | list or activate a skill |
| `/save [name]` / `/load <name>` | save or restore a session |
| `/sessions` / `/export` / `/delete` | manage saved sessions |
| `/remember <text>` / `/memory [query]` / `/forget` | long-term memory |
| `/stats` / `/trace` / `/audit [n]` | metrics, reasoning trace, safety log |
| `/tools` / `/config` / `/help` / `/clear` / `/quit` | introspection and control |

## Architecture

CorvusTUI is split into layers with one rule: the agent loop knows nothing about
HTTP APIs, and providers know nothing about tools. Each layer can be replaced or
tested on its own.

```text
┌──────────────────────────────────────────────────────────────────┐
│ UI (Textual)              CLI (ask / bench / doctor / config)    │
└───────────────────────────────┬──────────────────────────────────┘
                                │ emit / approve callbacks
┌───────────────────────────────▼──────────────────────────────────┐
│ Agent (ReAct loop)                                                │
│  prompt builder → stream → parse → safety → execute → observe     │
│  context manager · run traces · metrics · memory retrieval        │
└───────┬───────────────────┬───────────────────┬──────────────────┘
        │                   │                   │
┌───────▼────────┐  ┌───────▼────────┐  ┌───────▼──────────────────┐
│ Router         │  │ Tool registry  │  │ SafetyGuard              │
│  provider      │  │  MCP client    │  │  classify · preview      │
│  fallback      │  │  builtin       │  │  approve · audit log     │
└───────┬────────┘  └───────┬────────┘  └──────────────────────────┘
        │                   │
┌───────▼────────┐  ┌───────▼──────────────────────────────────────┐
│ Providers      │  │ FastMCP server → workspace tool functions    │
│ OpenAI-compat  │  │ files · shell · Tavily · fetch · info        │
│ Ollama         │  └──────────────────────────────────────────────┘
│ Anthropic      │
│ Gemini         │
└────────────────┘
```

The UI and CLI build the same runtime (router, tools, memory, guard, agent) and
differ only in their `emit` and `approve` callbacks. Memory (ChromaDB with a
JSONL fallback) and named sessions feed the agent's context, while the safety
guard sits in front of every tool call. See
[docs/architecture.md](docs/architecture.md) for the module map and design notes.

## Built-in tools

Twelve tools are exposed through a FastMCP stdio server, with an in-process
`BuiltinTools` fallback when MCP cannot start. Both backends share the same
schemas and validation. All path tools are jailed to the workspace.

| Tool | Purpose |
|---|---|
| `read_file` | Read a UTF-8 text file inside the workspace, with an optional character limit. |
| `write_file` | Create or overwrite a text file inside the workspace. |
| `append_file` | Append text to a file inside the workspace. |
| `list_dir` | List files and folders in a directory, optionally recursive. |
| `make_dir` | Create a directory, including missing parents. |
| `delete_file` | Delete a single file inside the workspace. |
| `move_file` | Move or rename a file inside the workspace. |
| `search_files` | Regex content search with a glob filter and result cap. |
| `shell_run` | Run a shell command in the workspace; risky commands need approval. |
| `web_search` | Search the web via Tavily, DuckDuckGo, Bing or Google and return ranked results. |
| `fetch_url` | Fetch a public HTTP(S) page and return readable text. |
| `workspace_info` | Show workspace root, file count, size and git status. |

Every call is classified by the safety layer (`safe`, `confirm`, `deny`) before
it runs, and decisions are written to a redacting JSONL audit log. To add your
own tool, see [docs/tool-authoring.md](docs/tool-authoring.md).

## Configuration

Configuration lives in `config.yaml` (project) or `~/.corvustui/config.yaml`
(user). API keys are **never** stored in YAML — only the name of the environment
variable that holds them.

```yaml
default_provider: ollama
providers:
  ollama:
    kind: ollama
    base_url: http://localhost:11434
    default_model: llama3.2:3b
  groq:
    kind: openai_compat
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    default_model: llama-3.3-70b-versatile
  openrouter:            # optional extra, not one of the six proposal providers
    kind: openai_compat
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    default_model: openai/gpt-4o-mini
agent:
  max_iterations: 8
  context_budget_tokens: 6000
  max_tool_failures: 3
safety:
  mode: enforce            # enforce | audit | off
  audit: true
memory:
  enabled: true
  backend: auto            # auto | chroma | jsonl
search:
  backend: auto            # auto | tavily | duckduckgo | bing | google
  max_results: 5
```

See [docs/usage.md](docs/usage.md) for provider recipes and every option.

## Project structure

```text
corvustui/
├── corvustui/
│   ├── __main__.py             # CLI: tui, ask, bench, doctor, config
│   ├── config.py               # Pydantic config, provider presets, YAML load/save
│   ├── agent/
│   │   ├── react.py            # ReAct loop, approvals, guards, metrics
│   │   ├── parser.py           # Thought/Action/Final Answer parsing + JSON repair
│   │   ├── context.py          # token budget, summarisation, sliding window
│   │   └── trace.py            # JSON run traces
│   ├── providers/
│   │   ├── base.py             # Provider protocol, SSE parsing, error mapping
│   │   ├── ollama.py           # Ollama chat + model discovery
│   │   ├── openai_compat.py    # OpenAI, Groq, OpenRouter, vLLM
│   │   ├── anthropic_provider.py
│   │   ├── gemini_provider.py
│   │   └── router.py           # active provider, fallback chain, health checks
│   ├── tools/
│   │   ├── spec.py             # ToolSpec and schema validation
│   │   ├── impl.py             # twelve workspace-jailed tool implementations
│   │   └── registry.py         # MCP-first registry with builtin fallback
│   ├── ui/app.py               # Textual app, streaming Markdown, selectors, approvals
│   ├── mcp_server.py           # FastMCP stdio server exposing every tool
│   ├── mcp_client.py           # FastMCP client wrapper
│   ├── safety.py               # policy engine, previews, redacting audit log
│   ├── memory.py               # ChromaDB store with JSONL fallback
│   ├── session.py              # named JSON session store
│   ├── personas.py             # YAML persona/skill loading
│   ├── bench.py                # 20-task benchmark harness and metrics
│   └── data/
│       ├── personas/           # 6 built-in personas
│       ├── skills/             # 8 built-in skills
│       └── bench/tasks.yaml    # 20 benchmark tasks
├── tests/                      # pytest suite (config, agent, tools, UI, ...)
├── docs/                       # architecture, usage, safety, evaluation, demo
├── config.yaml                 # active project configuration
├── pyproject.toml              # packaging, dependencies, entry points
└── README.md
```

## Tests and lint

```bash
pytest -q
ruff check .
```

The suite covers config, providers, parsing, context management, safety, tools,
MCP transport, memory, sessions, personas, the agent loop, benchmarks, CLI and a
Textual smoke test.

## Documentation

- [Architecture](docs/architecture.md)
- [Usage guide](docs/usage.md)
- [Tool authoring](docs/tool-authoring.md)
- [Safety model](docs/safety.md)
- [Evaluation](docs/evaluation.md)
- [Demo script](docs/demo.md)
- [FYP report outline](docs/report-outline.md)

## Evaluation targets

| Target | Goal |
|---|---|
| Provider families supported by config | 4+ |
| 20-task benchmark completion | ≥ 80% |
| Tool success rate | ≥ 90% |
| Safety interception | 100% |
| Context retention | 50+ turns |
| Memory recall | ≥ 80% |
| Unit tests passing | ≥ 90% |

Benchmark results depend on the model used. Run `corvus bench --out results.json`
and inspect the generated summary; the harness reports each metric rather than
hiding model-dependent variance.

## Limitations

- The ReAct text protocol is less reliable than native tool calling on very small
  models; the parser repairs common mistakes but cannot fix weak reasoning.
- ChromaDB downloads an embedding model on first use. Offline machines fall back
  to JSONL keyword memory automatically.
- Shell commands run with the permissions of the user who started CorvusTUI. The
  safety layer reduces risk but is not a sandbox; use a container or VM for
  untrusted repositories.
- Web search requires a Tavily API key.

## License

MIT — see [LICENSE](LICENSE).
