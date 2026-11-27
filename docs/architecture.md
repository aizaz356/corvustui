# Architecture

CorvusTUI is organised as a small set of layers with one rule: the agent loop
knows nothing about HTTP APIs, and providers know nothing about tools. Each layer
can be replaced or tested in isolation.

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

## Module map

| Path | Responsibility |
|---|---|
| `corvustui/config.py` | Pydantic models, provider presets, YAML load/save, home directory |
| `corvustui/providers/base.py` | `Message`, `Provider`, `ProviderInfo`, SSE parser, HTTP error mapping |
| `corvustui/providers/openai_compat.py` | OpenAI, Groq, OpenRouter, vLLM and any compatible endpoint |
| `corvustui/providers/ollama.py` | Ollama chat + model discovery |
| `corvustui/providers/anthropic_provider.py` | Anthropic messages API and SSE events |
| `corvustui/providers/gemini_provider.py` | Gemini `streamGenerateContent` |
| `corvustui/providers/router.py` | Active provider, model selection, fallback chain, health |
| `corvustui/agent/parser.py` | ReAct parsing, fenced/loose JSON repair, observation guard |
| `corvustui/agent/context.py` | Token estimation, truncation, summarisation, sliding window |
| `corvustui/agent/react.py` | Main loop, approval flow, failure/repeat guards, metrics |
| `corvustui/agent/trace.py` | JSON run traces |
| `corvustui/tools/spec.py` | `ToolSpec`, schema-derived required args, validation |
| `corvustui/tools/impl.py` | Workspace-jailed tool implementations and schemas |
| `corvustui/tools/registry.py` | `MCPTools`, `BuiltinTools`, `open_tools()` fallback |
| `corvustui/mcp_server.py` | FastMCP stdio server exposing every tool |
| `corvustui/safety.py` | Policy engine, previews, audit log |
| `corvustui/memory.py` | ChromaDB store with JSONL fallback |
| `corvustui/session.py` | Named JSON session store |
| `corvustui/personas.py` | YAML persona/skill loading and user overrides |
| `corvustui/bench.py` | Metrics, task model, runner, summaries |
| `corvustui/ui/app.py` | Textual app, streaming Markdown, approval modal, commands |
| `corvustui/__main__.py` | Argument parsing, runtime assembly, CLI commands |

## The ReAct loop

The agent uses a text protocol rather than provider-native tool calls, so every
backend behaves the same way and small local models remain usable.

```text
Thought: I need to inspect the workspace.
Action: list_dir
Action Input: {"path": "."}
```

The loop then appends `Observation: <tool result>` and asks the model again. It
stops when the model emits:

```text
Thought: I have the answer.
Final Answer: ...
```

Key implementation details in `agent/react.py`:

1. **Bounded iterations** — `agent.max_iterations` caps the loop.
2. **Streaming** — tokens are forwarded to the UI as they arrive; `FINAL_RE`
   allows the answer to stream before the reply finishes.
3. **Early stop** — generation stops when a complete action JSON arrives or the
   model starts hallucinating an `Observation:`.
4. **Validation before execution** — the tool schema rejects missing or wrongly
   typed arguments and returns a corrective example to the model.
5. **Safety before execution** — `deny` is blocked, `confirm` awaits the UI/CLI
   approval callback, `safe` runs immediately.
6. **Failure guards** — repeated identical *successful* calls stop with an
   explanation; consecutive failures stop after `max_tool_failures`.
7. **Context fitting** — old turns are summarised, then a sliding window keeps
   the system prompt and the newest user turn.
8. **Observability** — every run produces metrics and an optional JSON trace.

### Why text protocol?

Native tool calling is provider-specific and often unavailable on small local
models. A text protocol keeps one code path across Ollama, vLLM and hosted APIs.
The trade-off is parser fragility, mitigated by accepting fenced JSON, Python
dicts, trailing commas, `Action: tool({...})` syntax and key/value lines.

## Provider layer

Every provider implements:

```python
async def stream(messages, model=None) -> AsyncIterator[str]
async def complete(messages, model=None) -> str
async def health() -> ProviderInfo
async def list_models() -> list[str]
```

`Router` owns the active provider and a fallback chain. Fallback only happens
before the first token; after tokens have been emitted, restarting would duplicate
output, so the error is surfaced instead. Health checks run concurrently with
`asyncio.gather`.

## Tool execution: MCP first, builtin fallback

`open_tools()` tries `MCPTools` unless `CORVUS_NO_MCP=1` or `--no-mcp` is set.
`MCPTools` spawns `corvustui/mcp_server.py` through FastMCP's stdio transport.
The server configures the workspace from `CORVUS_WORKSPACE` and exposes the same
functions as the in-process registry.

If MCP startup fails (missing optional dependency, restricted environment,
subprocess error), `open_tools()` starts `BuiltinTools` and records
`fallback_reason`, which the UI and `doctor` display. Both backends share the
same `ToolSpec` list and validation, so behaviour is consistent.

## Context management

`ContextManager` uses exact `tiktoken` counts when installed and a ~4 chars/token
estimate otherwise. Fitting strategy:

1. Truncate any single oversized message.
2. Keep the system prompt pinned; shrink it if it consumes most of the budget.
3. Summarise older turns with the active model when a summariser is available.
4. Drop the oldest turns until the budget fits.
5. Ensure the conversation starts with a user turn.
6. Last resort: system prompt plus the newest user turn.

Summarisation failure is non-fatal: the manager falls back to the sliding window.

## Memory

`MemoryStore` prefers ChromaDB with a persistent client and cosine space. If
Chroma or its embedding model is unavailable, it degrades to a JSONL store with
TF-IDF-style keyword scoring and recency tie-breaking. The agent queries memory
for long prompts and optionally stores a compact summary of each exchange.

## Safety

`safety.py` is deliberately independent of the UI. The guard returns a `Decision`
with a level (`safe`, `confirm`, `deny`), a human-readable reason and the matching
rule. The workspace jail is enforced for path tools even in `audit` mode. See
[docs/safety.md](safety.md).

## UI and CLI

Both construct the same runtime (router, tools, memory, guard, agent) and differ
only in callbacks:

- `emit(kind, data)` receives `thought`, `tool`, `observation`, `safety`, `token`
  and `done` events.
- `approve(title, body)` returns a boolean and receives a shell preview or unified
  diff.

This keeps the agent testable with fake callbacks and lets the CLI run headless.

## Failure handling

- Provider errors before tokens → try the fallback chain, then raise a normalised
  `ProviderError`.
- Tool errors → become observations (`Tool error: ...`), never crash the loop.
- Approval callback errors → treated as a denial.
- Timeouts → request and tool timeouts are separate config values.
- MCP startup failure → builtin fallback with a visible reason.
- Summariser failure → sliding window.
- Chroma failure → JSONL memory.

## Extension points

- **New provider**: subclass `Provider`, add it to `PROVIDER_CLASSES`, add a
  preset in `config.py`.
- **New tool**: add a function and schema in `tools/impl.py`, register it in
  `DISPATCH` and `mcp_server.py`. See [tool-authoring.md](tool-authoring.md).
- **New persona/skill**: drop a YAML file in `corvustui/data/personas` or
  `~/.corvustui/personas` (user files win).
- **New benchmark task**: append to `corvustui/data/bench/tasks.yaml`.
