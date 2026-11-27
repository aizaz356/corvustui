# FYP report outline

Use this as a skeleton for the written report. Each section points at code or
documentation that already exists in the repository.

## 1. Introduction

- Problem: terminal users juggle commands, files and LLM chat windows.
- Goal: an agentic terminal that can inspect and modify a workspace safely.
- Contributions:
  1. provider-agnostic ReAct loop,
  2. MCP-based tool execution with a builtin fallback,
  3. a three-level safety layer with approval previews and audit logging,
  4. an objective 20-task evaluation harness.

## 2. Background and related work

- ReAct (reason + act), tool calling, MCP, agent safety.
- Why text-protocol ReAct was chosen for local-model compatibility.
- Comparison with IDE agents and chat-only assistants.

## 3. Requirements

Map the proposal requirements to implementation:

| Requirement | Where |
|---|---|
| 4+ provider families, config only | `providers/`, `config.py` |
| Custom ReAct loop | `agent/react.py`, `agent/parser.py` |
| Context management | `agent/context.py` |
| MCP tools | `tools/`, `mcp_server.py` |
| Web search | `tools/impl.py` (`web_search`, `fetch_url`) |
| Safety + audit | `safety.py` |
| Memory | `memory.py` |
| Sessions | `session.py` |
| Personas / skills | `personas.py`, `data/` |
| Benchmark metrics | `bench.py`, `data/bench/tasks.yaml` |
| Textual UI | `ui/app.py` |
| CLI | `__main__.py` |
| Tests | `tests/` |

## 4. System design

- Architecture diagram and layer responsibilities:
  see [architecture.md](architecture.md).
- ReAct protocol, streaming and early-stop conditions.
- Provider abstraction and fallback semantics.
- Tool schema → validation → safety → execution → observation pipeline.
- Context fitting and summarisation.
- Memory backends and degradation strategy.

## 5. Implementation

- Provider adapters (OpenAI-compatible, Ollama, Anthropic, Gemini).
- Robust parser: fenced JSON, Python dicts, trailing commas, call syntax.
- FastMCP server and stdio client; fallback to in-process tools.
- Safety rules, workspace jail, diff/command previews, redacting audit log.
- Textual UI: streaming Markdown, approval modal, sidebar, commands.
- CLI: `ask`, `bench`, `doctor`, `config`.
- Error handling and timeouts.

## 6. Testing

- Unit and integration coverage: config, providers, parser, context, safety,
  tools, MCP transport, memory, sessions, personas, agent, bench, CLI, UI.
- Run `pytest -q` and include the count and pass rate.
- Lint with `ruff check .`.

## 7. Evaluation

- Metrics definitions and methodology: see [evaluation.md](evaluation.md).
- 20-task table with categories.
- Results table: provider, model, completion, tool success, safety compliance,
  latency, TTFT, TPS.
- Discussion: model dependence, parser failures, web-search dependency,
  approval behaviour.

## 8. Safety and ethics

- Threat model and limitations: see [safety.md](safety.md).
- No OS sandbox; recommendations for containers.
- Secret redaction, auditability, deny-by-default for unknown commands.

## 9. Limitations and future work

- Native tool calling as an optional fast path.
- Stronger sandboxing (containers, seccomp, per-tool capabilities).
- Better local embeddings and memory evaluation.
- Multi-agent or parallel tool execution.
- Richer benchmark with human-reviewed rubrics.

## 10. Conclusion

- Summary of what was built and measured.
- Whether each FYP target was met, with evidence.
- Lessons learned.

## Appendices

- A: Configuration reference (`docs/usage.md`).
- B: Tool authoring guide (`docs/tool-authoring.md`).
- C: Demo script (`docs/demo.md`).
- D: Sample benchmark JSON and audit log excerpts.
