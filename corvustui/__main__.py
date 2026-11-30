"""CorvusTUI command line interface.

    corvus                      open the terminal UI
    corvus ask "..."            one-shot headless request
    corvus bench                run the evaluation harness
    corvus doctor               check providers and environment
    corvus config --init        write a starter config file
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, home_dir, load_config, save_config
from .errors import CorvusError
from .personas import PersonaEngine
from .providers.router import Router
from .safety import SafetyGuard
from .tools import open_tools


def _add_common(parser: argparse.ArgumentParser, *, suppress: bool = False) -> None:
    """Add options shared by every subcommand.

    ``suppress`` keeps subparser defaults from overwriting options given
    before the subcommand (``corvus --provider openai ask ...``).
    """
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--config", default=default, help="path to config.yaml")
    parser.add_argument("--workspace", default=default if suppress else ".",
                        help="directory file/shell tools may access")
    parser.add_argument("--provider", default=default, help="override the default provider")
    parser.add_argument("--model", default=default, help="override the model")
    parser.add_argument("--persona", default=default, help="persona to activate")
    parser.add_argument("--skill", default=default, help="skill to activate")
    parser.add_argument(
        "--search-backend",
        choices=["auto", "tavily", "duckduckgo", "bing", "google"],
        default=default,
        help="web search backend (auto uses Tavily when a key is set)",
    )
    parser.add_argument("--no-mcp", action="store_true", default=argparse.SUPPRESS if suppress else False,
                        help="use the in-process tool fallback")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corvus",
        description="CorvusTUI - agentic terminal interface for local and cloud LLMs",
    )
    parser.add_argument("--version", action="version", version=f"CorvusTUI {__version__}")
    _add_common(parser)
    sub = parser.add_subparsers(dest="command")

    tui = sub.add_parser("tui", help="open the terminal UI (default)")
    _add_common(tui, suppress=True)

    ask = sub.add_parser("ask", help="run a single prompt without the UI")
    _add_common(ask, suppress=True)
    ask.add_argument("prompt", nargs="+", help="the request to send")
    ask.add_argument("--yes", action="store_true", help="auto-approve confirmation prompts")
    ask.add_argument("--json", action="store_true", help="print a JSON result instead of streaming")
    ask.add_argument("--save", metavar="NAME", help="save the conversation as a session")

    bench = sub.add_parser("bench", help="run the benchmark task set")
    _add_common(bench, suppress=True)
    bench.add_argument("--tasks", help="custom benchmark YAML file")
    bench.add_argument("--limit", type=int, default=None, help="run only the first N tasks")
    bench.add_argument("--out", help="write results JSON here")
    bench.add_argument("--interactive", action="store_true", help="ask before confirm-level actions")
    bench.add_argument("--workdir", help="workspace used for benchmark fixtures")

    doctor = sub.add_parser("doctor", help="check providers, keys and environment")
    _add_common(doctor, suppress=True)
    doctor.add_argument("--json", action="store_true")

    cfg = sub.add_parser("config", help="show or create the configuration file")
    _add_common(cfg, suppress=True)
    cfg.add_argument("--init", action="store_true", help="write a starter config to ~/.corvustui")
    cfg.add_argument("--path", help="write the starter config to this path")

    return parser


def _apply_common(cfg: Config, args: argparse.Namespace) -> None:
    if getattr(args, "workspace", None):
        cfg.workspace = str(Path(args.workspace).expanduser().resolve())
    if getattr(args, "provider", None):
        cfg.default_provider = args.provider
    if getattr(args, "model", None):
        provider = cfg.providers.get(cfg.default_provider)
        if provider is not None:
            provider.default_model = args.model
    if getattr(args, "search_backend", None):
        cfg.search.backend = args.search_backend


async def _runtime(cfg: Config, args: argparse.Namespace, workspace: str | None = None):
    """Build a router, tool registry, memory, guard and agent."""
    from .agent.react import Agent
    from .memory import MemoryStore

    if workspace:
        cfg.workspace = str(Path(workspace).expanduser().resolve())
    router = Router(cfg)
    tools = await open_tools(
        cfg.workspace,
        prefer_mcp=not getattr(args, "no_mcp", False),
        max_output=cfg.agent.max_observation_chars,
        search=cfg.search,
    )
    memory = MemoryStore(home_dir() / "memory", cfg.memory)
    guard = SafetyGuard(
        cfg.safety, cfg.workspace,
        session_id=time.strftime("cli-%Y%m%d-%H%M%S"),
    )
    engine = PersonaEngine.load()
    agent = Agent(
        cfg, router, tools, guard, memory,
        engine.persona_dict(), engine.skill_dict(),
        trace_dir=home_dir() / "traces",
    )
    if getattr(args, "persona", None):
        agent.set_persona(args.persona)
    if getattr(args, "skill", None):
        agent.set_skill(args.skill)
    return agent, tools, router, guard


# ----------------------------------------------------------------------
# TUI
# ----------------------------------------------------------------------
def run_tui(cfg: Config, args: argparse.Namespace) -> int:
    from .ui.app import CorvusApp

    app = CorvusApp(cfg, persona=getattr(args, "persona", None),
                    skill=getattr(args, "skill", None),
                    no_mcp=bool(getattr(args, "no_mcp", False)))
    app.run()
    return 0


# ----------------------------------------------------------------------
# One-shot ask
# ----------------------------------------------------------------------
def run_ask(cfg: Config, args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print("error: empty prompt", file=sys.stderr)
        return 2

    async def main() -> int:
        agent, tools, router, _guard = await _runtime(cfg, args)
        stream = not args.json

        async def emit(kind: str, data: Any) -> None:
            if kind == "token" and stream:
                sys.stdout.write(str(data))
                sys.stdout.flush()
            elif kind == "tool" and stream:
                print(f"\n[tool] {data}", file=sys.stderr)
            elif kind == "thought" and stream:
                print(f"[thought] {data}", file=sys.stderr)
            elif kind == "observation" and stream:
                print(f"[observation] {str(data)[:400]}", file=sys.stderr)

        async def approve(title: str, body: str) -> bool:
            if args.yes:
                return True
            if not sys.stdin.isatty():
                print(f"\n[denied: no TTY for approval] {title}\n{body}", file=sys.stderr)
                return False
            print(f"\n--- approval needed: {title} ---\n{body}\n", file=sys.stderr)
            try:
                answer = input("Approve? [y/N] ").strip().lower()
            except EOFError:
                return False
            return answer in ("y", "yes")

        try:
            answer = await agent.run(prompt, emit, approve)
            if stream:
                print()
            metrics = agent.last_metrics
            if args.json:
                payload = {
                    "answer": answer,
                    "provider": router.last_provider,
                    "model": router.last_model,
                    "metrics": metrics.to_dict() if metrics else None,
                    "trace": agent.trace.to_dict() if agent.trace else None,
                }
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            elif metrics:
                print(f"[{metrics.line()}]", file=sys.stderr)
            if args.save:
                from . import session
                name = session.save(agent.history, {
                    "provider": router.name, "model": router.model,
                    "persona": agent.persona, "skill": agent.skill,
                    "workspace": cfg.workspace,
                }, args.save)
                print(f"[saved session {name}]", file=sys.stderr)
            return 0
        finally:
            await tools.stop()

    try:
        return asyncio.run(main())
    except CorvusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------
def run_bench(cfg: Config, args: argparse.Namespace) -> int:
    from .bench import BenchRunner, load_tasks, render_summary

    tasks = load_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    # A fresh directory per run keeps fixtures from previous runs out of the
    # benchmark (especially the "count the files" task).
    workdir = args.workdir or str(
        home_dir() / "bench-workspace" / time.strftime("%Y%m%d-%H%M%S")
    )

    async def main() -> int:
        agent, tools, router, _guard = await _runtime(cfg, args, workspace=workdir)

        def factory():
            from .agent.react import Agent
            return Agent(
                cfg, router, tools, agent.guard, agent.memory,
                agent.personas, agent.skills, trace_dir=None,
            )

        async def approve(title: str, body: str) -> bool:
            if not args.interactive:
                return True
            print(f"\n--- approval needed: {title} ---\n{body}\n", file=sys.stderr)
            if not sys.stdin.isatty():
                return False
            try:
                return input("Approve? [y/N] ").strip().lower() in ("y", "yes")
            except EOFError:
                return False

        def on_result(result) -> None:
            mark = "PASS" if result.success else "FAIL"
            print(f"[{mark}] {result.task.id:<6} {result.task.category:<12} "
                  f"{result.metrics.latency:6.2f}s  {result.metrics.line()}", file=sys.stderr)

        runner = BenchRunner(factory, tasks, workspace=workdir, approve=approve,
                             on_result=on_result)
        try:
            results = await runner.run(args.limit)
        finally:
            await tools.stop()
        print(render_summary(results))
        out = args.out or str(
            home_dir() / "bench-results" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        )
        path = BenchRunner.write_results(results, out)
        print(f"\nResults written to {path}")
        summary = BenchRunner.summarize(results)
        return 0 if summary["completion_rate"] >= 0.8 else 1

    try:
        return asyncio.run(main())
    except CorvusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


# ----------------------------------------------------------------------
# Doctor
# ----------------------------------------------------------------------
def run_doctor(cfg: Config, args: argparse.Namespace) -> int:
    async def main() -> tuple[list, list[str]]:
        router = Router(cfg)
        infos = await router.health_all()
        notes: list[str] = []
        if not Path(cfg.workspace).is_dir():
            notes.append(f"workspace does not exist: {cfg.workspace}")
        if cfg.search.backend == "tavily" and not cfg.search.tavily_key:
            notes.append(
                f"search backend is Tavily but ${cfg.search.tavily_api_key_env} is not set"
            )
        elif cfg.search.effective_backend() == "duckduckgo" and not cfg.search.tavily_key:
            notes.append("web search: DuckDuckGo fallback (TAVILY_API_KEY is not set)")
        for name, provider in cfg.providers.items():
            if provider.api_key_env and not provider.api_key and not provider.base_url_is_local:
                notes.append(f"{name}: missing ${provider.api_key_env}")
        return infos, notes

    try:
        infos, notes = asyncio.run(main())
    except CorvusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        from dataclasses import asdict
        print(json.dumps({
            "providers": [asdict(info) for info in infos],
            "notes": notes,
            "workspace": cfg.workspace,
            "search": cfg.search.describe(),
            "config": getattr(cfg, "_source", "built-in defaults"),
        }, indent=2, default=str))
    else:
        print(f"CorvusTUI {__version__}")
        print(f"config:    {getattr(cfg, '_source', 'built-in defaults')}")
        print(f"workspace: {cfg.workspace}")
        print(f"search:    {cfg.search.describe()}")
        print(f"tools:     {'in-process fallback (--no-mcp)' if args.no_mcp else 'MCP (FastMCP)'}")
        print("\nProviders")
        for info in infos:
            print("  " + info.line())
        if notes:
            print("\nNotes")
            for note in notes:
                print(f"  - {note}")
    return 0 if any(info.ok for info in infos) else 1


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
def run_config(cfg: Config, args: argparse.Namespace) -> int:
    if args.init or args.path:
        target = save_config(cfg, args.path)
        print(f"Wrote starter configuration to {target}")
        return 0
    print(f"# source: {getattr(cfg, '_source', 'built-in defaults')}")
    print(cfg.model_dump_json(indent=2, exclude_none=True))
    return 0


# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(getattr(args, "config", None))
    except CorvusError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    _apply_common(cfg, args)

    command = getattr(args, "command", None) or "tui"
    handlers = {
        "tui": run_tui,
        "ask": run_ask,
        "bench": run_bench,
        "doctor": run_doctor,
        "config": run_config,
    }
    handler = handlers.get(command)
    if handler is None:  # pragma: no cover - argparse guards this
        parser.print_help()
        raise SystemExit(2)
    raise SystemExit(handler(cfg, args))


if __name__ == "__main__":
    main()


def bench_main() -> None:
    """Entry point for the ``corvus-bench`` script."""
    main(["bench", *sys.argv[1:]])
