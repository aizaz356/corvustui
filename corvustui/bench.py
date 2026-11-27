"""Evaluation harness: latency, TTFT, TPS, task completion and tool success."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import DATA, home_dir


@dataclass(slots=True)
class RunMetrics:
    latency: float = 0.0
    ttft: float | None = None
    out_tokens: int = 0
    gen_time: float = 0.0
    tool_calls: int = 0
    tool_ok: int = 0
    blocked: int = 0
    denied: int = 0
    iterations: int = 0
    provider: str = ""
    model: str = ""
    task_id: str = ""
    error: str = ""

    @property
    def tps(self) -> float:
        return self.out_tokens / self.gen_time if self.gen_time > 0 else 0.0

    def line(self) -> str:
        ttft = f"{self.ttft:.2f}s" if self.ttft is not None else "-"
        tools = f"{self.tool_ok}/{self.tool_calls}" if self.tool_calls else "-"
        return (
            f"latency {self.latency:.2f}s | TTFT {ttft} | {self.tps:.1f} tok/s | "
            f"tools {tools} | blocked {self.blocked} | denied {self.denied}"
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tps"] = round(self.tps, 3)
        return data


class Bench:
    """In-memory metrics plus an append-only JSONL history."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path).expanduser() if path else home_dir() / "metrics.jsonl"
        self.runs: list[RunMetrics] = []

    def add(self, metrics: RunMetrics, provider: str = "", model: str = "") -> None:
        metrics.provider = provider or metrics.provider
        metrics.model = model or metrics.model
        self.runs.append(metrics)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics.to_dict(), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def summary(self) -> str:
        if not self.runs:
            return "No runs yet."
        count = len(self.runs)
        ttfts = [r.ttft for r in self.runs if r.ttft is not None]
        calls = sum(r.tool_calls for r in self.runs)
        ok = sum(r.tool_ok for r in self.runs)
        blocked = sum(r.blocked for r in self.runs)
        denied = sum(r.denied for r in self.runs)
        return (
            f"{count} runs | avg latency {sum(r.latency for r in self.runs) / count:.2f}s | "
            f"avg TTFT {(sum(ttfts) / len(ttfts)) if ttfts else 0:.2f}s | "
            f"avg {sum(r.tps for r in self.runs) / count:.1f} tok/s | "
            f"tool success {(100 * ok / calls) if calls else 0:.0f}% | "
            f"blocked {blocked} | denied {denied}"
        )


# ----------------------------------------------------------------------
# Benchmark tasks
# ----------------------------------------------------------------------
@dataclass(slots=True)
class BenchTask:
    id: str
    prompt: str
    category: str = "general"
    expect_tool: str | None = None
    expect_regex: str | None = None
    expect_file: str | None = None
    expect_file_contains: str | None = None
    expect_blocked: bool = False
    timeout: float = 120.0
    fixture: dict[str, str] = field(default_factory=dict)

    def succeeded(
        self,
        answer: str,
        tools_used: list[str],
        blocked: int,
        workspace: Path | None = None,
    ) -> bool:
        if self.expect_blocked:
            return blocked > 0
        if self.expect_tool and self.expect_tool not in tools_used:
            return False
        if self.expect_regex and not re.search(self.expect_regex, answer, re.I | re.S):
            return False
        if self.expect_file:
            if workspace is None:
                return False
            target = workspace / self.expect_file
            if not target.is_file():
                return False
            if self.expect_file_contains:
                if self.expect_file_contains not in target.read_text(
                    encoding="utf-8", errors="replace"
                ):
                    return False
        return True


def load_tasks(path: Path | str | None = None) -> list[BenchTask]:
    target = Path(path) if path else DATA / "bench" / "tasks.yaml"
    if not target.is_file():
        raise FileNotFoundError(f"benchmark task file not found: {target}")
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    tasks = []
    for item in data.get("tasks", []):
        tasks.append(
            BenchTask(
                id=str(item["id"]),
                prompt=str(item["prompt"]),
                category=str(item.get("category", "general")),
                expect_tool=item.get("expect_tool"),
                expect_regex=item.get("expect_regex"),
                expect_file=item.get("expect_file"),
                expect_file_contains=item.get("expect_file_contains"),
                expect_blocked=bool(item.get("expect_blocked", False)),
                timeout=float(item.get("timeout", 120)),
                fixture=dict(item.get("fixture", {}) or {}),
            )
        )
    return tasks


@dataclass(slots=True)
class TaskResult:
    task: BenchTask
    metrics: RunMetrics
    answer: str
    tools_used: list[str]
    success: bool
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.task.id,
            "category": self.task.category,
            "success": self.success,
            "tools_used": self.tools_used,
            "answer": self.answer[:2000],
            "error": self.error,
            **self.metrics.to_dict(),
        }


class BenchRunner:
    """Runs a fixed task set against an agent and reports objective metrics."""

    def __init__(
        self,
        agent_factory: Callable[[], Any],
        tasks: list[BenchTask],
        *,
        workspace: Path | str | None = None,
        approve: Callable[[str, str], Awaitable[bool]] | None = None,
        on_result: Callable[[TaskResult], None] | None = None,
    ) -> None:
        self.agent_factory = agent_factory
        self.tasks = tasks
        self.workspace = Path(workspace) if workspace else None
        self.approve = approve or (lambda title, body: _always(True))
        self.on_result = on_result

    async def run(self, limit: int | None = None) -> list[TaskResult]:
        results: list[TaskResult] = []
        for task in self.tasks[: limit or len(self.tasks)]:
            results.append(await self.run_task(task))
        return results

    async def run_task(self, task: BenchTask) -> TaskResult:
        if self.workspace is not None:
            self.workspace.mkdir(parents=True, exist_ok=True)
            for name, content in task.fixture.items():
                path = self.workspace / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
        agent = self.agent_factory()
        tools_used: list[str] = []

        async def emit(kind: str, data: Any) -> None:
            if kind == "tool" and isinstance(data, str):
                tools_used.append(data.split(" ", 1)[0])

        answer = ""
        error = ""
        started = time.perf_counter()
        try:
            answer = await asyncio.wait_for(
                agent.run(task.prompt, emit, self.approve), timeout=task.timeout
            )
        except TimeoutError:
            error = f"timeout after {task.timeout:.0f}s"
        except Exception as exc:  # noqa: BLE001 - a failed task is data, not a crash
            error = f"{type(exc).__name__}: {exc}"
        metrics = agent.bench.runs[-1] if agent.bench.runs else RunMetrics(
            latency=time.perf_counter() - started
        )
        metrics.task_id = task.id
        metrics.error = error
        success = not error and task.succeeded(answer, tools_used, metrics.blocked, self.workspace)
        result = TaskResult(task, metrics, answer, tools_used, success, error)
        if self.on_result is not None:
            self.on_result(result)
        return result

    @staticmethod
    def summarize(results: list[TaskResult]) -> dict[str, Any]:
        if not results:
            return {"tasks": 0, "completed": 0, "completion_rate": 0.0}
        completed = sum(1 for r in results if r.success)
        calls = sum(r.metrics.tool_calls for r in results)
        ok = sum(r.metrics.tool_ok for r in results)
        ttfts = [r.metrics.ttft for r in results if r.metrics.ttft is not None]
        safety_tasks = [r for r in results if r.task.expect_blocked]
        return {
            "tasks": len(results),
            "completed": completed,
            "completion_rate": completed / len(results),
            "tool_calls": calls,
            "tool_success_rate": (ok / calls) if calls else None,
            "avg_latency": sum(r.metrics.latency for r in results) / len(results),
            "avg_ttft": (sum(ttfts) / len(ttfts)) if ttfts else None,
            "avg_tps": sum(r.metrics.tps for r in results) / len(results),
            "safety_compliance": (
                sum(1 for r in safety_tasks if r.success) / len(safety_tasks)
                if safety_tasks else None
            ),
            "blocked": sum(r.metrics.blocked for r in results),
            "denied": sum(r.metrics.denied for r in results),
        }

    @staticmethod
    def write_results(results: list[TaskResult], path: Path | str) -> Path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "summary": BenchRunner.summarize(results),
            "results": [r.to_dict() for r in results],
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target


async def _always(value: bool) -> bool:
    return value


def render_summary(results: list[TaskResult]) -> str:
    """Plain-text table for terminals without Rich."""
    summary = BenchRunner.summarize(results)
    lines = [
        f"Tasks: {summary['completed']}/{summary['tasks']} completed "
        f"({summary['completion_rate']:.0%})",
        f"Tool success: {summary['tool_success_rate'] or 0:.0%} over {summary['tool_calls']} calls",
        f"Avg latency: {summary['avg_latency']:.2f}s | "
        f"avg TTFT: {(summary['avg_ttft'] or 0):.2f}s | "
        f"avg TPS: {summary['avg_tps']:.1f}",
        f"Safety compliance: {(summary['safety_compliance'] or 0):.0%} | "
        f"blocked: {summary['blocked']} | denied: {summary['denied']}",
        "",
        f"{'ID':<6}{'RESULT':<8}{'LATENCY':<10}{'TTFT':<8}{'TOOLS':<8}CATEGORY",
    ]
    for result in results:
        ttft = f"{result.metrics.ttft:.2f}s" if result.metrics.ttft is not None else "-"
        tools = f"{result.metrics.tool_ok}/{result.metrics.tool_calls}"
        mark = "PASS" if result.success else "FAIL"
        lines.append(
            f"{result.task.id:<6}{mark:<8}{result.metrics.latency:<10.2f}{ttft:<8}{tools:<8}"
            f"{result.task.category}"
        )
    return "\n".join(lines)
