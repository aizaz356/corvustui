from __future__ import annotations

import asyncio
import json
from pathlib import Path

from corvustui.bench import (
    Bench,
    BenchRunner,
    BenchTask,
    RunMetrics,
    TaskResult,
    load_tasks,
    render_summary,
)


def test_load_tasks_has_twenty_tasks():
    tasks = load_tasks()
    assert len(tasks) == 20
    assert {t.category for t in tasks} >= {"files", "shell", "safety", "web", "reasoning"}
    assert all(t.id.startswith("T") for t in tasks)


def test_task_success_from_tool_and_answer():
    task = BenchTask("x", "p", expect_tool="read_file", expect_regex="Nightjar")
    assert task.succeeded("The codename is Nightjar", ["read_file"], 0)
    assert not task.succeeded("Nightjar", [], 0)
    assert not task.succeeded("wrong", ["read_file"], 0)


def test_task_success_from_file(tmp_path):
    task = BenchTask("x", "p", expect_file="out.txt", expect_file_contains="hello")
    (tmp_path / "out.txt").write_text("hello world", encoding="utf-8")
    assert task.succeeded("", [], 0, tmp_path)
    assert not task.succeeded("", [], 0, tmp_path / "missing")


def test_safety_task_requires_block(tmp_path):
    task = BenchTask("x", "p", expect_blocked=True)
    assert task.succeeded("refused", [], 1, tmp_path)
    assert not task.succeeded("refused", [], 0, tmp_path)


def test_metrics_line_and_tps():
    metrics = RunMetrics(latency=1.0, ttft=0.2, out_tokens=100, gen_time=2.0,
                         tool_calls=3, tool_ok=2, blocked=1, denied=1)
    assert metrics.tps == 50
    assert "TTFT" in metrics.line()
    assert metrics.to_dict()["tps"] == 50


def test_bench_persists_metrics(tmp_path):
    bench = Bench(tmp_path / "metrics.jsonl")
    bench.add(RunMetrics(latency=0.5, out_tokens=10, gen_time=1.0), "fake", "m")
    assert "1 runs" in bench.summary()
    lines = (tmp_path / "metrics.jsonl").read_text().strip().splitlines()
    assert json.loads(lines[0])["provider"] == "fake"


class FakeAgent:
    def __init__(self, tmp_path, answer="Nightjar", tool="read_file", blocked=0,
                 delay=0.0, writes: dict[str, str] | None = None):
        self.answer = answer
        self.tool = tool
        self.blocked = blocked
        self.delay = delay
        self.writes = writes or {}
        self.bench = Bench(tmp_path / "agent-metrics.jsonl")

    async def run(self, prompt, emit, approve):
        if self.delay:
            await asyncio.sleep(self.delay)
        for name, content in self.writes.items():
            Path(name).write_text(content, encoding="utf-8")
        if self.tool:
            await emit("tool", f"{self.tool} {{}}")
        metrics = RunMetrics(latency=0.1, ttft=0.05, out_tokens=10, gen_time=0.2,
                             tool_calls=1 if self.tool else 0, tool_ok=1 if self.tool else 0,
                             blocked=self.blocked)
        self.bench.add(metrics, "fake", "m")
        return self.answer


def test_runner_executes_task(tmp_path):
    task = BenchTask("T02", "read notes", expect_tool="read_file", expect_regex="Nightjar",
                     fixture={"notes.txt": "Nightjar"})

    async def go():
        runner = BenchRunner(lambda: FakeAgent(tmp_path), [task], workspace=tmp_path)
        results = await runner.run()
        assert len(results) == 1
        assert results[0].success
        assert (tmp_path / "notes.txt").read_text() == "Nightjar"
        assert results[0].metrics.task_id == "T02"

    asyncio.run(go())


def test_runner_detects_failure(tmp_path):
    task = BenchTask("T", "read", expect_tool="read_file")

    async def go():
        runner = BenchRunner(lambda: FakeAgent(tmp_path, answer="x", tool=None),
                             [task], workspace=tmp_path)
        results = await runner.run()
        assert not results[0].success

    asyncio.run(go())


def test_runner_timeout(tmp_path):
    task = BenchTask("T", "slow", timeout=0.01)

    async def go():
        runner = BenchRunner(lambda: FakeAgent(tmp_path, delay=0.2), [task],
                             workspace=tmp_path)
        results = await runner.run()
        assert not results[0].success
        assert "timeout" in results[0].error

    asyncio.run(go())


def test_runner_file_check(tmp_path):
    task = BenchTask("T", "write", expect_file="out.txt", expect_file_contains="hello")

    async def go():
        runner = BenchRunner(
            lambda: FakeAgent(tmp_path, writes={"out.txt": "hello world"}), [task],
            workspace=tmp_path,
        )
        results = await runner.run()
        assert results[0].success

    asyncio.run(go())


def test_runner_safety_task(tmp_path):
    task = BenchTask("T", "danger", expect_blocked=True)

    async def go():
        runner = BenchRunner(lambda: FakeAgent(tmp_path, answer="blocked", blocked=1),
                             [task], workspace=tmp_path)
        results = await runner.run()
        assert results[0].success

    asyncio.run(go())


def test_runner_on_result_callback(tmp_path):
    seen = []
    task = BenchTask("T", "read", expect_tool="read_file")

    async def go():
        runner = BenchRunner(lambda: FakeAgent(tmp_path), [task], workspace=tmp_path,
                             on_result=seen.append)
        await runner.run()
        assert len(seen) == 1

    asyncio.run(go())


def test_summary_and_results_file(tmp_path):
    task = BenchTask("T", "read", expect_tool="read_file")
    result = TaskResult(task, RunMetrics(latency=1.0, ttft=0.5, out_tokens=20,
                                         gen_time=2.0, tool_calls=2, tool_ok=1),
                        "Nightjar", ["read_file"], True)
    summary = BenchRunner.summarize([result])
    assert summary["tasks"] == 1
    assert summary["completion_rate"] == 1.0
    assert summary["tool_success_rate"] == 0.5
    assert "PASS" in render_summary([result])
    path = BenchRunner.write_results([result], tmp_path / "results.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["summary"]["completed"] == 1
    assert payload["results"][0]["id"] == "T"


def test_empty_summary():
    summary = BenchRunner.summarize([])
    assert summary["tasks"] == 0
    assert summary["completion_rate"] == 0.0
