from __future__ import annotations

import asyncio
import json

import pytest

from corvustui.agent.react import Agent
from corvustui.config import AgentCfg, Config, MemoryCfg, SafetyCfg
from corvustui.errors import ProviderError
from corvustui.memory import MemoryStore
from corvustui.safety import AuditLog, SafetyGuard
from corvustui.tools.spec import ToolSpec

DEFAULT_PERSONAS = {
    "default": {"name": "default", "system": "You are a helpful test assistant."},
    "coder": {"name": "coder", "system": "You are a senior developer."},
}
DEFAULT_SKILLS = {
    "review": {"name": "review", "description": "review code", "instructions": "Read then report."},
}


class FakeRouter:
    def __init__(self, replies, name: str = "fake", model: str = "m") -> None:
        self.replies = list(replies)
        self.name = name
        self.model = model
        self.last_provider = name
        self.last_model = model

    async def stream(self, messages, provider=None, model=None):
        if not self.replies:
            raise AssertionError("FakeRouter ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        for char in reply:
            yield char

    async def complete(self, messages, provider=None, model=None):
        return "summary of earlier conversation"


class FakeTools:
    def __init__(self, outputs=None):
        self.specs = [
            ToolSpec("read_file", "read a file", {
                "type": "object", "properties": {"path": {"type": "string"}},
                "required": ["path"],
            }),
            ToolSpec("write_file", "write a file", {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            }),
            ToolSpec("shell_run", "run a command", {
                "type": "object", "properties": {"command": {"type": "string"}},
                "required": ["command"],
            }),
            ToolSpec("list_dir", "list", {
                "type": "object", "properties": {"path": {"type": "string"}},
            }),
        ]
        self.outputs = outputs or {}
        self.calls = []

    @property
    def names(self):
        return {spec.name for spec in self.specs}

    def spec(self, name):
        return next((spec for spec in self.specs if spec.name == name), None)

    async def call(self, name, args):
        self.calls.append((name, args))
        if name in self.outputs:
            return self.outputs[name]
        return f"content of {args.get('path', '?')}"


def make_config(tmp_path, **agent_overrides) -> Config:
    return Config(
        providers={"fake": {"kind": "openai_compat", "default_model": "m"}},
        default_provider="fake",
        workspace=str(tmp_path),
        agent=AgentCfg(**agent_overrides),
        safety=SafetyCfg(audit=False),
        memory=MemoryCfg(enabled=False),
    )


def make_agent(tmp_path, replies, *, tools=None, memory=None, personas=None,
               skills=None, trace_dir=None, **agent_overrides):
    cfg = make_config(tmp_path, **agent_overrides)
    guard = SafetyGuard(cfg.safety, str(tmp_path),
                        audit=AuditLog(tmp_path / "audit.jsonl", enabled=False))
    return Agent(
        cfg,
        FakeRouter(replies),
        tools or FakeTools(),
        guard,
        memory,
        personas or DEFAULT_PERSONAS,
        skills or DEFAULT_SKILLS,
        trace_dir=trace_dir,
    )


def run(agent, prompt, approve=True, collect=None):
    events = collect if collect is not None else []

    async def emit(kind, data):
        events.append((kind, data))

    async def approve_fn(title, body):
        if callable(approve):
            return await approve(title, body)
        return approve

    answer = asyncio.run(agent.run(prompt, emit, approve_fn))
    return answer, events


def test_tool_then_final(tmp_path):
    agent = make_agent(tmp_path, [
        'Thought: need the file\nAction: read_file\nAction Input: {"path": "a.txt"}',
        "Thought: got it\nFinal Answer: It says hi",
    ])
    answer, events = run(agent, "what is in a.txt?")
    assert answer == "It says hi"
    kinds = [kind for kind, _ in events]
    assert "tool" in kinds and "observation" in kinds and "token" in kinds
    assert kinds[-1] == "done"
    metrics = agent.last_metrics
    assert metrics.tool_calls == 1
    assert metrics.tool_ok == 1
    assert metrics.ttft is not None
    assert metrics.out_tokens > 0
    assert [step.kind for step in agent.trace.steps] == ["action", "final"]
    assert agent.bench.runs


def test_blocked_and_denied_actions(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: shell_run\nAction Input: {"command": "rm -rf /"}',
        'Action: shell_run\nAction Input: {"command": "rm a.txt"}',
        "Final Answer: done",
    ])
    answer, events = run(agent, "clean up", approve=False)
    observations = [data for kind, data in events if kind == "observation"]
    assert answer == "done"
    assert observations[0].startswith("Blocked by safety guard")
    assert "denied" in observations[1]
    assert agent.last_metrics.blocked == 1
    assert agent.last_metrics.denied == 1


def test_missing_arguments_stop_after_limit(tmp_path):
    agent = make_agent(tmp_path, [
        "Action: read_file\nAction Input: {}",
        "Action: read_file\nAction Input: {}",
        "Action: read_file\nAction Input: {}",
        "Action: read_file\nAction Input: {}",
    ], max_tool_failures=3)
    answer, events = run(agent, "read it")
    observations = [data for kind, data in events if kind == "observation"]
    assert len(observations) == 3
    assert "missing required argument" in observations[0]
    assert "kept failing" in answer


def test_repeated_identical_call_stops(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: read_file\nAction Input: {"path": "a.txt"}',
        'Action: read_file\nAction Input: {"path": "a.txt"}',
        'Action: read_file\nAction Input: {"path": "a.txt"}',
    ])
    answer, _ = run(agent, "read a.txt")
    assert "repeating" in answer
    assert agent.last_metrics.tool_calls == 3


def test_iteration_limit(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: read_file\nAction Input: {"path": "a.txt"}',
        'Action: read_file\nAction Input: {"path": "b.txt"}',
    ], max_iterations=2)
    answer, _ = run(agent, "read files")
    assert "iteration limit" in answer
    assert agent.last_metrics.iterations == 2


def test_provider_error_propagates_and_traces(tmp_path):
    agent = make_agent(tmp_path, [ProviderError("boom", provider="fake")])
    with pytest.raises(ProviderError):
        run(agent, "hello")
    assert "boom" in agent.trace.error


def test_confirmation_preview_and_execution(tmp_path):
    seen = {}

    async def approve(title, body):
        seen["title"] = title
        seen["body"] = body
        return True

    agent = make_agent(tmp_path, [
        'Action: write_file\nAction Input: {"path": "a.txt", "content": "new"}',
        "Final Answer: written",
    ], tools=FakeTools({"write_file": "wrote a.txt"}))
    answer, _ = run(agent, "write it", approve=approve)
    assert answer == "written"
    assert "write_file" in seen["title"]
    assert "+new" in seen["body"]
    assert agent.last_metrics.tool_ok == 1


def test_approval_exception_counts_as_denial(tmp_path):
    async def approve(title, body):
        raise RuntimeError("UI crashed")

    agent = make_agent(tmp_path, [
        'Action: write_file\nAction Input: {"path": "a.txt", "content": "x"}',
        "Final Answer: stopped",
    ])
    answer, events = run(agent, "write", approve=approve)
    assert answer == "stopped"
    assert any("denied" in data for kind, data in events if kind == "observation")


def test_unknown_tool_and_invalid_json(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: mystery\nAction Input: {"x": 1}',
        "Action: read_file\nAction Input: {bad",
        "Final Answer: done",
    ], max_tool_failures=5)
    answer, events = run(agent, "try")
    observations = [data for kind, data in events if kind == "observation"]
    assert "unknown tool" in observations[0]
    assert "not valid JSON" in observations[1]
    assert answer == "done"


def test_observation_is_truncated(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: read_file\nAction Input: {"path": "a.txt"}',
        "Final Answer: ok",
    ], tools=FakeTools({"read_file": "x" * 5000}), max_observation_chars=100)
    _, events = run(agent, "read")
    observations = [data for kind, data in events if kind == "observation"]
    assert "truncated" in observations[0]
    assert len(observations[0]) < 500


def test_trace_is_saved(tmp_path):
    trace_dir = tmp_path / "traces"
    agent = make_agent(tmp_path, ["Final Answer: hello"], trace_dir=trace_dir)
    run(agent, "hi")
    files = list(trace_dir.glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["answer"] == "hello"
    assert data["steps"][-1]["kind"] == "final"


def test_memory_is_used_and_updated(tmp_path):
    memory = MemoryStore(tmp_path / "memory", MemoryCfg(backend="jsonl", enabled=True))
    memory.add("The codename is Nightjar.")
    agent = make_agent(tmp_path, ["Final Answer: Nightjar"], memory=memory)
    agent.cfg.memory = MemoryCfg(enabled=True, backend="jsonl", auto_store=True)
    run(agent, "what is the project codename?")
    assert memory.count() == 2
    assert "Nightjar" in memory.query("project codename")[0]


def test_persona_and_skill_selection(tmp_path):
    agent = make_agent(tmp_path, ["Final Answer: ok"])
    agent.set_persona("coder")
    agent.set_skill("review")
    prompt = agent._system_prompt([])
    assert "senior developer" in prompt
    assert "Active skill 'review'" in prompt
    assert agent.set_skill("off") is None
    with pytest.raises(KeyError):
        agent.set_persona("missing")
    with pytest.raises(KeyError):
        agent.set_skill("missing")


def test_reset_clears_history(tmp_path):
    agent = make_agent(tmp_path, ["Final Answer: hi"])
    run(agent, "hello")
    assert agent.history
    agent.reset()
    assert agent.history == []
    assert agent.trace is None


def test_safety_event_is_emitted(tmp_path):
    agent = make_agent(tmp_path, [
        'Action: read_file\nAction Input: {"path": "a.txt"}',
        "Final Answer: ok",
    ])
    _, events = run(agent, "read")
    safety = [data for kind, data in events if kind == "safety"]
    assert safety and safety[0]["level"] == "safe"
