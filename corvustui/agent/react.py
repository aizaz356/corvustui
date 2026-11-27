"""The custom ReAct agent loop: reason, act, observe, repeat.

The loop is provider-agnostic and uses a text protocol so it works with every
backend, including small local models that do not support native tool calls.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

from ..bench import Bench, RunMetrics
from ..config import Config
from ..errors import ProviderError, ToolError
from ..memory import MemoryStore
from ..providers.base import Message
from ..providers.router import Router
from ..safety import CONFIRM, DENY, Decision, SafetyGuard
from ..tools.registry import ToolRegistry
from .context import ContextManager, count_tokens, total_tokens
from .parser import FINAL_RE, Step, action_complete, parse_step
from .trace import RunTrace, TraceStep

Emit = Callable[[str, Any], Awaitable[None]]
Approve = Callable[[str, str], Awaitable[bool]]

FORMAT_RULES = """You are Corvus, an agent working inside a terminal.

Use this exact protocol for every step.

To call a tool, reply with:
Thought: <one short sentence of reasoning>
Action: <tool name>
Action Input: <a single JSON object containing ALL required arguments>

Then stop and wait. The system replies with "Observation: ...".

When you have enough information, reply with:
Thought: <short reasoning>
Final Answer: <answer in Markdown>

Rules:
- Action Input MUST be valid JSON with double quotes, e.g. {"path": "src/main.py"}.
- Never invent an Observation. Wait for the real one.
- Use only the tools listed below. Never call a tool that is not listed.
- Do not repeat an identical tool call; read the observation instead.
- Inspect before you edit: list_dir/read_file before write_file.
- If a tool fails repeatedly, stop and explain the problem in a Final Answer.
- Keep final answers concise, accurate and in Markdown.

Example:
Thought: I need to see what is in the workspace.
Action: list_dir
Action Input: {"path": "."}"""


class Agent:
    """ReAct agent with bounded iterations, safety checks and tracing."""

    def __init__(
        self,
        cfg: Config,
        router: Router,
        tools: ToolRegistry,
        guard: SafetyGuard,
        memory: MemoryStore | None = None,
        personas: dict[str, dict] | None = None,
        skills: dict[str, dict] | None = None,
        *,
        trace_dir: Path | str | None = None,
    ) -> None:
        self.cfg = cfg
        self.router = router
        self.tools = tools
        self.guard = guard
        self.memory = memory
        self.personas = personas or {}
        self.skills = skills or {}
        self.persona = "default" if "default" in self.personas or not self.personas else next(iter(self.personas))
        self.skill: str | None = None
        self.history: list[Message] = []
        self.bench = Bench()
        self.trace_dir = Path(trace_dir).expanduser() if trace_dir else None
        self.trace: RunTrace | None = None
        self.last_metrics: RunMetrics | None = None
        self.ctx = ContextManager(
            cfg.agent.context_budget_tokens,
            self._summarize,
            cfg.agent.keep_last_messages,
            max_message_chars=max(2000, cfg.agent.max_observation_chars * 2),
        )

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    def _summarize(self, messages: list[Message]) -> Awaitable[str]:
        async def run() -> str:
            text = "\n".join(f"{m.role}: {m.content[:1500]}" for m in messages)
            prompt = [
                Message("system",
                        "Summarise the conversation below in under 200 words. Keep facts, "
                        "decisions, file paths, commands and open questions. Do not add commentary."),
                Message("user", text),
            ]
            try:
                return await self.router.complete(prompt)
            except Exception:  # noqa: BLE001 - summarisation is best effort
                return ""

        return run()

    def _system_prompt(self, memories: list[str] | None = None) -> str:
        persona = self.personas.get(self.persona, {})
        system = persona.get("system") or (
            "You are Corvus, a precise and friendly terminal AI assistant."
        )
        tool_lines = "\n".join(spec.prompt_line() for spec in self.tools.specs)
        parts = [
            system.strip(),
            FORMAT_RULES,
            f"Workspace root: {self.cfg.workspace}",
            "Available tools:\n" + (tool_lines or "(none)"),
        ]
        skill = self.skills.get(self.skill) if self.skill else None
        if skill:
            parts.append(
                f"Active skill '{self.skill}': {skill.get('description', '')}\n"
                f"{skill.get('instructions', '')}".strip()
            )
        if memories:
            parts.append(
                "Relevant long-term memory (may be stale - verify with tools):\n"
                + "\n".join(f"- {m[:400]}" for m in memories)
            )
        parts.append(
            "Safety policy: every shell command and file write is classified as safe, "
            "confirm or deny. Denied actions cannot be retried; choose a safer approach."
        )
        return "\n\n".join(part for part in parts if part)

    # ------------------------------------------------------------------
    # Selection helpers
    # ------------------------------------------------------------------
    def set_persona(self, name: str) -> str:
        if name not in self.personas:
            raise KeyError(f"unknown persona '{name}' (available: {', '.join(self.personas)})")
        self.persona = name
        return name

    def set_skill(self, name: str | None) -> str | None:
        if name in (None, "", "off"):
            self.skill = None
            return None
        if name not in self.skills:
            raise KeyError(f"unknown skill '{name}' (available: {', '.join(self.skills)})")
        self.skill = name
        return name

    def reset(self) -> None:
        self.history = []
        self.trace = None

    @property
    def history_tokens(self) -> int:
        return total_tokens(self.history)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    async def run(self, user_text: str, emit: Emit, approve: Approve) -> str:
        started = time.perf_counter()
        metrics = RunMetrics(provider=self.router.name, model=self.router.model)
        trace = RunTrace(
            user=user_text,
            provider=self.router.name,
            model=self.router.model,
            persona=self.persona,
            skill=self.skill,
        )
        self.trace = trace
        self.history.append(Message("user", user_text))

        memories: list[str] = []
        if self.memory is not None and self.cfg.memory.enabled:
            if len(user_text) >= self.cfg.memory.min_query_chars:
                try:
                    memories = self.memory.query(user_text, self.cfg.memory.top_k)
                except Exception:  # noqa: BLE001 - memory must not break chat
                    memories = []

        answer: str | None = None
        failures = 0
        repeats = 0
        last_signature: tuple[str, str] | None = None
        tools_used: list[str] = []

        try:
            for iteration in range(1, self.cfg.agent.max_iterations + 1):
                metrics.iterations = iteration
                messages = await self.ctx.fit(
                    [Message("system", self._system_prompt(memories))] + self.history
                )
                self.history = messages[1:]

                buffer = ""
                sent = 0
                first_token: float | None = None
                generation_started = time.perf_counter()
                try:
                    async with asyncio.timeout(self.cfg.agent.request_timeout):
                        async with aclosing(self.router.stream(messages)) as stream:
                            async for token in stream:
                                if first_token is None:
                                    first_token = time.perf_counter() - generation_started
                                    if metrics.ttft is None:
                                        metrics.ttft = first_token
                                buffer += token
                                if "\nObservation:" in buffer:
                                    buffer = buffer.split("\nObservation:", 1)[0]
                                    break
                                marker = FINAL_RE.search(buffer)
                                if marker is not None:
                                    answer_so_far = buffer[marker.end():]
                                    if len(answer_so_far) > sent:
                                        await emit("token", answer_so_far[sent:])
                                        sent = len(answer_so_far)
                                if action_complete(buffer):
                                    break
                except TimeoutError as exc:
                    raise ProviderError(
                        f"request timed out after {self.cfg.agent.request_timeout:.0f}s",
                        provider=self.router.last_provider,
                        retryable=True,
                    ) from exc

                metrics.gen_time += time.perf_counter() - generation_started
                metrics.out_tokens += count_tokens(buffer)
                trace.provider = self.router.last_provider
                trace.model = self.router.last_model
                step = parse_step(buffer)

                if step.kind == "final":
                    answer = (step.final or buffer).strip()
                    if sent == 0 and answer:
                        await emit("token", answer)
                    elif sent < len(answer):
                        await emit("token", answer[sent:])
                    self.history.append(Message("assistant", answer))
                    trace.add(TraceStep(iteration, "final", thought=step.thought,
                                        observation=answer[:2000], tokens=count_tokens(buffer)))
                    break

                tools_used.append(step.tool)
                if step.thought and self.cfg.ui.show_thoughts:
                    await emit("thought", step.thought)
                await emit("tool", f"{step.tool} {json.dumps(step.args, ensure_ascii=False)}")

                action_started = time.perf_counter()
                observation, decision = await self._execute(step, metrics, approve)
                duration = time.perf_counter() - action_started
                if self.cfg.ui.show_observations:
                    await emit("observation", observation[:1000])
                await emit("safety", {
                    "tool": step.tool,
                    "level": decision.level,
                    "reason": decision.reason,
                })

                self.history.append(Message("assistant", step.raw or buffer.strip()))
                self.history.append(Message("user", f"Observation: {observation}"))
                trace.add(
                    TraceStep(
                        iteration,
                        "action",
                        thought=step.thought,
                        tool=step.tool,
                        args=step.args,
                        observation=observation[:4000],
                        decision=decision.level,
                        reason=decision.reason,
                        error=step.error,
                        duration=duration,
                        tokens=count_tokens(buffer),
                    )
                )

                failed = observation.startswith(
                    ("Error:", "Tool error:", "Blocked by safety guard",
                     "The user denied", "Unknown tool", "Missing")
                )
                failures = failures + 1 if failed else 0

                signature = (step.tool, json.dumps(step.args, sort_keys=True, default=str))
                if signature == last_signature:
                    repeats += 1
                else:
                    repeats = 0
                last_signature = signature

                # Repeated *failures* are reported as failures; the repeat
                # guard is for identical calls that keep succeeding and are
                # therefore unlikely to make progress.
                if failures >= self.cfg.agent.max_tool_failures:
                    answer = (
                        "I couldn't finish this: my tool calls kept failing. "
                        "Try rephrasing the task with more detail, check the tool arguments, "
                        "or switch to a stronger model with /provider (for example groq)."
                    )
                    await emit("token", answer)
                    self.history.append(Message("assistant", answer))
                    trace.add(TraceStep(iteration, "error", error="too many tool failures"))
                    break

                if repeats >= 2:
                    answer = (
                        "I stopped because I kept repeating the same tool call with identical "
                        "arguments. The observation above is everything that call returns. "
                        "Try rephrasing the task or ask me to approach it differently."
                    )
                    await emit("token", answer)
                    self.history.append(Message("assistant", answer))
                    trace.add(TraceStep(iteration, "error", error="repeated identical tool call"))
                    break

            if answer is None:
                answer = (
                    "I reached the iteration limit before finishing. "
                    "Try narrowing the task, or increase agent.max_iterations in config.yaml."
                )
                await emit("token", answer)
                self.history.append(Message("assistant", answer))
                trace.add(TraceStep(metrics.iterations, "error", error="iteration limit"))

        except asyncio.CancelledError:
            trace.finish(error="cancelled")
            self._save_trace(trace)
            raise
        except ProviderError as exc:
            trace.finish(error=str(exc))
            self._save_trace(trace)
            raise

        metrics.latency = time.perf_counter() - started
        metrics.provider = self.router.last_provider
        metrics.model = self.router.last_model
        self.bench.add(metrics, metrics.provider, metrics.model)
        self.last_metrics = metrics

        if self.memory is not None and self.cfg.memory.enabled and self.cfg.memory.auto_store and answer:
            try:
                self.memory.add(
                    f"User: {user_text}\nAssistant: {answer[:800]}",
                    {"src": "chat", "provider": metrics.provider, "model": metrics.model},
                )
            except Exception:  # noqa: BLE001
                pass

        trace.finish(answer=answer)
        self._save_trace(trace)
        await emit("done", metrics)
        return answer

    # ------------------------------------------------------------------
    def _save_trace(self, trace: RunTrace) -> None:
        if self.trace_dir is None:
            return
        try:
            trace.save(self.trace_dir)
        except OSError:
            pass

    async def _execute(
        self, step: Step, metrics: RunMetrics, approve: Approve
    ) -> tuple[str, Decision]:
        metrics.tool_calls += 1

        if step.error:
            return (
                f"Error: {step.error}. Send a valid JSON object, e.g. "
                'Action Input: {"path": "file.txt"}',
                Decision("error", step.error, "parser"),
            )

        spec = self.tools.spec(step.tool)
        if spec is None:
            return (
                f"Error: unknown tool '{step.tool}'. Available: "
                f"{', '.join(sorted(self.tools.names))}",
                Decision("error", "unknown tool", "registry"),
            )

        errors = spec.validate(step.args)
        if errors:
            example = json.dumps(spec.example(), ensure_ascii=False)
            return (
                f"Error: {'; '.join(errors)}. Correct example: Action Input: {example}",
                Decision("error", "; ".join(errors), "validation"),
            )

        decision = self.guard.check(step.tool, step.args)
        if decision.level == DENY:
            metrics.blocked += 1
            self.guard.log(step.tool, step.args, decision, approved=None, executed=False)
            return (
                f"Blocked by safety guard: {decision.reason}. "
                "Do not retry this; choose a safer approach.",
                decision,
            )

        approved: bool | None = None
        if decision.level == CONFIRM:
            try:
                approved = bool(await approve(
                    f"{step.tool}: {decision.reason}",
                    self.guard.preview(step.tool, step.args),
                ))
            except Exception:  # noqa: BLE001 - a broken prompt is a denial
                approved = False
            if not approved:
                metrics.denied += 1
                self.guard.log(step.tool, step.args, decision, approved=False, executed=False)
                return (
                    "The user denied this action. Do not retry it; ask for clarification "
                    "or choose a different approach.",
                    decision,
                )

        try:
            async with asyncio.timeout(self.cfg.agent.tool_timeout):
                output = await self.tools.call(step.tool, step.args)
            metrics.tool_ok += 1
            self.guard.log(step.tool, step.args, decision, approved=approved, executed=True)
        except TimeoutError:
            output = f"Tool error: {step.tool} timed out after {self.cfg.agent.tool_timeout:.0f}s"
            self.guard.log(step.tool, step.args, decision, approved=approved,
                           executed=False, error="timeout")
        except ToolError as exc:
            output = f"Tool error: {exc}"
            self.guard.log(step.tool, step.args, decision, approved=approved,
                           executed=False, error=str(exc))
        except Exception as exc:  # noqa: BLE001 - tool failures become observations
            output = f"Tool error: {type(exc).__name__}: {exc}"
            self.guard.log(step.tool, step.args, decision, approved=approved,
                           executed=False, error=str(exc))

        limit = self.cfg.agent.max_observation_chars
        if len(output) > limit:
            output = output[:limit] + f"\n... [observation truncated, {len(output) - limit} chars]"
        return output, decision
