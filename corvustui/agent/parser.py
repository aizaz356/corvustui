"""Robust parsing of the text-based ReAct protocol.

Small local models rarely follow a format perfectly, so the parser accepts
fenced JSON, Python-style dicts, trailing commas and several marker variants.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

FINAL_RE = re.compile(r"(?is)\bfinal\s*answer\s*:\s*")
ANSWER_RE = re.compile(r"(?im)^\s*answer\s*:\s*")
ACTION_RE = re.compile(r"(?im)^\s*action\s*:\s*([A-Za-z0-9_.\-]+)")
ACTION_CALL_RE = re.compile(r"(?im)^\s*action\s*:\s*([A-Za-z0-9_.\-]+)\s*\(")
INPUT_RE = re.compile(r"(?is)\baction\s*input\s*:\s*")
OBSERVATION_RE = re.compile(r"(?im)^\s*observation\s*:")


@dataclass(slots=True)
class Step:
    kind: str  # final | action
    thought: str = ""
    final: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    error: str = ""


def strip_hallucinated_observation(text: str) -> str:
    """Cut the model off if it starts inventing an ``Observation:``."""
    match = OBSERVATION_RE.search(text)
    if match and match.start() > 0:
        return text[: match.start()].rstrip()
    return text


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _balanced_json_end(text: str) -> int | None:
    """Return the index just past the first balanced JSON object, if any."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _repair_json(raw: str) -> tuple[dict[str, Any] | None, str]:
    """Best-effort conversion of model output into an argument dict."""
    text = _strip_fences(raw)
    # Drop trailing commentary after the balanced object.
    end = _balanced_json_end(text)
    if end is not None:
        text = text[:end]
    if not text:
        return None, "Action Input is empty"
    candidates = [text]
    fixed = re.sub(r",\s*([}\]])", r"\1", text)
    fixed = re.sub(r"\bTrue\b", "true", fixed)
    fixed = re.sub(r"\bFalse\b", "false", fixed)
    fixed = re.sub(r"\bNone\b", "null", fixed)
    if fixed != text:
        candidates.append(fixed)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, ""
        return None, "Action Input must be a JSON object"
    # Python literal syntax (single quotes) is a common small-model mistake.
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        value = None
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}, ""
    # Key: value lines, one per argument.
    pairs = re.findall(r"([A-Za-z_][\w-]*)\s*[:=]\s*(\"[^\"]*\"|'[^']*'|[^\s,}]+)", text)
    if pairs:
        out: dict[str, Any] = {}
        for key, value in pairs:
            try:
                out[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                out[key] = value.strip("\"'")
        return out, ""
    return None, "Action Input was not valid JSON"


def _thought_before(text: str, index: int) -> str:
    thought = text[:index]
    thought = re.sub(r"(?im)^\s*thought\s*:\s*", "", thought)
    return thought.strip()


def parse_step(text: str) -> Step:
    """Parse one model reply into a final answer or a tool action."""
    if not text:
        return Step("final", final="")
    text = text.replace("\r\n", "\n")
    text = strip_hallucinated_observation(text)

    final_match = FINAL_RE.search(text)
    if final_match is None:
        answer_match = ANSWER_RE.search(text)
        if answer_match and not ACTION_RE.search(text):
            final_match = answer_match

    action_match = ACTION_RE.search(text)
    call_match = ACTION_CALL_RE.search(text)
    if call_match is not None:
        action_match = call_match

    if final_match is not None and (action_match is None or final_match.start() < action_match.start()):
        final = text[final_match.end():].strip()
        return Step("final", thought=_thought_before(text, final_match.start()), final=final,
                    raw=text.strip())

    if action_match is not None:
        tool = action_match.group(1)
        step = Step("action", thought=_thought_before(text, action_match.start()),
                    tool=tool, raw=text.strip())
        remainder = text[action_match.end():]

        # Support ``Action: tool({"path": "x"})`` - the call regex consumed "(".
        if call_match is not None:
            depth = 1
            end = len(remainder)
            for index, char in enumerate(remainder):
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        end = index
                        break
            args, error = _repair_json(remainder[:end])
            step.args = args or {}
            step.error = error
            return step

        input_match = INPUT_RE.search(remainder)
        if input_match is None:
            # The model may put the JSON object directly on the next line.
            candidate = remainder.strip()
            if candidate.startswith("{"):
                args, error = _repair_json(candidate)
                step.args = args or {}
                step.error = error
            return step
        args, error = _repair_json(remainder[input_match.end():])
        step.args = args or {}
        step.error = error
        return step

    # No protocol markers at all: treat the whole reply as the answer.
    return Step("final", final=text.strip(), raw=text.strip())


def action_complete(text: str) -> bool:
    """True once the streamed reply contains a complete action input."""
    if ACTION_RE.search(text) is None:
        return False
    match = INPUT_RE.search(text)
    if match is None:
        return False
    tail = text[match.end():]
    if "{" not in tail:
        # ``Action Input:`` followed by a newline means "no arguments".  Do not
        # treat a bare marker as complete while JSON may still be streaming.
        return "\n" in text[match.start():]
    return _balanced_json_end(tail) is not None
