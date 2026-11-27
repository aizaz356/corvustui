from __future__ import annotations

from corvustui.agent.parser import (
    action_complete,
    parse_step,
    strip_hallucinated_observation,
)


def test_action_with_json():
    step = parse_step(
        'Thought: I should read it.\nAction: read_file\nAction Input: {"path": "a.txt"}'
    )
    assert step.kind == "action"
    assert step.tool == "read_file"
    assert step.args == {"path": "a.txt"}
    assert step.thought == "I should read it."
    assert not step.error


def test_final_answer():
    step = parse_step("Thought: done\nFinal Answer: The answer is **42**.")
    assert step.kind == "final"
    assert step.final == "The answer is **42**."
    assert step.thought == "done"


def test_direct_text_without_protocol_is_final():
    step = parse_step("Just a plain answer.")
    assert step.kind == "final"
    assert step.final == "Just a plain answer."


def test_fenced_json_is_accepted():
    step = parse_step(
        'Action: write_file\nAction Input: ```json\n{"path": "x.py", "content": "print(1)"}\n```'
    )
    assert step.args == {"path": "x.py", "content": "print(1)"}


def test_single_quoted_python_dict_is_repaired():
    step = parse_step("Action: read_file\nAction Input: {'path': 'notes.txt'}")
    assert step.args == {"path": "notes.txt"}


def test_trailing_comma_is_repaired():
    step = parse_step('Action: read_file\nAction Input: {"path": "a.txt",}')
    assert step.args == {"path": "a.txt"}


def test_python_booleans_and_none_are_repaired():
    step = parse_step(
        'Action: list_dir\nAction Input: {"path": ".", "recursive": True, "x": None}'
    )
    assert step.args["recursive"] is True
    assert step.args["x"] is None


def test_action_call_syntax():
    step = parse_step('Action: read_file({"path": "a.txt"})')
    assert step.kind == "action"
    assert step.tool == "read_file"
    assert step.args == {"path": "a.txt"}


def test_invalid_json_sets_error():
    step = parse_step("Action: read_file\nAction Input: {bad")
    assert step.kind == "action"
    assert step.error


def test_missing_input_yields_empty_args():
    step = parse_step("Action: list_dir")
    assert step.args == {}
    assert not step.error


def test_json_on_next_line():
    step = parse_step('Action: read_file\n{"path": "a.txt"}')
    assert step.args == {"path": "a.txt"}


def test_key_value_lines_are_repaired():
    step = parse_step('Action: shell_run\nAction Input: command: "echo hi"')
    assert step.args == {"command": "echo hi"}


def test_hallucinated_observation_is_cut():
    text = 'Action: read_file\nAction Input: {"path": "a"}\nObservation: made up'
    step = parse_step(text)
    assert "made up" not in step.raw
    assert strip_hallucinated_observation(text).endswith('{"path": "a"}')


def test_final_before_action_wins():
    step = parse_step("Final Answer: done\nAction: read_file")
    assert step.kind == "final"


def test_multiline_thought():
    step = parse_step("Thought: line one\nline two\nAction: list_dir\nAction Input: {}")
    assert step.thought == "line one\nline two"


def test_empty_input():
    step = parse_step("")
    assert step.kind == "final"
    assert step.final == ""


def test_action_complete_detects_balanced_json():
    assert not action_complete("Thought: thinking")
    assert not action_complete('Action: read_file\nAction Input: {"path": "a')
    assert action_complete('Action: read_file\nAction Input: {"path": "a"}')


def test_action_complete_handles_no_args():
    assert action_complete("Action: workspace_info\nAction Input: {}\n")
    assert action_complete("Action: workspace_info\nAction Input:\n")
