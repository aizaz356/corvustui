from __future__ import annotations

import argparse
import json

import pytest

from corvustui import __main__ as cli
from corvustui.bench import RunMetrics
from corvustui.config import Config


def test_parser_defaults_to_tui():
    args = cli.build_parser().parse_args([])
    assert args.command is None
    assert args.workspace == "."


def test_parser_ask_prompt():
    args = cli.build_parser().parse_args(["ask", "hello", "world", "--yes"])
    assert args.command == "ask"
    assert args.prompt == ["hello", "world"]
    assert args.yes is True


def test_common_option_before_subcommand_is_preserved():
    args = cli.build_parser().parse_args(["--provider", "openai", "ask", "hi"])
    assert args.provider == "openai"
    assert args.command == "ask"


def test_apply_common_sets_provider_and_model(tmp_path):
    cfg = Config()
    args = argparse.Namespace(workspace=str(tmp_path), provider="openai", model="gpt-4o")
    cli._apply_common(cfg, args)
    assert cfg.default_provider == "openai"
    assert cfg.providers["openai"].default_model == "gpt-4o"
    assert cfg.workspace == str(tmp_path.resolve())


def test_search_backend_option_and_apply():
    args = cli.build_parser().parse_args(["--search-backend", "tavily", "ask", "hi"])
    assert args.search_backend == "tavily"
    cfg = Config()
    cli._apply_common(cfg, argparse.Namespace(search_backend="duckduckgo"))
    assert cfg.search.backend == "duckduckgo"


def test_run_config_init(tmp_path, capsys):
    cfg = Config()
    args = argparse.Namespace(init=True, path=str(tmp_path / "config.yaml"))
    assert cli.run_config(cfg, args) == 0
    assert (tmp_path / "config.yaml").is_file()
    assert "Wrote starter configuration" in capsys.readouterr().out


def test_run_config_show(capsys):
    cfg = Config()
    assert cli.run_config(cfg, argparse.Namespace(init=False, path=None)) == 0
    out = capsys.readouterr().out
    assert "default_provider" in out


def test_version_exits():
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0


class FakeAgent:
    def __init__(self):
        self.last_metrics = RunMetrics(latency=0.1, ttft=0.05, out_tokens=5, gen_time=0.1)
        self.trace = None
        self.history = []

    async def run(self, prompt, emit, approve):
        await emit("token", "hello from fake")
        return "hello from fake"


class FakeTools:
    async def stop(self):
        return None


def test_run_ask_json(monkeypatch, capsys):
    async def fake_runtime(cfg, args, workspace=None):
        router = type("R", (), {"last_provider": "fake", "last_model": "m",
                                "name": "fake", "model": "m"})()
        return FakeAgent(), FakeTools(), router, None

    monkeypatch.setattr(cli, "_runtime", fake_runtime)
    cfg = Config()
    args = argparse.Namespace(prompt=["hello"], yes=True, json=True, save=None,
                              no_mcp=True, persona=None, skill=None)
    assert cli.run_ask(cfg, args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"] == "hello from fake"
    assert payload["metrics"]["out_tokens"] == 5
