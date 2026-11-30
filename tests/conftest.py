"""Shared test fixtures: every test runs in an isolated home and workspace."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    home = tmp_path / "corvus-home"
    home.mkdir()
    monkeypatch.setenv("CORVUS_HOME", str(home))
    monkeypatch.setenv("CORVUS_NO_MCP", "1")
    monkeypatch.chdir(tmp_path)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                "GROQ_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    yield home
    # Ensure no test leaks a shell disable flag.
    os.environ.pop("CORVUS_SHELL_DISABLED", None)
    # Reset the process-wide web search configuration.
    from corvustui.tools import impl

    impl.configure_search("auto", 5)
