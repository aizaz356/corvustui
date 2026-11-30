from __future__ import annotations

import asyncio

from textual.widgets import Input, Static

from corvustui.config import Config, MemoryCfg, SafetyCfg
from corvustui.tools import search_info
from corvustui.ui.app import ApprovalScreen, CorvusApp, SelectScreen


def test_app_mounts_and_builds_agent(tmp_path):
    cfg = Config(
        providers={"fake": {"kind": "openai_compat", "default_model": "m"}},
        default_provider="fake",
        workspace=str(tmp_path),
        memory=MemoryCfg(enabled=True, backend="jsonl"),
        safety=SafetyCfg(audit=False),
    )

    async def go():
        app = CorvusApp(cfg)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            assert app.agent is not None
            assert app.query_one(Input) is not None
            assert app.query_one("#status", Static) is not None
            assert app.query_one("#side_tools", Static) is not None
            assert "fake:m" in str(app.query_one("#status", Static).render())

    asyncio.run(go())


def test_approval_screen_composes():
    screen = ApprovalScreen("write_file", "--- a/x\n+++ b/x\n@@\n-old\n+new")
    assert screen.title_text == "write_file"
    assert "+new" in screen.body


def test_thinking_indicator_toggles_and_status(tmp_path):
    cfg = Config(
        providers={"fake": {"kind": "openai_compat", "default_model": "m"}},
        default_provider="fake",
        workspace=str(tmp_path),
        memory=MemoryCfg(enabled=True, backend="jsonl"),
        safety=SafetyCfg(audit=False),
    )

    async def go():
        app = CorvusApp(cfg)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            bar = app.query_one("#thinking")
            assert not bar.has_class("visible")

            app._set_thinking(True, "Thinking...")
            await pilot.pause()
            assert bar.has_class("visible")
            assert "Thinking" in str(app.query_one("#thinking_label", Static).render())

            app.busy = True
            app._refresh_status()
            assert "thinking" in str(app.query_one("#status", Static).render()).lower()

            app._set_thinking(False)
            await pilot.pause()
            assert not bar.has_class("visible")

    asyncio.run(go())


def test_select_screen_lists_options():
    screen = SelectScreen("Pick", [("a", "Alpha"), ("b", "Beta")], current="b")
    assert screen.title_text == "Pick"
    assert screen.options == [("a", "Alpha"), ("b", "Beta")]
    assert screen.current == "b"


def test_setup_and_provider_pickers_open(tmp_path):
    cfg = Config(
        providers={
            "alpha": {"kind": "openai_compat", "default_model": "m1"},
            "beta": {"kind": "openai_compat", "default_model": "m2"},
        },
        default_provider="alpha",
        workspace=str(tmp_path),
        memory=MemoryCfg(enabled=False),
        safety=SafetyCfg(audit=False),
    )

    async def go():
        app = CorvusApp(cfg)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            app._open_setup()
            await pilot.pause()
            assert isinstance(app.screen, SelectScreen)
            assert app.screen.title_text == "Configure CorvusTUI"
            await pilot.press("escape")
            await pilot.pause()

            app._pick_provider()
            await pilot.pause()
            assert isinstance(app.screen, SelectScreen)
            assert [value for value, _ in app.screen.options] == ["alpha", "beta"]
            assert app.screen.current == "alpha"
            await pilot.press("escape")
            await pilot.pause()

    asyncio.run(go())


def test_search_backend_switch_updates_tools(tmp_path):
    cfg = Config(
        providers={"fake": {"kind": "openai_compat", "default_model": "m"}},
        default_provider="fake",
        workspace=str(tmp_path),
        memory=MemoryCfg(enabled=False),
        safety=SafetyCfg(audit=False),
    )

    async def go():
        app = CorvusApp(cfg)
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            app._search_selected("duckduckgo")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.cfg.search.backend == "duckduckgo"
            assert search_info()["backend"] == "duckduckgo"
            assert "duckduckgo" in str(app.query_one("#side_info", Static).render())

    asyncio.run(go())
