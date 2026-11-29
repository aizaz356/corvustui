from __future__ import annotations

import asyncio

from textual.widgets import Input, Static

from corvustui.config import Config, MemoryCfg, SafetyCfg
from corvustui.ui.app import ApprovalScreen, CorvusApp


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
