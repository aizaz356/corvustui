"""Textual terminal UI for CorvusTUI."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, LoadingIndicator, OptionList, Static

from .. import session
from ..agent.react import Agent
from ..config import Config, home_dir
from ..errors import CorvusError
from ..memory import MemoryStore
from ..personas import PersonaEngine
from ..providers.router import Router
from ..safety import SafetyGuard
from ..tools import open_tools, search_info

HELP = """[bold]Commands[/bold]
  /setup                    pick provider, model, persona, skill and web search
  /provider [name] [model]  switch provider (ollama, vllm, openai, groq, anthropic, gemini, openrouter)
  /providers                health-check every configured provider
  /models [provider]        list discovered models
  /model [name]             choose or set the model for the active provider
  /search [backend]         choose web search: auto, tavily, duckduckgo, bing, google
  /persona [name]           list or switch persona
  /skill [name|off]         list or activate a skill
  /save [name]              save the session
  /load <name>              restore a session
  /sessions                 list saved sessions
  /export [name] [md|json]  export a session
  /delete <name>            delete a saved session
  /clear                    clear the conversation
  /remember <text>          store a fact in long-term memory
  /memory [query]           memory stats or search
  /forget                   wipe long-term memory
  /stats                    performance metrics
  /trace                    show the last reasoning trace
  /audit [n]                show the safety audit log
  /tools                    list available tools
  /config                   show active configuration
  /help                     this help
  /quit                     exit

[dim]Risky shell commands and file writes ask for approval. Denied commands are blocked and logged.[/dim]"""


class ApprovalScreen(ModalScreen[bool]):
    """Modal confirmation dialog with a diff or command preview."""

    BINDINGS = [
        ("y", "approve", "Approve"),
        ("n", "deny", "Deny"),
        ("escape", "deny", "Deny"),
    ]

    def __init__(self, title: str, body: str) -> None:
        super().__init__()
        self.title_text = title
        self.body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(Text(f"Approval needed - {self.title_text}", style="bold yellow"))
            with VerticalScroll(id="preview"):
                if self.body.startswith(("---", "+++")) or "\n@@" in self.body:
                    yield Static(Syntax(self.body, "diff", word_wrap=True, theme="ansi_dark"))
                elif self.body.startswith("$ "):
                    yield Static(Syntax(self.body, "bash", word_wrap=True, theme="ansi_dark"))
                else:
                    yield Static(Text(self.body))
            with Horizontal(id="buttons"):
                yield Button("Approve [y]", id="approve", variant="success")
                yield Button("Deny [n]", id="deny", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


class SelectScreen(ModalScreen[str | None]):
    """Keyboard-driven menu used by /setup, /provider, /model and /search."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(
        self,
        title: str,
        options: list[tuple[str, str]],
        current: str | None = None,
        hint: str = "Enter to choose - Esc to cancel",
    ) -> None:
        super().__init__()
        self.title_text = title
        self.options = options
        self.current = current
        self.hint = hint

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Static(Text(self.title_text, style="bold"), id="picker_title")
            option_list = OptionList(id="picker_options")
            for value, label in self.options:
                marker = "  (active)" if value == self.current else ""
                option_list.add_option(f"{label}{marker}")
            yield option_list
            yield Static(Text(self.hint, style="dim"), id="picker_hint")

    def on_mount(self) -> None:
        options = self.query_one("#picker_options", OptionList)
        options.focus()
        for index, (value, _) in enumerate(self.options):
            if value == self.current:
                options.highlighted = index
                break

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        index = event.option_index
        self.dismiss(self.options[index][0] if 0 <= index < len(self.options) else None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class CorvusApp(App):
    TITLE = "CorvusTUI"
    SUB_TITLE = "Agentic terminal assistant"
    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+l", "clear_chat", "Clear"),
        ("f1", "show_help", "Help"),
    ]

    CSS = """
    Screen { layout: vertical; }
    #body { height: 1fr; }
    #chat { width: 1fr; padding: 0 1; }
    #sidebar { width: 40; border-left: solid $primary; padding: 0 1; }
    #side_info, #side_tools, #side_stats { margin-bottom: 1; }
    #thinking { height: 1; display: none; padding: 0 1; background: $boost; }
    #thinking.visible { display: block; }
    #thinking_spinner { width: 10; height: 1; }
    #thinking_label { width: 1fr; height: 1; padding: 0 1; color: $text-muted; }
    #status { height: 1; background: $boost; padding: 0 1; color: $text; }
    Input { dock: bottom; }
    ApprovalScreen { align: center middle; background: $background 60%; }
    #dialog { width: 86%; height: 72%; border: thick $warning; background: $surface; padding: 1 2; }
    #preview { height: 1fr; border: solid $primary; padding: 0 1; }
    #buttons { height: 3; align-horizontal: right; }
    #buttons Button { margin-left: 2; }
    SelectScreen { align: center middle; background: $background 60%; }
    #picker { width: 78%; height: auto; max-height: 80%; border: thick $primary;
              background: $surface; padding: 1 2; }
    #picker_title { margin-bottom: 1; }
    #picker_options { height: auto; max-height: 18; border: none; }
    #picker_hint { margin-top: 1; }
    .user { color: $text; text-style: bold; }
    .dim { color: $text-muted; }
    """

    def __init__(
        self,
        cfg: Config,
        persona: str | None = None,
        skill: str | None = None,
        *,
        no_mcp: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.cfg.workspace = str(Path(cfg.workspace).expanduser().resolve())
        self.persona_override = persona
        self.skill_override = skill
        self.no_mcp = no_mcp
        self.router = Router(cfg)
        self.memory: MemoryStore | None = None
        self.engine = PersonaEngine.load()
        self.agent: Agent | None = None
        self.tools = None
        self.guard: SafetyGuard | None = None
        self.session_name: str | None = None
        self.session_title: str = ""
        self.last_stats = ""
        self.busy = False
        self._stream: Static | None = None
        self._stream_buf = ""
        self._stream_plain = False

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="body"):
            yield VerticalScroll(id="chat")
            with Vertical(id="sidebar"):
                yield Static(id="side_info")
                yield Static(id="side_tools")
                yield Static(id="side_stats")
        with Horizontal(id="thinking"):
            yield LoadingIndicator(id="thinking_spinner")
            yield Static("Thinking...", id="thinking_label")
        yield Static(id="status")
        yield Input(placeholder="Message Corvus...  (/help for commands)")
        yield Footer()

    async def on_mount(self) -> None:
        self.theme = self.cfg.ui.theme if self.cfg.ui.theme else "textual-dark"
        await self._add(Text("Starting tools...", style="dim"))
        try:
            self.tools = await open_tools(
                self.cfg.workspace, prefer_mcp=not self.no_mcp,
                max_output=self.cfg.agent.max_observation_chars,
                search=self.cfg.search,
            )
        except Exception as exc:  # noqa: BLE001 - never fail to open the UI
            await self._add(Text(f"Tool startup failed: {exc}", style="red"))
        self.memory = MemoryStore(home_dir() / "memory", self.cfg.memory)
        self.guard = SafetyGuard(
            self.cfg.safety, self.cfg.workspace,
            session_id=time.strftime("ui-%Y%m%d-%H%M%S"),
        )
        self.agent = Agent(
            self.cfg, self.router, self.tools, self.guard, self.memory,
            self.engine.persona_dict(), self.engine.skill_dict(),
            trace_dir=home_dir() / "traces",
        )
        if self.persona_override:
            try:
                self.agent.set_persona(self.persona_override)
            except KeyError as exc:
                await self._add(Text(f"Persona override ignored: {exc}", style="yellow"))
        if self.skill_override:
            try:
                self.agent.set_skill(self.skill_override)
            except KeyError as exc:
                await self._add(Text(f"Skill override ignored: {exc}", style="yellow"))
        self.session_title = ""

        tool_names = ", ".join(sorted(self.tools.names)) if self.tools else "none"
        backend = self.tools.describe() if self.tools else "unavailable"
        fallback = getattr(self.tools, "fallback_reason", "") if self.tools else ""
        if fallback:
            backend += f" (MCP unavailable: {fallback[:80]})"
        await self._add(
            Text.assemble(
                ("CorvusTUI ready\n", "bold green"),
                (f"provider  {self.router.name}:{self.router.model}\n", "dim"),
                (f"search    {self.cfg.search.describe()}\n", "dim"),
                (f"tools     {backend}\n", "dim"),
                (f"memory    {self.memory.stats()}\n", "dim"),
                (f"workspace {self.cfg.workspace}\n", "dim"),
                (f"tools     {tool_names}", "dim"),
            )
        )
        self._refresh_status()
        self._refresh_sidebar()
        self.query_one(Input).focus()

    async def on_unmount(self) -> None:
        if self.tools is not None:
            await self.tools.stop()

    # ------------------------------------------------------------------
    # Widget helpers
    # ------------------------------------------------------------------
    async def _add(self, renderable, classes: str = "") -> Static:
        chat = self.query_one("#chat", VerticalScroll)
        widget = Static(renderable, classes=classes)
        await chat.mount(widget)
        chat.scroll_end(animate=False)
        return widget

    def _scroll(self) -> None:
        self.query_one("#chat", VerticalScroll).scroll_end(animate=False)

    def _refresh_status(self) -> None:
        agent = self.agent
        session_part = self.session_name or "unsaved"
        text = (
            f"{self.router.name}:{self.router.model} | "
            f"persona {agent.persona if agent else '-'} | "
            f"skill {(agent.skill if agent else None) or '-'} | "
            f"{self.tools.describe() if self.tools else 'tools -'} | "
            f"session {session_part} | {self.last_stats}"
        )
        label = Text(text)
        if self.busy:
            label.append(" | thinking...", style="bold yellow")
        self.query_one("#status", Static).update(label)

    def _set_thinking(self, active: bool, message: str = "Thinking...") -> None:
        """Show or hide the animated 'thinking' bar above the status line."""
        try:
            bar = self.query_one("#thinking")
            label = self.query_one("#thinking_label", Static)
        except Exception:  # noqa: BLE001 - widget may not be mounted yet
            return
        if active:
            label.update(Text(message, style="dim"))
            bar.add_class("visible")
            try:
                spinner = self.query_one("#thinking_spinner", LoadingIndicator)
                spinner._start_time = time.time()  # restart the animation
                spinner.refresh()
            except Exception:  # noqa: BLE001 - spinner is cosmetic
                pass
        else:
            bar.remove_class("visible")

    def _refresh_sidebar(self) -> None:
        agent = self.agent
        info = Text()
        info.append("Provider\n", style="bold")
        info.append(f"{self.router.name}:{self.router.model}\n", style="cyan")
        info.append("Web search\n", style="bold")
        info.append(f"{self.cfg.search.describe()}\n")
        info.append("Persona / skill\n", style="bold")
        info.append(f"{agent.persona if agent else '-'} / {(agent.skill if agent else None) or '-'}\n")
        info.append("Workspace\n", style="bold")
        info.append(f"{self.cfg.workspace}\n")
        info.append("Session\n", style="bold")
        info.append(f"{self.session_name or 'unsaved'}\n")
        self.query_one("#side_info", Static).update(info)

        tools = Text("Tools\n", style="bold")
        if self.tools is not None:
            tools.append(f"{self.tools.describe()}\n", style="dim")
            for spec in self.tools.specs:
                tools.append(f"- {spec.name}\n", style="dim")
        else:
            tools.append("unavailable", style="red")
        self.query_one("#side_tools", Static).update(tools)

        stats = Text("Metrics\n", style="bold")
        if agent and agent.last_metrics:
            m = agent.last_metrics
            stats.append(f"{m.line()}\n", style="dim")
        stats.append(f"Context: {agent.history_tokens if agent else 0} tokens\n", style="dim")
        stats.append(f"Memory: {self.memory.stats() if self.memory else '-'}\n", style="dim")
        if self.tools is not None and getattr(self.tools, "fallback_reason", ""):
            stats.append("MCP fallback active\n", style="yellow")
        self.query_one("#side_stats", Static).update(stats)

    # ------------------------------------------------------------------
    # Selectors: provider, model, persona, skill and web search
    # ------------------------------------------------------------------
    def _open_setup(self) -> None:
        self.push_screen(
            SelectScreen(
                "Configure CorvusTUI",
                [
                    ("provider", "Provider & model"),
                    ("search", "Web search backend"),
                    ("persona", "Persona"),
                    ("skill", "Skill"),
                ],
                hint="Enter to open - Esc to cancel",
            ),
            self._setup_selected,
        )

    def _setup_selected(self, value: str | None) -> None:
        if value == "provider":
            self._pick_provider()
        elif value == "search":
            self._pick_search()
        elif value == "persona":
            self._pick_persona()
        elif value == "skill":
            self._pick_skill()

    # -- provider / model ----------------------------------------------
    def _pick_provider(self) -> None:
        options = [
            (name, f"{name}  ({self.cfg.providers[name].kind})  {self.cfg.providers[name].default_model}")
            for name in self.router.provider_names()
        ]
        self.push_screen(
            SelectScreen("Provider", options, self.router.name),
            self._provider_selected,
        )

    def _provider_selected(self, name: str | None) -> None:
        if not name:
            return
        try:
            provider, model = self.router.use(name)
        except CorvusError as exc:
            self.notify(str(exc), severity="error")
            return
        self.notify(f"Provider: {provider}:{model}", timeout=3)
        self._refresh_status()
        self._refresh_sidebar()
        self.run_worker(self._pick_model(name), name="models", exclusive=False)

    async def _pick_model(self, provider: str) -> None:
        try:
            async with asyncio.timeout(20):
                models = await self.router.list_models(provider)
        except Exception as exc:  # noqa: BLE001 - discovery is best effort
            self.notify(f"Could not list models for {provider}: {exc}", severity="warning")
            return
        unique = list(dict.fromkeys(models))
        if not unique:
            self.notify(f"No models reported by {provider}; use /model <name>", severity="warning")
            return
        options = [(model, model) for model in unique[:60]]
        choice = await self.push_screen_wait(
            SelectScreen(f"Model for {provider}", options, self.router.model)
        )
        if not choice:
            return
        _, model = self.router.set_model(choice)
        self.notify(f"Model: {model}", timeout=3)
        self._refresh_status()
        self._refresh_sidebar()

    # -- web search -----------------------------------------------------
    def _pick_search(self) -> None:
        info = search_info()
        options = [
            ("auto", f"auto  (currently {info['backend']})"),
            ("tavily", "tavily  (needs $TAVILY_API_KEY)"),
            ("duckduckgo", "duckduckgo  (no key)"),
            ("bing", "bing  (no key)"),
            ("google", "google  (no key)"),
        ]
        self.push_screen(
            SelectScreen("Web search backend", options, self.cfg.search.backend),
            self._search_selected,
        )

    def _search_selected(self, backend: str | None) -> None:
        if not backend:
            return
        self.cfg.search.backend = backend  # type: ignore[assignment]
        self.run_worker(self._apply_search(), name="search", exclusive=True)

    async def _apply_search(self) -> None:
        old = self.tools
        try:
            self.tools = await open_tools(
                self.cfg.workspace,
                prefer_mcp=not self.no_mcp,
                max_output=self.cfg.agent.max_observation_chars,
                search=self.cfg.search,
            )
        except Exception as exc:  # noqa: BLE001 - keep the old registry
            self.notify(f"Could not switch search backend: {exc}", severity="error")
            return
        if self.agent is not None:
            self.agent.tools = self.tools
        if old is not None:
            try:
                await old.stop()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
        self.notify(f"Web search: {search_info()['backend']}", timeout=3)
        self._refresh_status()
        self._refresh_sidebar()

    # -- persona / skill -------------------------------------------------
    def _pick_persona(self) -> None:
        current = self.agent.persona if self.agent else None
        options = [(name, name) for name in self.engine.persona_names]
        self.push_screen(SelectScreen("Persona", options, current), self._persona_selected)

    def _persona_selected(self, name: str | None) -> None:
        if not name or self.agent is None:
            return
        try:
            self.agent.set_persona(name)
        except KeyError as exc:
            self.notify(str(exc), severity="error")
            return
        self.notify(f"Persona: {name}", timeout=3)
        self._refresh_status()
        self._refresh_sidebar()

    def _pick_skill(self) -> None:
        current = (self.agent.skill if self.agent else None) or "off"
        options = [("off", "off (no skill)")]
        options += [(name, name) for name in self.engine.skill_names]
        self.push_screen(SelectScreen("Skill", options, current), self._skill_selected)

    def _skill_selected(self, name: str | None) -> None:
        if not name or self.agent is None:
            return
        try:
            selected = self.agent.set_skill(None if name == "off" else name)
        except KeyError as exc:
            self.notify(str(exc), severity="error")
            return
        self.notify("Skill off" if selected is None else f"Skill: {selected}", timeout=3)
        self._refresh_status()
        self._refresh_sidebar()

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text or self.agent is None:
            return
        if text.startswith("/"):
            await self._command(text)
            return
        if self.busy:
            self.notify("Please wait for the current response.", severity="warning")
            return
        await self._add(Text(f"> {text}", style="bold cyan"), classes="user")
        if not self.session_title:
            self.session_title = text[:60]
        self.run_worker(self._chat(text), exclusive=True, name="chat")

    async def _chat(self, text: str) -> None:
        assert self.agent is not None
        self.busy = True
        inp = self.query_one(Input)
        inp.disabled = True
        self._stream = None
        self._stream_buf = ""
        self._stream_plain = False
        thinking = True
        self._set_thinking(True)
        self._refresh_status()

        async def emit(kind: str, data) -> None:
            nonlocal thinking
            if thinking and kind in {"token", "thought", "tool", "observation", "safety"}:
                thinking = False
                self._set_thinking(False)
                self._refresh_status()
            if kind == "token":
                await self._emit_token(str(data))
            elif kind == "thought":
                await self._add(Text(f"thought  {data}", style="dim"))
                self._scroll()
            elif kind == "tool":
                self._stream = None
                self._stream_buf = ""
                await self._add(Text(f"tool     {data}", style="yellow"))
                self._scroll()
            elif kind == "observation":
                await self._add(Text(f"         {str(data)[:900]}", style="dim"))
                self._scroll()
            elif kind == "safety":
                level = data.get("level") if isinstance(data, dict) else str(data)
                reason = data.get("reason", "") if isinstance(data, dict) else ""
                if level in ("confirm", "deny", "error"):
                    style = {"deny": "bold red", "confirm": "yellow"}.get(level, "red")
                    await self._add(Text(f"safety   {level}: {reason}", style=style))
                    self._scroll()
            elif kind == "done":
                self.last_stats = data.line()
                self._refresh_status()
                self._refresh_sidebar()

        async def approve(title: str, body: str) -> bool:
            result = await self.push_screen_wait(ApprovalScreen(title, body))
            return bool(result)

        try:
            await self.agent.run(text, emit, approve)
        except asyncio.CancelledError:
            raise
        except CorvusError as exc:
            await self._add(Text(f"Error: {exc}", style="red"))
        except Exception as exc:  # noqa: BLE001 - show, do not crash the UI
            await self._add(Text(f"Unexpected error: {type(exc).__name__}: {exc}", style="red"))
        finally:
            self._stream = None
            self._stream_buf = ""
            self.busy = False
            self._set_thinking(False)
            inp.disabled = False
            inp.focus()
            self._refresh_status()
            self._refresh_sidebar()

    async def _emit_token(self, token: str) -> None:
        if not token:
            return
        self._stream_buf += token
        if self._stream is None:
            self._stream = await self._add(Markdown(self._stream_buf) if self.cfg.ui.stream_markdown
                                           else Text(self._stream_buf))
        else:
            try:
                self._stream.update(
                    Markdown(self._stream_buf) if self.cfg.ui.stream_markdown
                    else Text(self._stream_buf)
                )
            except Exception:  # noqa: BLE001 - malformed Markdown while streaming
                self._stream.update(Text(self._stream_buf))
        self._scroll()

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    async def _command(self, line: str) -> None:
        command, _, rest = line[1:].partition(" ")
        command = command.lower().strip()
        rest = rest.strip()
        agent = self.agent
        assert agent is not None
        message: str | Text | Table = ""

        try:
            if command == "help":
                message = Text.from_markup(HELP)
            elif command == "setup":
                self._open_setup()
                return
            elif command == "search":
                if not rest:
                    self._pick_search()
                    return
                if rest not in ("auto", "tavily", "duckduckgo", "bing", "google"):
                    raise ValueError("usage: /search auto|tavily|duckduckgo|bing|google")
                self._search_selected(rest)
                return
            elif command == "provider":
                if not rest:
                    self._pick_provider()
                    return
                parts = rest.split()
                name, model = self.router.use(parts[0], parts[1] if len(parts) > 1 else None)
                message = f"Using {name}:{model}"
            elif command == "providers":
                message = await self._health_table()
            elif command == "models":
                models = await self.router.list_models(rest or None)
                message = f"Models for {rest or self.router.name}:\n" + "\n".join(f"- {m}" for m in models)
            elif command == "model":
                if not rest:
                    self.run_worker(self._pick_model(self.router.name), name="models", exclusive=False)
                    return
                _, model = self.router.set_model(rest)
                message = f"Model set to {model}"
            elif command == "persona":
                if not rest:
                    message = "Personas: " + ", ".join(
                        f"*{n}*" if n == agent.persona else n for n in self.engine.persona_names
                    )
                else:
                    message = f"Persona: {agent.set_persona(rest)}"
            elif command == "skill":
                if not rest:
                    message = "Skills: " + ", ".join(
                        f"*{n}*" if n == agent.skill else n for n in self.engine.skill_names
                    )
                else:
                    selected = agent.set_skill(rest)
                    message = "Skill off" if selected is None else f"Skill: {selected}"
            elif command == "save":
                self.session_name = session.save(
                    agent.history, self._meta(), rest or None
                )
                message = f"Saved session '{self.session_name}'"
            elif command == "load":
                if not rest:
                    raise ValueError("usage: /load <name>")
                history, meta = session.load(rest)
                agent.history = history
                self.session_name = meta.name
                self.session_title = meta.title
                if meta.provider in self.router.provider_names():
                    self.router.use(meta.provider, meta.model or None)
                if meta.persona in self.engine.personas:
                    agent.persona = meta.persona
                agent.skill = meta.skill if meta.skill in self.engine.skills else None
                message = f"Loaded '{meta.name}' ({len(history)} messages)"
            elif command == "sessions":
                sessions = session.store().list()
                message = "\n".join(m.line() for m in sessions) or "No saved sessions."
            elif command == "export":
                parts = rest.split()
                name = parts[0] if parts else self.session_name
                fmt = parts[1] if len(parts) > 1 else "md"
                if not name:
                    raise ValueError("save the session first or use /export <name>")
                path = session.export(name, fmt)
                message = f"Exported to {path}"
            elif command == "delete":
                if not rest:
                    raise ValueError("usage: /delete <name>")
                deleted = session.store().delete(rest)
                message = f"Deleted '{rest}'" if deleted else f"No session '{rest}'"
            elif command == "clear":
                agent.reset()
                self.query_one("#chat", VerticalScroll).remove_children()
                self.session_name = None
                self.session_title = ""
                message = "Conversation cleared."
            elif command == "remember":
                if not rest:
                    raise ValueError("usage: /remember <text>")
                stored = self.memory.add(rest, {"src": "manual"}) if self.memory else False
                message = "Stored in long-term memory." if stored else "Already known or memory disabled."
            elif command == "memory":
                if self.memory is None:
                    message = "Memory disabled."
                elif rest:
                    results = self.memory.query(rest, 5)
                    message = "\n".join(f"- {m[:300]}" for m in results) or "Nothing relevant found."
                else:
                    message = self.memory.stats()
            elif command == "forget":
                if self.memory is not None:
                    self.memory.clear()
                message = "Long-term memory cleared."
            elif command == "stats":
                message = agent.bench.summary()
                if agent.last_metrics:
                    message += "\nLast run: " + agent.last_metrics.line()
            elif command == "trace":
                if agent.trace is None:
                    message = "No trace yet."
                else:
                    message = agent.trace.to_markdown()
            elif command == "audit":
                limit = int(rest) if rest.isdigit() else 10
                message = self.guard.audit_summary(limit) if self.guard else "Safety disabled."
            elif command == "tools":
                message = "\n".join(
                    f"- {spec.name}: {spec.description}" for spec in (self.tools.specs if self.tools else [])
                ) or "No tools."
            elif command == "config":
                source = getattr(self.cfg, "_source", "built-in defaults")
                message = (
                    f"config: {source}\nworkspace: {self.cfg.workspace}\n"
                    f"provider: {self.router.name}:{self.router.model}\n"
                    f"web search: {self.cfg.search.describe()}\n"
                    f"iterations: {self.cfg.agent.max_iterations} | "
                    f"context budget: {self.cfg.agent.context_budget_tokens} tokens\n"
                    f"safety: {self.cfg.safety.mode} | memory: {self.cfg.memory.backend} | "
                    f"tools: {self.tools.describe() if self.tools else '-'}"
                )
            elif command in ("quit", "exit", "q"):
                self.exit()
                return
            else:
                message = f"Unknown command /{command}. Try /help"
        except (CorvusError, KeyError, ValueError, OSError) as exc:
            message = f"Error: {exc}"
        except Exception as exc:  # noqa: BLE001
            message = f"Error: {type(exc).__name__}: {exc}"

        if isinstance(message, (Text, Table)):
            await self._add(message)
        else:
            await self._add(Text(str(message), style="green"))
        self._refresh_status()
        self._refresh_sidebar()

    def _meta(self) -> dict:
        agent = self.agent
        return {
            "title": self.session_title,
            "provider": self.router.name,
            "model": self.router.model,
            "persona": agent.persona if agent else "default",
            "skill": agent.skill if agent else None,
            "workspace": self.cfg.workspace,
        }

    async def _health_table(self) -> Table:
        infos = await self.router.health_all()
        table = Table(title="Provider health", expand=True)
        table.add_column("Provider", style="cyan")
        table.add_column("Model")
        table.add_column("Status")
        table.add_column("Detail", overflow="fold")
        for info in infos:
            table.add_row(
                info.name,
                info.model,
                Text("OK", style="green") if info.ok else Text("FAIL", style="red"),
                info.detail,
            )
        return table

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def action_clear_chat(self) -> None:
        self.query_one("#chat", VerticalScroll).remove_children()

    def action_show_help(self) -> None:
        self.run_worker(self._add(Text.from_markup(HELP)))
