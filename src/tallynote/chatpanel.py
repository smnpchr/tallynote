"""The chat panel (F6): a conversation with a model about the notebook and its data.

The model is told the frames' census and the cells (`chat.build_context`); code in its
replies goes into cells only when asked (F7 inserts, Shift+F7 replaces), never runs by
itself. Requests run in a thread so the editor stays responsive; Esc stops a reply.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from rich.markdown import Markdown
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, Static

from . import llm
from .chat import CHARS_PER_TOKEN, Context, code_blocks, fit_request

SETUP = """\
Chat needs a connection to a model. Pick one in the command palette (Ctrl+P):
{choices}

or start with one every time, in {path}:

  [llm]
  use = "claude"

claude needs pip install 'tallynote[claude]' and ANTHROPIC_API_KEY; huggingface needs
HF_TOKEN. Your own connections (a LiteLLM proxy, a local server) go there too:

  [llm.local]
  url = "http://localhost:4000"
"""

REDRAW_EVERY = 0.1  # seconds between redraws of a reply being written
WAITING_EVERY = 0.5  # seconds between redraws of the wait for the first word
THOUGHT_SHOWN = 240  # characters of a reasoning model's latest thinking shown while it thinks


class ChatPanel(Vertical):
    DEFAULT_CSS = """
    ChatPanel { width: 45%; border-left: tall $panel-lighten-1; padding: 0 1; display: none; }
    ChatPanel > #chat-head { height: auto; color: $text-muted; }
    ChatPanel > #chat-log { height: 1fr; }
    ChatPanel .you { margin-top: 1; text-style: bold; }
    ChatPanel .note { color: $text-muted; }
    ChatPanel .error { color: $error; }
    ChatPanel .reply { margin-top: 1; }
    ChatPanel .actions { color: $accent; margin-bottom: 1; }
    """
    BINDINGS = [Binding("escape", "escape", "Stop / back", show=False)]

    def __init__(self) -> None:
        super().__init__(id="chat")
        self.history: list[dict[str, str]] = []  # the conversation, without the system message
        self.replies: list[str] = []  # finished replies, numbered for their insert/replace links
        self.connection: str | None = None  # chosen in the palette; None: the settings' default
        self.share_output: bool | None = None  # chosen in the palette; None: the connection's setting
        self.connections: list[str] = []  # the names on offer, for the command palette
        self.model: str | None = None  # the model in use, once known
        self.models: list[str] = []  # what the connection offers, for the command palette
        self._stop = threading.Event()
        self.answering = False
        # The reply being waited for: since when, what the model thought so far, and whether
        # it has started on the answer (set from the thread that reads the reply).
        self._asked_at = 0.0
        self._phase = ""  # what is being waited for, until the first word
        self._thought = ""
        self._writing = False

    def compose(self) -> ComposeResult:
        yield Static(Text("chat · F6 back to the code · Esc stops a reply or closes", style="dim"), id="chat-head")
        yield VerticalScroll(id="chat-log")
        yield Input(placeholder="Ask about the notebook · Enter sends", id="chat-input")

    # -- the log -------------------------------------------------------------------------

    @property
    def log_view(self) -> VerticalScroll:
        return self.query_one("#chat-log", VerticalScroll)

    def add(self, renderable: Any, classes: str = "", before: Static | None = None) -> Static:
        w = Static(renderable, classes=classes)
        self.log_view.mount(w, before=before)
        self.log_view.scroll_end(animate=False)
        return w

    def note(self, text: str, error: bool = False) -> None:
        self.add(Text(text), "error" if error else "note")

    def clear(self) -> None:
        self.history.clear()
        self.replies.clear()
        self.log_view.remove_children()

    def settings(self) -> llm.Settings:
        settings = llm.load_settings()
        self.connections = list(settings.connections)
        return settings

    def current(self) -> llm.Connection | None:
        """The connection questions go to now; raises LLMError when the settings are wrong."""
        return self.settings().get(self.connection)

    def offer(self) -> tuple[list[str], str | None]:
        """For the command palette: the connections, and the name of the one in use."""
        try:
            cfg = self.current()
        except llm.LLMError:
            return self.connections, self.connection
        return self.connections, cfg.name if cfg else None

    def use_connection(self, name: str) -> None:
        """Switch connection; the conversation carries over to the next question."""
        self.connection = name
        self.model = None
        self.models = []
        try:
            cfg = self.current()
        except llm.LLMError as e:
            self.note(str(e), error=True)
            return
        self.set_head(cfg)
        if self.history:
            self.note(f"Now asking {name} ({cfg.where}); the conversation so far goes along.")

    @staticmethod
    def budget_tokens(cfg: llm.Connection | None) -> int:
        """How much notebook and data a question carries: `context_tokens`, and never more
        than half of what a request may hold, so the conversation has room."""
        if cfg is None:
            return 6000
        return min(cfg.context_tokens, cfg.max_request_bytes // 2 // CHARS_PER_TOKEN)

    def sharing(self, cfg: llm.Connection | None) -> bool:
        """Whether questions carry the output of the cell edited last. `cfg` None: the current one."""
        if self.share_output is not None:
            return self.share_output
        if cfg is None:
            try:
                cfg = self.current()
            except llm.LLMError:
                return False
        return bool(cfg and cfg.share_output)

    def share(self, on: bool) -> None:
        self.share_output = on
        self.note("Questions now also carry what the cell edited last showed (up to "
                  "20 rows of a table)." if on else "Questions no longer carry cell output.")
        try:
            self.set_head(self.current())
        except llm.LLMError:
            pass

    def use_model(self, model: str) -> None:
        self.model = model
        try:
            self.set_head(self.current())
        except llm.LLMError:
            pass

    def set_head(self, cfg: llm.Connection | None) -> None:
        model = self.model or (cfg and (cfg.model or (cfg.models[0] if cfg.models else None))) or "model?"
        where = f"{cfg.name}: {model} at {cfg.where}" if cfg else "no connection chosen"
        if self.sharing(cfg):
            where += " · output shared"
        self.query_one("#chat-head", Static).update(
            Text(f"chat · {where} · F6 back to the code · Esc stops a reply or closes", style="dim"))

    def focus_input(self) -> None:
        self.query_one("#chat-input", Input).focus()

    # -- sending ---------------------------------------------------------------------------

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        text = event.value.strip()
        if not text:
            return
        if self.answering:
            self.app.notify("A reply is still being written: Esc stops it")
            return
        event.input.value = ""
        self.send(text)

    def send(self, text: str) -> None:
        try:
            cfg = self.current()
        except llm.LLMError as e:
            self.note(str(e), error=True)
            return
        if cfg is None:
            choices = "\n".join(f"  Chat: connect to {n}" for n in self.connections)
            self.note(SETUP.format(choices=choices, path=llm.config_path()))
            return
        self.add(Text(text), "you")
        self.history.append({"role": "user", "content": text})
        self.answering = True
        self._stop.clear()
        self.run_worker(self._answer(cfg), group="chat", exclusive=True)

    async def _answer(self, cfg: llm.Connection) -> None:
        # From Enter on, the reply says what it waits for and for how long: the frames' census,
        # the model list and the model itself can each take a while.
        reply = self.add(Text("…", style="dim"), "reply")
        self._asked_at, self._thought, self._writing = time.monotonic(), "", False
        self._phase = "reading the notebook's frames"
        waiting = self.set_interval(WAITING_EVERY, lambda: self._show_waiting(reply))
        try:
            ctx: Context = await self.app.chat_context(  # type: ignore[attr-defined]
                self.budget_tokens(cfg), self.sharing(cfg))
            if not self.models:  # for the command palette's model choice, and the default
                self._phase = f"asking {cfg.where} for its models"
                try:
                    self.models = await asyncio.to_thread(llm.list_models, cfg)
                except llm.LLMError:
                    if not cfg.model:
                        raise
            if self.model is None:  # the palette's choice stays; else the setting, else the first listed
                self.model = cfg.model or (self.models[0] if self.models else None)
                if self.model is None:
                    raise llm.LLMError(f"{cfg.where} lists no models: set model in [llm.{cfg.name}]")
            self.set_head(cfg)
            try:
                fitted = fit_request(ctx.text, self.history, cfg.max_request_bytes)
            except ValueError as e:
                raise llm.LLMError(f"Not sent: {e}, over max_request_bytes = "
                                   f"{cfg.max_request_bytes:,} in [llm.{cfg.name}]") from e
            sent = f"sent: {ctx.summary()}"
            if fitted.turns_left_out:
                sent += (f" · the {fitted.turns_left_out} oldest question{'s' * (fitted.turns_left_out != 1)}"
                         f" and replies left out")
            if fitted.system_shortened:
                sent += " · notebook shortened"
            if fitted.turns_left_out or fitted.system_shortened:
                sent += f" (request limit {cfg.max_request_bytes:,} bytes)"
            self.add(Text(sent), "note", before=reply)
            messages = fitted.messages
            self._phase = "waiting for the model"
            text = "" if self._stop.is_set() else await asyncio.to_thread(
                self._stream, cfg, self.model, messages, reply)
        except llm.LLMError as e:
            self.history.pop()  # unanswered: asking again should not send it twice
            if not self._writing:
                reply.remove()
            self.note(str(e), error=True)
            return
        finally:
            waiting.stop()
            self.answering = False
        stopped = self._stop.is_set()
        if not text:
            self.history.pop()
            if not stopped:
                took = int(time.monotonic() - self._asked_at)
                self.note(f"The model thought for {took} s but wrote no answer." if self._thought
                          else "The model sent an empty reply.", error=True)
            reply.update(Text("(stopped)" if stopped else "", style="dim"))
            return
        self.history.append({"role": "assistant", "content": text})
        self.replies.append(text)
        reply.update(Markdown(text + ("\n\n*(stopped)*" if stopped else "")))
        n = len(self.replies) - 1
        blocks = code_blocks(text)
        if blocks:
            cells = f"{len(blocks)} cells" if len(blocks) > 1 else "a cell"
            self.add(f"[@click=app.chat_insert({n})]▸ insert as {cells} below[/] · "
                     f"[@click=app.chat_replace({n})]▸ replace the cell[/]  [dim]F7 · ⇧F7[/]",
                     "actions")
        self.log_view.scroll_end(animate=False)

    def _stream(self, cfg: llm.Connection, model: str, messages: list[dict], reply: Static) -> str:
        """In a thread: collect the reply, redrawing it every so often."""
        text = ""
        shown = 0.0
        for piece in llm.stream_chat(cfg, model, messages, cancelled=self._stop.is_set,
                                     thinking=self._think):
            self._writing = True
            text += piece
            now = time.monotonic()
            if now - shown >= REDRAW_EVERY:
                shown = now
                self.app.call_from_thread(self._redraw, reply, text)
        return text

    def _think(self, piece: str) -> None:
        """In the reading thread: a reasoning model's thinking, shown until the answer starts."""
        self._thought += piece

    def _show_waiting(self, reply: Static) -> None:
        """Until the first word of the answer: how long it has been, and the latest thinking."""
        if self._writing:
            return
        waited = f"{int(time.monotonic() - self._asked_at)} s"
        if self._thought:
            latest = " ".join(self._thought[-THOUGHT_SHOWN * 2:].split())[-THOUGHT_SHOWN:]
            reply.update(Text(f"thinking · {waited} · Esc stops\n…{latest}", style="dim"))
        else:
            reply.update(Text(f"… {self._phase} · {waited} · Esc stops", style="dim"))
        self.log_view.scroll_end(animate=False)

    def _redraw(self, reply: Static, text: str) -> None:
        reply.update(Markdown(text))
        self.log_view.scroll_end(animate=False)

    # -- keys ----------------------------------------------------------------------------

    def action_escape(self) -> None:
        if self.answering:
            self._stop.set()
        else:
            self.app.close_chat()  # type: ignore[attr-defined]

    def code_of(self, n: int) -> list[str]:
        """The code blocks of reply `n` (-1: the latest)."""
        if not self.replies:
            return []
        try:
            return code_blocks(self.replies[n])
        except IndexError:
            return []
