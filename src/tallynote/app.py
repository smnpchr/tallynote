"""The editor: a notebook of `# %%` cells with census-backed completion."""

from __future__ import annotations

import asyncio
import itertools
import os
import re
from typing import Any

from dataclasses import dataclass

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Footer, Header, Static, TextArea
from textual.widgets.text_area import Selection

from . import cells as cellfile
from . import indent, pairs, rename
from .client import KernelClient, KernelError, find_python
from .calltip import CallSite, call_sites, format_call
from .context import expr_before, lex
from .chatpanel import ChatInput, ChatPanel
from .dialogs import FileNameDialog, QuitDialog, RenameDialog, ReplaceDialog
from .history import (CellState, DeleteCell, History, InsertCell, JoinCells, Operation, ReplaceTexts,
                      SplitCell, join_texts, split_text)
from .protocol import Completion, KernelGone
from .searchbar import SearchBar

MENU_ROWS = 12
PLAIN_TYPES = {"int", "float", "str", "bool", "NoneType", "list", "dict", "tuple", "set", "bytes", "complex"}
AUTO_KINDS = ("column", "value")


@dataclass
class Menu:
    """A completion answer from the kernel."""

    items: list[Completion]
    title: str
    kind: str  # the cursor context: column / value / attr / general
    frag: str  # what has been typed of the thing being completed


# --- completion menu -----------------------------------------------------------------


class CompletionMenu(Widget):
    """A list that floats over the editor. Never takes focus: the editor drives it."""

    DEFAULT_CSS = """
    CompletionMenu {
        layer: overlay;
        position: absolute;
        width: auto;
        min-width: 30;
        max-width: 90;
        height: auto;
        background: $panel;
        border: round $accent;
        padding: 0 1;
        display: none;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.result: Menu | None = None
        self.index = 0
        self.top = 0

    @property
    def items(self) -> list[Completion]:
        return self.result.items if self.result else []

    @property
    def visible(self) -> bool:
        return self.display

    def show(self, result: Menu, x: int, y: int) -> None:
        self.result = result
        self.index = 0
        self.top = 0
        rows = min(len(result.items), MENU_ROWS) + 3
        screen_h = self.screen.size.height
        if y + 1 + rows > screen_h and y - rows >= 0:
            y = y - rows
        else:
            y = y + 1
        self.styles.offset = (max(0, x - 2), max(0, y))
        self.display = True
        self.refresh(layout=True)

    def hide(self) -> None:
        self.display = False
        self.result = None

    def move(self, delta: int) -> None:
        if not self.items:
            return
        self.index = (self.index + delta) % len(self.items)
        if self.index < self.top:
            self.top = self.index
        elif self.index >= self.top + MENU_ROWS:
            self.top = self.index - MENU_ROWS + 1
        self.refresh()

    @property
    def selected(self) -> Completion | None:
        return self.items[self.index] if self.items else None

    def render(self) -> Text:
        r = self.result
        out = Text()
        if r is None:
            return out
        if r.title:
            out.append(r.title + "\n", style="dim italic")
        if not r.items:
            out.append("nothing to offer", style="dim")
            return out
        width = max(len(c.label) for c in r.items[: self.top + MENU_ROWS]) + 2
        width = min(width, 48)
        prev_group = r.items[self.top - 1].group if self.top else None
        for i in range(self.top, min(len(r.items), self.top + MENU_ROWS)):
            c = r.items[i]
            if c.group != prev_group and c.group in ("sparse", "empty") :
                out.append(f"── {c.group} " + "─" * 12 + "\n", style="dim")
            prev_group = c.group
            style = "reverse" if i == self.index else ""
            label = c.label if len(c.label) <= width else c.label[: width - 1] + "…"
            out.append(label.ljust(width), style=style + (" dim" if c.group == "empty" else ""))
            out.append(" " + c.meta, style=("reverse " if i == self.index else "") + "dim")
            out.append("\n")
        more = len(r.items) - (self.top + MENU_ROWS)
        if more > 0:
            out.append(f"… {more} more", style="dim")
        else:
            out.rstrip()
        return out


# --- one cell ------------------------------------------------------------------------


class CodeArea(TextArea):
    """The editor of one cell. Knows when to ask for completion."""

    class Navigate(Message):
        def __init__(self, area: "CodeArea", direction: int) -> None:
            super().__init__()
            self.area = area
            self.direction = direction

    line_numbers = True  # for every cell; toggled from the command palette

    BINDINGS = [
        Binding("ctrl+down", "step_down", "Output table, or next cell", show=False),
        Binding("ctrl+up", "step_up", "Previous output table, or previous cell", show=False),
        # Ctrl+/ is unreliable: terminals send it as Ctrl+_ (kitty keeps that for zooming out), or not
        # at all where / needs Shift. Ctrl+# is what editors use for this on a German keyboard.
        Binding("ctrl+number_sign", "toggle_comment", "Comment / uncomment", show=False),
        Binding("ctrl+k", "cut_line", "Cut line", show=False),  # as in nano, not Textual's "to line end"
    ]

    _cutting = False  # the last key was Ctrl+K: the next one adds to what was cut

    def action_cut_line(self) -> None:
        """Ctrl+K cuts the cursor's line, or every selected line, to the clipboard; in a row, they add up."""
        if self.read_only:
            return
        result = self._delete_cursor_line()
        if result is None:
            return
        text = result.replaced_text
        if not text.endswith("\n"):
            text += "\n"  # the last line has no line break of its own: pasted, it should still be a line
        self.app.copy_to_clipboard((self.app.clipboard if self._cutting else "") + text)
        self._cutting = True
        row = self.cursor_location[0]
        self.move_cursor((row, 0))

    def on_mouse_down(self) -> None:
        self._cutting = False

    def action_toggle_comment(self) -> None:
        """Ctrl+# comments out the cursor's line or the selected lines, or uncomments them."""
        if self.read_only:
            return
        start, end = self.selection
        first, last = sorted((start[0], end[0]))
        if last > first and max(start, end)[1] == 0:
            last -= 1  # a selection that ends at a line's start does not include that line
        old = [self.document[i] for i in range(first, last + 1)]
        new = indent.toggle_comment(old)
        if [line for line, _ in new] == old:
            return
        self.replace("\n".join(line for line, _ in new), (first, 0), (last, len(old[-1])))

        def shift(loc: tuple[int, int]) -> tuple[int, int]:
            row, col = loc
            if not first <= row <= last:
                return loc
            line, at = new[row - first]
            if col < at:
                return loc
            return row, max(at, col + len(line) - len(old[row - first]))

        self.selection = Selection(shift(start), shift(end))

    def action_step_down(self) -> None:
        """Ctrl+↓ goes one stop down: into this cell's table if it scrolls, else to the next cell."""
        if self.cell.output.scrollable:
            self.cell.output.enter()
        else:
            self.app.action_focus_cell(1)  # type: ignore[attr-defined]

    def action_step_up(self) -> None:
        """Ctrl+↑, the reverse: into the previous cell's table if it scrolls, else to the previous cell."""
        cells = self.app.cells()  # type: ignore[attr-defined]
        i = cells.index(self.cell)
        if i == 0:
            return
        above = cells[i - 1]
        if above.output.scrollable:
            above.output.enter(from_below=True)
        else:
            above.area.focus()
            last = above.area.document.line_count - 1
            above.area.move_cursor((last, len(above.area.document[last])))
            above.scroll_visible()

    def __init__(self, text: str) -> None:
        super().__init__(
            text,
            language="python",
            theme="monokai",
            soft_wrap=False,
            tab_behavior="indent",
            show_line_numbers=CodeArea.line_numbers,
        )

    @property
    def menu(self) -> CompletionMenu:
        return self.app.query_one(CompletionMenu)

    @property
    def cell(self) -> "Cell":
        return self.parent  # type: ignore[return-value]

    # navigation: up/down drive the menu, or leave the cell at its edges
    def action_cursor_up(self, select: bool = False) -> None:
        if self.menu.visible and not select:
            self.menu.move(-1)
        elif not select and self.cursor_location[0] == 0:
            self.post_message(self.Navigate(self, -1))
        else:
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        if self.menu.visible and not select:
            self.menu.move(1)
        elif not select and self.cursor_location[0] == self.document.line_count - 1:
            self.post_message(self.Navigate(self, 1))
        else:
            super().action_cursor_down(select)

    async def _on_key(self, event: events.Key) -> None:
        if event.key != "ctrl+k":
            self._cutting = False
        menu = self.menu
        if menu.visible:
            if event.key in ("tab", "enter"):
                event.stop()
                event.prevent_default()
                if menu.selected:
                    self.accept(menu.selected)
                menu.hide()
                return
            if event.key == "escape":
                event.stop()
                event.prevent_default()
                menu.hide()
                return
            if event.key in ("pageup", "pagedown"):
                event.stop()
                event.prevent_default()
                menu.move(-MENU_ROWS if event.key == "pageup" else MENU_ROWS)
                return
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            self.app.action_close_panel()
            return
        if not self.read_only and self._indentation_key(event.key):
            event.stop()
            event.prevent_default()
            return
        if not self.read_only and event.character and self._pair_key(event.character):
            event.stop()
            event.prevent_default()
            self.call_after_refresh(self.app.update_completion, self, False)  # type: ignore[attr-defined]
            return
        await super()._on_key(event)
        if event.character == ":":
            self._dedent_branch()
        if event.is_printable:
            self.call_after_refresh(self.app.update_completion, self, False)  # type: ignore[attr-defined]

    # -- indentation -------------------------------------------------------------------

    def _indentation_key(self, key: str) -> bool:
        """Enter keeps (or adds, or drops) indentation; Tab and Shift+Tab shift selected lines."""
        start, end = self.selection
        if key == "enter":
            first, last = sorted((start, end))
            before = self.get_text_range((0, 0), first)
            line = self.document[last[0]]
            if start == end and pairs.between_brackets(before, line[first[1]:]):
                # f(|) → the arguments on a line of their own, the `)` back at the statement's indent
                inner = indent.newline_indent(before)
                self._replace_via_keyboard(f"\n{' ' * inner}\n{' ' * indent.leading(line)}", first, first)
                self.move_cursor((first[0] + 1, inner))
                return True
            after = len(line[last[1]:]) - len(line[last[1]:].lstrip(" "))  # spaces the new line would start with
            self._replace_via_keyboard("\n" + " " * indent.newline_indent(before), first, (last[0], last[1] + after))
            return True
        if key == "shift+tab" or (key == "tab" and start[0] != end[0]):
            first, last = sorted((start[0], end[0]))
            if key == "tab" and max(start, end)[1] == 0 and last > first:
                last -= 1  # a selection that ends at a line's start does not include that line
            old = [self.document[i] for i in range(first, last + 1)]
            new = indent.indent_lines("\n".join(old), 0, last - first, dedent=key == "shift+tab").split("\n")
            self.replace("\n".join(new), (first, 0), (last, len(old[-1])))
            shift = lambda loc: (loc[0], max(0, loc[1] + len(new[loc[0] - first]) - len(old[loc[0] - first])))  # noqa: E731
            if first <= start[0] <= last and first <= end[0] <= last:
                self.selection = Selection(shift(start), shift(end))
            return True
        return False

    # -- brackets and quotes -----------------------------------------------------------

    def _pair_key(self, char: str) -> bool:
        """`(` brings its `)`, a quote its partner; typing the closer steps over it; a selection is wrapped."""
        start, end = self.selection
        if start != end:
            first, last = sorted((start, end))
            wrapped = pairs.wrap(char, self.get_text_range(first, last))
            if wrapped is None:
                return False
            self._replace_via_keyboard(wrapped, first, last)
            self.selection = Selection((first[0], first[1] + 1), (last[0], last[1] + 1))
            return True
        row, col = start
        t = pairs.typed(char, self.get_text_range((0, 0), start), self.document[row][col:])
        if t is None:
            return False
        if t.text:
            self._replace_via_keyboard(t.text, start, start)
            self.move_cursor((row, col + t.caret))
        else:
            self.move_cursor((row, col + 1))
        return True

    def _dedent_branch(self) -> None:
        """Typing the `:` of `else:`, `elif …:`, `except …:` or `finally:` moves it under its `if`/`try`."""
        row, col = self.cursor_location
        lines = self.text.split("\n")
        to = indent.branch_indent(lines, row)
        if to is None or col != len(lines[row].rstrip()):
            return
        cur = indent.leading(lines[row])
        self.replace(" " * to, (row, 0), (row, cur))
        self.cursor_location = (row, col - (cur - to))

    def action_delete_left(self) -> None:
        start, end = self.selection
        row, col = start
        if start == end and col > 0 and pairs.empty_pair(self.get_text_range((0, 0), start), self.document[row][col:]):
            self.delete((row, col - 1), (row, col + 1))  # ( | ) → both go
            return
        if start == end and col > 0:
            width = indent.backspace_width(self.document[row][:col])
            if width > 1:
                self.delete((row, col - width), start)
                return
        super().action_delete_left()
        if self.menu.visible:
            self.call_after_refresh(self.app.update_completion, self, False)  # type: ignore[attr-defined]

    def offset_of(self, location: tuple[int, int]) -> int:
        row, col = location
        lines = self.text.split("\n")
        return sum(len(l) + 1 for l in lines[:row]) + col

    def location_of(self, offset: int) -> tuple[int, int]:
        before = self.text[:offset]
        row = before.count("\n")
        return row, offset - (before.rfind("\n") + 1)

    def accept(self, c: Completion) -> None:
        start = self.location_of(c.start)
        self.replace(c.insert, start, self.cursor_location)

    def on_blur(self) -> None:
        self.border_subtitle = ""  # the type hint belongs to the cell being edited

    def on_focus(self) -> None:
        self.app.last_area = self  # type: ignore[attr-defined]  # where chat code goes


class Output(Static):
    """A cell's output. A table longer than its window scrolls: Ctrl+↓ in the code enters it.

    The kernel keeps the frame behind each cell's output; windows of it are asked for as the
    cursor row moves, so the editor never holds more than one window.
    """

    DEFAULT_CSS = """
    Output:focus { background: $boost; }
    """
    BINDINGS = [
        Binding("up", "move(-1)", show=False),
        Binding("down", "move(1)", show=False),
        Binding("pageup", "move(-15)", show=False),
        Binding("pagedown", "move(15)", show=False),
        Binding("home", "jump(0)", show=False),
        Binding("end", "jump(-1)", show=False),
        Binding("left", "columns(-1)", show=False),
        Binding("right", "columns(1)", show=False),
        Binding("escape,ctrl+up", "leave", show=False),
        Binding("ctrl+down", "app.focus_cell(1)", show=False),
    ]

    def __init__(self) -> None:
        super().__init__(classes="output")
        self.can_focus = False
        self.prefix: list[Any] = []  # stdout, error: shown above the table
        self.frame: dict | None = None  # the window of the table shown now
        self.row = 0  # the cursor row, in the whole table
        self.col = 0  # the first data column shown
        self.want: int | None = None  # the window start asked for
        self.widths: dict[int, int] = {}  # widest text seen per column: windows keep their layout
        self.notice = ""

    @property
    def cell(self) -> "Cell":
        return self.parent  # type: ignore[return-value]

    @property
    def table_width(self) -> int | None:
        """The width the table may take, once the output has been laid out."""
        return self.content_size.width or None

    def columns_shown(self) -> tuple[int, int, int]:
        """The data columns shown: first, end (exclusive), and how many there are."""
        assert self.frame is not None
        end = visible_columns(self.frame, column_widths(self.frame, self.widths), self.col, self.table_width)
        return self.col, end, len(self.frame["columns"])

    @property
    def rows_hidden(self) -> bool:
        return self.frame is not None and self.frame["shape"][0] > len(self.frame["rows"])

    @property
    def columns_hidden(self) -> bool:
        if self.frame is None:
            return False
        first, end, n = self.columns_shown()
        return first > 0 or end < n

    @property
    def scrollable(self) -> bool:
        return self.rows_hidden or self.columns_hidden

    def set(self, prefix: list[Any], display: dict | None) -> None:
        self.prefix = prefix
        self.frame = display if display is not None and display.get("type") == "frame" else None
        self.row, self.col, self.want, self.widths, self.notice = 0, 0, None, {}, ""
        self.display = bool(prefix or display)
        self.redraw(display)

    def redraw(self, display: dict | None = None) -> None:
        parts = list(self.prefix)
        if self.frame is not None:
            parts.append(render_display(self.frame, self.widths, self.row if self.has_focus else None,
                                        self.position(), self.col, self.table_width))
        elif display is not None:
            parts.append(render_display(display))
        self.can_focus = self.scrollable  # columns that fit depend on the width: asked again on resize
        self.update(Group(*parts) if parts else "")

    def on_resize(self) -> None:
        if self.frame is not None:
            self.redraw()

    def position(self) -> Text | None:
        if not self.scrollable:
            return None
        assert self.frame is not None
        total = self.frame["shape"][0]
        first, end, n = self.columns_shown()
        cols = f"columns {first + 1}–{end} of {n}" if self.columns_hidden else ""
        if not self.has_focus:
            what = " · ".join(x for x in (f"{total:,} rows" if self.rows_hidden else "", cols) if x)
            return Text(f"{what} · Ctrl+↓ from the code scrolls them", style="dim")
        start = self.frame["start"]
        parts = [f"row {self.row + 1:,} of {total:,}"]
        if self.rows_hidden:
            parts.append(f"showing {start + 1:,}–{start + len(self.frame['rows']):,}")
        if cols:
            parts.append(cols)
        keys = "↑↓ PgUp PgDn Home End" if self.rows_hidden else "↑↓"
        if self.columns_hidden:
            keys += " ←→"
        t = Text(" · ".join(parts) + f" · {keys} · Ctrl+↑ code · Ctrl+↓ next cell", style="dim")
        if self.notice:
            t.append(f" · {self.notice}", style="yellow")
        return t

    def action_columns(self, delta: int) -> None:
        """←/→ shift the data columns shown by one; → stops once the last column is in view."""
        first, end, n = self.columns_shown()
        if delta > 0 and end >= n:
            return
        self.col = max(0, min(n - 1, first + delta))
        self.redraw()

    def on_focus(self) -> None:
        self.redraw()

    def on_blur(self) -> None:
        self.redraw()

    def enter(self, from_below: bool = False) -> None:
        """Focus the table: the cursor starts on the first row shown, or the last when coming from below."""
        if self.frame is not None:
            self.row = self.frame["start"] + (len(self.frame["rows"]) - 1 if from_below else 0)
        self.focus()
        self.scroll_visible()

    def action_move(self, delta: int) -> None:
        assert self.frame is not None
        total = self.frame["shape"][0]
        if delta < 0 and self.row == 0:
            return self.action_leave()
        if delta > 0 and self.row == total - 1:
            self.app.action_focus_cell(1)  # type: ignore[attr-defined]
            return
        self.action_jump(max(0, min(total - 1, self.row + delta)))

    def action_jump(self, row: int) -> None:
        assert self.frame is not None
        total, size, start = self.frame["shape"][0], len(self.frame["rows"]), self.frame["start"]
        self.row = row % total
        if self.row < start:
            self.fetch(self.row)
        elif self.row >= start + size:
            self.fetch(self.row - size + 1)
        self.redraw()

    def action_leave(self) -> None:
        area = self.cell.area
        area.focus()
        last = area.document.line_count - 1
        area.move_cursor((last, len(area.document[last])))

    def fetch(self, start: int) -> None:
        """Ask the kernel for the window at `start`; while one request is out, only the newest wish is kept."""
        busy = self.want is not None
        self.want = start
        if not busy:
            self.run_worker(self._fetch(), group="rows")

    async def _fetch(self) -> None:
        app: PandasEdit = self.app  # type: ignore[assignment]
        while self.want is not None and self.frame is not None:
            want = self.want
            if not app.kernel.alive or app.cell_running:
                self.notice = "kernel busy: scrolling waits for the running cell"
                break
            try:
                r = await asyncio.to_thread(app.kernel.request, "rows", key=self.cell.uid, start=want,
                                            count=len(self.frame["rows"]))
            except (KernelError, KernelGone):
                r = None
            if r is None:
                self.notice = "the kernel no longer has this output: run the cell again"
                break
            self.frame = {**r, "about": self.frame.get("about")}
            self.notice = ""
            if self.want == want:
                break
        self.want = None
        self.redraw()


class Cell(Vertical):
    DEFAULT_CSS = """
    Cell { height: auto; margin: 0 0 1 0; }
    Cell > .header { height: 1; color: $text-muted; }
    Cell CodeArea { height: auto; max-height: 30; border: tall $panel-lighten-1; }
    Cell CodeArea:focus { border: tall $accent; }
    Cell > .output { height: auto; padding: 0 1 0 2; }
    Cell.running > .header { color: $warning; }
    Cell.error > .header { color: $error; }
    """

    _ids = itertools.count(1)

    def __init__(self, source: cellfile.CellSource, uid: int | None = None) -> None:
        super().__init__()
        self.uid = uid if uid is not None else next(Cell._ids)
        self.title = source.title
        self.count: int | None = None
        self.outcome: dict | None = None  # the last run's answer from the kernel
        self.area = CodeArea(source.code)
        self.header = Static(classes="header")
        self.output = Output()
        self.output.display = False

    def compose(self) -> ComposeResult:
        yield self.header
        yield self.area
        yield self.output

    def on_mount(self) -> None:
        if self.outcome is not None and self.count is not None:
            self.show(self.outcome, self.count)  # a restored cell gets its output back
        self.update_header()

    def update_header(self, status: str = "") -> None:
        """`[3] title  0.42 s · 12.3 MB`: the run's time and the result's size, while the count stands."""
        n = f"[{self.count}]" if self.count is not None else "[ ]"
        title = f" {self.title}" if self.title else ""
        t = Text(f"{n}{title}")
        if status:
            t.append(f"  {status}")
        elif self.count is not None and self.outcome is not None:
            facts = run_facts(self.outcome)
            if facts:
                t.append(f"  {facts}", style="dim")
        self.header.update(t)

    def source(self) -> cellfile.CellSource:
        return cellfile.CellSource(self.area.text, self.title)

    def show(self, outcome: dict, count: int) -> None:
        self.count = count
        self.outcome = outcome
        self.remove_class("running")
        self.set_class(outcome.get("error") is not None, "error")
        parts: list[Any] = []
        if outcome.get("stdout"):
            parts.append(Text(outcome["stdout"].rstrip("\n")))
        if outcome.get("error"):
            parts.append(Text(outcome["error"].rstrip("\n"), style="red"))
        self.output.set(parts, None if outcome.get("error") else outcome.get("display"))
        self.update_header()


def run_facts(outcome: dict) -> str:
    """`0.42 s · 12.3 MB`, from what the kernel measured; empty if it measured nothing."""
    parts = []
    if outcome.get("seconds") is not None:
        parts.append(format_seconds(outcome["seconds"]))
    memory = outcome.get("memory")
    if memory:
        parts.append(("≥ " if memory.get("approx") else "") + format_bytes(memory["bytes"]))
    return " · ".join(parts)


def format_seconds(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 60:
        return f"{s:.1f} s"
    m, s = divmod(round(s), 60)
    return f"{m} min {s} s" if m < 60 else f"{m // 60} h {m % 60} min"


def format_bytes(n: int) -> str:
    """Binary units, as pandas' `info()` counts them."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def format_hint(about: dict | None, style: str = "") -> Text | str:
    """`DataFrameGroupBy · by country · 12 groups — pandas.api.typing.DataFrameGroupBy`."""
    if not about:
        return ""
    t = Text(style=style)
    t.append(about["name"], style="bold")
    if about.get("detail"):
        t.append(f" · {about['detail']}")
    if about.get("source", "live") != "live":
        t.append(f" · {about['source']}", style="italic")
    doc = about.get("doc", "")
    if doc.removeprefix("pandas.") not in (about["name"], about.get("detail")):
        t.append(f" — {doc}", style="dim")  # where to look it up
    return t


def render_display(d: dict, widths: dict[int, int] | None = None, row: int | None = None,
                   position: Text | None = None, first_col: int = 0, width: int | None = None) -> Any:
    """A cell's value, as the kernel formatted it, with what kind of value it is.

    For a table: `widths` (updated here) keeps columns from jumping as windows change,
    `row` is the cursor row in the whole table, `position` a line on where the window is.
    Of the data columns, those from `first_col` on that fit in `width` are shown, beside the index.
    """
    about = d.get("about")
    if d.get("type") != "frame":
        text = Text(d.get("text", ""))
        if about and about["name"] not in PLAIN_TYPES:
            return Group(text, format_hint(about, "dim"))
        return text
    rows, cols = d["shape"]
    caption = format_hint(about, "dim") if about else Text(f"{rows:,} rows × {cols} columns", style="dim")
    if about and about["name"].endswith("GroupBy"):
        caption.append(" (showing group sizes)", style="dim italic")
    widths = column_widths(d, widths)
    n_index = len(d["index_names"])
    end = visible_columns(d, widths, first_col, width)
    shown = list(range(n_index)) + list(range(n_index + first_col, n_index + end))
    headers = d["index_names"] + d["columns"]
    t = Table(show_edge=False, header_style="bold")
    for i in shown:
        numeric = i >= n_index and d["numeric"][i - n_index]
        t.add_column(Text(headers[i]), style="dim" if i < n_index else "", min_width=widths[i],
                     justify="right" if numeric else "left")
    start = d.get("start", 0)
    for i, r in enumerate(d["rows"]):
        t.add_row(*[Text(r[j]) for j in shown], style="reverse" if row == start + i else None)
    return Group(t, caption, position) if position is not None else Group(t, caption)


def column_widths(d: dict, widths: dict[int, int] | None = None) -> dict[int, int]:
    """The widest text seen per column (index columns first), merged into `widths`."""
    widths = {} if widths is None else widths
    for i, h in enumerate(d["index_names"] + d["columns"]):
        widths[i] = max([widths.get(i, 0), len(h)] + [len(r[i]) for r in d["rows"]])
    return widths


def visible_columns(d: dict, widths: dict[int, int], first: int, width: int | None) -> int:
    """How far data columns from `first` on fit in `width` beside the index: the end, exclusive.

    A column takes its text, a space either side and a rule between columns. At least one
    data column is shown, however narrow the output.
    """
    n_index, n = len(d["index_names"]), len(d["columns"])
    if width is None:
        return n
    used = sum(widths[i] + 3 for i in range(n_index)) - 1
    end = first
    while end < n:
        w = widths[n_index + end] + 3
        if end > first and used + w > width:
            break
        used += w
        end += 1
    return end


# --- help, census and why panel -------------------------------------------------------

_DIRECTIVES = {"versionadded": "New in", "versionchanged": "Changed in", "deprecated": "Deprecated since"}
_SECTION_PARAMS = {"Parameters", "Other Parameters", "Returns", "Yields", "Raises", "Attributes", "Warns"}


def render_help(h: dict | None) -> Any:
    """F1: name, signature, then the docstring with its numpydoc sections set off."""
    if not h:
        return Text("No help here: put the cursor on a name, a method or inside a call.\n"
                    "Only expressions completion may evaluate are looked up (no unsafe calls).", style="dim")
    parts: list[Any] = [Text(h["title"], style="bold")]
    if h.get("about") and h["about"]["name"] != "method":  # a method's line would repeat the title
        parts.append(format_hint(h["about"], "dim"))
    if h.get("signature"):
        parts.append(Text("\n" + h["signature"], style="cyan"))
    parts.append(Text(""))
    parts += render_docstring(h.get("doc", ""))
    url = doc_url(h["title"])
    if url:
        parts.append(Text.assemble(("\nonline: ", "dim"), (url, f"link {url}")))
    hint = "F1 again or click to scroll · Esc closes" if not h.get("jedi") else "from Jedi · Esc closes"
    parts.append(Text(hint, style="dim"))
    return Group(*parts)


def render_docstring(doc: str) -> list[Any]:
    """A numpydoc docstring for a narrow panel: paragraphs reflowed, sections and parameters set off.

    Docstrings are wrapped at ~80 columns by hand; wrapped again by the panel they turn
    ragged, so each paragraph is joined into one line and left to the panel to wrap.
    """
    from rich.padding import Padding

    out: list[Any] = []
    lines = doc.split("\n")
    section = ""
    para: list[str] = []
    para_indent = 0

    def flush() -> None:
        if not para:
            return
        body = Text(" ".join(l.strip() for l in para))
        out.append(Padding(body, (0, 0, 0, 2)) if para_indent else body)
        para.clear()

    for i, line in enumerate(lines):
        stripped = line.strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if stripped and nxt and set(nxt) == {"-"}:  # a section heading, underlined by the next line
            flush()
            section = stripped
            if out and not (isinstance(out[-1], Text) and not out[-1].plain):
                out.append(Text(""))
            out.append(Text(section, style="bold underline"))
            continue
        if stripped and set(stripped) == {"-"} and section:
            continue
        if section == "Examples":  # code and printed tables: as they are
            out.append(Text(line, style="cyan" if stripped.startswith((">>>", "...")) else ""))
            continue
        if not stripped:
            flush()
            if out and not (isinstance(out[-1], Text) and not out[-1].plain):
                out.append(Text(""))
            continue
        if stripped.startswith(".. "):  # .. warning:: / .. versionadded:: 2.0
            flush()
            directive, _, rest = stripped[3:].partition("::")
            label = _DIRECTIVES.get(directive.strip(), directive.strip().capitalize() + ":")
            out.append(Text.assemble((label, "bold yellow"), " " + rest.strip()))
            continue
        indent = len(line) - len(line.lstrip())
        if section in _SECTION_PARAMS and indent == 0:
            flush()
            name, _, kind = stripped.partition(" : ")
            out.append(Text.assemble((name, "bold yellow"), (f" : {kind}" if kind else "", "dim")))
            continue
        starts_item = stripped.startswith(("* ", "- ", ">>>"))
        continues_item = para and para[0].lstrip().startswith(("* ", "- ")) and indent > para_indent
        if para and not continues_item and (indent != para_indent or starts_item):
            flush()
        if not para:
            para_indent = indent
        para.append(line)
    flush()
    return out


def doc_url(title: str) -> str | None:
    """The page of `title` in the pandas API reference (the current release's: not every version has one)."""
    if not title.startswith("pandas."):
        return None
    base = "https://pandas.pydata.org/docs"
    rest = title.removeprefix("pandas.api.typing.")
    if rest != title and "." not in rest:  # GroupBy, Rolling, …: their methods have pages, they do not
        return f"{base}/search.html?q={rest}"
    return f"{base}/reference/api/{title}.html"


def render_census(c: dict) -> Any:
    if c["kind"] == "error":
        return Text(c["message"], style="red")
    if c["kind"] == "frames":
        if not c["frames"]:
            return Text("No DataFrames yet: run a cell that loads one.", style="dim")
        t = Table(title="DataFrames", title_justify="left", show_edge=False, header_style="bold")
        t.add_column("name")
        t.add_column("rows", justify="right")
        t.add_column("cols", justify="right")
        t.add_column("source")
        for f in c["frames"]:
            t.add_row(Text(f["name"]), f"{f['rows']:,}", str(f["cols"]), f["source"])
        return Group(t, Text("\nF2 on a frame's name shows its census.", style="dim"))
    t = Table(title=f"{c['name']} · {c['rows']:,} rows · {c['source']}", title_justify="left",
              show_edge=False, header_style="bold")
    t.add_column("column")
    t.add_column("dtype")
    t.add_column("null", justify="right")
    t.add_column("top values / range")
    for col in c["columns"]:
        t.add_row(Text(col["name"]), col["dtype"], col["null"], Text(col["top"]),
                  style="dim" if col["group"] == "empty" else "")
    return t


def render_why(w: dict) -> Any:
    if "error" in w:
        return Text(f"why: {w['error']}", style="red")
    t = Table(title=f"why: {w['expr']}", title_justify="left", show_header=False, show_edge=False)
    t.add_column(justify="right")
    t.add_column()
    t.add_column()
    for i, s in enumerate(w["steps"]):
        rows = f"{s['rows']:,}" if s["rows"] is not None else ("!" if s["error"] else "—")
        mark = Text("◀ empty here", style="bold red") if i == w["empty_at"] else Text("")
        t.add_row(rows, Text(s["source"]), mark)
        if s["error"]:
            t.add_row("", Text(s["error"], style="red"), "")
    parts: list[Any] = [t]
    if w["empty_at"] is None and all(s["error"] is None for s in w["steps"]):
        parts.append(Text("\nnot empty: every step keeps rows", style="green"))
    for h in w["hints"]:
        parts.append(Text("  " + h, style="yellow"))
    return Group(*parts)


# --- the app -------------------------------------------------------------------------


class PandasEdit(App):
    TITLE = "tallynote"
    CSS = """
    Screen { layers: base overlay; }
    #main { height: 1fr; }
    #main > Horizontal { height: 1fr; }
    #notebook { width: 1fr; padding: 0 1; }
    #panel { width: 45%; border-left: tall $panel-lighten-1; padding: 0 1; display: none; }
    """

    BINDINGS = [
        Binding("shift+enter", "shift_enter", "Run ▸ next", priority=True, key_display="⇧⏎/^R"),
        Binding("ctrl+r", "run(True)", "Run ▸ next", priority=True, show=False),
        Binding("ctrl+enter,ctrl+j", "ctrl_enter", "Run", priority=True, key_display="^⏎/^J"),
        Binding("ctrl+shift+enter,alt+enter", "run_insert", "Run + new", priority=True, show=False),
        Binding("f5", "run_all", "Run all", priority=True),
        Binding("f4", "interrupt", "Interrupt", priority=True, show=False),
        Binding("ctrl+space,ctrl+@", "complete", "Complete", priority=True),
        Binding("f1", "help", "Help", priority=True),
        Binding("f2", "census", "Census", priority=True),
        Binding("f3", "why", "Why empty", priority=True),
        Binding("f6", "chat", "Chat", priority=True),
        Binding("shift+f6", "rename", "Rename", priority=True, show=False),
        Binding("f7", "chat_insert(-1)", "Insert chat code", priority=True, show=False),
        Binding("shift+f7", "chat_replace(-1)", "Replace cell with chat code", priority=True, show=False),
        Binding("ctrl+n", "new_cell", "New cell", priority=True),
        Binding("f8", "delete_cell", "Delete cell", priority=True, show=False),
        Binding("f9", "split_cell", "Split cell", priority=True, show=False),
        Binding("f10", "join_cell", "Join with next", priority=True, show=False),
        Binding("ctrl+f", "find(False)", "Find", priority=True),
        Binding("ctrl+h", "find(True)", "Replace", priority=True, show=False),
        Binding("alt+up", "focus_cell(-1)", "Prev cell", show=False, priority=True),
        Binding("alt+down", "focus_cell(1)", "Next cell", show=False, priority=True),
        Binding("ctrl+z", "undo", "Undo", priority=True, show=False),
        Binding("ctrl+y,ctrl+shift+z", "redo", "Redo", priority=True, show=False),
        Binding("ctrl+s", "save", "Save", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("escape", "close_panel", "Close panel", show=False),
    ]

    def __init__(self, path: str | None, python: str | None = None) -> None:
        super().__init__()
        self.path = path
        self.base_dir = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
        self.kernel = KernelClient(find_python(path, python), self.base_dir)
        self.kernel_gen = 0  # increases with every (re)start: tells a crash from a restart
        self._kernel_lock = asyncio.Lock()
        self.lock = asyncio.Lock()  # one cell runs at a time
        text = ""
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                text = f.read()
        self.initial = cellfile.parse(text)
        self.saved_text = cellfile.serialize(self.initial)  # what is on disk, as we would write it
        self.history = History()  # cell operations; typing is undone per cell by the editors
        self._signatures: dict[str, dict | None] = {}  # callee → signature (None: has none); until a run

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="main"):
            from textual.containers import Horizontal

            with Horizontal():
                self.cell_list = [Cell(s) for s in self.initial]
                yield VerticalScroll(*self.cell_list, id="notebook")
                yield VerticalScroll(Static(id="panel-body"), id="panel")
                yield ChatPanel()
            yield SearchBar()
        yield Footer(compact=True)
        yield CompletionMenu()

    def on_mount(self) -> None:
        self.update_title()
        self.cells()[0].area.focus()
        self.run_worker(self._ensure_kernel(), group="kernel")

    def on_unmount(self) -> None:
        self.kernel.close()

    # -- helpers -----------------------------------------------------------------------

    def cells(self) -> list[Cell]:
        """The cells in order. Kept by hand: removing a widget is asynchronous, a query may lag."""
        return list(self.cell_list)

    def sources(self) -> list[str]:
        return [c.area.text for c in self.cells()]

    def current(self) -> Cell | None:
        f = self.focused
        return f.parent if isinstance(f, (CodeArea, Output)) else None  # type: ignore[return-value]

    def notebook_text(self) -> str:
        return cellfile.serialize([c.source() for c in self.cells()])

    @property
    def dirty(self) -> bool:
        """Unsaved changes: the notebook differs from what was last loaded or saved."""
        return self.notebook_text() != self.saved_text

    def update_title(self) -> None:
        name = os.path.basename(self.path) if self.path else "untitled"
        kernel = self.kernel.info.label() if self.kernel.info and self.kernel.alive else "no kernel"
        self.sub_title = name + (" •" if self.dirty else "") + "  —  " + kernel

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.update_title()

    # -- the type hint: what the expression at the cursor is, on the cell's bottom border --

    HINT_DELAY = 0.3
    _hint_timer: Any = None

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        area = event.text_area
        if not isinstance(area, CodeArea) or self.focused is not area:
            return  # e.g. the find bar selecting a match in another cell: hints are for the cell being edited
        if self._show_call_hint(area):
            if self._hint_timer is not None:
                self._hint_timer.stop()  # a hint asked for before the cursor got here would replace it
        else:
            self.schedule_hint(area)  # the kernel has to be asked: once the cursor rests

    def forget_signatures(self) -> None:
        """After a run or a restart names may be bound to other things; answers still on their way are stale."""
        self._signatures = {}
        self._signatures_gen += 1

    _signatures_gen = 0

    # parameter hints: inside a call, the border shows its signature instead of the type

    def call_context(self, area: CodeArea) -> list[CallSite]:
        before = area.text[:area.offset_of(area.cursor_location)]
        if re.search(r"\.\w*$", before):
            return []  # typing an attribute: what its receiver is helps more than the call
        return call_sites(area.text, len(before))

    def _show_call_hint(self, area: CodeArea) -> bool:
        """Show the parameter hint from the known signatures; False if the kernel must be asked first,
        or there is no call with a signature here."""
        for site in self.call_context(area):
            if site.callee not in self._signatures:
                return False
            sig = self._signatures[site.callee]
            if sig is not None:  # the innermost call with a known signature
                area.border_subtitle = format_call(sig, site.index, site.keyword, max(40, area.size.width - 4))
                return True
        return False

    def schedule_hint(self, area: CodeArea) -> None:
        """Ask for the hint once the cursor rests: moving through the code sends no requests."""
        if self._hint_timer is not None:
            self._hint_timer.stop()
        self._hint_timer = self.set_timer(self.HINT_DELAY, lambda: self._update_hint(area))

    def hint_exprs(self, area: CodeArea) -> list[str]:
        """The expression at the cursor, then its receiver: `df.groupby("a").su|` → …, `df.groupby("a")`."""
        row, col = area.cursor_location
        line = area.document[row]
        text = area.text
        if lex(text[:area.offset_of((row, col))]).string is not None:
            return []  # inside a string: a column name or value, not code
        m = re.match(r"[A-Za-z0-9_]*", line[col:])
        end = area.offset_of((row, col + (m.end() if m else 0)))
        exprs = [e] if (e := expr_before(text, end)) else []
        j = end
        while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
            j -= 1
        if j > 0 and text[j - 1] == "." and (r := expr_before(text, j - 1)) and r not in exprs:
            exprs.append(r)
        return [e for e in exprs if not e.isdigit()]

    def _update_hint(self, area: CodeArea) -> None:
        if self.focused is not area or self._show_call_hint(area):
            return
        exprs = self.hint_exprs(area)
        unknown = [s.callee for s in self.call_context(area) if s.callee not in self._signatures]
        if not exprs and not unknown:
            area.border_subtitle = ""
            return
        if not self.kernel.alive or self.cell_running or self.kernel.busy():
            return  # keep what is shown; asked again when the cursor moves

        async def ask() -> None:
            text, cursor, gen = area.text, area.cursor_location, self._signatures_gen
            try:
                if unknown:
                    sigs = await asyncio.to_thread(self.kernel.request, "signatures", exprs=unknown,
                                                   sources=self.sources())
                    if gen != self._signatures_gen:
                        return  # a cell ran or the kernel restarted meanwhile: these may be stale
                    self._signatures.update(zip(unknown, sigs))
                if self.focused is not area or (area.text, area.cursor_location) != (text, cursor):
                    return  # moved on meanwhile: that move scheduled its own hint
                if self._show_call_hint(area):
                    return
                r = await asyncio.to_thread(self.kernel.request, "inspect", exprs=exprs,
                                            sources=self.sources()) if exprs else None
            except (KernelError, KernelGone):
                r = None
            if self.focused is area and self.hint_exprs(area) == exprs:
                area.border_subtitle = format_hint(r)

        self.run_worker(ask(), group="hint", exclusive=True)

    def on_code_area_navigate(self, msg: CodeArea.Navigate) -> None:
        cells = self.cells()
        i = cells.index(msg.area.cell)
        j = i + msg.direction
        if 0 <= j < len(cells):
            area = cells[j].area
            area.focus()
            if msg.direction < 0:
                last = area.document.line_count - 1
                area.move_cursor((last, min(msg.area.cursor_location[1], len(area.document[last]))))
            else:
                area.move_cursor((0, min(msg.area.cursor_location[1], len(area.document[0]))))
            cells[j].scroll_visible()

    # -- completion --------------------------------------------------------------------

    def update_completion(self, area: CodeArea, explicit: bool) -> None:
        """Ask the kernel for completions, in the background: typing never waits.

        One request at a time: while one is on its way, only the newest wish is kept,
        and sent when the answer is in.
        """
        menu = self.query_one(CompletionMenu)
        if not self.kernel.alive or self.cell_running:
            if explicit:
                x, y = area.cursor_screen_offset
                title = "kernel busy: a cell is running (F4 interrupts)" if self.kernel.alive else "no kernel"
                menu.show(Menu([], title, "general", ""), x, y)
            return
        if self._completing:
            self._completion_wanted = (area, explicit or bool(self._completion_wanted and self._completion_wanted[1]))
            return
        self._completing = True
        self.run_worker(self._complete(area, explicit), group="complete")

    @property
    def cell_running(self) -> bool:
        return self.lock.locked()

    _completing = False
    _completion_wanted: tuple[CodeArea, bool] | None = None

    async def _complete(self, area: CodeArea, explicit: bool) -> None:
        menu = self.query_one(CompletionMenu)
        row, col = area.cursor_location
        text = area.text
        try:
            r = await asyncio.to_thread(self.kernel.request, "complete", text=text, cursor=area.offset_of((row, col)),
                                        line=row, column=col, sources=self.sources())
        except (KernelError, KernelGone) as e:  # completion must never break typing
            self.log.error(f"completion failed: {e!r}")
            r = None
        finally:
            self._completing = False
        wanted, self._completion_wanted = self._completion_wanted, None
        if wanted is not None:  # typed on meanwhile: ask again for the current text
            self.update_completion(*wanted)
            return
        if r is None or area.text != text or area.cursor_location != (row, col) or self.focused is not area:
            if r is None:
                menu.hide()
            return
        result = Menu([Completion(**i) for i in r["items"]], r["title"], r["kind"], r["frag"])
        if not (explicit or menu.visible or result.kind in AUTO_KINDS) or (not result.items and not explicit):
            menu.hide()
            return
        x, y = area.cursor_screen_offset
        menu.show(result, x - len(result.frag), y)

    def action_complete(self) -> None:
        f = self.focused
        if isinstance(f, CodeArea):
            self.update_completion(f, True)

    # -- running -----------------------------------------------------------------------

    async def run_cell(self, cell: Cell) -> bool:
        async with self.lock:
            if not await self._ensure_kernel():
                return False
            cell.add_class("running")
            cell.update_header("running…")
            gen = self.kernel_gen
            try:
                out = await asyncio.to_thread(self.kernel.request, "run", code=cell.area.text, sources=self.sources(),
                                            key=cell.uid)
            except KernelGone:
                if gen != self.kernel_gen:
                    error = "The kernel was restarted while this cell ran."
                else:
                    detail = self.kernel.drain_stderr().strip()
                    error = ("The kernel died while running this cell" + (f":\n{detail}" if detail else ".")
                             + "\nA new kernel is starting: variables from earlier cells are gone.")
                    self.run_worker(self._restart_kernel(announce=False), group="kernel")
                out = {"stdout": "", "error": error, "display": None, "count": cell.count}
            except KernelError as e:
                out = {"stdout": "", "error": str(e), "display": None, "count": cell.count}
            stray = self.kernel.drain_stderr()  # output written around the capture, e.g. by C code
            if stray:
                out["stdout"] = (out.get("stdout") or "") + stray
            cell.show(out, out["count"])
            self.forget_signatures()
            if isinstance(self.focused, CodeArea):
                self.schedule_hint(self.focused)  # what was sniffed may be live now
            return out["error"] is None

    # -- the kernel ----------------------------------------------------------------------

    async def _ensure_kernel(self) -> bool:
        async with self._kernel_lock:
            if self.kernel.alive:
                return True
            try:
                await asyncio.to_thread(self.kernel.start)
            except Exception as e:  # noqa: BLE001 — shown to the user
                self.notify(f"The kernel did not start ({self.kernel.python}): {e}", severity="error", timeout=15)
                return False
            self.kernel_gen += 1
            self.update_title()
            return True

    async def _restart_kernel(self, announce: bool = True) -> None:
        async with self._kernel_lock:
            self.kernel_gen += 1
            self.forget_signatures()
            try:
                await asyncio.to_thread(self.kernel.restart)
            except Exception as e:  # noqa: BLE001
                self.notify(f"The kernel did not start: {e}", severity="error", timeout=15)
            self.update_title()
            for c in self.cells():
                c.count = None  # the old counts referred to the old kernel
                c.update_header()
        if announce:
            self.notify("Kernel restarted: variables are gone")

    def action_interrupt(self) -> None:
        if not self.cell_running:
            self.notify("Nothing is running")
            return
        self.kernel.interrupt()
        gen = self.kernel_gen

        def still_running() -> None:
            if self.cell_running and gen == self.kernel_gen:
                self.notify("Still running: restart the kernel from the command palette (Ctrl+P)",
                            severity="warning", timeout=8)

        self.set_timer(3, still_running)

    # Runs happen in workers, not in the action itself: Textual handles the app's actions
    # one after another, so an action awaiting a long run would hold back every other key, F4 too.

    async def action_run(self, advance: bool) -> None:
        cell = self.current()
        if cell is None:
            return
        self.query_one(CompletionMenu).hide()
        if advance:
            self._advance(cell)
        self.run_worker(self.run_cell(cell), group="run")

    async def action_run_insert(self) -> None:
        if isinstance(self.focused, ChatInput):  # Alt+Enter: a new line in a chat question
            self.focused.new_line()
            return
        cell = self.current()
        if cell is None:
            return
        new = await self._insert_after(cell)
        new.area.focus()
        self.run_worker(self.run_cell(cell), group="run")

    async def action_run_all(self) -> None:
        async def run_all() -> None:
            for cell in self.cells():
                if not await self.run_cell(cell):
                    cell.scroll_visible()
                    break

        self.run_worker(run_all(), group="run")

    def _advance(self, cell: Cell) -> None:
        cells = self.cells()
        i = cells.index(cell)
        if i + 1 < len(cells):
            cells[i + 1].area.focus()
            cells[i + 1].scroll_visible()
        else:
            self.call_later(self._append_and_focus, cell)

    async def _append_and_focus(self, cell: Cell) -> None:
        new = await self._insert_after(cell)
        new.area.focus()

    async def _insert_after(self, cell: Cell) -> Cell:
        before = self.snapshot()
        new = Cell(cellfile.CellSource(""))
        await self._mount_cell(new, after=cell)
        self.record(InsertCell("insert cell", before, cid=new.uid, after_cid=cell.uid))
        new.scroll_visible()
        return new

    async def action_new_cell(self) -> None:
        cell = self.current() or self.cells()[-1]
        new = await self._insert_after(cell)
        new.area.focus()

    async def action_delete_cell(self) -> None:
        cell = self.current()
        cells = self.cells()
        if cell is None or len(cells) == 1:
            return
        i = cells.index(cell)
        op = DeleteCell("delete cell", self.snapshot(), cid=cell.uid, state=self.cell_state(cell.uid),
                        after_cid=cells[i - 1].uid if i else None)
        self.remove_cell(cell.uid)
        self.record(op)
        self.notify("Cell deleted · Ctrl+Z restores it")

    def action_split_cell(self) -> None:
        """Cut the cell at the cursor; the part from the cursor on becomes a new cell below."""
        cell = self.current()
        if cell is None:
            return
        area = cell.area
        offset = area.offset_of(min(area.selection))
        parts = split_text(area.text, offset)
        if parts is None:
            self.notify("Put the cursor inside the code to split it (Ctrl+N adds an empty cell)")
            return
        upper, lower = parts
        op = SplitCell("split cell", self.snapshot(), cid=cell.uid, old_text=area.text, upper=upper,
                       new_cid=next(Cell._ids), lower=CellState(lower))
        self.set_cell_text(cell.uid, upper)
        self.insert_cell(op.new_cid, op.lower, cell.uid)
        self.record(op)
        new = self._cell(op.new_cid)
        self.call_after_refresh(new.area.move_cursor, (0, 0))

    def action_join_cell(self) -> None:
        """Append the cell below to the current one."""
        cell = self.current()
        cells = self.cells()
        if cell is None:
            return
        i = cells.index(cell)
        if i + 1 >= len(cells):
            self.notify("No cell below to join")
            return
        below = cells[i + 1]
        joined, at = join_texts(cell.area.text, below.area.text)
        op = JoinCells("join cells", self.snapshot(), cid=cell.uid, old_text=cell.area.text, joined=joined,
                       other=below.uid, other_state=self.cell_state(below.uid))
        self.remove_cell(below.uid)
        self.set_cell_text(cell.uid, joined)
        self.record(op)
        cell.area.focus()
        cell.area.move_cursor(cell.area.location_of(at))

    # -- notebook-level undo ---------------------------------------------------------------

    def record(self, op: Operation) -> None:
        op.after = self.snapshot()
        self.history.record(op)
        self.update_title()

    def action_undo(self) -> None:
        """Undo a cell operation if nothing changed since it, or if this cell has no edits to undo.

        Otherwise undo typing in the focused cell (or input field).
        """
        area = self.focused if isinstance(self.focused, CodeArea) else None
        typing_to_undo = area is not None and bool(area.history.undo_stack)
        if self.history.can_undo(self, fresh_only=True) or (
            self.history.can_undo(self, fresh_only=False) and not typing_to_undo and area is not None
        ):
            op, warning = self.history.undo(self)
            self._after_history("undone", op, warning)
        elif hasattr(self.focused, "action_undo"):
            self.focused.action_undo()  # type: ignore[union-attr]

    def action_redo(self) -> None:
        if self.history.can_redo(self):
            op, warning = self.history.redo(self)
            self._after_history("redone", op, warning)
        elif hasattr(self.focused, "action_redo"):
            self.focused.action_redo()  # type: ignore[union-attr]

    def _after_history(self, verb: str, op: Operation, warning: str | None) -> None:
        self.update_title()
        self.notify(f"{verb}: {op.label}" + (f" ({warning})" if warning else ""),
                    severity="warning" if warning else "information")

    def get_system_commands(self, screen):  # the command palette, Ctrl+P
        yield from super().get_system_commands(screen)
        yield SystemCommand("Restart kernel", f"Fresh Python process ({self.kernel.python}); variables are lost",
                            lambda: self.run_worker(self._restart_kernel(), group="kernel"))
        if self.cell_running:
            yield SystemCommand("Interrupt kernel", "F4: stop the running cell", self.action_interrupt)
        if self.history.undo_stack:
            op = self.history.undo_stack[-1]
            yield SystemCommand(f"Undo {op.label}", "Undo the last cell operation",
                                lambda: self._after_history("undone", *self.history.undo(self)))
        chat = self.query_one(ChatPanel)
        yield SystemCommand("Chat", "F6: ask a model about the notebook and its data", self.action_chat)
        if chat.history:
            yield SystemCommand("Chat: new conversation", "Forget the conversation so far", chat.clear)
        yield SystemCommand("Chat: show what is sent", "The frames and cells a question carries now",
                            lambda: self.run_worker(self._show_chat_context(), group="chat-context"))
        if chat.sharing(None):
            yield SystemCommand("Chat: stop sharing cell output", "Questions carry no rows again",
                                lambda: chat.share(False))
        else:
            yield SystemCommand("Chat: share cell output", "Questions also carry what the cell edited "
                                "last showed: real rows go to the model", lambda: chat.share(True))
        connections, active = chat.offer()
        for name in connections:
            if name != active:
                yield SystemCommand(f"Chat: connect to {name}", "Ask this connection the next questions",
                                    lambda n=name: chat.use_connection(n))
        for model in chat.models:
            if model != chat.model:
                yield SystemCommand(f"Chat model: {model}", "Use this model for the next questions",
                                    lambda m=model: chat.use_model(m))
        state = "off" if CodeArea.line_numbers else "on"
        yield SystemCommand(f"Line numbers {state}", "Show or hide the line numbers of every cell",
                            self.action_toggle_line_numbers)
        if self.current() is not None:
            yield SystemCommand("Rename", "Shift+F6: the variable, function, class or parameter at the cursor, "
                                "in every cell", self.action_rename)
            yield SystemCommand("Split cell at cursor", "F9", self.action_split_cell)
            yield SystemCommand("Join with the cell below", "F10", self.action_join_cell)
        if self.history.redo_stack:
            op = self.history.redo_stack[-1]
            yield SystemCommand(f"Redo {op.label}", "Redo the last undone cell operation",
                                lambda: self._after_history("redone", *self.history.redo(self)))

    def action_toggle_line_numbers(self) -> None:
        CodeArea.line_numbers = not CodeArea.line_numbers
        for c in self.cells():
            c.area.show_line_numbers = CodeArea.line_numbers

    # the Notebook protocol of history.py

    def cell_ids(self) -> list[int]:
        return [c.uid for c in self.cell_list]

    def _cell(self, cid: int) -> Cell:
        return next(c for c in self.cell_list if c.uid == cid)

    def cell_state(self, cid: int) -> CellState:
        c = self._cell(cid)
        return CellState(c.area.text, c.title, c.outcome, c.count)

    def cell_text(self, cid: int) -> str:
        return self._cell(cid).area.text

    def set_cell_text(self, cid: int, text: str) -> None:
        area = self._cell(cid).area
        area.replace(text, (0, 0), area.location_of(len(area.text)))

    def insert_cell(self, cid: int, state: CellState, after: int | None) -> None:
        new = Cell(cellfile.CellSource(state.code, state.title), uid=cid)
        new.outcome, new.count = state.outcome, state.count
        self._mount_cell(new, after=self._cell(after) if after is not None else None)
        self.call_after_refresh(new.area.focus)
        self.call_after_refresh(new.scroll_visible)

    def remove_cell(self, cid: int) -> None:
        cell = self._cell(cid)
        i = self.cell_list.index(cell)
        self.cell_list.remove(cell)
        if self.focused is not None and cell in self.focused.ancestors_with_self and self.cell_list:
            self.cell_list[min(i, len(self.cell_list) - 1)].area.focus()
        cell.remove()

    def snapshot(self) -> str:
        return self.notebook_text()

    def _mount_cell(self, new: Cell, after: Cell | None):
        """Mount `new` after `after`, or first when None. Updates the cell list at once."""
        notebook = self.query_one("#notebook")
        if after is None:
            first = self.cell_list[0] if self.cell_list else None
            self.cell_list.insert(0, new)
            return notebook.mount(new, before=first) if first else notebook.mount(new)
        self.cell_list.insert(self.cell_list.index(after) + 1, new)
        return notebook.mount(new, after=after)

    def action_rename(self) -> None:
        """Shift+F6: rename the name at the cursor wherever it means the same thing, in every cell."""
        area = self.focused if isinstance(self.focused, CodeArea) else None
        if area is None:
            return
        self.query_one(CompletionMenu).hide()
        self.run_worker(self._rename(area), group="rename", exclusive=True)

    async def _rename(self, area: CodeArea) -> None:
        cell = area.cell
        texts, before = self.sources(), self.snapshot()
        index = self.cells().index(cell)
        row, col = area.cursor_location
        target = await asyncio.to_thread(rename.find, texts, index, row, col)
        if target.error:
            self.notify(f"Cannot rename: {target.error}", severity="warning")
            return
        if self.snapshot() != before:
            return  # typed on while Jedi was looking: its places are stale

        def check(new: str) -> tuple[str, str] | None:
            if problem := rename.check_name(new, target.name):
                return "error", problem
            if rename.in_use(texts, new):
                return "warning", f"{new} is used in the notebook already"
            return None

        def done(new: str | None) -> None:
            if not new or self.snapshot() != before:
                return
            ids = [c.uid for c in self.cells()]
            op = ReplaceTexts(f"rename {target.name} → {new}", before)
            for i, (old, text) in enumerate(zip(texts, rename.apply(texts, target, new))):
                if text != old:
                    self.set_cell_text(ids[i], text)
                    op.changes.append((ids[i], old, text))
            if not op.changes:
                return
            self.record(op)
            area.cursor_location = (row, rename.moved_column(target, new, index, row, col))
            area.focus()
            ran = any(c.count is not None for c in self.cells())
            self.notify(f"Renamed {target.name} → {new}: {target.describe()} · Ctrl+Z undoes"
                        + (" · run the cells again for the kernel to know it" if ran else ""))

        self.push_screen(RenameDialog(target.name, target.describe(), check), done)

    def action_focus_cell(self, delta: int) -> None:
        cells = self.cells()
        cell = self.current()
        i = cells.index(cell) if cell else 0
        j = max(0, min(len(cells) - 1, i + delta))
        cells[j].area.focus()
        cells[j].scroll_visible()

    def action_find(self, replace: bool) -> None:
        self.query_one(CompletionMenu).hide()
        self.query_one(SearchBar).open(replace)

    def _in_search_bar(self) -> bool:
        bar = self.query_one(SearchBar)
        return bool(bar.display and self.focused is not None and bar in self.focused.ancestors)

    async def action_ctrl_enter(self) -> None:
        """Run in a cell; replace all in the find bar."""
        if self._in_search_bar():
            self.query_one(SearchBar).action_replace_all()
        else:
            await self.action_run(False)

    async def action_shift_enter(self) -> None:
        """Run ▸ next in a cell; previous match in the find bar; a new line in a chat question."""
        if isinstance(self.focused, ChatInput):
            self.focused.new_line()
        elif self._in_search_bar():
            self.query_one(SearchBar).action_step(-1)
        else:
            await self.action_run(True)

    def action_save(self) -> None:
        if self.path:
            self._write(self.path)
        else:
            self.push_screen(FileNameDialog(), self._save_as)

    def _save_as(self, name: str | None, then_quit: bool = False) -> None:
        if not name:
            return
        path = os.path.abspath(os.path.expanduser(name))
        if os.path.exists(path):
            self.notify(f"{name} exists already: choose another name", severity="warning")
            return
        self.path = path
        self._write(path)
        if then_quit:
            self.exit()

    def _write(self, path: str) -> None:
        text = self.notebook_text()
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        self.saved_text = text
        self.update_title()
        self.notify(f"saved {os.path.basename(path)}")

    async def action_quit(self) -> None:
        """Every way of quitting (Ctrl+Q, the command palette) comes through here."""
        if not self.dirty:
            self.exit()
            return
        name = os.path.basename(self.path) if self.path else "this untitled notebook"
        self.push_screen(QuitDialog(name), self._after_quit_dialog)

    def _after_quit_dialog(self, choice: str | None) -> None:
        if choice == "discard":
            self.exit()
        elif choice == "save":
            if self.path:
                self._write(self.path)
                self.exit()
            else:
                self.push_screen(FileNameDialog(), lambda name: self._save_as(name, then_quit=True))

    # -- panel: census and why ---------------------------------------------------------

    def show_panel(self, renderable: Any) -> None:
        self.query_one("#panel-body", Static).update(renderable)
        self.query_one("#panel").display = True
        self.query_one(ChatPanel).display = False  # one side panel at a time

    def action_close_panel(self) -> None:
        panel = self.query_one("#panel")
        if panel.display and self.focused is panel and self._panel_return is not None:
            self._panel_return.focus()  # back to the code the panel was opened from
        panel.display = False

    _panel_return: CodeArea | None = None
    _help_shown: list[str] | None = None  # what the help panel explains now

    def help_exprs(self, area: CodeArea) -> list[str]:
        """What F1 explains, best first: the expression at the cursor, the call it is in, its receiver.

        `orders.merge(customers, on=|` → orders.merge; `orders.groupby("cou|` → orders.groupby.
        """
        exprs = self.hint_exprs(area)
        text = area.text
        before = text[:area.offset_of(area.cursor_location)]
        calls = [b for b in lex(before).stack if b.char == "("]
        if calls and (callee := expr_before(text, calls[-1].pos)) and callee not in exprs:
            exprs.insert(1 if exprs and not before.endswith((".", "(", ",", " ", "=")) else 0, callee)
        return exprs

    def action_help(self) -> None:
        panel = self.query_one("#panel")
        area = self.focused if isinstance(self.focused, CodeArea) else None
        if area is None:
            if self.focused is panel:
                self.action_close_panel()  # F1 again: back to the code
            return
        exprs = self.help_exprs(area)
        if panel.display and self._help_shown == exprs:
            self._panel_return = area  # F1 again on the same thing: into the panel, to scroll it
            panel.focus()
            return
        row, col = area.cursor_location
        self._ask_kernel_for_panel("help", render_help, exprs=exprs, text=area.text, line=row, column=col)

    def _expr_at_cursor(self, area: CodeArea) -> str | None:
        row, col = area.cursor_location
        line = area.document[row]
        m = re.match(r"[A-Za-z0-9_]*", line[col:])
        end = col + (m.end() if m else 0)
        return expr_before(line, end)

    def action_census(self) -> None:
        area = self.focused if isinstance(self.focused, CodeArea) else None
        expr = self._expr_at_cursor(area) if area else None
        self._ask_kernel_for_panel("census", render_census, expr=expr)

    def action_why(self) -> None:
        area = self.focused if isinstance(self.focused, CodeArea) else None
        if area is None:
            return
        expr = area.selected_text.strip() or area.document[area.cursor_location[0]].strip()
        expr = re.sub(r"^[A-Za-z_]\w*\s*=(?!=)\s*", "", expr)  # `x = <expr>`: explain the expr
        if expr:
            self._ask_kernel_for_panel("why", render_why, expr=expr)

    def _ask_kernel_for_panel(self, op: str, render, **args: Any) -> None:
        if not self.kernel.alive or self.cell_running:
            self.notify("The kernel is busy: a cell is running (F4 interrupts)" if self.kernel.alive else "No kernel")
            return
        self._help_shown = args.get("exprs") if op == "help" else None  # F1 again scrolls only its own help

        async def ask() -> None:
            try:
                result = await asyncio.to_thread(self.kernel.request, op, sources=self.sources(), **args)
            except (KernelError, KernelGone) as e:
                self.show_panel(Text(f"{op}: {e}", style="red"))
                return
            self.show_panel(render(result))

        self.show_panel(Text("asking the kernel …", style="dim"))
        self.run_worker(ask(), group="panel", exclusive=True)

    # -- chat ----------------------------------------------------------------------------

    last_area: CodeArea | None = None  # the cell edited last: what chat code replaces or goes below

    def action_chat(self) -> None:
        """F6: open the chat; from the chat, back to the code; from the code, back into the chat."""
        chat = self.query_one(ChatPanel)
        if chat.display and self.focused is not None and chat in self.focused.ancestors_with_self:
            self.close_chat(keep_open=True)
            return
        self.query_one("#panel").display = False
        chat.display = True
        chat.focus_input()

    def close_chat(self, keep_open: bool = False) -> None:
        chat = self.query_one(ChatPanel)
        chat.display = keep_open
        area = self.last_area if self.last_area in [c.area for c in self.cells()] else self.cells()[0].area
        area.focus()

    async def _show_chat_context(self) -> None:
        from . import llm

        chat = self.query_one(ChatPanel)
        try:
            cfg = chat.current()
        except llm.LLMError:
            cfg = None
        ctx = await self.chat_context(chat.budget_tokens(cfg), chat.sharing(cfg))
        if not chat.display:
            self.action_chat()
        chat.note(f"What a question carries now ({ctx.summary()}):\n\n{ctx.text}")

    def _chat_cell(self) -> Cell:
        cells = self.cells()
        return next((c for c in cells if c.area is self.last_area), cells[-1])

    async def chat_context(self, budget_tokens: int, share_output: bool = False):
        """What the model is told: every frame's census (if the kernel is free), the cells, the
        last error, and, if shared, what the cell edited last showed."""
        from .chat import OUTPUT_ROWS, build_context, output_text

        cell = self._chat_cell()
        cells = self.cells()
        schemas: list[dict] = []
        if self.kernel.alive and not self.cell_running:
            try:
                schemas = await asyncio.to_thread(self.kernel.request, "schemas", sources=self.sources())
            except (KernelError, KernelGone):
                schemas = []
        error = cell.outcome.get("error") if cell.outcome else None
        output = None
        if share_output:
            table = None
            display = (cell.outcome or {}).get("display") or {}
            if display.get("type") == "frame" and self.kernel.alive and not self.cell_running:
                try:  # the table with its values in full, not as the cell shortens them
                    table = await asyncio.to_thread(self.kernel.request, "shown_text", key=cell.uid,
                                                    rows=OUTPUT_ROWS)
                except (KernelError, KernelGone):
                    table = None
            output = output_text(cell.outcome, table)
        return build_context(schemas, self.sources(), cells.index(cell), error, budget_tokens, output)

    def action_chat_copy(self, n: int) -> None:
        """"▸ copy" under a reply: the whole reply to the clipboard."""
        self.query_one(ChatPanel).copy_reply(n)

    async def action_chat_insert(self, n: int) -> None:
        """F7 (or the link under a reply): its code blocks become new cells below the cell edited last."""
        blocks = self.query_one(ChatPanel).code_of(n)
        if not blocks:
            self.notify("No code in that reply")
            return
        after = self._chat_cell()
        for code in blocks:
            before = self.snapshot()
            new = Cell(cellfile.CellSource(code))
            await self._mount_cell(new, after=after)
            self.record(InsertCell("insert cell from chat", before, cid=new.uid, after_cid=after.uid))
            after = new
        after.scroll_visible()
        what = f"{len(blocks)} cells" if len(blocks) > 1 else "a cell"
        self.notify(f"Inserted {what} below cell {self.cells().index(self._chat_cell()) + 1} · Ctrl+Z removes")

    def action_chat_replace(self, n: int) -> None:
        """Shift+F7: replace the cell edited last with the reply's code, after showing the change."""
        blocks = self.query_one(ChatPanel).code_of(n)
        if not blocks:
            self.notify("No code in that reply")
            return
        cell = self._chat_cell()
        old, new = cell.area.text, "\n\n".join(blocks)
        number = self.cells().index(cell) + 1

        def done(ok: bool | None) -> None:
            if not ok or cell not in self.cells():
                return
            op = ReplaceTexts("replace cell from chat", self.snapshot())
            self.set_cell_text(cell.uid, new)
            op.changes.append((cell.uid, old, new))
            self.record(op)
            cell.scroll_visible()

        self.push_screen(ReplaceDialog(old, new, f"Replace cell {number} with the suggestion?"), done)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(prog="tallynote", description="A terminal notebook for pandas.")
    p.add_argument("file", nargs="?", help="a .py file in # %% cell format (created on save)")
    p.add_argument("--python", help="interpreter or venv for the kernel "
                   "(default: $VIRTUAL_ENV, else the nearest .venv above the notebook, else this Python)")
    p.add_argument("--keys", action="store_true", help="show the keys this terminal reports, then exit")
    p.add_argument("--init-config", action="store_true",
                   help="write a commented settings file to ~/.config/tallynote/config.toml, then exit")
    args = p.parse_args()
    if args.init_config:
        from . import llm

        try:
            print(f"wrote {llm.init_config()}: everything in it is commented out, edit what you need")
        except (llm.LLMError, OSError) as e:
            raise SystemExit(f"tallynote: {e}")
        return
    if args.keys:
        KeyProbe().run()
        return
    app = PandasEdit(args.file, args.python)
    try:
        app.run()
    finally:
        app.kernel.close()


class KeyProbe(App):
    """Shows what the terminal reports for each key, to find which bindings it can send."""

    TITLE = "tallynote --keys"
    BINDINGS = [Binding("ctrl+q", "quit", "Quit", priority=True)]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(
            "Press Shift+Enter, Ctrl+Enter, Ctrl+Shift+Enter, Ctrl+Space …  "
            "If Shift+Enter shows up as plain 'enter', the terminal cannot send it.\n",
            id="intro",
        )
        yield VerticalScroll(id="log")
        yield Footer()

    async def on_key(self, event: events.Key) -> None:
        event.stop()
        log = self.query_one("#log")
        await log.mount(Static(Text(f"key={event.key!r:24} character={event.character!r}")))
        log.scroll_end(animate=False)
