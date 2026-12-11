"""The find / replace bar. It searches every cell; the app supplies the cells."""

from __future__ import annotations

import re

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, Static
from textual.widgets.text_area import Selection

from . import search
from .search import Match, Options

# One search mode at a time, cycled with ← and → at the ends of the find field.
MODES: list[tuple[str, Options]] = [
    ("text", Options()),
    ("match case", Options(case=True)),
    ("whole word", Options(word=True)),
    ("regex", Options(regex=True)),
]


class FindInput(Input):
    """The find field: ← at its start and → at its end switch the search mode."""

    def action_cursor_left(self, select: bool = False) -> None:
        if not select and self.cursor_position == 0 and self.selection.start == self.selection.end:
            self._bar().action_mode(-1)
        else:
            super().action_cursor_left(select)

    def action_cursor_right(self, select: bool = False) -> None:
        if not select and self.cursor_at_end:
            self._bar().action_mode(1)
        else:
            super().action_cursor_right(select)

    def _bar(self) -> "SearchBar":
        return next(a for a in self.ancestors if isinstance(a, SearchBar))


class SearchBar(Vertical):
    DEFAULT_CSS = """
    SearchBar {
        height: auto;
        background: $panel;
        border-top: tall $accent;
        padding: 0 1;
        display: none;
    }
    SearchBar Horizontal { height: auto; }
    SearchBar Input, SearchBar Input:focus { width: 1fr; max-width: 60; height: 1; border: none; padding: 0 1; }
    SearchBar Input:focus { background: $boost; }
    SearchBar Static { width: 1fr; height: 1; padding: 0 1; }
    SearchBar #replace-row { display: none; }
    SearchBar.replacing #replace-row { display: block; }
    """

    BINDINGS = [
        Binding("down", "step(1)", "Next", show=False),
        Binding("up", "step(-1)", "Previous", show=False),
        Binding("escape", "close", "Close", show=False),
        Binding("alt+a,ctrl+alt+enter", "replace_all", "Replace all", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.mode = 0
        self.matches: list[Match] = []
        self.index: int | None = None
        self.anchor = (0, 0)  # (cell, offset) the search starts from
        self.message = ""
        self._selected_area = None  # where the previous match was selected

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield FindInput(placeholder="find", id="find")
            yield Static(id="status")
        with Horizontal(id="replace-row"):
            yield Input(placeholder="replace", id="replace")
            yield Static(Text("⏎ replace · ^⏎ all · \\1 groups in regex mode", style="dim"), id="hint")

    # -- opening and closing -------------------------------------------------------------

    def open(self, replace: bool) -> None:
        area = self._focused_area()
        cells = self.app.cells()  # type: ignore[attr-defined]
        if area is not None:
            cell_index = cells.index(area.parent)
            start, end = sorted(area.selection)
            self.anchor = (cell_index, area.offset_of(start))
            selected = area.selected_text
            if selected and "\n" not in selected:
                self.query_one("#find", Input).value = selected
        self.set_class(replace, "replacing")
        self.display = True
        find = self.query_one("#find", Input)
        find.focus()
        find.action_select_all()
        self.refresh_matches(jump=True)

    def action_close(self) -> None:
        self.display = False
        cells = self.app.cells()  # type: ignore[attr-defined]
        if self.index is not None and self.index < len(self.matches):
            m = self.matches[self.index]
            if m.cell < len(cells):
                cells[m.cell].area.focus()
                return
        if cells:
            cells[min(self.anchor[0], len(cells) - 1)].area.focus()

    # -- matching ------------------------------------------------------------------------

    def _pattern(self) -> re.Pattern[str] | None:
        try:
            self.message = ""
            return search.compile_query(self.query_one("#find", Input).value, self.opts)
        except re.error as e:
            self.message = f"invalid regex: {e.msg}"
            return None

    def refresh_matches(self, jump: bool) -> None:
        pattern = self._pattern()
        self.matches = search.find_all(self.app.sources(), pattern)  # type: ignore[attr-defined]
        if jump:
            self.index = search.next_match(self.matches, *self.anchor)
            self._select()
        self._update_status()

    def action_step(self, delta: int) -> None:
        current = self.matches[self.index] if self.index is not None and self.matches else None
        self.refresh_matches(jump=False)
        if current is None:
            self.index = search.next_match(self.matches, *self.anchor, backwards=delta < 0)
        elif delta > 0:
            self.index = search.next_match(self.matches, current.cell, current.start + 1)
        else:
            self.index = search.next_match(self.matches, current.cell, current.start, backwards=True)
        self._select()
        self._update_status()

    @property
    def opts(self) -> Options:
        return MODES[self.mode][1]

    def action_mode(self, delta: int) -> None:
        self.mode = (self.mode + delta) % len(MODES)
        self.refresh_matches(jump=True)

    def _select(self) -> None:
        if self.index is None:
            return
        m = self.matches[self.index]
        cell = self.app.cells()[m.cell]  # type: ignore[attr-defined]
        area = cell.area
        prev = self._selected_area
        if prev is not None and prev is not area and prev.is_attached:
            prev.selection = Selection.cursor(prev.selection.end)  # leave one highlighted match
        area.selection = Selection(area.location_of(m.start), area.location_of(m.end))
        self._selected_area = area
        area.scroll_cursor_visible()
        cell.scroll_visible(animate=False)

    # -- replacing -----------------------------------------------------------------------

    def replace_current(self) -> None:
        pattern = self._pattern()
        if pattern is None or self.index is None:
            return
        current = self.matches[self.index]
        self.refresh_matches(jump=False)
        if current not in self.matches:  # the text changed under us: just go to the next match
            self.anchor = (current.cell, current.start)
            self.refresh_matches(jump=True)
            return
        area = self.app.cells()[current.cell].area  # type: ignore[attr-defined]
        repl = search.replacement(area.text, current, pattern, self.query_one("#replace", Input).value, self.opts)
        area.replace(repl, area.location_of(current.start), area.location_of(current.end))
        self.anchor = (current.cell, current.start + len(repl))
        self.refresh_matches(jump=True)

    def action_replace_all(self) -> None:
        if not self.has_class("replacing"):
            return
        pattern = self._pattern()
        if pattern is None:
            return
        from .history import ReplaceTexts

        repl = self.query_one("#replace", Input).value
        total = 0
        app = self.app
        op = ReplaceTexts("replace all", app.snapshot())  # type: ignore[attr-defined]
        for cell in app.cells():  # type: ignore[attr-defined]
            area = cell.area
            old = area.text
            new, n = search.replace_all(old, pattern, repl, self.opts)
            if n:
                area.replace(new, (0, 0), area.location_of(len(old)))
                op.changes.append((cell.uid, old, new))
                total += n
        if op.changes:
            app.record(op)  # type: ignore[attr-defined]  # one Ctrl+Z undoes it in every cell
        self.refresh_matches(jump=False)
        self.index = None
        self.message = f"replaced {total}"
        self._update_status()

    # -- events --------------------------------------------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "find":
            event.stop()
            self.refresh_matches(jump=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if event.input.id == "find":
            self.action_step(1)
        else:
            self.replace_current()

    def _focused_area(self):
        from .app import CodeArea

        f = self.app.focused
        return f if isinstance(f, CodeArea) else None

    def _update_status(self) -> None:
        t = Text()
        for i, (label, _) in enumerate(MODES):
            t.append(f" {label} ", style="bold reverse" if i == self.mode else "dim")
        t.append("  ")
        if self.message:
            t.append(self.message, style="red" if self.message.startswith("invalid") else "green")
        elif not self.query_one("#find", Input).value:
            t.append("←→ mode · ↑↓ ⏎ ⇧⏎ matches", style="dim")
        elif not self.matches:
            t.append("no matches", style="yellow")
        else:
            pos = f"{self.index + 1} of " if self.index is not None else ""
            cells = len({m.cell for m in self.matches})
            t.append(f"{pos}{len(self.matches)}" + (f" in {cells} cells" if cells > 1 else ""))
        self.query_one("#status", Static).update(t)
