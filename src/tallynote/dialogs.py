"""Modal dialogs: unsaved changes on quit, asking for a file name, opening one, replacing a cell, renaming."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DirectoryTree, Input, Static

DIALOG_CSS = """
{name} {{ align: center middle; background: $background 60%; }}
{name} > Vertical {{
    width: 64; height: auto; padding: 1 2;
    background: $panel; border: thick $accent;
}}
{name} .title {{ text-style: bold; margin-bottom: 1; }}
{name} Input {{ margin-bottom: 1; }}
{name} Horizontal {{ height: auto; align-horizontal: right; }}
{name} Button {{ margin-left: 1; min-width: 12; }}
"""


class QuitDialog(ModalScreen[str | None]):
    """Returns "save", "discard", or None to keep editing. `closing`: asked before closing a tab, not quitting."""

    DEFAULT_CSS = DIALOG_CSS.format(name="QuitDialog")
    BINDINGS = [
        Binding("s", "choose('save')", "Save and quit", show=False),
        Binding("q", "choose('discard')", "Quit without saving", show=False),
        Binding("escape", "choose(None)", "Cancel", show=False),
        Binding("left,up", "app.focus_previous", "Previous button", show=False),
        Binding("right,down", "app.focus_next", "Next button", show=False),
    ]

    def __init__(self, name: str, closing: bool = False) -> None:
        super().__init__()
        self.file_name = name
        self.closing = closing

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(Text(f"Unsaved changes in {self.file_name}"), classes="title")
            yield Static("Save them before closing the tab?" if self.closing else "Save them before quitting?")
            with Horizontal():
                yield Button("Cancel  Esc", id="cancel")
                yield Button("Discard  Q" if self.closing else "Quit  Q", id="discard", variant="error")
                yield Button("Save  S", id="save", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#save", Button).focus()  # Enter saves: the safe default

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss({"save": "save", "discard": "discard"}.get(event.button.id or ""))

    def action_choose(self, choice: str | None) -> None:
        self.dismiss(choice)


class FileNameDialog(ModalScreen[str | None]):
    """Asks for the file to save an untitled notebook to. Returns the name, or None."""

    DEFAULT_CSS = DIALOG_CSS.format(name="FileNameDialog")
    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    def __init__(self, suggestion: str = "notebook.py") -> None:
        super().__init__()
        self.suggestion = suggestion

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("Save notebook as", classes="title")
            yield Input(self.suggestion, placeholder="file.py", id="name")
            yield Static(Text("⏎ save · Esc cancel", style="dim"))

    def on_mount(self) -> None:
        name = self.query_one("#name", Input)
        name.focus()
        stem = len(self.suggestion) - 3 if self.suggestion.endswith(".py") else len(self.suggestion)
        name.selection = (0, stem)  # type over the stem, keep ".py"

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        if value:
            self.dismiss(value if value.endswith(".py") else value + ".py")

    def action_cancel(self) -> None:
        self.dismiss(None)


class NotebookTree(DirectoryTree):
    """Folders and .py files, without hidden ones and caches."""

    def filter_paths(self, paths: Iterable[Path]) -> Iterable[Path]:
        return [p for p in paths if not p.name.startswith(".") and p.name != "__pycache__"
                and (p.suffix == ".py" or p.is_dir())]


class OpenDialog(ModalScreen[str | None]):
    """Ctrl+O: the file to open in a new tab, typed or picked from the folder's tree. Returns its path, or None.

    A name relative to the folder is fine; a name that does not exist yet starts a new notebook.
    """

    DEFAULT_CSS = DIALOG_CSS.format(name="OpenDialog") + """
    OpenDialog > Vertical { width: 80; max-width: 100%; }
    OpenDialog NotebookTree { height: 14; max-height: 50vh; margin-bottom: 1; background: $surface; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    def __init__(self, folder: str) -> None:
        super().__init__()
        self.folder = folder

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("Open a notebook in a new tab", classes="title")
            yield Input(self.folder.rstrip(os.sep) + os.sep, placeholder="file.py", id="path")
            yield NotebookTree(self.folder, id="tree")
            yield Static(Text("⏎ open · Tab to the files · a new name starts a new notebook · Esc cancel",
                              style="dim"))

    def on_mount(self) -> None:
        path = self.query_one("#path", Input)
        path.focus()
        path.cursor_position = len(path.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = os.path.expanduser(event.value.strip())
        if not value:
            return
        path = os.path.join(self.folder, value)  # an absolute name stays as it is
        if os.path.isdir(path):  # a folder: show its files instead
            tree = self.query_one(NotebookTree)
            tree.path = path
            self.folder = path
            return
        self.dismiss(os.path.normpath(path))

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        event.stop()
        self.dismiss(str(event.path))

    def action_cancel(self) -> None:
        self.dismiss(None)


class ReplaceDialog(ModalScreen[bool]):
    """Shows how a cell would change; returns True to replace it."""

    DEFAULT_CSS = DIALOG_CSS.format(name="ReplaceDialog") + """
    ReplaceDialog > Vertical { width: 90%; max-height: 90%; }
    ReplaceDialog VerticalScroll { height: auto; max-height: 30; margin-bottom: 1; }
    """
    BINDINGS = [
        Binding("enter,y", "choose(True)", "Replace", show=False),
        Binding("escape,n", "choose(False)", "Cancel", show=False),
    ]

    def __init__(self, old: str, new: str, title: str) -> None:
        super().__init__()
        self.old, self.new, self.title_text = old, new, title

    def compose(self) -> ComposeResult:
        from textual.containers import VerticalScroll

        with Vertical():
            yield Static(Text(self.title_text), classes="title")
            yield VerticalScroll(Static(diff_text(self.old, self.new)))
            with Horizontal():
                yield Button("Cancel  Esc", id="cancel")
                yield Button("Replace  Enter", id="replace", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#replace", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss(event.button.id == "replace")

    def action_choose(self, choice: bool) -> None:
        self.dismiss(choice)


def diff_text(old: str, new: str) -> Text:
    """The change as a unified diff: removed lines red, added green."""
    import difflib

    out = Text()
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "cell", "suggestion", lineterm="", n=2))
    for line in lines[2:]:  # the file header lines say nothing here
        style = "green" if line.startswith("+") else "red" if line.startswith("-") else "cyan" if line.startswith("@@") else ""
        out.append(line + "\n", style=style)
    return out if lines else Text("(no change)", style="dim")


class RenameDialog(ModalScreen[str | None]):
    """Asks for a name's new name. Returns it, or None.

    `check(new)` says why a name cannot be used (an error), or that it already names
    something (a warning: Enter again renames anyway), or None.
    """

    DEFAULT_CSS = DIALOG_CSS.format(name="RenameDialog") + """
    RenameDialog #message { margin-bottom: 1; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel", show=False)]

    def __init__(self, old: str, where: str, check) -> None:
        super().__init__()
        self.old, self.where, self.check = old, where, check
        self._warned: str | None = None  # the name the warning was shown for

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(Text(f"Rename {self.old} · {self.where}"), classes="title")
            yield Input(self.old, id="name")
            yield Static(id="message")
            yield Static(Text("⏎ rename · Esc cancel · Ctrl+Z undoes it afterwards", style="dim"))

    def on_mount(self) -> None:
        name = self.query_one("#name", Input)
        name.focus()
        name.action_select_all()

    def on_input_changed(self, event: Input.Changed) -> None:
        self._warned = None
        self.query_one("#message", Static).update("")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        new = event.value.strip()
        problem = self.check(new)
        if problem is None or (problem[0] == "warning" and self._warned == new):
            self.dismiss(new)
            return
        severity, text = problem
        if severity == "warning":
            self._warned = new
            text += "; ⏎ again renames anyway"
        self.query_one("#message", Static).update(Text(text, style="yellow" if severity == "warning" else "red"))

    def action_cancel(self) -> None:
        self.dismiss(None)
