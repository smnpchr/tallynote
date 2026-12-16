"""The file tree on the left (Ctrl+B): folders and .py files, from the working folder; ▲ goes up."""

from __future__ import annotations

import os

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import DirectoryTree, Static

from .dialogs import NotebookTree


class FolderTree(NotebookTree):
    BINDINGS = [
        Binding("backspace", "app.tree_up", "Parent folder", show=False),
        Binding("escape", "app.leave_tree", "Back to the code", show=False),
    ]


class ParentLink(Static):
    """`▲ ..  ~/proj`: the folder shown; a click goes to its parent."""

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.app.action_tree_up()  # type: ignore[attr-defined]


class FilePanel(Vertical):
    DEFAULT_CSS = """
    FilePanel { width: 30; border-right: tall $panel-lighten-1; }
    FilePanel > ParentLink { height: 1; padding: 0 1; color: $text-muted; }
    FilePanel > ParentLink:hover { color: $text; background: $boost; }
    FilePanel > FolderTree { height: 1fr; background: $surface; }
    """

    def __init__(self, root: str) -> None:
        super().__init__(id="files-panel")
        self.root = os.path.abspath(root)

    def compose(self) -> ComposeResult:
        yield ParentLink()
        yield FolderTree(self.root, id="file-tree")

    def on_mount(self) -> None:
        self.update_header()

    @property
    def tree(self) -> FolderTree:
        return self.query_one(FolderTree)

    def update_header(self) -> None:
        home = os.path.expanduser("~")
        shown = "~" + self.root[len(home):] if self.root == home or self.root.startswith(home + os.sep) else self.root
        width = max(8, self.size.width - 8 if self.size.width else 22)
        if len(shown) > width:
            shown = "…" + shown[-(width - 1):]
        t = Text("▲ .. ", style="bold")
        t.append(shown, style="dim")
        self.query_one(ParentLink).update(t)
        self.query_one(ParentLink).tooltip = f"{self.root}\nclick or Backspace: the parent folder"

    def on_resize(self) -> None:
        self.update_header()

    def set_root(self, folder: str) -> None:
        self.root = os.path.abspath(folder)
        self.tree.path = self.root
        self.update_header()

    def go_up(self) -> None:
        parent = os.path.dirname(self.root)
        if parent != self.root:  # the file system's root has no parent
            self.set_root(parent)

    def on_directory_tree_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        event.stop()
        self.run_worker(self.app.open_path(str(event.path)), group="open")  # type: ignore[attr-defined]
