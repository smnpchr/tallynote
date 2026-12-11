"""Undo and redo for operations on the notebook as a whole.

Typing has an undo history per cell, kept by each cell's editor. This one
records what that cannot: deleting and inserting cells, and a replace-all that
touches several cells at once. Cells are referred to by a stable id, not by
position, so an operation can be undone even after the notebook changed around it.

The notebook is reached through the small `Notebook` protocol, so the history
can be tested without a UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

MAX_OPERATIONS = 100


@dataclass
class CellState:
    """Everything needed to bring a deleted cell back."""

    code: str
    title: str = ""
    outcome: Any = None  # the last run's result, shown again on restore
    count: int | None = None


class Notebook(Protocol):
    def cell_ids(self) -> list[int]: ...
    def cell_state(self, cid: int) -> CellState: ...
    def cell_text(self, cid: int) -> str: ...
    def set_cell_text(self, cid: int, text: str) -> None: ...
    def insert_cell(self, cid: int, state: CellState, after: int | None) -> None: ...
    def remove_cell(self, cid: int) -> None: ...
    def snapshot(self) -> str: ...  # the notebook's whole content, to tell whether anything changed


@dataclass
class Operation:
    label: str  # "delete cell", shown in notifications
    before: str = ""  # notebook snapshot before the operation
    after: str = ""  # … and after it

    def undo(self, nb: Notebook) -> str | None:
        """Apply the inverse. Returns a warning if it could only be done in part."""
        raise NotImplementedError

    def redo(self, nb: Notebook) -> str | None:
        raise NotImplementedError


@dataclass
class DeleteCell(Operation):
    cid: int = 0
    state: CellState = field(default_factory=lambda: CellState(""))
    after_cid: int | None = None  # the cell it followed; None: it was first

    def undo(self, nb: Notebook) -> str | None:
        anchor = self.after_cid if self.after_cid in nb.cell_ids() else None
        nb.insert_cell(self.cid, self.state, anchor)
        return None

    def redo(self, nb: Notebook) -> str | None:
        if self.cid not in nb.cell_ids():
            return "the cell is gone already"
        self.state = nb.cell_state(self.cid)
        nb.remove_cell(self.cid)
        return None


@dataclass
class InsertCell(Operation):
    cid: int = 0
    after_cid: int | None = None
    state: CellState = field(default_factory=lambda: CellState(""))

    def undo(self, nb: Notebook) -> str | None:
        if self.cid not in nb.cell_ids():
            return "the cell is gone already"
        self.state = nb.cell_state(self.cid)  # whatever was typed into it comes back on redo
        nb.remove_cell(self.cid)
        return None

    def redo(self, nb: Notebook) -> str | None:
        anchor = self.after_cid if self.after_cid in nb.cell_ids() else None
        nb.insert_cell(self.cid, self.state, anchor)
        return None


@dataclass
class ReplaceTexts(Operation):
    """Several cells' text changed in one go (replace all)."""

    changes: list[tuple[int, str, str]] = field(default_factory=list)  # (cid, old text, new text)

    def undo(self, nb: Notebook) -> str | None:
        return self._apply(nb, new_index=2, old_index=1)

    def redo(self, nb: Notebook) -> str | None:
        return self._apply(nb, new_index=1, old_index=2)

    def _apply(self, nb: Notebook, new_index: int, old_index: int) -> str | None:
        skipped = 0
        ids = nb.cell_ids()
        for change in self.changes:
            cid, expect, target = change[0], change[new_index], change[old_index]
            if cid in ids and nb.cell_text(cid) == expect:
                nb.set_cell_text(cid, target)
            else:
                skipped += 1  # edited since, or deleted: leave it alone
        if skipped:
            return f"{skipped} cell(s) changed since and were left as they are"
        return None


@dataclass
class SplitCell(Operation):
    """A cell cut in two at the cursor: its upper part stays, the rest becomes a new cell below."""

    cid: int = 0
    old_text: str = ""
    upper: str = ""
    new_cid: int = 0
    lower: CellState = field(default_factory=lambda: CellState(""))

    def undo(self, nb: Notebook) -> str | None:
        ids = nb.cell_ids()
        if not (self.cid in ids and self.new_cid in ids and nb.cell_text(self.cid) == self.upper
                and nb.cell_text(self.new_cid) == self.lower.code):
            return "the cells changed since; left as they are"
        nb.remove_cell(self.new_cid)
        nb.set_cell_text(self.cid, self.old_text)
        return None

    def redo(self, nb: Notebook) -> str | None:
        if self.cid not in nb.cell_ids() or nb.cell_text(self.cid) != self.old_text:
            return "the cell changed since; left as it is"
        nb.set_cell_text(self.cid, self.upper)
        nb.insert_cell(self.new_cid, self.lower, self.cid)
        return None


@dataclass
class JoinCells(Operation):
    """The cell below appended to a cell."""

    cid: int = 0
    old_text: str = ""
    joined: str = ""
    other: int = 0
    other_state: CellState = field(default_factory=lambda: CellState(""))

    def undo(self, nb: Notebook) -> str | None:
        if self.cid not in nb.cell_ids() or nb.cell_text(self.cid) != self.joined:
            return "the cell changed since; left as it is"
        nb.set_cell_text(self.cid, self.old_text)
        nb.insert_cell(self.other, self.other_state, self.cid)
        return None

    def redo(self, nb: Notebook) -> str | None:
        ids = nb.cell_ids()
        if not (self.cid in ids and self.other in ids and nb.cell_text(self.cid) == self.old_text
                and nb.cell_text(self.other) == self.other_state.code):
            return "the cells changed since; left as they are"
        nb.remove_cell(self.other)
        nb.set_cell_text(self.cid, self.joined)
        return None


def split_text(text: str, offset: int) -> tuple[str, str] | None:
    """Cut `text` at `offset` into (upper, lower), trimming the blank lines at the cut.

    None if one side would be empty: that is inserting a cell, not splitting one.
    """
    upper, lower = text[:offset].rstrip(), text[offset:].lstrip("\n").rstrip()
    if not upper.strip() or not lower.strip():
        return None
    return upper, lower


def join_texts(upper: str, lower: str) -> tuple[str, int]:
    """The joined text and the offset where the lower part starts."""
    head = upper.rstrip("\n")
    joined = head + "\n" + lower.lstrip("\n")
    return joined, len(head) + 1


class History:
    def __init__(self) -> None:
        self.undo_stack: list[Operation] = []
        self.redo_stack: list[Operation] = []

    def record(self, op: Operation) -> None:
        self.undo_stack.append(op)
        del self.undo_stack[:-MAX_OPERATIONS]
        self.redo_stack.clear()

    def can_undo(self, nb: Notebook, *, fresh_only: bool) -> bool:
        """fresh_only: only if nothing changed since the operation."""
        if not self.undo_stack:
            return False
        return not fresh_only or self.undo_stack[-1].after == nb.snapshot()

    def can_redo(self, nb: Notebook) -> bool:
        """Only straight after an undo: once anything else changed, redo would surprise."""
        return bool(self.redo_stack) and self.redo_stack[-1].before == nb.snapshot()

    def undo(self, nb: Notebook) -> tuple[Operation, str | None]:
        op = self.undo_stack.pop()
        warning = op.undo(nb)
        op.before = nb.snapshot()  # the state redo starts from
        self.redo_stack.append(op)
        return op, warning

    def redo(self, nb: Notebook) -> tuple[Operation, str | None]:
        op = self.redo_stack.pop()
        warning = op.redo(nb)
        op.after = nb.snapshot()
        self.undo_stack.append(op)
        return op, warning
