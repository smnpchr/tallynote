"""Rename a variable, function, class, parameter or attribute everywhere in the notebook.

The cells are read as one module, in order, and Jedi finds the references of the
name at the cursor: by scope, so a function's local `total` is not confused with a
global `total`, and not in strings or comments. Nothing is run. A name defined
outside the notebook (`read_csv`, `print`, `import os`) is not renamed, since its
definition could not change with it; an alias of one (`import pandas as pd`) is.
"""

from __future__ import annotations

import keyword
from dataclasses import dataclass, field


@dataclass(frozen=True, order=True)
class Place:
    cell: int  # index of the cell
    line: int  # 0-based, within the cell
    column: int


@dataclass
class Target:
    name: str
    places: list[Place] = field(default_factory=list)
    error: str | None = None  # why it cannot be renamed

    @property
    def cells(self) -> int:
        return len({p.cell for p in self.places})

    def describe(self) -> str:
        n = len(self.places)
        where = f"{n} place{'s' * (n != 1)}"
        return where + (f" in {self.cells} cells" if self.cells > 1 else "")


def _join(texts: list[str]) -> tuple[str, list[int]]:
    """The cells as one module, and the 1-based line each cell starts at."""
    starts, lines = [], []
    for text in texts:
        lines.append("# %%")  # a line of its own between cells, as in the saved file
        starts.append(len(lines) + 1)
        lines.extend(text.split("\n"))
    return "\n".join(lines), starts


def _locate(starts: list[int], line: int) -> tuple[int, int]:
    """(cell, 0-based line in it) of a 1-based line of the joined module."""
    cell = max(i for i, s in enumerate(starts) if s <= line)
    return cell, line - starts[cell]


def _is_own_alias(ref) -> bool:
    """`pd` in `import pandas as pd`, `np2` in `from numpy import array as np2`."""
    tree = getattr(ref._name, "tree_name", None)
    parent = getattr(tree, "parent", None)
    return (parent is not None and parent.type in ("dotted_as_name", "import_as_name")
            and parent.children[-1] is tree and len(parent.children) == 3)


def find(texts: list[str], cell: int, line: int, column: int) -> Target:
    """What renaming the name at (line, column) of cell `cell` would change."""
    from .jedicache import load

    jedi = load()

    source = texts[cell].split("\n")[line] if line < len(texts[cell].split("\n")) else ""
    start = column
    while start > 0 and (source[start - 1].isalnum() or source[start - 1] == "_"):
        start -= 1
    end = column
    while end < len(source) and (source[end].isalnum() or source[end] == "_"):
        end += 1
    name = source[start:end]
    if not name.isidentifier() or keyword.iskeyword(name):
        return Target(name, error="no name at the cursor")

    code, starts = _join(texts)
    script = jedi.Script(code)
    pos = (starts[cell] + line, start)
    try:
        refs = script.get_references(*pos, scope="file")
        defs = script.goto(*pos)
    except Exception as e:  # Jedi gives up on some code; say so rather than crash
        return Target(name, error=f"Jedi could not follow it ({type(e).__name__})")
    refs = [r for r in refs if r.module_path is None and r.name == name]
    if not refs:
        return Target(name, error=f"{name} is not a name that can be renamed here")
    outside = [d for d in defs if d.module_path is not None]
    if outside and not any(_is_own_alias(r) for r in refs):
        module = outside[0].module_name or "elsewhere"
        return Target(name, error=f"{name} is defined in {module}, outside the notebook")

    places = sorted(Place(*_locate(starts, r.line), r.column) for r in refs)
    return Target(name, places=places)


def check_name(new: str, old: str) -> str | None:
    """Why `new` cannot be the new name, or None."""
    if not new.isidentifier():
        return f"{new!r} is not a Python name" if new else "type a name"
    if keyword.iskeyword(new):
        return f"{new} is a Python keyword"
    if new == old:
        return "that is its name already"
    return None


def in_use(texts: list[str], name: str) -> bool:
    """Whether `name` already names something in the notebook: renaming onto it could change what code means."""
    from .jedicache import load

    jedi = load()

    code, _ = _join(texts)
    try:
        names = jedi.Script(code).get_names(all_scopes=True, definitions=True, references=True)
    except Exception:
        return False
    return any(n.name == name for n in names)


def apply(texts: list[str], target: Target, new: str) -> list[str]:
    """The cells' texts with every place renamed. A place whose text changed since is left alone."""
    out = list(texts)
    by_cell: dict[int, list[Place]] = {}
    for p in target.places:
        by_cell.setdefault(p.cell, []).append(p)
    for cell, places in by_cell.items():
        lines = out[cell].split("\n")
        for p in sorted(places, key=lambda p: (p.line, p.column), reverse=True):
            line = lines[p.line] if p.line < len(lines) else ""
            if line[p.column:p.column + len(target.name)] == target.name:
                lines[p.line] = line[:p.column] + new + line[p.column + len(target.name):]
        out[cell] = "\n".join(lines)
    return out


def moved_column(target: Target, new: str, cell: int, line: int, column: int) -> int:
    """Where a cursor at `column` ends up once the line is renamed: in the same name, or after the same text."""
    old, delta = len(target.name), len(new) - len(target.name)
    out = column
    for p in target.places:
        if (p.cell, p.line) != (cell, line) or p.column >= column:
            continue
        out += delta if p.column + old <= column else min(column - p.column, len(new)) - (column - p.column)
    return out
