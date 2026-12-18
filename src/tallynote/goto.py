"""Go to the definition of the name at the cursor (Ctrl+click, or Ctrl+L).

As for renaming, the cells are read as one module, in order, and Jedi follows the
name statically: nothing is run. Imports are followed to where the name is made,
so `load` in `from shop import load` leads into shop.py, not to the import line.
A definition in the notebook is a cell and a place in it; one in a file of the
user's own is a file to open in a tab; one in an installed library or in Python
itself is only named, since such files are not the user's to edit.
"""

from __future__ import annotations

import keyword
import os
import re
import sys
import sysconfig
from dataclasses import dataclass

from . import cells as cellfile
from .rename import Place, _join, _locate


@dataclass
class Definition:
    name: str
    place: Place | None = None  # in this notebook
    path: str | None = None  # in this file, at (line, column): 0-based line of the file
    line: int = 0
    column: int = 0
    where: str = ""  # a library module or "Python itself", when there is nowhere to go
    error: str | None = None


def _word(source: str, column: int) -> tuple[str, int]:
    """The name around `column` of `source`, and the column it starts at."""
    start = column
    while start > 0 and (source[start - 1].isalnum() or source[start - 1] == "_"):
        start -= 1
    end = column
    while end < len(source) and (source[end].isalnum() or source[end] == "_"):
        end += 1
    return source[start:end], start


def _library_dirs() -> list[str]:
    dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix}
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        if p := sysconfig.get_paths().get(key):
            dirs.add(p)
    return [os.path.normcase(os.path.abspath(d)) for d in dirs if d]


def is_library(path: str) -> bool:
    """Installed with Python or a package: a site-packages file, the standard library, a stub."""
    norm = os.path.normcase(os.path.abspath(path))
    parts = set(re.split(r"[\\/]", norm))
    if parts & {"site-packages", "dist-packages", "typeshed"} or norm.endswith(".pyi"):
        return True
    return any(norm == d or norm.startswith(d.rstrip("\\/") + os.sep) for d in _library_dirs())


def find(texts: list[str], cell: int, line: int, column: int, path: str | None = None) -> Definition:
    """Where the name at (line, column) of cell `cell` is defined. `path`: the notebook's file,
    so that its own folder's modules can be followed."""
    from .jedicache import load

    jedi = load()

    lines = texts[cell].split("\n")
    name, start = _word(lines[line] if line < len(lines) else "", column)
    if not name.isidentifier() or keyword.iskeyword(name):
        return Definition(name, error="no name at the cursor")

    code, starts = _join(texts)
    try:
        script = jedi.Script(code, path=path)
        defs = script.goto(starts[cell] + line, start, follow_imports=True)
    except Exception as e:  # Jedi gives up on some code; say so rather than crash
        return Definition(name, error=f"Jedi could not follow it ({type(e).__name__})")
    if not defs:
        return Definition(name, error=f"cannot tell where {name} is defined")
    d = defs[0]
    own = path and d.module_path and os.path.abspath(str(d.module_path)) == os.path.abspath(path)
    if (d.module_path is None or own) and d.line is not None:
        return Definition(name, place=Place(*_locate(starts, d.line), d.column))
    if d.module_path is None or d.line is None or d.in_builtin_module():
        return Definition(name, where="Python itself (a builtin)")
    file = str(d.module_path)
    if is_library(file) or not file.endswith(".py"):
        return Definition(name, where=f"{d.module_name or os.path.basename(file)} ({file}:{d.line})")
    return Definition(name, path=file, line=d.line - 1, column=d.column)


def place_in_file(text: str, line: int, column: int) -> Place:
    """The cell and place a 0-based line of a file has once it is read as cells."""
    starts = cellfile.code_starts(text)
    counts = [c.code.count("\n") + 1 for c in cellfile.parse(text)]
    for i in reversed(range(len(starts))):
        if starts[i] <= line:
            return Place(i, min(line - starts[i], counts[i] - 1), column)
    return Place(0, 0, column)


def search(texts: list[str], name: str) -> Place | None:
    """Where `name` is made in the cells, read from the text alone: when the file changed since it was saved."""
    pattern = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+({re.escape(name)})\b|^({re.escape(name)})\s*[:=]")
    for i, text in enumerate(texts):
        for j, source in enumerate(text.split("\n")):
            if m := pattern.match(source):
                return Place(i, j, m.start(1) if m.group(1) else m.start(2))
    return None


def at(texts: list[str], place: Place, name: str) -> bool:
    """Whether `name` is still written at `place`."""
    if place.cell >= len(texts):
        return False
    lines = texts[place.cell].split("\n")
    return place.line < len(lines) and lines[place.line][place.column:place.column + len(name)] == name
