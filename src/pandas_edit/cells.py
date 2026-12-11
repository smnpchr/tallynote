"""Read and write notebooks as plain Python files in the `# %%` (percent) format.

The same format is understood by VS Code, PyCharm, Spyder and jupytext, so a
file edited here opens unchanged elsewhere and diffs cleanly in git.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MARKER = re.compile(r"^# %%(.*)$")


@dataclass
class CellSource:
    code: str
    title: str = ""  # whatever followed "# %%" on the marker line
    extra: list[str] = field(default_factory=list)


def parse(text: str) -> list[CellSource]:
    """Split a file into cells. Text before the first marker is a cell of its own."""
    cells: list[CellSource] = []
    title = ""
    lines: list[str] = []
    seen_marker = False
    for line in text.splitlines():
        m = MARKER.match(line)
        if m:
            if seen_marker or any(l.strip() for l in lines):
                cells.append(CellSource(_trim(lines), title))
            title = m.group(1).strip()
            lines = []
            seen_marker = True
        else:
            lines.append(line)
    if seen_marker or any(l.strip() for l in lines):
        cells.append(CellSource(_trim(lines), title))
    return cells or [CellSource("")]


def serialize(cells: list[CellSource]) -> str:
    parts = []
    for c in cells:
        header = "# %%" + (f" {c.title}" if c.title else "")
        parts.append(header + "\n" + c.code.rstrip("\n") + "\n")
    return "\n".join(parts)


def _trim(lines: list[str]) -> str:
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return "\n".join(lines)
