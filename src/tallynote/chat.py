"""What a chat model is told about the notebook, and the code taken back from its replies.

Pure functions, so they are easy to test; `chatpanel.py` puts them on the screen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHARS_PER_TOKEN = 4  # a rough rule for English and code; only used to keep requests in budget

INSTRUCTIONS = """\
You help with a pandas notebook in tallynote, a terminal notebook. The notebook's
cells and the DataFrames that exist in its kernel are listed below.

- Code you write goes into a notebook cell as it is. Put it in ```python blocks,
  one block per cell.
- The frames below already exist as variables: use their exact names and columns.
  Do not load the data again and do not invent columns.
- pandas is imported as pd. Keep answers short; explain only what is not obvious."""


OUTPUT_ROWS = 20  # rows of an output table that go to the model, when output is shared


@dataclass
class Context:
    text: str
    frames: int  # how many frames were described
    frames_left_out: int
    cells: int  # how many cells were included
    cells_left_out: int
    output: str = ""  # "", "shared", "cut" (shortened to the budget) or "none" (shared, but there is none)

    @property
    def tokens(self) -> int:
        return len(self.text) // CHARS_PER_TOKEN

    def summary(self) -> str:
        parts = [f"{self.frames} frame{'s' * (self.frames != 1)}", f"{self.cells} cell{'s' * (self.cells != 1)}"]
        left = []
        if self.frames_left_out:
            left.append(f"{self.frames_left_out} frames")
        if self.cells_left_out:
            left.append(f"{self.cells_left_out} cells")
        if self.output == "shared":
            parts.append("its output")
        elif self.output == "cut":
            parts.append("its output, shortened")
        s = " · ".join(parts) + f" · ≈{self.tokens:,} tokens"
        return s + (f" ({' and '.join(left)} left out: budget)" if left else "")


def describe_frame(census: dict) -> str:
    """One frame, compactly: a line per column with its type, missing share and top values or range."""
    lines = [f"DataFrame {census['name']}: {census['rows']:,} rows ({census['source']})"]
    for c in census["columns"]:
        facts = [c["dtype"]]
        if c.get("null"):
            facts.append(f"{c['null']} null")
        if c.get("top"):
            facts.append(c["top"])
        lines.append(f"  {c['name']}: " + " · ".join(facts))
    return "\n".join(lines)


def output_text(outcome: dict | None, table: str | None = None) -> str:
    """What a cell showed, as text: printed output, then its value.

    `table`: the value's table in full, if the kernel still has it; else the shortened
    window the cell displays is used."""
    if not outcome:
        return ""
    parts = []
    if outcome.get("stdout"):
        parts.append(outcome["stdout"].rstrip())
    d = outcome.get("display")
    if d:
        if d.get("about"):
            parts.append(str(d["about"]))
        if table:
            parts.append(table)
        elif d.get("type") == "text":
            parts.append(d["text"])
        elif d.get("type") == "frame":
            head = [*d["index_names"], *d["columns"]]
            parts.append("\n".join(" | ".join(r) for r in [head, *d["rows"][:OUTPUT_ROWS]]))
        if d.get("type") == "frame" and d["shape"][0] > OUTPUT_ROWS:
            parts.append(f"(first {OUTPUT_ROWS} of {d['shape'][0]:,} rows)")
    return "\n".join(parts)


def build_context(schemas: list[dict], cells: list[str], current: int | None, error: str | None,
                  budget_tokens: int, output: str | None = None) -> Context:
    """The system message: instructions, frames, then cells, as far as the budget goes.

    Frames come first: they are what the model cannot guess. Then the current cell, its
    error and, if `output` is given (shared), what it showed, at most half of what is left;
    then the other cells, nearest to the current one first. Cells are listed in notebook
    order.
    """
    budget = budget_tokens * CHARS_PER_TOKEN - len(INSTRUCTIONS)
    frames = []
    for s in schemas:
        block = describe_frame(s)
        if len(block) > budget and frames:
            break
        frames.append(block)
        budget -= len(block) + 2
    order = list(range(len(cells)))
    if current is not None and 0 <= current < len(cells):
        order.sort(key=lambda i: abs(i - current))
    chosen: set[int] = set()
    err = f"\nIts last run failed:\n{error.strip()}" if error and current is not None else ""
    budget -= len(err)
    shared = ""
    if output is not None and current is not None:
        shared = "none"
        if output.strip():
            room = max(budget // 2, 400)
            shared = "shared"
            if len(output) > room:
                output, shared = output[:room] + "\n… (shortened)", "cut"
            err += f"\nWhat it showed when it last ran:\n{output.rstrip()}"
            budget -= len(output) + 40
    for i in order:
        size = len(cells[i]) + 30
        if size > budget and chosen:
            continue
        chosen.add(i)
        budget -= size
    parts = [INSTRUCTIONS]
    if frames:
        parts.append("## DataFrames\n\n" + "\n\n".join(frames))
    else:
        parts.append("## DataFrames\n\nNone yet: no cell that makes one has run.")
    listed = []
    for i in sorted(chosen):
        mark = " (the cell being edited)" if i == current else ""
        listed.append(f"# %% cell {i + 1}{mark}\n{cells[i].rstrip()}" + (err if i == current else ""))
    if listed:
        parts.append("## Notebook cells\n\n" + "\n\n".join(listed))
    return Context("\n\n".join(parts), len(frames), len(schemas) - len(frames), len(chosen),
                   len(cells) - len(chosen), shared)


_FENCE = re.compile(r"```[ \t]*(\w*)[^\n]*\n(.*?)```", re.DOTALL)


def code_blocks(reply: str) -> list[str]:
    """The Python code blocks of a reply: fenced as python, py, or with no language at all."""
    return [m.group(2).rstrip() for m in _FENCE.finditer(reply)
            if m.group(1).lower() in ("", "python", "py", "python3")]
