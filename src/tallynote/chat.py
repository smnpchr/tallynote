"""What a chat model is told about the notebook, and the code taken back from its replies.

Pure functions, so they are easy to test; `chatpanel.py` puts them on the screen.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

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
# Parts that once went whole, held to the budget: the first frame takes at most half of it,
# the error a quarter; the cell being edited what is left. Each keeps at least this much.
MIN_CELL_CHARS = 1000
MIN_ERROR_CHARS = 500
REQUEST_SLACK = 2000  # bytes kept free for what goes along with the messages: model, options


@dataclass
class Context:
    text: str
    frames: int  # how many frames were described
    frames_left_out: int
    cells: int  # how many cells were included
    cells_left_out: int
    output: str = ""  # "", "shared", "cut" (shortened to the budget) or "none" (shared, but there is none)
    shortened: list[str] = field(default_factory=list)  # parts cut to the budget, e.g. "the cell"

    @property
    def tokens(self) -> int:
        return len(self.text) // CHARS_PER_TOKEN

    def summary(self) -> str:
        parts = [f"{self.frames} frame{'s' * (self.frames != 1)}", f"{self.cells} cell{'s' * (self.cells != 1)}"]
        left = []
        if self.frames_left_out:
            left.append(f"{self.frames_left_out} frame{'s' * (self.frames_left_out != 1)}")
        if self.cells_left_out:
            left.append(f"{self.cells_left_out} cell{'s' * (self.cells_left_out != 1)}")
        left.extend(self.shortened)
        if self.output == "shared":
            parts.append("its output")
        elif self.output == "cut":
            parts.append("its output, shortened")
        s = " · ".join(parts) + f" · ≈{self.tokens:,} tokens"
        return s + (f" ({', '.join(left)} left out: budget)" if left else "")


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


def _shorten_frame(census: dict, room: int) -> tuple[str, int]:
    """A frame too big for the budget: its header and as many columns as fit; how many did not."""
    lines = describe_frame(census).split("\n")
    kept, used = [lines[0]], len(lines[0])
    for line in lines[1:]:
        if used + len(line) + 1 > room - 60:
            break
        kept.append(line)
        used += len(line) + 1
    more = len(lines) - len(kept)
    if more:
        kept.append(f"  … {more:,} more columns, left out")
    return "\n".join(kept), more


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
    shortened = []
    frames = []
    for s in schemas:
        block = describe_frame(s)
        if len(block) > budget:
            if frames:
                break
            block, more = _shorten_frame(s, budget // 2)  # the first frame, as much as fits
            if more:
                shortened.append(f"{more:,} columns of {s['name']}")
        frames.append(block)
        budget -= len(block) + 2
    order = list(range(len(cells)))
    if current is not None and 0 <= current < len(cells):
        order.sort(key=lambda i: abs(i - current))
    chosen: set[int] = set()
    err = ""
    if error and current is not None:
        error = error.strip()
        room = max(budget // 4, MIN_ERROR_CHARS)
        if len(error) > room:  # the end of a traceback says the most
            error = "… (start of the error left out)\n" + error[-room:]
            shortened.append("most of the error")
        err = f"\nIts last run failed:\n{error}"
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
    text: dict[int, str] = {}
    for i in order:
        size = len(cells[i]) + 30
        if size > budget and chosen:
            continue
        text[i] = cells[i].rstrip()
        room = max(budget - 30, MIN_CELL_CHARS)
        if not chosen and len(text[i]) > room:  # the first, nearest the cursor: its start
            left = len(text[i]) - room
            text[i] = text[i][:room] + f"\n# … ({left:,} more characters of this cell left out)"
            shortened.append(f"{left:,} characters of cell {i + 1}")
            size = len(text[i]) + 30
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
        listed.append(f"# %% cell {i + 1}{mark}\n{text[i]}" + (err if i == current else ""))
    if listed:
        parts.append("## Notebook cells\n\n" + "\n\n".join(listed))
    return Context("\n\n".join(parts), len(frames), len(schemas) - len(frames), len(chosen),
                   len(cells) - len(chosen), shared, shortened)


def request_bytes(messages: list[dict]) -> int:
    """The messages' size in a request body: JSON with everything beyond ASCII escaped, as the
    standard library client sends them; no less than the SDKs send."""
    return len(json.dumps(messages).encode())


@dataclass
class Fitted:
    messages: list[dict]
    turns_left_out: int  # earlier questions, each with its reply, not sent
    system_shortened: bool


def fit_request(system: str, history: list[dict], limit: int) -> Fitted:
    """The messages for a question, at most `limit` bytes with room for the rest of the request.

    The oldest questions and replies go first, then the end of the system message. Raises
    ValueError when the question alone is over the limit."""
    limit -= REQUEST_SLACK
    earlier, question = history[:-1], history[-1:]
    turns = 0

    def messages() -> list[dict]:
        return [{"role": "system", "content": system}, *earlier, *question]

    while request_bytes(messages()) > limit and earlier:
        earlier = earlier[2:]  # a question and its reply
        turns += 1
    full, keep = system, len(system)
    while (size := request_bytes(messages())) > limit:
        if not system:
            raise ValueError(f"the question alone is {size - REQUEST_SLACK:,} bytes")
        own = len(json.dumps(system).encode())  # what the system message takes, escaped
        room = own - (size - limit) - 100
        # Characters take 1 to 6 bytes each: cut in proportion, then measure again.
        keep = min(int(keep * room / own), keep - 1) if room > 0 else 0
        system = full[:keep] + "\n… (the rest left out: request limit)" if keep > 0 else ""
    return Fitted(messages(), turns, system != full)


_FENCE = re.compile(r"```[ \t]*(\w*)[^\n]*\n(.*?)```", re.DOTALL)


def code_blocks(reply: str) -> list[str]:
    """The Python code blocks of a reply: fenced as python, py, or with no language at all."""
    return [m.group(2).rstrip() for m in _FENCE.finditer(reply)
            if m.group(1).lower() in ("", "python", "py", "python3")]
