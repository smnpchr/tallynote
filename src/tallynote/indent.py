"""Indentation while typing: what a new line, a backspace or a `:` should do.

Pure functions over the cell's text, so they work on incomplete code and are
easy to test. The editor (`CodeArea` in `app.py`) applies their answers.
"""

from __future__ import annotations

import re

from .context import lex

WIDTH = 4

_DEDENT_AFTER = re.compile(r"(return|pass|break|continue|raise)\b")
_BRANCH = re.compile(r"(else|elif|except|finally)\b")
# which opener each branch can belong to
_OPENS = {
    "else": ("if", "elif", "for", "while", "try", "except"),
    "elif": ("if", "elif"),
    "except": ("try", "except"),
    "finally": ("try", "except", "else"),
}


def leading(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _strip_comment(line: str) -> str:
    """The line without a trailing comment (a `#` outside of strings)."""
    state = lex(line)
    if state.string is not None:
        return line
    quote = None
    i = 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "#":
            return line[:i]
        i += 1
    return line


def newline_indent(before: str) -> int:
    """How many spaces a line opened at the end of `before` (the text up to the cursor) gets."""
    state = lex(before)
    line_start = before.rfind("\n") + 1
    line = before[line_start:]
    if state.string is not None:
        return leading(line)  # inside a (triple-quoted) string: keep the indentation
    if state.stack:
        b = state.stack[-1]
        b_start = before.rfind("\n", 0, b.pos) + 1
        rest = _strip_comment(before[b.pos + 1:].split("\n", 1)[0])
        if not rest.strip():
            return leading(before[b_start:b.pos]) + WIDTH  # hanging: `f(` ⏎
        return b.pos - b_start + 1  # aligned with what follows the bracket
    # the statement may have started on an earlier line, inside brackets that close on this one
    head = lex(before[:line_start]).stack
    if head:
        first = before.rfind("\n", 0, head[0].pos) + 1
        statement = before[first:]
    else:
        statement = line
    base = leading(statement)
    code = _strip_comment(line).rstrip()
    if code.endswith(":"):
        return base + WIDTH
    if _DEDENT_AFTER.match(statement.lstrip()) and not code.endswith("\\"):
        return max(0, base - WIDTH)
    if not line.strip():
        return len(line)  # a blank line keeps the indentation the cursor is at
    return base  # code, or a comment: the statement's indentation


def backspace_width(line_before_cursor: str) -> int:
    """Characters a backspace deletes: back to the previous indent level inside leading spaces."""
    col = len(line_before_cursor)
    if col == 0 or line_before_cursor.strip(" "):
        return 1
    return (col - 1) % WIDTH + 1


def branch_indent(lines: list[str], row: int) -> int | None:
    """After `:` closes `else:`, `elif …:`, `except …:` or `finally:` on line `row`: its new indent.

    None if the line is not such a branch or is already where it belongs.
    """
    line = lines[row]
    m = _BRANCH.match(line.lstrip())
    if not m or not _strip_comment(line).rstrip().endswith(":"):
        return None
    cur = leading(line)
    openers = _OPENS[m.group(1)]
    for prev in reversed(lines[:row]):
        if not prev.strip() or leading(prev) > cur:
            continue  # blank, or deeper in the block's body
        word = re.match(r"[a-z]+", prev.lstrip())
        is_opener = bool(word) and word.group(0) in openers and _strip_comment(prev).rstrip().endswith(":")
        if leading(prev) == cur:
            if is_opener:
                return None  # already aligned with its opener
            continue  # the body of the block, still at the branch's level: its opener is further left
        return leading(prev) if is_opener else None
    return None


def toggle_comment(lines: list[str]) -> list[tuple[str, int]]:
    """Comment out `lines`, or uncomment them if every non-blank one is already a comment.

    Returns each new line with the column where it changed. Comments go in at the block's
    shallowest indent, so the block stays aligned; blank lines are left alone.
    """
    code = [line for line in lines if line.strip()]
    if not code:
        return [(line, 0) for line in lines]
    if all(line.lstrip().startswith("#") for line in code):
        out = []
        for line in lines:
            if not line.strip():
                out.append((line, 0))
                continue
            at = leading(line)
            width = 2 if line[at + 1:at + 2] == " " else 1
            out.append((line[:at] + line[at + width:], at))
        return out
    at = min(leading(line) for line in code)
    return [(line[:at] + "# " + line[at:] if line.strip() else line, at) for line in lines]


def indent_lines(text: str, first: int, last: int, dedent: bool) -> str:
    """Indent or dedent lines `first`..`last` (inclusive) of `text` by one level."""
    lines = text.split("\n")
    for i in range(first, last + 1):
        if dedent:
            lines[i] = lines[i][min(WIDTH, leading(lines[i])):]
        elif lines[i].strip():
            lines[i] = " " * WIDTH + lines[i]
    return "\n".join(lines)
