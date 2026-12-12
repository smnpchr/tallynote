"""Brackets and quotes that close themselves while typing.

Pure functions over the text around the cursor, like `indent.py`; the editor
(`CodeArea` in `app.py`) applies their answers.
"""

from __future__ import annotations

from dataclasses import dataclass

from .context import lex
from .indent import _strip_comment

PAIRS = {"(": ")", "[": "]", "{": "}", '"': '"', "'": "'"}
CLOSERS = set(")]}")
QUOTES = set("\"'")
# string prefixes that may stand right before an opening quote
_PREFIXES = {"r", "u", "f", "b", "br", "rb", "fr", "rf"}


@dataclass
class Typed:
    """What typing a character does: insert `text` and put the cursor `caret` characters into it."""

    text: str
    caret: int


def _free_after(after: str) -> bool:
    """Only pair where nothing sticks to the cursor's right: `(|x` stays as typed."""
    return not after or after[0].isspace() or after[0] in ")]},:;"


def _in_comment(before: str) -> bool:
    line = before[before.rfind("\n") + 1:]
    return _strip_comment(line) != line


def typed(char: str, before: str, after: str) -> Typed | None:
    """What typing `char` should do, or None to just insert it.

    `before` is the cell's text up to the cursor, `after` the rest of the cursor's line.
    A `Typed` with empty text means: step over the character that is already there.
    """
    if char not in PAIRS and char not in CLOSERS:
        return None
    state = lex(before)
    if state.string is None and _in_comment(before):
        return None
    if char in QUOTES:
        return _quote(char, before, after, state)
    if state.string is not None:
        return None  # brackets inside a string are just text
    if char in CLOSERS:
        return Typed("", 0) if after.startswith(char) else None
    return Typed(char + PAIRS[char], 1) if _free_after(after) else None


def _quote(q: str, before: str, after: str, state) -> Typed | None:
    s = state.string
    if s is not None:
        # inside a string: step over its closing quote, or just type the other kind of quote
        return Typed("", 0) if s.quote == q and after.startswith(q) else None
    if not _free_after(after):
        return None
    if before.endswith(q * 2) and not before.endswith(q * 3):
        return Typed(q + q * 3, 1)  # the third quote of `"""`: close the triple-quoted string
    word = len(before) - len(before.rstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"))
    prefix = before[len(before) - word:]
    if prefix and prefix.lower() not in _PREFIXES:
        return None  # `it's`: a quote straight after a name is not a string's start
    return Typed(q * 2, 1)


def wrap(char: str, selected: str) -> str | None:
    """Typing an opening bracket or a quote over a selection puts the pair around it."""
    if char in PAIRS and "\n" not in selected:
        return char + selected + PAIRS[char]
    return None


def empty_pair(before: str, after: str) -> bool:
    """Backspace between `(` and `)` (or `""`, …) deletes both."""
    if not before or before[-1] not in PAIRS or not after.startswith(PAIRS[before[-1]]):
        return False
    # a quote must open a string: in `"a"|"b"` it closes one, and the quotes are not a pair
    return before[-1] not in QUOTES or lex(before[:-1]).string is None


def between_brackets(before: str, after: str) -> bool:
    """Enter between `(` and `)` puts the closer on a line of its own."""
    return bool(before) and before[-1] in "([{" and after.startswith(PAIRS[before[-1]])
