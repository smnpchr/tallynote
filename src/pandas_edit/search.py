"""Search and replace across all cells of a notebook."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Options:
    case: bool = False  # match case
    regex: bool = False
    word: bool = False  # whole word


@dataclass(frozen=True)
class Match:
    cell: int
    start: int  # offsets into the cell's text
    end: int


def compile_query(query: str, opts: Options) -> re.Pattern[str] | None:
    """None for an empty query; raises re.error for an invalid regex."""
    if not query:
        return None
    pattern = query if opts.regex else re.escape(query)
    if opts.word:
        pattern = rf"\b(?:{pattern})\b"
    flags = re.MULTILINE | (0 if opts.case else re.IGNORECASE)
    return re.compile(pattern, flags)


def find_all(texts: list[str], pattern: re.Pattern[str] | None) -> list[Match]:
    if pattern is None:
        return []
    out = []
    for i, text in enumerate(texts):
        for m in pattern.finditer(text):
            if m.end() > m.start():  # an empty match cannot be selected or replaced usefully
                out.append(Match(i, m.start(), m.end()))
    return out


def next_match(matches: list[Match], cell: int, offset: int, backwards: bool = False) -> int | None:
    """Index of the first match after (cell, offset), or the last one before it; wraps around."""
    if not matches:
        return None
    if backwards:
        for i in range(len(matches) - 1, -1, -1):
            m = matches[i]
            if (m.cell, m.start) < (cell, offset):
                return i
        return len(matches) - 1
    for i, m in enumerate(matches):
        if (m.cell, m.start) >= (cell, offset):
            return i
    return 0


def replacement(text: str, match: Match, pattern: re.Pattern[str], repl: str, opts: Options) -> str:
    """The text that replaces one match: with regex on, `\\1` and `\\g<name>` are expanded."""
    if not opts.regex:
        return repl
    m = pattern.match(text, match.start)
    return m.expand(repl) if m else repl


def replace_all(text: str, pattern: re.Pattern[str], repl: str, opts: Options) -> tuple[str, int]:
    if opts.regex:
        return pattern.subn(repl, text)
    return pattern.subn(lambda _m: repl, text)
