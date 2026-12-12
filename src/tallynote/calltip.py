"""Parameter hints: which call the cursor is in, which argument it is at, and the line to show.

Editor side, pure functions over incomplete code. The signatures themselves come from
the kernel (`help.signatures`) once per callee; finding the current parameter happens
here, on every keystroke, without asking the kernel.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass

from rich.text import Text

from .context import expr_before, lex

_KEYWORD_ARG = re.compile(r"\s*([A-Za-z_]\w*)\s*=(?!=)")
_LAMBDA = re.compile(r"lambda\b")


def _is_ident(c: str) -> bool:
    return c.isalnum() or c == "_"


@dataclass
class CallSite:
    callee: str  # `orders.merge`
    index: int  # the argument the cursor is in, counted from 0
    keyword: str | None  # `on` in `orders.merge(customers, on=…`


def call_sites(text: str, cursor: int) -> list[CallSite]:
    """The calls the cursor is inside, innermost first. Grouping parentheses are skipped."""
    before = text[:cursor]
    out = []
    for b in reversed(lex(before).stack):
        if b.char != "(":
            continue
        callee = expr_before(text, b.pos)
        if not callee or keyword.iskeyword(callee):  # `(a + b`, `if (`
            continue
        index, kw = current_argument(before[b.pos + 1:])
        out.append(CallSite(callee, index, kw))
    return out


def current_argument(inside: str) -> tuple[int, str | None]:
    """The text from just after `(` to the cursor → (argument index, keyword if `name=` is typed)."""
    depth = 0
    index = 0
    start = 0
    quote: str | None = None
    in_lambda = False  # between `lambda` and its `:`, commas separate the lambda's parameters
    i = 0
    while i < len(inside):
        c = inside[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if inside.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
        elif c in "\"'":
            quote = c * 3 if inside.startswith(c * 3, i) else c
            i += len(quote)
            continue
        elif c == "#":  # a comment: brackets and commas in it count for nothing
            nl = inside.find("\n", i)
            i = len(inside) if nl < 0 else nl
            continue
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0 and _LAMBDA.match(inside, i) and (i == 0 or not _is_ident(inside[i - 1])):
            in_lambda = True
            i += len("lambda")
            continue
        elif c == ":" and depth == 0 and in_lambda:
            in_lambda = False
        elif c == "," and depth == 0 and not in_lambda:
            index += 1
            start = i + 1
        i += 1
    m = _KEYWORD_ARG.match(inside[start:])
    return index, (m.group(1) if m else None)


def current_param(params: list[dict], index: int, kw: str | None) -> int | None:
    """Which parameter an argument binds to: by keyword, else by position."""
    if kw is not None:
        for i, p in enumerate(params):
            if p["name"] == kw and p["kind"] not in ("var_positional", "var_keyword"):
                return i
        return next((i for i, p in enumerate(params) if p["kind"] == "var_keyword"), None)
    positional = [i for i, p in enumerate(params) if p["kind"] in ("positional_only", "positional")]
    if index < len(positional):
        return positional[index]
    return next((i for i, p in enumerate(params) if p["kind"] == "var_positional"), None)


def _param_text(p: dict) -> str:
    prefix = {"var_positional": "*", "var_keyword": "**"}.get(p["kind"], "")
    return prefix + p["name"] + (f"={p['default']}" if p["default"] is not None else "")


def format_call(sig: dict, index: int, kw: str | None, width: int) -> Text:
    """`merge(…, how='inner', on=None, left_on=None, …)  on: Column or index level names to join on`.

    The current parameter is highlighted; parameters far from it are cut to fit `width`.
    """
    params = sig["params"]
    cur = current_param(params, index, kw)
    parts = [_param_text(p) for p in params]
    doc = params[cur]["doc"] if cur is not None else ""
    name = sig["name"]
    budget = width - len(name) - 2
    if doc:  # the description gets what the signature leaves, but at least a little
        budget -= min(len(doc) + len(params[cur]["name"]) + 4, max(24, width // 3))
    lo = hi = cur if cur is not None else 0
    if parts:
        used = len(parts[lo])
        grew = True
        while grew:
            grew = False
            for side in (1, -1):
                j = hi + 1 if side > 0 else lo - 1
                if 0 <= j < len(parts) and used + len(parts[j]) + 2 + 5 <= budget:
                    used += len(parts[j]) + 2
                    lo, hi = (lo, j) if side > 0 else (j, hi)
                    grew = True
    t = Text(name + "(")
    if parts and lo > 0:
        t.append("…, ", style="dim")
    for i in range(lo, hi + 1 if parts else 0):
        if i > lo:
            t.append(", ")
        t.append(parts[i], style="bold underline" if i == cur else "")  # reverse is lost on a border
    if parts and hi < len(parts) - 1:
        t.append(", …", style="dim")
    t.append(")")
    if doc:
        room = width - len(t.plain) - len(params[cur]["name"]) - 4
        if room >= 12:
            text = doc if len(doc) <= room else doc[:room - 1] + "…"
            t.append(f"  {params[cur]['name']}: ", style="bold")
            t.append(text, style="dim")
    return t
