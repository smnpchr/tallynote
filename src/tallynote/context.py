"""Where is the cursor, in pandas terms?

Works on incomplete code — the code being typed is never valid Python at the
moment completion is wanted — so this is a small hand-written lexer plus a
backward scanner, not an AST walk. The result names *what* to complete
(columns, values, attributes) and *of which frame expression*; resolving that
expression to data is someone else's job (see `resolve.py`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Bracket:
    char: str
    pos: int


@dataclass
class OpenString:
    quote: str  # ' or "
    triple: bool
    start: int  # where the literal starts, including any prefix (f, r, b)
    content_start: int
    stack: list[Bracket]  # brackets open when the string began


@dataclass
class LexState:
    stack: list[Bracket]
    string: OpenString | None


def lex(text: str) -> LexState:
    """Scan `text` (code up to the cursor) for open brackets and an unterminated string."""
    stack: list[Bracket] = []
    string: OpenString | None = None
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if string is not None:
            if c == "\\":
                i += 2
                continue
            q = string.quote
            if string.triple and text.startswith(q * 3, i):
                string = None
                i += 3
                continue
            if not string.triple and c == q:
                string = None
            elif not string.triple and c == "\n":
                string = None  # unterminated single-line string; give up on it
            i += 1
            continue
        if c == "#":
            nl = text.find("\n", i)
            if nl < 0:
                break
            i = nl + 1
            continue
        if c in "\"'":
            p = i
            while p > 0 and text[p - 1] in "rRbBfFuU" and (p - 1 == 0 or not _is_ident(text[p - 2])):
                p -= 1
            triple = text.startswith(c * 3, i)
            width = 3 if triple else 1
            string = OpenString(c, triple, p, i + width, list(stack))
            i += width
            continue
        if c in "([{":
            stack.append(Bracket(c, i))
        elif c in ")]}":
            if stack:
                stack.pop()
        i += 1
    return LexState(stack, string)


def _is_ident(c: str) -> bool:
    return c.isalnum() or c == "_"


# --- backward scanning ---------------------------------------------------------------

_CLOSE = {")": "(", "]": "[", "}": "{"}


def _match_open(text: str, close_pos: int) -> int | None:
    """Index of the bracket that opens the one at `close_pos`."""
    depth = 0
    i = close_pos
    while i >= 0:
        c = text[i]
        if c in "\"'":
            j = text.rfind(c, 0, i)
            if j < 0:
                return None
            i = j - 1
            continue
        if c in ")]}":
            depth += 1
        elif c in "([{":
            depth -= 1
            if depth == 0:
                return i
        i -= 1
    return None


def expr_before(text: str, end: int) -> str | None:
    """The primary expression (name, attribute chain, calls, subscripts) ending at `end`."""
    i = end
    while i > 0 and text[i - 1] in " \t":
        i -= 1
    stop = i
    while i > 0:
        c = text[i - 1]
        if c in ")]":
            j = _match_open(text, i - 1)
            if j is None:
                return None
            i = j
            if i > 0 and (_is_ident(text[i - 1]) or text[i - 1] in ")]"):
                continue
            break
        if _is_ident(c):
            while i > 0 and _is_ident(text[i - 1]):
                i -= 1
            if i > 0 and text[i - 1] == ".":
                i -= 1
                continue
            break
        break
    expr = text[i:stop].strip()
    if not expr or expr[0].isdigit() or expr[0] == ".":
        return None
    return expr


_SUBSCRIPT_COL = re.compile(r"^(?P<frame>.+)\[\s*(?P<q>[\"'])(?P<col>(?:(?!(?P=q)).)*)(?P=q)\s*\]$")
_LOC_COL = re.compile(r"^(?P<frame>.+)\.loc\[[^\]]*,\s*(?P<q>[\"'])(?P<col>(?:(?!(?P=q)).)*)(?P=q)\s*\]$")
_ATTR_COL = re.compile(r"^(?P<frame>.+)\.(?P<col>[A-Za-z_][A-Za-z0-9_]*)$")


def split_column(expr: str) -> tuple[str, str] | None:
    """`df["a"]`, `df.loc[:, "a"]` or `df.a` → (frame expression, column)."""
    for rx in (_LOC_COL, _SUBSCRIPT_COL, _ATTR_COL):
        m = rx.match(expr)
        if m:
            return m.group("frame"), m.group("col")
    return None


# --- what the argument position means ---------------------------------------------

# method -> {positional index or keyword: role}
# roles: "col" receiver's columns; "key" receiver's columns, only as a dict key;
# "namedagg" receiver's columns as first element of a (col, func) tuple
COLUMN_ARGS: dict[str, dict[int | str, str]] = {
    "groupby": {0: "col", "by": "col"},
    "sort_values": {0: "col", "by": "col"},
    "drop_duplicates": {0: "col", "subset": "col"},
    "duplicated": {0: "col", "subset": "col"},
    "dropna": {"subset": "col"},
    "set_index": {0: "col", "keys": "col"},
    "value_counts": {0: "col", "subset": "col"},
    "pivot_table": {"values": "col", "index": "col", "columns": "col"},
    "pivot": {"index": "col", "columns": "col", "values": "col"},
    "melt": {"id_vars": "col", "value_vars": "col"},
    "drop": {0: "col", "columns": "col", "labels": "col"},
    "filter": {"items": "col"},
    "nlargest": {1: "col", "columns": "col"},
    "nsmallest": {1: "col", "columns": "col"},
    "explode": {0: "col", "column": "col"},
    "get": {0: "col", "key": "col"},
    "pop": {0: "col", "item": "col"},
    "reindex": {"columns": "col"},
    "join": {"on": "col"},
    "rename": {"columns": "key", 0: "key"},
    "fillna": {0: "key", "value": "key"},
    "astype": {0: "key", "dtype": "key"},
    "agg": {0: "key", "func": "key", "*": "namedagg"},
    "aggregate": {0: "key", "func": "key", "*": "namedagg"},
}
MERGE_ARGS = {"on": "both", "left_on": "left", "right_on": "right"}
READ_ARGS = {"usecols", "index_col", "parse_dates"}
VALUE_METHODS = {"isin", "eq", "ne"}


@dataclass
class Context:
    kind: str  # "column" | "value" | "attr" | "general"
    frag: str  # what has been typed of the thing being completed
    start: int  # offset where `frag` starts; a completion replaces start..cursor
    frames: list[str] = field(default_factory=list)  # frame expressions; >1 → intersection
    column: str | None = None  # for kind == "value"
    quote: str | None = None  # quote char when completing inside a string literal
    query: bool = False  # inside DataFrame.query(): columns need backticks if not identifiers
    file_read: tuple[str, str, dict] | None = None  # (reader, path, literal kwargs) for usecols=
    note: str = ""


def analyse(text: str, cursor: int) -> Context:
    """Classify the completion context at `cursor` in the cell source `text`."""
    head = text[:cursor]
    st = lex(head)
    if st.string is not None:
        ctx = _in_string(head, st.string)
        if ctx is not None:
            return ctx
        return Context("general", head[st.string.content_start:], st.string.content_start, quote=st.string.quote)
    return _in_code(head)


def _in_code(head: str) -> Context:
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", head)
    frag = m.group(0) if m else ""
    start = len(head) - len(frag)
    before = head[:start]
    if before.endswith("."):
        recv = expr_before(before, len(before) - 1)
        if recv:
            return Context("attr", frag, start, frames=[recv])
    if not frag:
        cmp = re.search(r"(==|!=)\s*$", before)
        if cmp:
            left = expr_before(before, cmp.start())
            sc = split_column(left) if left else None
            if sc:
                return Context("value", "", start, frames=[sc[0]], column=sc[1])
    return Context("general", frag, start)


def _in_string(head: str, s: OpenString) -> Context | None:
    frag = head[s.content_start:]
    if s.triple:
        return None
    start = s.content_start
    before = head[: s.start]
    stripped = before.rstrip()

    # value: df["col"] == "…   /   df.col != "…
    cmp = re.search(r"(==|!=)\s*$", before)
    if cmp:
        left = expr_before(before, cmp.start())
        sc = split_column(left) if left else None
        if sc:
            return Context("value", frag, start, frames=[sc[0]], column=sc[1], quote=s.quote)

    governing, inner = _governing(head, s.stack)
    if governing is None:
        return None
    b = governing
    owner = expr_before(head, b.pos)
    arg_text = head[b.pos + 1 : s.start]
    kw, pos = _arg_slot(arg_text)

    if b.char == "[":
        if owner is None:
            return None
        if owner.endswith(".loc") or owner.endswith(".iloc"):
            if pos >= 1:  # df.loc[rows, "…
                return Context("column", frag, start, frames=[owner.rsplit(".", 1)[0]], quote=s.quote)
            return None
        return Context("column", frag, start, frames=[owner], quote=s.quote)

    # a call
    if owner is None:
        return None
    recv, _, method = owner.rpartition(".")
    if not recv:
        method = owner

    if method in VALUE_METHODS and recv:
        sc = split_column(recv)
        if sc:
            return Context("value", frag, start, frames=[sc[0]], column=sc[1], quote=s.quote)
        return None

    if method in ("query", "eval") and recv and pos == 0 and kw in (None, "expr") and not inner:
        return _in_query(recv, frag, start, s.quote, values=(method == "query"))

    if method == "merge":
        role = MERGE_ARGS.get(kw or "")
        if role is None:
            return None
        args = _top_level_args(head[b.pos + 1 : s.start])
        if recv and recv not in ("pd", "pandas"):
            left, right = recv, (args[0] if args else None)
        else:
            left, right = (args[0] if args else None), (args[1] if len(args) > 1 else None)
        right = _kwarg_value(head[b.pos + 1 : s.start], "right") or right
        frames = {"both": [left, right], "left": [left], "right": [right]}[role]
        if any(f is None for f in frames):
            return None
        return Context("column", frag, start, frames=frames, quote=s.quote)

    if method.startswith("read_") and kw in READ_ARGS:
        call_text = head[b.pos + 1 :]
        pm = re.match(r"\s*(?:filepath_or_buffer\s*=\s*|io\s*=\s*|path\s*=\s*)?([rR]?)([\"'])(.*?)\2", call_text)
        if pm:
            return Context("column", frag, start, quote=s.quote, file_read=(method, pm.group(3), _literal_kwargs(arg_text)))
        return None

    spec = COLUMN_ARGS.get(method)
    if spec is None or not recv:
        return None
    role = spec.get(kw) if kw is not None else spec.get(pos)
    if kw is not None and role is None and "*" in spec:
        role = spec["*"]
    if role is None:
        return None
    if role == "key" and not _is_dict_key(head, inner, s.start):
        return None
    if role == "namedagg":
        if not (inner and inner[-1].char == "(" and _arg_slot(head[inner[-1].pos + 1 : s.start])[1] == 0):
            return None
    return Context("column", frag, start, frames=[recv], quote=s.quote)


def _governing(head: str, stack: list[Bracket]) -> tuple[Bracket | None, list[Bracket]]:
    """The innermost call or subscript around the string, skipping list/tuple/dict literals.

    Returns it together with the literal brackets between it and the string.
    """
    inner: list[Bracket] = []
    for b in reversed(stack):
        prev = head[: b.pos].rstrip()
        attached = head[b.pos - 1 : b.pos] if b.pos else ""
        is_trailer = bool(attached) and (_is_ident(attached) or attached in ")]\"'")
        if b.char in "([" and is_trailer and not re.search(r"\b(in|and|or|not|return|if|else)$", prev):
            return b, list(reversed(inner))
        inner.append(b)
    return None, []


def _split_top(text: str) -> list[str]:
    parts, depth, cur, i = [], 0, [], 0
    quote = None
    while i < len(text):
        c = text[i]
        if quote:
            cur.append(c)
            if c == "\\" and i + 1 < len(text):
                cur.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            cur.append(c)
        elif c in "([{":
            depth += 1
            cur.append(c)
        elif c in ")]}":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _arg_slot(arg_text: str) -> tuple[str | None, int]:
    """For the text between a call's '(' and the cursor: (keyword, positional index)."""
    parts = _split_top(arg_text)
    last = parts[-1]
    m = re.match(r"\s*([A-Za-z_]\w*)\s*=(?!=)", last)
    kw = m.group(1) if m else None
    positional = sum(1 for p in parts[:-1] if not re.match(r"\s*[A-Za-z_]\w*\s*=(?!=)", p))
    return kw, positional


def _top_level_args(arg_text: str) -> list[str]:
    """Complete positional arguments before the cursor, as source text."""
    parts = _split_top(arg_text)[:-1]
    return [p.strip() for p in parts if p.strip() and not re.match(r"\s*[A-Za-z_]\w*\s*=(?!=)", p)]


def _kwarg_value(arg_text: str, name: str) -> str | None:
    for p in _split_top(arg_text)[:-1]:
        m = re.match(rf"\s*{name}\s*=\s*(.+?)\s*$", p, re.S)
        if m:
            return m.group(1)
    return None


def _literal_kwargs(arg_text: str) -> dict:
    import ast

    out = {}
    for p in _split_top(arg_text)[:-1]:
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$", p, re.S)
        if m:
            try:
                out[m.group(1)] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
    return out


def _is_dict_key(head: str, inner: list[Bracket], string_start: int) -> bool:
    if not inner or inner[-1].char != "{":
        return False
    seg = _split_top(head[inner[-1].pos + 1 : string_start])[-1]
    return ":" not in seg


# --- inside df.query("…") ------------------------------------------------------------


def _in_query(recv: str, text: str, offset: int, outer_quote: str, values: bool) -> Context:
    st = lex(text)
    if st.string is not None and values:
        before = text[: st.string.start]
        m = re.search(r"(`[^`]+`|[A-Za-z_]\w*)\s*(==|!=)\s*$", before) or re.search(
            r"(`[^`]+`|[A-Za-z_]\w*)\s+(?:not\s+)?in\s*[\[(]\s*(?:[^\])]*,\s*)?$", before
        )
        if m:
            col = m.group(1).strip("`")
            frag = text[st.string.content_start :]
            return Context("value", frag, offset + st.string.content_start, frames=[recv], column=col,
                           quote=st.string.quote, query=True)
        return Context("general", "", offset + len(text))
    if st.string is not None:
        return Context("general", "", offset + len(text))
    bt = re.search(r"`([^`]*)$", text)
    if bt:
        return Context("column", bt.group(1), offset + bt.start(), frames=[recv], quote=outer_quote, query=True)
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", text)
    frag = m.group(0) if m else ""
    if frag and text[: len(text) - len(frag)].endswith("@"):
        return Context("general", frag, offset + len(text) - len(frag))
    return Context("column", frag, offset + len(text) - len(frag), frames=[recv], quote=outer_quote, query=True)
