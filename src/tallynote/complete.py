"""Completion: the census answers for data, Jedi for everything else."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .census import FrameCensus, _short
from .context import Context, analyse
from .protocol import Completion
from .resolve import Resolver

GROUP_ORDER = {"populated": 0, "sparse": 1, "empty": 2, "value": 0, "code": 3}


@dataclass
class Result:
    items: list[Completion]
    title: str  # e.g. "columns of sales · live" — the list's header line
    context: Context


def complete(text: str, cursor: int, resolver: Resolver, *, line: int, column: int) -> Result:
    ctx = analyse(text, cursor)
    if ctx.kind == "column":
        return _columns(ctx, resolver, text, cursor)
    if ctx.kind == "value":
        return _values(ctx, resolver, text, cursor)
    items: list[Completion] = []
    title = ""
    if ctx.kind == "attr":
        census = resolver.census(ctx.frames[0])
        if census is not None:
            title = f"{ctx.frames[0]} · {census.source}"
            for col in _ranked(census):
                name = str(col.name)
                if isinstance(col.name, str) and name.isidentifier() and _match(name, ctx.frag):
                    items.append(Completion(name, name, col.describe(), col.group, ctx.start))
    if ctx.quote is None:
        items += _jedi(text, resolver, line, column, ctx, skip={c.insert for c in items})
    return Result(_filtered(items, ctx.frag), title, ctx)


# -- columns --------------------------------------------------------------------------


def _columns(ctx: Context, resolver: Resolver, text: str, cursor: int) -> Result:
    if ctx.file_read:
        reader, path, kw = ctx.file_read
        censuses = [c] if (c := resolver.file_census(reader, path, kw)) else []
        label = path
    else:
        censuses = [resolver.census(f) for f in ctx.frames]
        label = " ∩ ".join(ctx.frames)
        if len(ctx.frames) == 1 and censuses[0] is None and resolver.unknown(ctx.frames[0]):
            return _pooled_columns(ctx, resolver, text, cursor)
    if not censuses or any(c is None for c in censuses):
        return Result([], f"{label}: no data known — run the cell that defines it", ctx)
    first = censuses[0]
    common = set(first.columns)
    for c in censuses[1:]:
        common &= set(c.columns)
    close = _closing(text, cursor, ctx.quote) if not ctx.query else ""
    items = []
    for col in _ranked(first):
        if col.name not in common:
            continue
        name = str(col.name)
        insert = _column_insert(name, ctx, text, close)
        meta = col.describe() if len(censuses) == 1 else " / ".join(c.columns[col.name].dtype for c in censuses)
        items.append(Completion(insert, name, meta, col.group, ctx.start))
    title = f"columns of {label} · {first.source}"
    frag = ctx.frag.lstrip("`")
    return Result(_filtered(items, frag), title, ctx)


# -- values ---------------------------------------------------------------------------


def _column_insert(name: str, ctx: Context, text: str, close: str) -> str:
    if ctx.query:
        if not name.isidentifier() or text[ctx.start: ctx.start + 1] == "`":
            return f"`{name}`"
        return name
    return _escape(name, ctx.quote) + close


def _pooled_columns(ctx: Context, resolver: Resolver, text: str, cursor: int) -> Result:
    """The columns of every frame, for a name nothing binds (a function's parameter)."""
    expr = ctx.frames[0]
    frames = resolver.frames()
    if not frames:
        return Result([], f"{expr} is not a known variable, and no frame is known yet", ctx)
    pooled: dict[str, tuple[Any, list[str]]] = {}
    for name, census in frames:
        for col in _ranked(census):
            pooled.setdefault(str(col.name), (col, []))[1].append(name)
    close = _closing(text, cursor, ctx.quote) if not ctx.query else ""
    items = [Completion(_column_insert(label, ctx, text, close), label, f"{col.dtype} · {', '.join(names)}",
                        col.group, ctx.start)
             for label, (col, names) in pooled.items()]
    items.sort(key=lambda c: GROUP_ORDER[c.group])
    title = f"columns of any frame · {expr} is not a known variable"
    return Result(_filtered(items, ctx.frag.lstrip("`")), title, ctx)


def _pooled_values(ctx: Context, resolver: Resolver, text: str, cursor: int) -> Result:
    """Values of a column of a name nothing binds: from every frame that has such a column."""
    where = f"{ctx.frames[0]}[{ctx.column!r}]"
    counts: dict[Any, int] = {}
    owners = []
    for name, census in resolver.frames():
        key = _find_column(census, ctx.column)
        if key is None:
            continue
        owners.append(name)
        for v, n in census.values(key):
            try:
                counts[v] = counts.get(v, 0) + n
            except TypeError:  # unhashable: a dict or a list in the column
                continue
    if not owners:
        return Result([], f"{ctx.column!r} is not a column of any known frame", ctx)
    close = _closing(text, cursor, ctx.quote) if ctx.quote else ""
    items = []
    for v, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if ctx.quote is not None:
            if not isinstance(v, str):
                continue
            insert = _escape(v, ctx.quote) + close
        else:
            insert = _literal(v)
            if insert is None:
                continue
        items.append(Completion(insert, _short_label(v), f"{n:,} ×", "value", ctx.start))
    title = f"values of {where} · from {', '.join(owners)} · {ctx.frames[0]} is not a known variable"
    return Result(_filtered(items, ctx.frag, keep_order=True), title, ctx)


def _values(ctx: Context, resolver: Resolver, text: str, cursor: int) -> Result:
    census = resolver.census(ctx.frames[0])
    where = f"{ctx.frames[0]}[{ctx.column!r}]"
    if census is None and resolver.unknown(ctx.frames[0]):
        return _pooled_values(ctx, resolver, text, cursor)
    if census is None:
        return Result([], f"{where}: no data known — run the cell that defines it", ctx)
    col_key = _find_column(census, ctx.column)
    if col_key is None:
        return Result([], f"{ctx.column!r} is not a column of {ctx.frames[0]}", ctx)
    col = census.columns[col_key]
    values = census.values(col_key)
    close = _closing(text, cursor, ctx.quote) if ctx.quote else ""
    items = []
    skipped = 0
    for v, n in values:
        if ctx.quote is not None:
            if not isinstance(v, str):
                skipped += 1
                continue
            insert = _escape(v, ctx.quote) + close
        else:
            insert = _literal(v)
            if insert is None:
                continue
        items.append(Completion(insert, _short_label(v), f"{n:,} ×", "value", ctx.start))
    title = f"values of {where} · {col.describe()} · {census.source}"
    if skipped and not items:
        title += f" — {col.dtype} column: drop the quotes"
    return Result(_filtered(items, ctx.frag, keep_order=True), title, ctx)


def _find_column(census: FrameCensus, name: str | None) -> Any:
    if name in census.columns:
        return name
    for k in census.columns:
        if str(k) == name:
            return k
    return None


def _literal(v: Any) -> str | None:
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, (int, str)):
        return repr(v)
    if isinstance(v, float):
        return None if math.isnan(v) else repr(v)
    if hasattr(v, "item"):  # numpy scalar
        return _literal(v.item())
    if isinstance(v, pd.Timestamp):
        return repr(v.isoformat())
    return None


def _short_label(v: Any) -> str:
    s = v if isinstance(v, str) else _short(v)
    return s if len(s) <= 48 else s[:47] + "…"


# -- jedi -----------------------------------------------------------------------------


def _jedi(text: str, resolver: Resolver, line: int, column: int, ctx: Context, skip: set[str]) -> list[Completion]:
    try:
        from .jedicache import load

        jedi = load()

        script = jedi.Interpreter(text, [resolver.namespace])
        out = []
        for c in script.complete(line + 1, column)[:400]:
            if c.name in skip or (c.name.startswith("_") and not ctx.frag.startswith("_")):
                continue
            out.append(Completion(c.name, c.name, c.type, "code", ctx.start))
        return out
    except Exception:
        return []


# -- helpers --------------------------------------------------------------------------


def _ranked(census: FrameCensus):
    return sorted(census.columns.values(), key=lambda c: GROUP_ORDER[c.group])


def _match(name: str, frag: str) -> bool:
    return not frag or frag.lower() in name.lower()


def _filtered(items: list[Completion], frag: str, keep_order: bool = False) -> list[Completion]:
    if not frag:
        return items
    f = frag.lower()
    prefix = [c for c in items if c.label.lower().startswith(f)]
    inner = [c for c in items if f in c.label.lower() and not c.label.lower().startswith(f)]
    if not keep_order:
        prefix.sort(key=lambda c: GROUP_ORDER[c.group])
    return prefix + inner


def _escape(s: str, quote: str | None) -> str:
    if quote is None:
        return s
    return s.replace("\\", "\\\\").replace(quote, "\\" + quote)


def _closing(text: str, cursor: int, quote: str | None) -> str:
    """Close the string unless the editor already did."""
    if quote is None:
        return ""
    return "" if text[cursor: cursor + 1] == quote else quote
