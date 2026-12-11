"""`why`: where did a filter chain go empty?

The expression is cut into its steps — each method call, each subscript, and
each `&`-conjunct of a boolean mask or `and`-clause of a query string — and the
rows surviving each prefix are counted. At the step that empties the result the
filtered column's observed values in the step before are shown, with a close
match to the literal compared against, if there is one.
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .resolve import Resolver


@dataclass
class Step:
    source: str  # the step's own text, e.g. '.query("age > 90")'
    expr: str  # the full prefix up to and including this step
    rows: int | None = None
    error: str | None = None


@dataclass
class Why:
    expr: str
    steps: list[Step]
    empty_at: int | None  # index of the step that emptied the result
    hints: list[str] = field(default_factory=list)


def why(expr: str, resolver: Resolver) -> Why:
    tree = ast.parse(expr.strip(), mode="eval").body
    steps = _decompose(tree)
    prev: Any = None
    empty_at = None
    hints: list[str] = []
    for i, st in enumerate(steps):
        try:
            value = resolver.evaluate(st.expr, limit=None)
            st.rows = len(value) if hasattr(value, "__len__") and not isinstance(value, str) else None
        except Exception as e:  # noqa: BLE001 — shown to the user
            st.error = f"{type(e).__name__}: {e}"
            break
        if st.rows == 0 and empty_at is None:
            empty_at = i
            hints = _hints(st, prev)
            break
        prev = value
    return Why(expr.strip(), steps, empty_at, hints)


def _decompose(node: ast.expr) -> list[Step]:
    chain: list[ast.expr] = []  # calls and subscripts, outermost first
    cur = node
    while True:
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            chain.append(cur)
            cur = cur.func.value
        elif isinstance(cur, ast.Subscript):
            chain.append(cur)
            cur = cur.value
        elif isinstance(cur, ast.Attribute):
            cur = cur.value  # `.loc`, `.str`: folded into the step that uses them
        else:
            break
    base = ast.unparse(cur)
    steps = [Step(base, base)]
    last = base
    for n in reversed(chain):
        full = ast.unparse(n)
        inner = n.func.value if isinstance(n, ast.Call) else n.value
        prefix = ast.unparse(inner)
        for sub_src, sub_full in _split_filter(n, prefix):
            steps.append(Step(sub_src, sub_full))
        steps.append(Step(full[len(last) :] if full.startswith(last) else full, full))
        last = full
    return steps


def _split_filter(n: ast.expr, prefix: str) -> list[tuple[str, str]]:
    """Cumulative prefixes of an `&` mask or an `and` query, all but the full one."""
    if isinstance(n, ast.Subscript):
        terms = _and_terms(n.slice)
        if len(terms) > 1:
            out, acc = [], []
            for t in terms[:-1]:
                acc.append(t)
                mask = " & ".join(f"({a})" for a in acc)
                out.append((f"[… & {t}]" if len(acc) > 1 else f"[{t}]", f"{prefix}[{mask}]"))
            return out
    if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "query"
            and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
        clauses = re.split(r"\s+and\s+|\s*&\s*", n.args[0].value)
        if len(clauses) > 1:
            out, acc = [], []
            for c in clauses[:-1]:
                acc.append(c)
                q = " and ".join(acc)
                out.append((f".query({c!r})" if len(acc) == 1 else f"  … and {c}", f"{prefix}.query({q!r})"))
            return out
    return []


def _and_terms(node: ast.expr) -> list[str]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _and_terms(node.left) + _and_terms(node.right)
    return [ast.unparse(node)]


_CMP = re.compile(r"""(?:\[\s*['"](?P<c1>[^'"]+)['"]\s*\]|\.(?P<c2>[A-Za-z_]\w*)|`(?P<c4>[^`]+)`|(?:^|(?<=[\s(]))(?P<c3>[A-Za-z_]\w*))\s*(?:==|\.eq\()\s*(?P<v>'[^']*'|"[^"]*"|[-\w.]+)""")


def _hints(step: Step, prev: Any) -> list[str]:
    """For the comparisons in the emptying step, show what the column holds instead.

    Comparisons whose literal does occur are reported only if none is missing:
    then the step is empty because its conditions do not co-occur.
    """
    if not isinstance(prev, pd.DataFrame):
        return []
    found: list[tuple[str, Any, bool]] = []  # (column, wanted, present)
    for m in _CMP.finditer(step.source):
        col = m.group("c1") or m.group("c2") or m.group("c4") or m.group("c3")
        if col is None or col not in prev.columns:
            continue
        try:
            want = ast.literal_eval(m.group("v"))
        except (ValueError, SyntaxError):
            want = m.group("v")
        present = bool((prev[col] == want).any())
        found.append((col, want, present))
    missing = [f for f in found if not f[2]]
    hints = []
    for col, want, present in missing or found:
        vc = prev[col].value_counts(dropna=False)
        shown = ", ".join(f"{v!r} {n:,}" for v, n in vc.head(6).items())
        more = f" (+{len(vc) - 6} more)" if len(vc) > 6 else ""
        hints.append(f"{col} before this step: {shown}{more}")
        if present:
            continue
        observed = [v for v in vc.index if isinstance(v, str)]
        if isinstance(want, str) and observed:
            close = [v for v in observed if v.lower() == want.lower() or v.strip() == want]
            close = close or difflib.get_close_matches(want, observed, n=2, cutoff=0.6)
            if close:
                hints.append(f"no {want!r} here; did you mean {' or '.join(repr(c) for c in close)}?")
        elif not isinstance(want, str) and str(want) in observed:
            hints.append(f"{col} holds strings: compare with {str(want)!r}, not {want!r}")
    if not missing and len(found) > 1:
        hints.append("each value occurs, but not together in one row")
    return hints
