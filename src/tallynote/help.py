"""Kernel side: F1 help, the signature and docstring of what is under the cursor.

Expressions are evaluated with the completion's rules (`Resolver.evaluate`): only
side-effect-free pandas calls run. What cannot be evaluated that way is left to
Jedi, which reads the source without running anything.
"""

from __future__ import annotations

import ast
import inspect
import sys
from typing import Any

from .display import describe

DOC_LIMIT = 30_000


def help_for(exprs: list[str], resolver: Any, namespace: dict[str, Any], text: str, line: int,
             column: int) -> dict[str, Any] | None:
    """Help for the first of `exprs` that can be evaluated safely; else Jedi's at (line, column)."""
    for expr in exprs:
        try:
            value, target, about = _target(expr, resolver, namespace)
        except Exception:  # noqa: BLE001 — unsafe, undefined, half typed: try the next one
            continue
        doc = inspect.getdoc(target) or ""
        return {
            "expr": expr,
            "title": _title(target, about),
            "signature": signature(target) if inspect.isroutine(value) or inspect.isclass(value) else "",
            "doc": _cut(doc),
            "about": about,
        }
    return _jedi(text, namespace, line, column)


def _target(expr: str, resolver: Any, namespace: dict[str, Any]) -> tuple[Any, Any, dict[str, str]]:
    """The value of `expr`, what to document for it, and what it is.

    `x.attr` is documented as the class attribute where there is one: `df.loc` shows the
    docs of DataFrame.loc, not of the indexer class; `s.str` those of the accessor. Data
    (a frame, a column, a number) is documented by its type.
    """
    value = _evaluate(expr, resolver, namespace)
    about = describe(value)
    node = ast.parse(expr, mode="eval").body
    if isinstance(node, ast.Attribute) and not callable(value):
        owner = _evaluate(ast.unparse(node.value), resolver, namespace)
        attr = getattr(type(owner), node.attr, None)
        if attr is not None and (inspect.getdoc(attr) or "").strip():
            about = {**about, "doc": f"{describe(owner)['doc']}.{node.attr}"}
            return value, attr, about
    if callable(value) or inspect.ismodule(value):
        return value, value, about
    return value, type(value), about


def _evaluate(expr: str, resolver: Any, namespace: dict[str, Any]) -> Any:
    if expr in namespace:
        return namespace[expr]
    return resolver.evaluate(expr)


def _title(target: Any, about: dict[str, str]) -> str:
    """The name to look the target up by: pandas.DataFrame.merge, pandas.read_csv, len."""
    if about.get("name") in ("function", "builtin_function_or_method", "type"):
        name = getattr(target, "__name__", "")
        mod = getattr(target, "__module__", None) or ""
        top = mod.split(".")[0]
        if mod in ("builtins", "__main__") or not mod:
            return name
        if getattr(sys.modules.get(top), name, None) is target:
            return f"{top}.{name}"  # pandas.read_csv, not pandas.io.parsers.readers.read_csv
        return f"{mod}.{getattr(target, '__qualname__', name)}"
    return about.get("doc") or type(target).__name__


def signature(target: Any) -> str:
    """`merge(right, how='inner', on=None, …)`: parameters with defaults, without annotations."""
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return ""
    params = []
    for p in sig.parameters.values():
        if p.name == "self":
            continue
        s = p.name
        if p.kind is p.VAR_POSITIONAL:
            s = "*" + s
        elif p.kind is p.VAR_KEYWORD:
            s = "**" + s
        if p.default is not p.empty:
            d = repr(p.default)
            s += "=" + (d if len(d) <= 40 else d[:39] + "…")
        params.append(s)
    # mark where keyword-only parameters start, as Python writes it
    kinds = [p.kind for p in sig.parameters.values() if p.name != "self"]
    if inspect.Parameter.KEYWORD_ONLY in kinds and inspect.Parameter.VAR_POSITIONAL not in kinds:
        params.insert(kinds.index(inspect.Parameter.KEYWORD_ONLY), "*")
    name = getattr(target, "__name__", "") or type(target).__name__
    return f"{name}({', '.join(params)})"


def _cut(doc: str) -> str:
    return doc if len(doc) <= DOC_LIMIT else doc[:DOC_LIMIT] + "\n…"


def _jedi(text: str, namespace: dict[str, Any], line: int, column: int) -> dict[str, Any] | None:
    try:
        import jedi

        names = jedi.Interpreter(text, [namespace]).help(line + 1, column)
    except Exception:  # noqa: BLE001
        return None
    for n in names:
        raw = n.docstring(raw=True)
        sigs = [s.to_string() for s in n.get_signatures()] if n.type in ("function", "class") else []
        if raw or sigs:
            return {
                "expr": n.name,
                "title": n.full_name or n.name,
                "signature": sigs[0] if sigs else "",
                "doc": _cut(raw),
                "about": None,
                "jedi": True,
            }
    return None
