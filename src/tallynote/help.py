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

from .display import TRUSTED_MODULES, describe, hooked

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
            "signature": signature(target) if _named_callable(value) else "",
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
    if hooked(value):
        return value, type(value), about  # its docs are its class's: asking it would run its code
    node = ast.parse(expr, mode="eval").body
    if isinstance(node, ast.Attribute) and not callable(value):
        owner = _evaluate(ast.unparse(node.value), resolver, namespace)
        attr = _class_attribute(type(owner), node.attr)
        if attr is not None and (inspect.getdoc(attr) or "").strip():
            about = {**about, "doc": f"{describe(owner)['doc']}.{node.attr}"}
            return value, attr, about
    if callable(value) or inspect.ismodule(value):
        return value, value, about
    return value, type(value), about


def _named_callable(value: Any) -> bool:
    """A function, method or class: what has a signature worth showing.

    `hooked()` first: `inspect.isroutine` and `isclass` use isinstance(), which reads `__class__`.
    """
    return not hooked(value) and (inspect.isroutine(value) or inspect.isclass(value))


def _class_attribute(cls: type, name: str) -> Any:
    """`cls.name`, for its docs: read through the guard where that is safe, else as it is stored."""
    from .resolve import Unsafe, safe_getattr

    try:
        return safe_getattr(cls, name)
    except Unsafe:
        return inspect.getattr_static(cls, name, None)  # the descriptor itself: its docs, no code run
    except AttributeError:
        return None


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
    # `self` is in it only where the caller passes it: `pd.DataFrame.merge(df, …)`, not `df.merge(…)`
    for p in sig.parameters.values():
        s = p.name
        if p.kind is p.VAR_POSITIONAL:
            s = "*" + s
        elif p.kind is p.VAR_KEYWORD:
            s = "**" + s
        if p.default is not p.empty:
            s += "=" + default_text(p.default, 40)
        params.append(s)
    # mark where keyword-only parameters start, as Python writes it
    kinds = [p.kind for p in sig.parameters.values()]
    if inspect.Parameter.KEYWORD_ONLY in kinds and inspect.Parameter.VAR_POSITIONAL not in kinds:
        params.insert(kinds.index(inspect.Parameter.KEYWORD_ONLY), "*")
    name = getattr(target, "__name__", "") or type(target).__name__
    return f"{name}({', '.join(params)})"


def default_text(value: Any, limit: int) -> str:
    """A default value as the signature shows it. Only repr() what the trusted modules define:
    the repr of the user's own objects is their code, and would run just to draw a hint."""
    if not _plain_value(value, 2):
        return f"<{type(value).__name__}>"
    text = repr(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _plain_value(value: Any, depth: int) -> bool:
    cls = type(value)
    if (cls.__module__ or "").split(".")[0] not in TRUSTED_MODULES or hooked(value):
        return False
    if cls in (list, tuple, set, frozenset):
        return depth > 0 and len(value) <= 20 and all(_plain_value(v, depth - 1) for v in value)
    if cls is dict:
        return depth > 0 and len(value) <= 20 and all(
            _plain_value(k, depth - 1) and _plain_value(v, depth - 1) for k, v in value.items())
    return True


def _cut(doc: str) -> str:
    return doc if len(doc) <= DOC_LIMIT else doc[:DOC_LIMIT] + "\n…"


def _jedi(text: str, namespace: dict[str, Any], line: int, column: int) -> dict[str, Any] | None:
    try:
        from .jedicache import load

        jedi = load()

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


# -- parameter hints: the signature of the call the cursor is in -------------------------

_KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "positional_only",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional",
    inspect.Parameter.VAR_POSITIONAL: "var_positional",
    inspect.Parameter.KEYWORD_ONLY: "keyword_only",
    inspect.Parameter.VAR_KEYWORD: "var_keyword",
}


def signatures(exprs: list[str], resolver: Any, namespace: dict[str, Any]) -> list[dict[str, Any] | None]:
    """For each callee expression: its parameters with defaults and one-line docs, or None.

    Only plain names and safe expressions are evaluated (`Resolver.evaluate`): getting the
    signature of `orders.merge` never runs `merge`.
    """
    out: list[dict[str, Any] | None] = []
    for expr in exprs:
        try:
            value = _evaluate(expr, resolver, namespace) if resolver is not None else namespace[expr]
            out.append(_signature(value))
        except Exception:  # noqa: BLE001 — unsafe, undefined, half typed, or no signature
            out.append(None)
    return out


def _signature(value: Any) -> dict[str, Any] | None:
    if not _named_callable(value):
        return None
    sig = inspect.signature(value)
    docs = param_docs(inspect.getdoc(value) or "")
    params = []
    for p in sig.parameters.values():  # with `self` only where the caller passes it, as in signature()
        default = None
        if p.default is not p.empty:
            default = default_text(p.default, 24)
        doc = docs.get(p.name) or docs.get(("*" if p.kind is p.VAR_POSITIONAL else "**") + p.name, "")
        params.append({"name": p.name, "kind": _KINDS[p.kind], "default": default, "doc": doc})
    return {"name": getattr(value, "__name__", "") or type(value).__name__, "params": params}


def param_docs(doc: str) -> dict[str, str]:
    """The first sentence about each parameter, from a numpydoc `Parameters` section."""
    lines = doc.split("\n")
    out: dict[str, str] = {}
    try:
        start = next(i for i, l in enumerate(lines[:-1])
                     if l.strip() == "Parameters" and set(lines[i + 1].strip()) == {"-"}) + 2
    except StopIteration:
        return out
    names: list[str] = []
    text: list[str] = []

    def flush() -> None:
        while text and text[0].lower().startswith("default"):
            text.pop(0)  # `default 'inner'`: the signature shows it already
        if names and text:
            sentence = " ".join(text).replace("``", "`").split(". ")[0].rstrip(".")
            sentence = sentence if len(sentence) <= 120 else sentence[:119] + "…"
            for n in names:
                out.setdefault(n, sentence)

    for i in range(start, len(lines)):
        line = lines[i]
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if line.strip() and nxt and set(nxt) == {"-"}:
            break  # the next section
        if line and not line[0].isspace():  # `name : type`, or `a, b : type`
            flush()
            names = [n.strip() for n in line.split(" : ")[0].split(",")]
            text = []
        elif line.strip() and names and (not text or text[-1]):
            text.append(line.strip())
        elif not line.strip() and text:
            text.append("")  # only the first paragraph counts
    flush()
    return out
