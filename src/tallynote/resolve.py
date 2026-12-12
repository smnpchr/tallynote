"""From a frame expression in the source to a census of the data it denotes.

Three sources, tried in order:

1. the live namespace — a name bound by a cell that has run;
2. a `name = pd.read_*("file", …)` that has *not* run yet — the file's first
   rows are sniffed, so completion works while the loading cell is being written;
3. a chain such as `df.query(...).groupby("a").agg(...)` — evaluated, but only
   if every call in it is a known side-effect-free pandas method.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import types
from typing import Any

import pandas as pd

from .census import FrameCensus, sniff
from .display import TRUSTED_MODULES

EVAL_ROW_LIMIT = 200_000  # frames larger than this are cut to their head for chain evaluation

SAFE_METHODS = {
    # selection and reshaping
    "query", "groupby", "agg", "aggregate", "head", "tail", "sort_values", "sort_index",
    "reset_index", "set_index", "rename", "drop", "dropna", "fillna", "assign", "merge", "join",
    "filter", "select_dtypes", "astype", "melt", "pivot", "pivot_table", "explode",
    "drop_duplicates", "duplicated", "stack", "unstack", "transpose", "nlargest", "nsmallest",
    "sample", "copy", "where", "mask", "add_prefix", "add_suffix", "reindex", "get",
    # predicates and element-wise
    "isin", "isna", "notna", "isnull", "notnull", "eq", "ne", "lt", "le", "gt", "ge", "between",
    "contains", "startswith", "endswith", "lower", "upper", "strip", "len", "replace", "round",
    "abs", "clip", "cumsum", "diff", "shift", "rank", "any", "all",
    # reductions
    "sum", "mean", "median", "min", "max", "count", "size", "nunique", "first", "last", "std",
    "var", "value_counts", "unique", "describe", "quantile", "idxmax", "idxmin", "to_frame",
}
SAFE_FUNCS = {"len", "list", "tuple", "set", "dict", "str", "int", "float", "bool", "abs", "min",
              "max", "sorted", "range", "sum", "round"}
SAFE_PD = {"merge", "concat", "to_datetime", "to_numeric", "Timestamp", "cut", "qcut", "isna",
           "notna", "DataFrame", "Series", "NA", "NaT"}


class Unsafe(Exception):
    pass


def check_safe(node: ast.AST) -> None:
    """Raise Unsafe unless the expression only reads data."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                if isinstance(f.value, ast.Name) and f.value.id in ("pd", "pandas"):
                    if f.attr not in SAFE_PD:
                        raise Unsafe(f"pd.{f.attr}")
                elif f.attr not in SAFE_METHODS:
                    raise Unsafe(f.attr)
            elif isinstance(f, ast.Name):
                if f.id not in SAFE_FUNCS:
                    raise Unsafe(f.id)
            else:
                raise Unsafe("call")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            raise Unsafe(n.attr)
        elif isinstance(n, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom, ast.ListComp,
                            ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Starred)):
            raise Unsafe(type(n).__name__)


# -- attribute access: reading an attribute can run code too --------------------------

_GUARD = "__tallynote_getattr__"
_PLAIN = (types.FunctionType, types.BuiltinFunctionType, types.MethodDescriptorType,
          types.WrapperDescriptorType, types.MemberDescriptorType, types.GetSetDescriptorType,
          staticmethod, classmethod)


def _trusted(thing: Any) -> bool:
    return (getattr(thing, "__module__", "") or "").split(".")[0] in TRUSTED_MODULES


def _defined_in(cls: type, name: str) -> type | None:
    return next((c for c in cls.__mro__ if name in vars(c)), None)


def _code_of(attr: Any) -> Any:
    """Where the code that reading `attr` runs comes from: a property's getter, an accessor's class."""
    if isinstance(attr, property):
        return attr.fget
    if isinstance(attr, functools.cached_property):
        return attr.func
    accessor = getattr(attr, "_accessor", None) if _trusted(type(attr)) else None
    if isinstance(accessor, type):  # pandas' Accessor: registered accessors may be the user's
        return accessor
    return type(attr)


def _check_descriptor(cls: type, name: str, where: str) -> bool:
    """Raise Unsafe if reading `name` through `cls` would run untrusted code; False if `cls` has no such name."""
    owner = _defined_in(cls, name)
    if owner is None:
        return False
    attr = vars(owner)[name]
    if hasattr(type(attr), "__get__") and not isinstance(attr, _PLAIN):
        if not (_trusted(owner) and _trusted(_code_of(attr))):  # also: user code put onto pandas' classes
            raise Unsafe(f"{where}.{name} runs code when read")
    return True


def _check_hook(cls: type, hook: str, where: str) -> None:
    owner = _defined_in(cls, hook)
    code = vars(owner)[hook] if owner is not None else None
    if owner is not None and not (_trusted(owner) and (not isinstance(code, types.FunctionType) or _trusted(code))):
        raise Unsafe(f"{where}.{hook}")


def safe_getattr(obj: Any, name: str) -> Any:
    """`getattr`, unless that would run code outside pandas, numpy and the standard library.

    Hints and completion evaluate the expression at the cursor, so a property, a
    cached_property, an accessor or a `__getattr__`/`__getattribute__` of the user's own
    would run just because the cursor rests on it. Instance attributes and methods (not
    called) are fine.
    """
    cls = type(obj)  # never isinstance(): it reads __class__, through the object's own __getattribute__
    if issubclass(cls, types.ModuleType):
        module = str(vars(obj).get("__name__", ""))  # not getattr: a lazy module answers that too
        lazy = callable(vars(obj).get("__getattr__"))
        if name not in vars(obj) and lazy and module.split(".")[0] not in TRUSTED_MODULES:
            raise Unsafe(f"{module}.__getattr__")  # a module's lazy attributes
        return getattr(obj, name)
    is_class = issubclass(cls, type)
    where = str(vars(obj).get("__name__", cls.__name__)) if is_class else cls.__name__
    _check_hook(cls, "__getattribute__", where)
    if is_class:  # a class: its metaclass's descriptors, then its own, read without an instance
        if not _check_descriptor(cls, name, where):
            _check_descriptor(obj, name, where)
    elif not _check_descriptor(cls, name, where) and name not in getattr(obj, "__dict__", {}):
        _check_hook(cls, "__getattr__", where)
    return getattr(obj, name)


class _GuardAttributes(ast.NodeTransformer):
    """`a.b` → `__tallynote_getattr__(a, "b")`."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.ctx, ast.Load):
            return node
        return ast.copy_location(
            ast.Call(ast.Name(_GUARD, ast.Load()), [node.value, ast.Constant(node.attr)], []), node)


_LITERALS = (ast.Dict, ast.DictComp, ast.List, ast.ListComp, ast.Set, ast.SetComp, ast.Tuple,
             ast.GeneratorExp, ast.Constant, ast.JoinedStr, ast.Lambda)
_BUILTIN_TYPES = {"dict", "list", "set", "frozenset", "tuple", "str", "int", "float", "bool", "bytes", "range"}


def _clearly_not_a_frame(rhs: ast.expr) -> bool:
    """`{...}`, `[...]`, `"..."`, `dict(...)`: what is assigned can be seen not to be a frame."""
    if isinstance(rhs, _LITERALS):
        return True
    return isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Name) and rhs.func.id in _BUILTIN_TYPES


def as_frame(obj: Any) -> pd.DataFrame | None:
    if isinstance(obj, pd.DataFrame):
        return obj
    if hasattr(obj, "obj") and isinstance(getattr(obj, "obj", None), pd.DataFrame):
        return obj.obj  # a GroupBy: its columns are the original frame's
    if isinstance(obj, pd.Series) and obj.name is not None:
        return obj.to_frame()
    return None


class Resolver:
    def __init__(self, namespace: dict[str, Any], sources: list[str] | None = None, base_dir: str | None = None):
        self.namespace = namespace
        self.sources = sources or []
        self.base_dir = base_dir
        self._cache: dict[str, FrameCensus | None] = {}
        self._live: dict[int, tuple[Any, FrameCensus]] = {}

    def invalidate(self, sources: list[str] | None = None) -> None:
        """Call after a cell ran or the code changed."""
        self._cache.clear()
        self._live.clear()
        if sources is not None:
            self.sources = sources

    # -- public ----------------------------------------------------------------------

    def census(self, expr: str) -> FrameCensus | None:
        expr = expr.strip()
        if expr not in self._cache:
            try:
                self._cache[expr] = self._resolve(expr)
            except Exception:
                self._cache[expr] = None
        return self._cache[expr]

    def file_census(self, reader: str, path: str, kwargs: dict) -> FrameCensus | None:
        key = f"\0file:{reader}:{path}:{sorted(kwargs.items())!r}"
        if key not in self._cache:
            self._cache[key] = sniff(reader, path, kwargs, self.base_dir)
        return self._cache[key]

    def frames(self) -> list[tuple[str, FrameCensus]]:
        """Every DataFrame bound in the namespace, plus sniffed ones not yet loaded."""
        out = []
        for name, obj in self.namespace.items():
            if isinstance(obj, pd.DataFrame) and not name.startswith("_"):
                c = self.census(name)
                if c:
                    out.append((name, c))
        for name in self._static_assignments():
            if name not in self.namespace:
                c = self.census(name)
                if c:
                    out.append((name, c))
        return out

    def unknown(self, expr: str) -> bool:
        """True if `expr` starts with a name nothing binds: a function's parameter, say.

        Such a frame's columns cannot be known, so completion pools those of every frame.
        A name bound to something that is not a frame is not unknown: a live value, or an
        assignment of a literal (`lookup = {...}`) in any cell, run or not.
        """
        m = re.match(r"\s*([A-Za-z_]\w*)", expr)
        if not m:
            return False
        root = m.group(1)
        if root in self.namespace or root in ("pd", "pandas"):
            return False
        rhs = self._static_assignments().get(root)
        if rhs is not None and _clearly_not_a_frame(rhs):
            return False
        return self.census(root) is None

    # -- resolution ------------------------------------------------------------------

    def _resolve(self, expr: str) -> FrameCensus | None:
        if expr.isidentifier():
            if expr in self.namespace:
                df = as_frame(self.namespace[expr])
                return self._live_census(df) if df is not None else None
            return self._static(expr)
        value = self.evaluate(expr)
        df = as_frame(value)
        if df is None:
            return None
        if self._exact:
            return self._live_census(df)
        return FrameCensus.of(df, source=self._label)

    def _live_census(self, df: pd.DataFrame) -> FrameCensus:
        hit = self._live.get(id(df))
        if hit is None or hit[0] is not df:
            hit = (df, FrameCensus.of(df))
            self._live[id(df)] = hit
        return hit[1]

    def evaluate(self, expr: str, limit: int | None = EVAL_ROW_LIMIT) -> Any:
        """Evaluate a read-only expression. Large frames are cut to `limit` rows."""
        tree = ast.parse(expr, mode="eval")
        check_safe(tree)
        tree = ast.fix_missing_locations(_GuardAttributes().visit(tree))
        ns = _LazyNamespace(self, limit)
        result = eval(compile(tree, "<completion>", "eval"),
                      {"pd": pd, "__builtins__": __builtins__, _GUARD: safe_getattr}, ns)
        self._exact = not ns.cut and not ns.sniffed
        self._label = ns.label()
        return result

    _exact = True
    _label = "live"

    def _static_assignments(self) -> dict[str, ast.expr]:
        found: dict[str, ast.expr] = {}
        for src in self.sources:
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    found[node.targets[0].id] = node.value
        return found

    def _static(self, name: str) -> FrameCensus | None:
        rhs = self._static_assignments().get(name)
        if rhs is None:
            return None
        if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute) and rhs.func.attr.startswith("read_"):
            if rhs.args and isinstance(rhs.args[0], ast.Constant) and isinstance(rhs.args[0].value, str):
                kwargs = {}
                for k in rhs.keywords:
                    try:
                        kwargs[k.arg] = ast.literal_eval(k.value)
                    except ValueError:
                        pass
                return self.file_census(rhs.func.attr, rhs.args[0].value, kwargs)
            return None
        # a derived frame not yet computed: evaluate its right-hand side on what we know
        df = as_frame(self.evaluate(ast.unparse(rhs)))
        return FrameCensus.of(df, source=f"not run yet; inferred from {self._label}") if df is not None else None


class _LazyNamespace(dict):
    """Names for evaluating an expression: live values, or sniffed samples of unrun reads.

    A dict subclass rather than a Mapping, because `DataFrame.query` copies the
    caller's locals to resolve `@name` references.
    """

    def __init__(self, resolver: Resolver, limit: int | None):
        super().__init__(resolver.namespace)
        self.r = resolver
        self.limit = limit
        self.cut = False
        self.sniffed = False

    def __getitem__(self, key: str) -> Any:
        v = super().__getitem__(key)
        if self.limit and issubclass(type(v), pd.DataFrame) and len(v) > self.limit:  # not isinstance: __class__
            self.cut = True
            return v.head(self.limit)
        return v

    def __missing__(self, key: str) -> Any:
        c = self.r._static(key) if key.isidentifier() else None
        if c is not None and c._frame is not None:
            self.sniffed = True
            return c._frame
        if key in ("pd", "pandas"):
            return pd
        raise KeyError(key)

    def label(self) -> str:
        if self.sniffed:
            return "sniffed sample"
        if self.cut:
            return f"first {self.limit:,} rows"
        return "live"


def base_dir_of(path: str | None) -> str | None:
    return os.path.dirname(os.path.abspath(path)) if path else None
