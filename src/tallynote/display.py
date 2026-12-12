"""Kernel side: turn a cell's value into a display payload of plain strings.

Only strings cross the pipe, never pandas objects, so the editor needs neither
the kernel's pandas version nor the data.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Any

ROWS = 15
TEXT_LIMIT = 20_000


def to_display(value: Any, shown: Any = ...) -> dict[str, Any]:
    """`shown`: the value's `shown_frame`, if the caller has it already."""
    about = describe(value)
    if shown is ...:
        shown = shown_frame(value)
    if shown is not None:
        return {**frame_window(shown), "about": about}
    text = repr(value)
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + f"\n… ({len(text) - TEXT_LIMIT:,} more characters)"
    return {"type": "text", "text": text, "about": about}


DEEP_MEMORY_ROWS = 1_000_000  # beyond this, strings are not measured one by one


def memory_of(value: Any) -> dict[str, Any] | None:
    """Bytes a pandas or numpy result takes, or None for other values.

    Strings in object columns are measured one by one (pandas' deep=True), up to
    DEEP_MEMORY_ROWS rows; past that only their pointers count and the figure is a
    lower bound (`approx`).
    """
    try:
        import pandas as pd

        if isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
            deep = len(value) <= DEEP_MEMORY_ROWS
            usage = value.memory_usage(deep=deep)
            total = int(usage.sum()) if hasattr(usage, "sum") else int(usage)
            return {"bytes": total, "approx": not deep and _has_objects(value, pd)}
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 — a size is a nicety, never an error
        return None
    if type(value).__module__ == "numpy" and type(value).__name__ == "ndarray":
        try:
            return {"bytes": int(value.nbytes), "approx": value.dtype == object}
        except Exception:  # noqa: BLE001
            return None
    return None


def _has_objects(value: Any, pd: Any) -> bool:
    dtypes = value.dtypes if isinstance(value, pd.DataFrame) else [value.dtype]
    return any(d == object for d in dtypes)


# -- what kind of thing is this, and where is it documented ----------------------------

PLAIN = {"int", "float", "str", "bool", "NoneType", "list", "dict", "tuple", "set", "bytes", "complex"}

_ACCESSORS = {
    "StringMethods": "Series.str",
    "CombinedDatetimelikeProperties": "Series.dt",
    "DatetimeProperties": "Series.dt",
    "TimedeltaProperties": "Series.dt",
    "PeriodProperties": "Series.dt",
    "CategoricalAccessor": "Series.cat",
    "SparseAccessor": "Series.sparse",
    "PlotAccessor": "DataFrame.plot",
}
_INDEXERS = {"_LocIndexer": "loc", "_iLocIndexer": "iloc", "_AtIndexer": "at", "_iAtIndexer": "iat"}


TRUSTED_MODULES = {"pandas", "numpy", "builtins", "datetime", "collections", "decimal"}


def hooked(value: Any) -> bool:
    """True if reading any attribute of `value`, even `__class__`, runs code outside the trusted modules."""
    cls = type(value)
    for hook in ("__getattribute__", "__getattr__"):
        owner = next((c for c in cls.__mro__ if hook in vars(c)), None)
        if owner is not None and isinstance(vars(owner)[hook], types.FunctionType):
            if (owner.__module__ or "").split(".")[0] not in TRUSTED_MODULES:
                return True
    return False


def describe(value: Any) -> dict[str, str]:
    """{name, detail, doc}: e.g. DataFrameGroupBy · by country · 12 groups · pandas.api.typing.DataFrameGroupBy.

    `doc` is the name to look up in the library's API reference.
    """
    try:
        import pandas as pd
    except ImportError:
        pd = None
    cls = type(value)
    name, detail = cls.__name__, ""
    if hooked(value):  # the class says what it is; asking the object would run its code
        return {"name": name, "detail": "", "doc": doc_name(cls)}
    try:
        if pd is not None:
            name, detail = _pandas_detail(value, pd, name)
        if not detail and type(value).__name__ == "ndarray":
            detail = f"{' × '.join(f'{n:,}' for n in value.shape)} · {value.dtype}"
    except Exception:  # noqa: BLE001 — a hint must never fail the request
        detail = ""
    owner = value.__self__ if cls in (types.MethodType, types.BuiltinMethodType) else None
    if owner is not None and not isinstance(owner, (types.ModuleType, type)) and not hooked(owner):
        doc = f"{doc_name(type(owner), owner)}.{getattr(value, '__name__', '')}"
        return {"name": "method", "detail": doc.removeprefix("pandas."), "doc": doc}
    return {"name": name, "detail": detail, "doc": doc_name(cls, value)}


def _pandas_detail(value: Any, pd: Any, name: str) -> tuple[str, str]:
    if isinstance(value, pd.DataFrame):
        return name, f"{len(value):,} rows × {value.shape[1]:,} columns" + _index_note(value.index)
    if isinstance(value, pd.Series):
        parts = [repr(value.name)] if value.name is not None else []
        parts += [str(value.dtype), f"{len(value):,} rows"]
        return name, " · ".join(parts) + _index_note(value.index)
    if isinstance(value, pd.Index):
        if isinstance(value, pd.MultiIndex):
            return name, f"{len(value):,} · levels {', '.join(str(n) for n in value.names)}"
        return name, f"{len(value):,} · {value.dtype}"
    if _is_groupby(value, pd):
        keys = value.keys
        if keys is None:
            by = f"level={value.level}"
        else:
            by = ", ".join(str(k) for k in keys) if isinstance(keys, list) else str(keys)
        what = f"{value.obj.name!r} " if isinstance(value.obj, pd.Series) and value.obj.name is not None else ""
        return name, f"{what}by {by} · {value.ngroups:,} groups"
    if name in _ACCESSORS and type(value).__module__.startswith("pandas"):
        return _ACCESSORS[name], ""
    if name in _INDEXERS and type(value).__module__.startswith("pandas"):
        return doc_name(type(value), value).removeprefix("pandas."), ""
    return name, ""


def _index_note(index: Any) -> str:
    names = [str(n) for n in index.names if n is not None]
    return f" · index: {', '.join(names)}" if names else ""


def _is_groupby(value: Any, pd: Any) -> bool:
    try:
        from pandas.core.groupby import GroupBy
    except ImportError:
        return False
    return isinstance(value, GroupBy)


def _group_sizes(g: Any, pd: Any) -> Any:
    """What to show for a GroupBy: its groups and their sizes."""
    try:
        sizes = g.size()
        return sizes.rename("rows") if isinstance(sizes, pd.Series) else sizes
    except Exception:  # noqa: BLE001
        return g


def doc_name(cls: type, value: Any = None) -> str:
    """Where `cls` is documented: pandas.DataFrame, pandas.api.typing.DataFrameGroupBy, numpy.int64, …"""
    name, mod = cls.__name__, cls.__module__ or ""
    if mod == "builtins":
        return name
    top = mod.split(".")[0]
    if top == "pandas":
        if name in _ACCESSORS:
            return f"pandas.{_ACCESSORS[name]}"
        if name in _INDEXERS:
            owner = type(getattr(value, "obj", None)).__name__
            return f"pandas.{owner if owner in ('DataFrame', 'Series') else 'DataFrame'}.{_INDEXERS[name]}"
        import pandas as pd

        typing = getattr(pd.api, "typing", None)
        if typing is not None and hasattr(typing, name):
            return f"pandas.api.typing.{name}"
        if hasattr(pd, name):
            return f"pandas.{name}"
    root = sys.modules.get(top)
    if root is not None and getattr(root, name, None) is cls:
        return f"{top}.{name}"
    return f"{mod}.{cls.__qualname__}"


def shown_frame(value: Any) -> Any:
    """The DataFrame a value is shown as (a Series as one column, a GroupBy as its group sizes), or None."""
    try:
        import pandas as pd
    except ImportError:
        return None
    if _is_groupby(value, pd):
        value = _group_sizes(value, pd)
    if isinstance(value, pd.Series):
        value = value.to_frame()
    return value if isinstance(value, pd.DataFrame) else None


def frame_window(df: Any, start: int = 0, count: int = ROWS) -> dict[str, Any]:
    """Rows `start` … `start + count` of `df`, as strings."""
    import pandas as pd

    start = max(0, min(start, len(df) - count))
    head = df.iloc[start:start + count]
    rows = []
    for idx, row in head.iterrows():
        idx_vals = idx if isinstance(idx, tuple) else (idx,)
        rows.append([str(i) for i in idx_vals] + [cell(x) for x in row])
    return {
        "type": "frame",
        "shape": list(df.shape),
        "index_names": [str(n) if n is not None else "" for n in df.index.names],
        "columns": [str(c) for c in df.columns],
        "numeric": [bool(pd.api.types.is_numeric_dtype(df.dtypes.iloc[i])) for i in range(df.shape[1])],
        "rows": rows,
        "start": start,
    }


def cell(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "·"
    if isinstance(x, float):
        return f"{x:,.2f}" if abs(x) < 1e12 else f"{x:.4g}"
    if isinstance(x, str):
        return x if len(x) <= 30 else x[:29] + "…"
    return short(x)


def short(v: Any) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.4g}"
    if hasattr(v, "strftime") and hasattr(v, "normalize"):  # a Timestamp
        try:
            return v.strftime("%Y-%m-%d") if v == v.normalize() else str(v)
        except (ValueError, TypeError):
            return str(v)
    s = str(v)
    return s if len(s) <= 16 else s[:15] + "…"
