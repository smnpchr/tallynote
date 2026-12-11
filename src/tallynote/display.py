"""Kernel side: turn a cell's value into a display payload of plain strings.

Only strings cross the pipe, never pandas objects, so the editor needs neither
the kernel's pandas version nor the data.
"""

from __future__ import annotations

import math
from typing import Any

ROWS = 15
TEXT_LIMIT = 20_000


def to_display(value: Any) -> dict[str, Any]:
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None:
        if isinstance(value, pd.Series):
            value = value.to_frame()
        if isinstance(value, pd.DataFrame):
            return _frame(value, pd)
    text = repr(value)
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + f"\n… ({len(text) - TEXT_LIMIT:,} more characters)"
    return {"type": "text", "text": text}


def _frame(df: Any, pd: Any) -> dict[str, Any]:
    head = df.head(ROWS)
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
