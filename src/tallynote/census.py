"""The census: what is actually *present* in a DataFrame, with counts.

It is built in tiers, so each completion pays only for what it shows:

- column names and dtypes: pandas metadata, free at any size;
- null fractions, for ranking columns populated / sparse / empty: from a sample
  of at most SAMPLE_ROWS rows spread evenly over the frame (marked ≈ when sampled);
- observed values of one column: counted the first time completion asks for them;
  for columns of lists, dicts or arrays (nested JSON, parquet lists and structs), by
  their text and in that sample, since pandas counts such cells slowly;
- exact nulls and min/max: only in `stats()`, for the census panel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TOP_VALUES = 200  # values kept per column; completion filters within these
SAMPLE_ROWS = 20_000  # frames longer than this get their null fractions from a sample


@dataclass
class ColumnSummary:
    name: Any  # usually str, but pandas allows any hashable
    dtype: str
    null_fraction: float
    approx: bool = False  # null_fraction comes from a sample
    _values: list[tuple[Any, int]] | None = None
    distinct: int | None = None
    values_sampled: bool = False  # values and distinct were counted in a sample (nested cells)

    @property
    def group(self) -> str:
        """populated / sparse / empty — completion lists them in that order."""
        if self.null_fraction == 1.0:
            return "empty"
        if self.null_fraction >= 0.5:
            return "sparse"
        return "populated"

    @property
    def is_text(self) -> bool:
        return self.dtype in ("object", "string", "str", "category") or self.dtype.startswith("string")

    def describe(self) -> str:
        parts = [self.dtype]
        if self.null_fraction:
            pct = 100 * self.null_fraction
            approx = "≈" if self.approx else ""
            parts.append(f"{approx}{pct:.0f}% null" if pct >= 1 else f"{approx}<1% null")
        if self.distinct is not None:
            parts.append(f"{self.distinct:,} distinct" + (" in a sample" if self.values_sampled else ""))
        return " · ".join(parts)


@dataclass(frozen=True)
class Nested:
    """A cell holding a list, dict or array, stood for by its text: counted and shown, never
    offered as a literal to insert."""
    text: str

    @classmethod
    def of(cls, v: Any) -> "Nested":
        return cls(repr(v.tolist() if hasattr(v, "tolist") else v))

    def __str__(self) -> str:
        return self.text


def _is_nested(s: pd.Series) -> bool:
    """Whether the column's cells are lists, dicts or arrays, judged by its first value."""
    if s.dtype != object:
        return False
    present = s[s.notna()]
    if present.empty:
        return False
    return isinstance(present.iloc[0], (list, tuple, dict, set, np.ndarray))  # parquet lists: arrays


@dataclass
class ColumnStats:
    """Exact figures for the census panel: these read every row."""

    nulls: int
    min: Any = None
    max: Any = None


@dataclass
class FrameCensus:
    rows: int
    columns: dict[Any, ColumnSummary]
    source: str  # "live", "first 200,000 rows", "sniffed: first 1,000 rows of x.csv"
    _frame: pd.DataFrame | None = field(default=None, repr=False)

    @classmethod
    def of(cls, df: pd.DataFrame, source: str = "live") -> "FrameCensus":
        rows = len(df)
        sampled = rows > SAMPLE_ROWS
        sample = df.iloc[:: -(-rows // SAMPLE_ROWS)] if sampled else df
        fractions = sample.isna().mean() if len(sample) else pd.Series(0.0, index=df.columns)
        cols = {}
        for i, name in enumerate(df.columns):
            cols[name] = ColumnSummary(
                name=name,
                dtype=str(df.dtypes.iloc[i]),
                null_fraction=float(fractions.iloc[i]),
                approx=sampled,
            )
        return cls(rows=rows, columns=cols, source=source, _frame=df)

    @property
    def is_exact(self) -> bool:
        return self.source == "live"

    def values(self, column: Any) -> list[tuple[Any, int]]:
        """Observed values of a column, most frequent first, with counts."""
        col = self.columns.get(column)
        if col is None:
            return []
        if col._values is None:
            col._values = []
            if self._frame is not None:
                s = self._frame[column]
                try:
                    if isinstance(s, pd.Series) and _is_nested(s):
                        # pandas hashes such cells one by one, slowly (minutes for a few hundred
                        # thousand rows): count their text instead, in a sample of a long frame.
                        if len(s) > SAMPLE_ROWS:
                            s = s.iloc[:: -(-len(s) // SAMPLE_ROWS)]
                            col.values_sampled = True
                        s = s[s.notna()].map(Nested.of)
                    vc = s.value_counts(dropna=True)
                    col.distinct = len(vc)
                    col._values = [(v, int(n)) for v, n in vc.head(TOP_VALUES).items()]
                except (TypeError, ValueError):  # unhashable cells, e.g. lists
                    pass
        return col._values

    def stats(self, column: Any) -> ColumnStats | None:
        """Exact null count and, for non-text columns, min and max."""
        col = self.columns.get(column)
        if col is None or self._frame is None:
            return None
        s = self._frame[column]
        if isinstance(s, pd.DataFrame):  # duplicate column name
            return None
        st = ColumnStats(nulls=int(s.isna().sum()))
        if not col.is_text and st.nulls < len(s):
            try:
                st.min, st.max = s.min(), s.max()
            except (TypeError, ValueError):
                pass
        return st


def _short(v: Any) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.4g}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d") if v == v.normalize() else str(v)
    s = str(v)
    return s if len(s) <= 16 else s[:15] + "…"


# --- before load: census from a file the code is about to read ----------------------

SNIFF_ROWS = 1000

_READERS = {"read_csv", "read_table", "read_excel", "read_json", "read_parquet", "read_feather"}


def sniff(reader: str, path: str, kwargs: dict[str, Any], base_dir: str | None = None) -> FrameCensus | None:
    """Read the first rows of a file named in a `pd.read_*` call that has not run yet."""
    import os

    if reader not in _READERS:
        return None
    full = path if os.path.isabs(path) or base_dir is None else os.path.join(base_dir, path)
    if not os.path.exists(full):
        return None
    kw = {k: v for k, v in kwargs.items() if k not in ("nrows", "chunksize", "iterator", "usecols")}
    try:
        if reader in ("read_csv", "read_table", "read_excel"):
            df = getattr(pd, reader)(full, nrows=SNIFF_ROWS, **kw)
        elif reader == "read_json" and kw.get("lines"):
            df = pd.read_json(full, nrows=SNIFF_ROWS, **kw)
        else:
            df = getattr(pd, reader)(full, **kw).head(SNIFF_ROWS)
    except Exception:
        return None
    return FrameCensus.of(df, source=f"sniffed: first {len(df):,} rows of {os.path.basename(path)}")
