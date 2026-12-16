"""In-process execution of cells, Jupyter-style: the last expression's value is the result."""

from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Outcome:
    stdout: str
    value: Any = None
    has_value: bool = False
    error: str | None = None


class CellOutput(io.TextIOBase):
    """What `sys.stdout` and `sys.stderr` are while a cell runs: one object for the kernel's life.

    Being always the same object matters: a logging handler made in one cell keeps the stream it
    saw then, and must still reach the cell that runs now. Outside a cell, text goes to the real
    stderr. Text is handed to `on_output` as it comes, at most every `interval` seconds, so a
    long cell shows its progress; what is left is handed over before the cell's answer.
    """

    def __init__(self, on_output: Callable[[str], None] | None = None, interval: float = 0.1) -> None:
        self.on_output = on_output
        self.interval = interval
        self._lock = threading.RLock()
        self._buf: io.StringIO | None = None
        self._pending: list[str] = []
        self._sent = 0.0
        self._timer: threading.Timer | None = None

    def begin(self) -> None:
        with self._lock:
            self._buf, self._pending, self._sent = io.StringIO(), [], 0.0

    def end(self) -> str:
        """Hand over what is pending; the cell's whole output."""
        with self._lock:
            self._send()
            buf, self._buf = self._buf, None
            return buf.getvalue() if buf is not None else ""

    # -- the stream ------------------------------------------------------------------------

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            raise TypeError(f"write() argument must be str, not {type(s).__name__}")
        with self._lock:
            if self._buf is None:  # between cells, e.g. a thread a cell started
                real = sys.__stderr__
                if real is not None:
                    real.write(s)
                    real.flush()
                return len(s)
            self._buf.write(s)
            if self.on_output is None or not s:
                return len(s)
            self._pending.append(s)
            if time.monotonic() - self._sent >= self.interval:
                self._send()
            elif self._timer is None:  # the rest goes soon, even if nothing more is written
                self._timer = threading.Timer(self.interval, self._send_later)
                self._timer.daemon = True
                self._timer.start()
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._buf is not None:
                self._send()

    def _send_later(self) -> None:
        with self._lock:
            self._timer = None
            if self._buf is not None:
                self._send()

    def _send(self) -> None:
        if not self._pending or self.on_output is None:
            return
        text, self._pending = "".join(self._pending), []
        self._sent = time.monotonic()
        self.on_output(text)


class Kernel:
    def __init__(self, cwd: str | None = None, on_output: Callable[[str], None] | None = None):
        self.namespace: dict[str, Any] = {"__name__": "__main__"}
        self.count = 0
        self.cwd = cwd
        self.out = CellOutput(on_output)
        try:
            import pandas as pd

            self.namespace["pd"] = pd
        except ImportError:
            pass

    def run(self, code: str) -> Outcome:
        self.count += 1
        out = self.out
        out.begin()
        old = os.getcwd()
        try:
            if self.cwd:
                os.chdir(self.cwd)
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                tree = ast.parse(code, "<cell>", "exec")
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                exec(compile(tree, f"<cell {self.count}>", "exec"), self.namespace)
                if last is not None:
                    value = eval(compile(last, f"<cell {self.count}>", "eval"), self.namespace)
                    if value is not None:
                        self.namespace["_"] = value
                        return Outcome(out.end(), value, True)
            return Outcome(out.end())
        except BaseException as e:  # noqa: BLE001 — a cell's error is its output
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                err = f"{type(e).__name__}"
            else:
                te = traceback.TracebackException.from_exception(e)
                # drop the frames that belong to this module: the user's code starts below them
                te.stack = traceback.StackSummary.from_list(
                    [f for f in te.stack if not f.filename.endswith("kernel.py")]
                )
                err = "".join(te.format())
            return Outcome(out.end(), error=err)
        finally:
            os.chdir(old)
