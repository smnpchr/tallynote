"""In-process execution of cells, Jupyter-style: the last expression's value is the result."""

from __future__ import annotations

import ast
import contextlib
import io
import os
import traceback
from dataclasses import dataclass
from typing import Any


@dataclass
class Outcome:
    stdout: str
    value: Any = None
    has_value: bool = False
    error: str | None = None


class Kernel:
    def __init__(self, cwd: str | None = None):
        self.namespace: dict[str, Any] = {"__name__": "__main__"}
        self.count = 0
        self.cwd = cwd
        try:
            import pandas as pd

            self.namespace["pd"] = pd
        except ImportError:
            pass

    def run(self, code: str) -> Outcome:
        self.count += 1
        buf = io.StringIO()
        old = os.getcwd()
        try:
            if self.cwd:
                os.chdir(self.cwd)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                tree = ast.parse(code, "<cell>", "exec")
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                exec(compile(tree, f"<cell {self.count}>", "exec"), self.namespace)
                if last is not None:
                    value = eval(compile(last, f"<cell {self.count}>", "eval"), self.namespace)
                    if value is not None:
                        self.namespace["_"] = value
                        return Outcome(buf.getvalue(), value, True)
            return Outcome(buf.getvalue())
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
            return Outcome(buf.getvalue(), error=err)
        finally:
            os.chdir(old)
