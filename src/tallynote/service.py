"""Kernel side: the request loop of the kernel process.

Started by `client.py` in the notebook's Python. It owns the namespace, the
census and everything that needs the data; the editor only sends requests and
renders the plain-data answers.
"""

from __future__ import annotations

import dataclasses
import os
import signal
import sys
import threading
import time
import traceback
from typing import Any, BinaryIO

from .kernel import Kernel
from .protocol import KernelGone, receive, send


class Service:
    def __init__(self, proto_out: BinaryIO | None = None) -> None:
        self.proto_out = proto_out
        self._send_lock = threading.Lock()
        self._sending = False  # the main thread is writing a message: an interrupt must wait
        self._interrupted = False
        self.kernel = Kernel(on_output=self.stream if proto_out is not None else None)
        self.executing = False
        self.shown: dict[Any, Any] = {}  # per cell: the frame its output shows, for scrolling it
        try:
            import pandas  # noqa: F401

            from .resolve import Resolver

            self.resolver = Resolver(self.kernel.namespace, [], os.getcwd())
            self.pandas_error = None
        except ImportError as e:  # no pandas here: run code, but no census
            self.resolver = None
            self.pandas_error = str(e)

    # -- requests ------------------------------------------------------------------------

    def hello(self) -> dict[str, Any]:
        try:
            import pandas

            pandas_version = pandas.__version__
        except ImportError:
            pandas_version = None
        try:
            import jedi

            jedi_version = jedi.__version__
        except ImportError:
            jedi_version = None
        return {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "prefix": sys.prefix,
            "pandas": pandas_version,
            "jedi": jedi_version,
            "pid": os.getpid(),
        }

    def run(self, code: str, sources: list[str], key: Any = None) -> dict[str, Any]:
        from .display import memory_of, shown_frame, to_display

        self.executing = True
        started = time.perf_counter()
        try:
            outcome = self.kernel.run(code)
        finally:
            self.executing = False
        seconds = time.perf_counter() - started
        self._inspected = (None, None)
        if self.resolver is not None:
            self.resolver.invalidate(sources)
        display = None
        memory = None
        self.shown.pop(key, None)
        if outcome.has_value:
            memory = memory_of(outcome.value)
            try:
                shown = shown_frame(outcome.value)
                display = to_display(outcome.value, shown)
                if key is not None and shown is not None:
                    self.shown[key] = shown
            except Exception as e:  # noqa: BLE001
                display = {"type": "text", "text": f"<cannot display: {e!r}>"}
        return {"stdout": outcome.stdout, "error": outcome.error, "display": display, "count": self.kernel.count,
                "seconds": seconds, "memory": memory}

    def complete(self, text: str, cursor: int, line: int, column: int, sources: list[str]) -> dict[str, Any]:
        if self.resolver is None:
            return {"items": [], "title": "", "kind": "general", "frag": ""}
        from .complete import complete

        self.resolver.sources = sources
        r = complete(text, cursor, self.resolver, line=line, column=column)
        return {
            "items": [c.to_dict() for c in r.items],
            "title": r.title,
            "kind": r.context.kind,
            "frag": r.context.frag,
        }

    def census(self, expr: str | None, sources: list[str]) -> dict[str, Any]:
        if self.resolver is None:
            return {"kind": "error", "message": f"pandas is not available in this kernel: {self.pandas_error}"}
        from .census import SAMPLE_ROWS
        from .display import short

        self.resolver.sources = sources
        c = self.resolver.census(expr) if expr else None
        if c is None and expr and "." in expr:
            expr = expr.split(".")[0]
            c = self.resolver.census(expr)
        if c is None:
            return {
                "kind": "frames",
                "frames": [{"name": n, "rows": f.rows, "cols": len(f.columns), "source": f.source}
                           for n, f in self.resolver.frames()],
            }
        order = {"populated": 0, "sparse": 1, "empty": 2}
        columns = []
        for col in sorted(c.columns.values(), key=lambda col: order[col.group]):
            st = c.stats(col.name)
            if col.is_text:
                vals = c.values(col.name)
                top = ", ".join(f"{short(v)} {n:,}" for v, n in vals[:4])
                if col.distinct and col.distinct > 4:
                    top += f"  ({col.distinct:,} distinct)"
                if col.values_sampled:
                    top += f"  (counted in a sample of {SAMPLE_ROWS:,} rows)"
            elif st is not None and st.min is not None:
                top = f"{short(st.min)} … {short(st.max)}"
            else:
                top = ""
            null = f"{100 * st.nulls / c.rows:.0f}%" if st and st.nulls else ""
            columns.append({"name": str(col.name), "dtype": col.dtype, "null": null, "top": top, "group": col.group})
        return {"kind": "census", "name": expr, "rows": c.rows, "source": c.source, "columns": columns}

    def inspect(self, exprs: list[str], sources: list[str]) -> dict[str, Any] | None:
        """What the first of `exprs` that can be evaluated safely is: a type hint while typing."""
        if self.resolver is None:
            return None
        from .display import describe

        self.resolver.sources = sources
        key = (tuple(exprs), tuple(sources))
        if self._inspected[0] != key:
            self._inspected = (key, self._inspect(exprs, describe))
        return self._inspected[1]

    _inspected: tuple[Any, dict[str, Any] | None] = (None, None)

    def _inspect(self, exprs: list[str], describe: Any) -> dict[str, Any] | None:
        ns = self.kernel.namespace
        for expr in exprs:
            try:
                if expr in ns:  # a plain name: as it is, never cut to its head
                    value, source = ns[expr], "live"
                else:
                    value, source = self.resolver.evaluate(expr), self.resolver._label
            except Exception:  # noqa: BLE001 — unsafe, not defined yet, or a typo: no hint
                continue
            return {"expr": expr, "source": source, **describe(value)}
        return None

    def help(self, exprs: list[str], text: str, line: int, column: int, sources: list[str]) -> dict[str, Any] | None:
        """F1: signature and docstring of the first of `exprs` that evaluates safely, else Jedi's."""
        from .help import help_for

        if self.resolver is not None:
            self.resolver.sources = sources
        return help_for(exprs if self.resolver is not None else [], self.resolver, self.kernel.namespace,
                        text, line, column)

    def signatures(self, exprs: list[str], sources: list[str]) -> list[dict[str, Any] | None]:
        """Parameter hints: the signature of each callee, innermost call first."""
        from .help import signatures

        if self.resolver is not None:
            self.resolver.sources = sources
        return signatures(exprs, self.resolver, self.kernel.namespace)

    def rows(self, key: Any, start: int, count: int) -> dict[str, Any] | None:
        """Another window of a cell's output table; None if the kernel no longer has it."""
        from .display import frame_window

        df = self.shown.get(key)
        return None if df is None else frame_window(df, start, count)

    def shown_text(self, key: Any, rows: int) -> str | None:
        """The first `rows` rows of a cell's output table as plain text, values in full: for the chat."""
        df = self.shown.get(key)
        if df is None:
            return None
        import pandas as pd

        with pd.option_context("display.max_colwidth", 400, "display.width", 100_000,
                               "display.max_columns", 200):
            return df.head(rows).to_string()

    def copy_text(self, key: Any, rows: int) -> dict[str, Any] | None:
        """A cell's output table for the clipboard: tab-separated, so it pastes into a spreadsheet.

        At most `rows` rows; None if the kernel no longer has the table."""
        df = self.shown.get(key)
        if df is None:
            return None
        return {"text": df.head(rows).to_csv(sep="\t"), "rows": min(rows, len(df)), "total": len(df)}

    def why(self, expr: str, sources: list[str]) -> dict[str, Any]:
        if self.resolver is None:
            return {"error": f"pandas is not available in this kernel: {self.pandas_error}"}
        from .why import why

        self.resolver.sources = sources
        try:
            return dataclasses.asdict(why(expr, self.resolver))
        except SyntaxError as e:
            return {"error": f"cannot parse this line: {e.msg}"}

    # -- loop ----------------------------------------------------------------------------

    def send(self, message: dict[str, Any]) -> None:
        """Write one message whole: from any thread, and never cut by an interrupt."""
        main = threading.current_thread() is threading.main_thread()
        with self._send_lock:
            if main:
                self._sending = True
            try:
                send(self.proto_out, message)
            finally:
                if main:
                    self._sending = False
        if main and self._interrupted:
            self._interrupted = False
            if self.executing:
                raise KeyboardInterrupt

    def stream(self, text: str) -> None:
        """A running cell's output, sent ahead of its answer: the editor shows it as it comes."""
        self.send({"stream": text})

    def on_sigint(self, signum: int, frame: Any) -> None:
        """Interrupt a running cell; ignore the signal when idle."""
        if self.executing:
            if self._sending:  # half a message would break the protocol: interrupt right after it
                self._interrupted = True
                return
            raise KeyboardInterrupt

    def schemas(self, sources: list[str]) -> list[dict[str, Any]]:
        """The census of every frame: what a chat model is told about the data."""
        if self.resolver is None:
            return []
        self.resolver.sources = sources
        return [self.census(name, sources) for name, _ in self.resolver.frames()]


def main(proto_in: BinaryIO, proto_out: BinaryIO) -> None:
    service = Service(proto_out)
    signal.signal(signal.SIGINT, service.on_sigint)
    handlers = {
        "hello": service.hello,
        "run": service.run,
        "complete": service.complete,
        "census": service.census,
        "why": service.why,
        "inspect": service.inspect,
        "rows": service.rows,
        "shown_text": service.shown_text,
        "copy_text": service.copy_text,
        "help": service.help,
        "signatures": service.signatures,
        "schemas": service.schemas,
    }
    while True:
        try:
            msg = receive(proto_in)
        except KernelGone:
            return  # the editor went away
        op = msg.get("op")
        if op == "shutdown":
            service.send({"ok": True, "result": None})
            return
        try:
            result = handlers[op](**msg.get("args", {}))
            reply = {"ok": True, "result": result}
        except KeyboardInterrupt:  # an interrupt that arrived just outside the cell
            reply = {"ok": False, "error": "KeyboardInterrupt"}
        except Exception as e:  # noqa: BLE001 — reported to the editor, the kernel stays up
            reply = {"ok": False, "error": "".join(traceback.format_exception_only(type(e), e)).strip()}
        service._interrupted = False
        service.send(reply)
