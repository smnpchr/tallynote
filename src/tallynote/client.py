"""Editor side: start a kernel process in the notebook's Python and talk to it.

The kernel runs `service.py`. The project's environment needs nothing but
pandas: the editor's own pure-Python modules are made importable in the kernel
by an import hook that maps exactly these package names to their directories,
so nothing else from the editor's environment leaks in. Jedi and parso are
mapped only as a fallback, after the project's own packages.

The protocol uses the child's stdin and stdout. Before anything else runs, the
kernel moves them to other file descriptors and points 0 at /dev/null and 1 at
stderr, so neither `input()` nor output from C code can corrupt it.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from .protocol import KernelGone, receive, send

BOOT = r"""
import importlib.util, json, os, sys

dirs = json.loads(os.environ.pop("TALLYNOTE_DIRS"))

class _Finder:
    def __init__(self, names):
        self.names = names
    def find_spec(self, name, path=None, target=None):
        d = self.names.get(name)
        if d is None:
            return None
        return importlib.util.spec_from_file_location(
            name, os.path.join(d, "__init__.py"), submodule_search_locations=[d])

sys.meta_path.insert(0, _Finder({"tallynote": dirs.pop("tallynote")}))  # always ours
sys.meta_path.append(_Finder(dirs))  # jedi, parso: only if the project has none

proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
proto_out = os.fdopen(os.dup(1), "wb")
null = os.open(os.devnull, os.O_RDONLY)
os.dup2(null, 0)
os.close(null)
os.dup2(2, 1)

from tallynote.service import main
main(proto_in, proto_out)
"""


class KernelError(Exception):
    """A request failed inside the kernel; the kernel is still running."""


@dataclass
class KernelInfo:
    python: str
    executable: str
    prefix: str
    pandas: str | None
    jedi: str | None
    pid: int

    def label(self) -> str:
        parts = self.prefix.rstrip(os.sep).split(os.sep)
        env = os.sep.join(parts[-2:]) if parts[-1] in (".venv", "venv", "env") else parts[-1]
        pandas = f"pandas {self.pandas}" if self.pandas else "no pandas"
        return f"{env} · Python {self.python} · {pandas}"


def find_python(notebook: str | None, explicit: str | None = None) -> str:
    """The interpreter for a notebook's kernel.

    In order: an explicit --python (an interpreter or a venv directory), an
    active $VIRTUAL_ENV, the nearest .venv from the notebook's folder upwards,
    and last the editor's own Python.
    """
    if explicit:
        return _interpreter_in(explicit) or explicit
    venv = os.environ.get("VIRTUAL_ENV")
    # `uv run tallynote` sets $VIRTUAL_ENV to the editor's own environment: that is not the project's
    if venv and not _same_path(venv, sys.prefix) and (py := _interpreter_in(venv)):
        return py
    start = os.path.dirname(os.path.abspath(notebook)) if notebook else os.getcwd()
    d = start
    while True:
        if py := _interpreter_in(os.path.join(d, ".venv")):
            return py
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return sys.executable


def _same_path(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _interpreter_in(path: str) -> str | None:
    if os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    for rel in ("bin/python", "Scripts/python.exe"):
        p = os.path.join(path, rel)
        if os.path.isfile(p):
            return p
    return None


def _module_dirs() -> dict[str, str]:
    import tallynote

    dirs = {"tallynote": os.path.dirname(tallynote.__file__)}
    for name in ("jedi", "parso"):
        try:
            mod = __import__(name)
            dirs[name] = os.path.dirname(mod.__file__)
        except ImportError:
            pass
    return dirs


class KernelClient:
    def __init__(self, python: str, cwd: str) -> None:
        self.python = python
        self.cwd = cwd
        self.proc: subprocess.Popen | None = None
        self.info: KernelInfo | None = None
        self._lock = threading.Lock()
        self._stderr: deque[str] = deque(maxlen=2000)
        self._on_output: Callable[[str], None] | None = None

    # -- lifecycle -----------------------------------------------------------------------

    def start(self) -> KernelInfo:
        env = dict(os.environ, TALLYNOTE_DIRS=json.dumps(_module_dirs()), PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen(
            [self.python, "-c", BOOT],
            cwd=self.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,  # keep the terminal's signals away from it
        )
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()
        try:
            self.info = KernelInfo(**self.request("hello"))
        except KernelGone:
            detail = self.drain_stderr().strip().splitlines()
            raise KernelGone(detail[-1] if detail else f"{self.python} did not start") from None
        return self.info

    def restart(self) -> KernelInfo:
        self.close()
        self._stderr.clear()
        return self.start()

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is not None:
            return
        if self._lock.acquire(blocking=False):  # idle: ask it to stop
            try:
                send(proc.stdin, {"op": "shutdown"})
                receive(proc.stdout)
                proc.wait(timeout=2)
                return
            except Exception:  # noqa: BLE001 — a kernel that will not shut down is killed
                pass
            finally:
                self._lock.release()
        proc.kill()  # busy (a cell is running) or unresponsive
        proc.wait()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def interrupt(self) -> None:
        if self.alive and hasattr(signal, "SIGINT"):
            os.kill(self.proc.pid, signal.SIGINT)

    # -- requests ------------------------------------------------------------------------

    def request(self, op: str, on_output: Callable[[str], None] | None = None, **args: Any) -> Any:
        """Send one request and wait for its answer. Raises KernelGone if the kernel died.

        `on_output` gets a running cell's output as it is written, from this thread, and what
        reaches the kernel's stderr meanwhile (C code, subprocesses), from another thread.
        """
        with self._lock:
            proc = self.proc
            if proc is None or proc.poll() is not None:
                raise KernelGone()
            self._on_output = on_output
            try:
                send(proc.stdin, {"op": op, "args": args})
                reply = receive(proc.stdout)
                while "stream" in reply:  # output of the cell, ahead of its answer
                    if on_output is not None:
                        on_output(reply["stream"])
                    reply = receive(proc.stdout)
            except (KernelGone, BrokenPipeError, OSError) as e:
                try:
                    proc.wait(timeout=2)  # let it finish dying, so `alive` is accurate
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise KernelGone() from e
            finally:
                self._on_output = None
        if not reply.get("ok"):
            raise KernelError(reply.get("error", "unknown error"))
        return reply.get("result")

    def busy(self) -> bool:
        """True while a request holds the pipe, e.g. a running cell."""
        return self._lock.locked()

    # -- stderr --------------------------------------------------------------------------

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        for line in iter(proc.stderr.readline, b""):
            text = line.decode("utf-8", "replace")
            self._stderr.append(text)  # still drained after the run: its place in the output
            if (on_output := self._on_output) is not None:
                on_output(text)

    def drain_stderr(self) -> str:
        """Output that bypassed the cell's capture: C libraries, subprocesses, crashes."""
        lines = []
        while self._stderr:
            lines.append(self._stderr.popleft())
        return "".join(lines)
