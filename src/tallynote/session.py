"""The tabs left open, per folder: `tallynote` with no files reopens them.

Kept in `$XDG_STATE_HOME/tallynote/sessions.json` (default `~/.local/state`), one
entry per working folder: the files in tab order, the tab shown, and the file tree
panel's folder and whether it was shown. Only files go back, not outputs or variables:
every tab starts a new kernel.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

MAX_FOLDERS = 50  # the folders remembered; the least recently used go first


@dataclass
class Session:
    files: list[str] = field(default_factory=list)  # absolute paths, in tab order
    active: str | None = None  # the file whose tab was shown
    tree_root: str | None = None  # the folder the file tree showed
    tree_shown: bool | None = None  # None: the default for the terminal's width


def state_path() -> str:
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return os.path.join(base, "tallynote", "sessions.json")


def _read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load(folder: str, path: str | None = None) -> Session | None:
    """The session last left in `folder`, with the files that still exist; None if there is none."""
    entry = _read(path or state_path()).get(os.path.abspath(folder))
    if not isinstance(entry, dict):
        return None
    files = [f for f in entry.get("files", []) if isinstance(f, str) and os.path.isfile(f)]
    active = entry.get("active") if entry.get("active") in files else None
    root = entry.get("tree_root")
    root = root if isinstance(root, str) and os.path.isdir(root) else None
    shown = entry.get("tree_shown")
    return Session(files, active, root, shown if isinstance(shown, bool) else None)


def save(folder: str, session: Session, path: str | None = None) -> None:
    """Remember `session` for `folder`. Never fails: losing it only costs reopening the files."""
    path = path or state_path()
    data = _read(path)
    key = os.path.abspath(folder)
    data.pop(key, None)
    data[key] = asdict(session)  # last: the most recent
    while len(data) > MAX_FOLDERS:
        data.pop(next(iter(data)))
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass
