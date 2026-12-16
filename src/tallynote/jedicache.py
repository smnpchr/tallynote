"""Keep Jedi working when its parse cache on disk holds a broken file.

Jedi stores parso's parse trees as pickles in its cache directory. parso writes
each one with `open(path, "wb")` and then `pickle.dump`, so a process killed in
between (a kernel closed while Jedi parses `typing.pyi`) leaves an empty file,
and every later Jedi call that needs that module raises EOFError.

`load()` imports Jedi with two changes to parso's cache, made once per process:
a pickle that cannot be read counts as a miss, so parso parses the module again
and writes a good pickle over it; and a pickle is written to a temporary file
and moved into place, so a reader never sees half of one. If parso's internals
are not what this expects (another version, in a project's own environment),
nothing is changed.
"""

from __future__ import annotations

import os
import pickle
import tempfile

_BROKEN = (EOFError, pickle.UnpicklingError, AttributeError, ImportError, IndexError, TypeError, ValueError)


def load():
    """The jedi module, with parso's cache made safe."""
    import jedi

    _guard()
    return jedi


def _guard() -> None:
    try:
        from parso import cache
    except ImportError:
        return
    if getattr(cache, "_tallynote_guarded", False):
        return
    load_file = getattr(cache, "_load_from_file_system", None)
    hashed_path = getattr(cache, "_get_hashed_path", None)
    if not callable(load_file) or not callable(hashed_path) or not callable(getattr(cache, "_save_to_file_system", None)):
        return

    def _load_from_file_system(hashed_grammar, path, p_time, cache_path=None):
        try:
            return load_file(hashed_grammar, path, p_time, cache_path=cache_path)
        except _BROKEN:
            return None  # parse it again; the new pickle replaces the broken one

    def _save_to_file_system(hashed_grammar, path, item, cache_path=None):
        target = hashed_path(hashed_grammar, path, cache_path=cache_path)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(item, f, pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    cache._load_from_file_system = _load_from_file_system
    cache._save_to_file_system = _save_to_file_system
    cache._tallynote_guarded = True
