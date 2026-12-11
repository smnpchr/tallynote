"""What editor and kernel exchange, and how: length-prefixed JSON over a pipe.

Standard library only: this module is loaded on both sides, and the kernel side
may be any Python with pandas, not the editor's.
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass
from typing import Any, BinaryIO

_HEADER = struct.Struct(">I")


class KernelGone(Exception):
    """The other side closed the pipe: the kernel exited or crashed."""


def send(stream: BinaryIO, message: dict[str, Any]) -> None:
    data = json.dumps(message, default=_fallback).encode("utf-8")
    stream.write(_HEADER.pack(len(data)) + data)
    stream.flush()


def receive(stream: BinaryIO) -> dict[str, Any]:
    header = _read_exactly(stream, _HEADER.size)
    (length,) = _HEADER.unpack(header)
    return json.loads(_read_exactly(stream, length).decode("utf-8"))


def _read_exactly(stream: BinaryIO, n: int) -> bytes:
    chunks, remaining = [], n
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise KernelGone()
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _fallback(obj: Any) -> Any:
    """Anything JSON cannot hold travels as its repr: payloads are for display."""
    return repr(obj)


@dataclass
class Completion:
    insert: str  # replaces text from `start` to the cursor
    label: str  # shown in the list
    meta: str  # dtype · nulls, or the count of a value
    group: str  # populated / sparse / empty / value / code
    start: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
