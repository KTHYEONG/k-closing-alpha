"""Window-scoped aggregation of repetitive per-item log events into one INFO line per key."""

from __future__ import annotations

import atexit
import logging
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_TOKEN_UNSAFE = re.compile(r"[\s=,:]+")


@dataclass
class _Group:
    n: int = 0
    sums: dict[str, float] = field(default_factory=dict)
    maxs: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)


def _token(value: object) -> str:
    return _TOKEN_UNSAFE.sub("-", str(value)) or "-"


class LogTally:
    """Aggregate repetitive per-item events into one key=value INFO line per key per window."""

    def __init__(
        self,
        logger: logging.Logger,
        head: str,
        *,
        key_fields: tuple[str, ...],
        value_fields: tuple[str, ...] = (),
        window_s: float,
        top_k: int = 5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError(f"window_s must be finite and > 0, got {window_s!r}")
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if not key_fields:
            raise ValueError("key_fields must be non-empty")
        for name in (*key_fields, *value_fields):
            if not _FIELD_NAME.match(name):
                raise ValueError(f"invalid field name: {name!r}")
        self._logger = logger
        self._head = head
        self._key_fields = tuple(key_fields)
        self._value_fields = tuple(value_fields)
        self._window_s = float(window_s)
        self._top_k = top_k
        self._clock = clock
        self._lock = threading.Lock()
        self._groups: dict[tuple[str, ...], _Group] = {}
        self._window_start: float | None = None
        atexit.register(self.flush)

    def add(self, key: tuple[str, ...], *, item: str, weight: float = 1.0, **values: float) -> None:
        if len(key) != len(self._key_fields):
            raise ValueError(f"key arity {len(key)} != {len(self._key_fields)}")
        unknown = set(values) - set(self._value_fields)
        if unknown:
            raise ValueError(f"unknown value fields: {sorted(unknown)}")
        now = self._clock()
        with self._lock:
            if self._window_start is None:
                self._window_start = now
            group = self._groups.setdefault(tuple(key), _Group())
            group.n += 1
            for name, value in values.items():
                group.sums[name] = group.sums.get(name, 0.0) + float(value)
                group.maxs[name] = max(group.maxs.get(name, float(value)), float(value))
            group.weights[item] = group.weights.get(item, 0.0) + float(weight)
            window_due = now - self._window_start >= self._window_s
        if window_due:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._groups or self._window_start is None:
                return
            groups = self._groups
            window_start = self._window_start
            self._groups = {}
            self._window_start = None
        elapsed = self._clock() - window_start
        for key, group in groups.items():
            self._logger.info("%s", self._render(key, group, elapsed))

    def _render(self, key: tuple[str, ...], group: _Group, elapsed: float) -> str:
        parts = [self._head]
        parts.extend(f"{name}={_token(value)}" for name, value in zip(self._key_fields, key, strict=True))
        parts.append(f"n={group.n}")
        for name in self._value_fields:
            parts.append(f"{name}_sum={group.sums.get(name, 0.0):g}")
            parts.append(f"{name}_max={group.maxs.get(name, 0.0):g}")
        ranked = sorted(group.weights.items(), key=lambda kv: (-kv[1], kv[0]))[: self._top_k]
        top = ",".join(f"{_token(item)}:{weight:g}" for item, weight in ranked) or "-"
        parts.append(f"top={top}")
        parts.append(f"window_s={elapsed:.1f}")
        return " ".join(parts)


__all__ = ["LogTally"]
