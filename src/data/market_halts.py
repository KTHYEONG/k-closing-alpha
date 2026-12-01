"""Market-wide trading halts: a reviewed registry and per-day evidence of halt minutes confirmed by a second family."""

from __future__ import annotations

import json
import re
import tomllib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Final

import pandas as pd

from src import settings
from src.data.io_utils import atomic_write_text
from src.data.pit1520_panel import (
    Pit1520PanelConfig,
    _hhmmss_to_seconds,
    _seconds_to_hhmmss,
    vendor_minute_gaps,
)

HALT_REFERENCE_SYMBOL_COUNT: Final[int] = 40
REFERENCE_VENDOR: Final[str] = "ls"
_REGISTRY_PATH: Final[Path] = Path(__file__).with_suffix(".toml")
_EVIDENCE_KINDS: Final[frozenset[str]] = frozenset({"cross_family", "exchange_record"})
_DAY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HALT_KEYS: Final[frozenset[str]] = frozenset({"date", "first_minute", "last_minute", "evidence", "source"})


@dataclass(frozen=True)
class MarketHalt:
    """One market-wide halt window, inclusive of both minute starts (HHMMSS)."""

    date: str
    first_minute: int
    last_minute: int
    evidence: str
    source: str

    def __post_init__(self) -> None:
        _check_day(self.date)
        _check_minute_start(self.first_minute)
        _check_minute_start(self.last_minute)
        if self.first_minute > self.last_minute:
            raise ValueError(f"halt range reversed on {self.date}: {self.first_minute}>{self.last_minute}")
        if self.evidence not in _EVIDENCE_KINDS:
            raise ValueError(f"unknown halt evidence {self.evidence!r} on {self.date}")
        if not self.source.strip():
            raise ValueError(f"halt on {self.date} has an empty source")


def load_halt_registry(path: Path | None = None) -> tuple[MarketHalt, ...]:
    """Return the reviewed halt windows, sorted by date and start minute.

    Raises:
        ValueError: Malformed TOML, an invalid entry, or overlapping windows on one date.
    """
    source = _REGISTRY_PATH if path is None else path
    with source.open("rb") as handle:
        document = tomllib.load(handle)
    raw_entries = document.get("halt", [])
    if not isinstance(raw_entries, list):
        raise ValueError("market halt registry 'halt' must be an array of tables")
    halts: list[MarketHalt] = []
    for entry in raw_entries:
        if not isinstance(entry, dict) or set(entry) != _HALT_KEYS:
            raise ValueError(f"market halt registry entry has unexpected keys: {entry!r}")
        halts.append(MarketHalt(
            date=str(entry["date"]),
            first_minute=_require_int(entry["first_minute"]),
            last_minute=_require_int(entry["last_minute"]),
            evidence=str(entry["evidence"]),
            source=str(entry["source"]),
        ))
    by_day: dict[str, list[MarketHalt]] = defaultdict(list)
    for halt in halts:
        by_day[halt.date].append(halt)
    for day, day_halts in by_day.items():
        ordered = sorted(day_halts, key=lambda h: h.first_minute)
        for prev, nxt in pairwise(ordered):
            if nxt.first_minute <= prev.last_minute:
                raise ValueError(f"overlapping market halts on {day}")
    return tuple(sorted(halts, key=lambda h: (h.date, h.first_minute)))


def halt_evidence_path(day: str, *, root: Path | None = None) -> Path:
    """Return the evidence JSON path of one trading day (root defaults to the history directory)."""
    _check_day(day)
    base = Path(settings.HISTORY_DIR) if root is None else root
    return base / "market_halts" / f"{day}.json"


def confirm_halt_minutes(
    primary: pd.DataFrame, reference: pd.DataFrame, *, config: Pit1520PanelConfig
) -> list[int]:
    """Return the minute starts silent in both the primary non-LS bars and an independent LS reference.

    Returns an empty list when the reference is thin or contains a non-LS vendor, since only an
    independent family can confirm a halt.
    """
    if reference.empty or reference["symbol"].astype(str).nunique() < int(config.minute_gap_min_symbols):
        return []
    if (reference["vendor"].astype(str) != REFERENCE_VENDOR).any():
        return []
    primary_gaps = vendor_minute_gaps(primary[primary["vendor"].astype(str) != REFERENCE_VENDOR], config=config)
    reference_gaps = set(vendor_minute_gaps(reference, config=config))
    return sorted(m for m in primary_gaps if m in reference_gaps)


def write_halt_evidence(
    day: str,
    *,
    gap_minutes: Sequence[int],
    confirmed_minutes: Sequence[int],
    reference_symbols: int,
    root: Path | None = None,
) -> Path:
    """Atomically write one day's halt evidence and return its path."""
    path = halt_evidence_path(day, root=root)
    payload = {
        "date": day,
        "gap_minutes": [int(m) for m in gap_minutes],
        "confirmed_minutes": [int(m) for m in confirmed_minutes],
        "reference_vendor": REFERENCE_VENDOR,
        "reference_symbols": int(reference_symbols),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n", mode=None)
    return path


def halt_minutes_for_day(
    day: str,
    *,
    registry: Sequence[MarketHalt] | None = None,
    root: Path | None = None,
) -> frozenset[int]:
    """Return every halted minute start of one day from the registry plus confirmed evidence.

    A missing evidence file adds nothing; an unreadable or malformed one raises, never reads as no halt.
    """
    halts = load_halt_registry() if registry is None else registry
    minutes: set[int] = set()
    for halt in halts:
        if halt.date == day:
            minutes.update(_minute_starts(halt.first_minute, halt.last_minute))
    try:
        with halt_evidence_path(day, root=root).open(encoding="utf-8") as handle:
            evidence = json.load(handle)
    except FileNotFoundError:
        return frozenset(minutes)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed market halt evidence for {day}") from exc
    if not isinstance(evidence, dict) or evidence.get("date") != day or not isinstance(
        evidence.get("confirmed_minutes"), list
    ):
        raise ValueError(f"malformed market halt evidence for {day}")
    for minute in evidence["confirmed_minutes"]:
        minutes.add(_check_minute_start(_require_int(minute)))
    return frozenset(minutes)


def _minute_starts(first: int, last: int) -> list[int]:
    start, end = _hhmmss_to_seconds(first), _hhmmss_to_seconds(last)
    return [_seconds_to_hhmmss(s) for s in range(start, end + 1, 60)]


def _check_day(day: str) -> None:
    if not isinstance(day, str) or not _DAY_PATTERN.match(day):
        raise ValueError(f"halt day must be YYYY-MM-DD: {day!r}")
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise ValueError(f"halt day is not a calendar date: {day!r}") from exc


def _check_minute_start(hhmmss: int) -> int:
    hours, minutes, seconds = hhmmss // 10000, (hhmmss // 100) % 100, hhmmss % 100
    if not (0 <= hours < 24 and 0 <= minutes < 60) or seconds != 0:
        raise ValueError(f"not a minute-start HHMMSS: {hhmmss}")
    return hhmmss


def _require_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an integer HHMMSS, got {value!r}")
    return value
