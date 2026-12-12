"""Deploy blackout window: defer VPS convergence while trading decisions run."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from datetime import time as clock_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from src.config import market_session as _session
from src.data.io_utils import atomic_write_text
from src.utils.cli_logging import CLI_LOG_FORMAT_TIMESTAMPED, configure_cli_logging

logger = logging.getLogger(__name__)

DEPLOY_BLACKOUT_GUARD_MINUTES: int = 10
DEPLOY_BLACKOUT_PREOPEN_LEAD_MINUTES: int = 30
DEPLOY_WAIT_HEARTBEAT_SECONDS: int = 60
# Host contract C3: each repo publishes its own critical windows for other repos' deploy gates.
VPS_WINDOWS_PROJECT: str = "k-closing-alpha"
VPS_WINDOWS_PATH: Path = Path.home() / ".config" / "vps-windows" / f"{VPS_WINDOWS_PROJECT}.json"
_WINDOW_NAMES: tuple[str, ...] = ("preopen_exit", "closing_decision")

_SEOUL = ZoneInfo("Asia/Seoul")
_MINUTES_PER_DAY: int = 24 * 60
# Earliest pre-open kca job start (kca-price-ingest 08:30); the pre-open blackout must begin no later.
_EARLIEST_PREOPEN_JOB_START: clock_time = clock_time(8, 30)


def _shift_hhmmss(hhmmss: str, *, delta_minutes: int) -> clock_time:
    """Shift an HHMMSS wall-clock by whole minutes, preserving seconds."""
    total = int(hhmmss[0:2]) * 60 + int(hhmmss[2:4]) + delta_minutes
    total %= _MINUTES_PER_DAY
    return clock_time(total // 60, total % 60, int(hhmmss[4:6]))


def _build_windows() -> tuple[tuple[clock_time, clock_time], ...]:
    guard = DEPLOY_BLACKOUT_GUARD_MINUTES
    preopen_start = _shift_hhmmss(
        _session.KRX_REGULAR_HOUR_FLOOR,
        delta_minutes=-DEPLOY_BLACKOUT_PREOPEN_LEAD_MINUTES,
    )
    if preopen_start > _EARLIEST_PREOPEN_JOB_START:
        raise ValueError(
            f"pre-open blackout start {preopen_start} is later than the earliest "
            f"pre-open job start {_EARLIEST_PREOPEN_JOB_START}"
        )
    return (
        (
            preopen_start,
            _shift_hhmmss(_session.PAPER_EXIT_WINDOW_END_HHMMSS, delta_minutes=guard),
        ),
        (
            _shift_hhmmss(_session.DECISION_WINDOW_START_HHMMSS, delta_minutes=-guard),
            _shift_hhmmss(_session.CLOSING_AUCTION_FINALIZE_DEADLINE_HHMMSS, delta_minutes=guard),
        ),
    )


DEPLOY_BLACKOUT_WINDOWS: tuple[tuple[clock_time, clock_time], ...] = _build_windows()


def blackout_remaining(
    now: datetime,
    *,
    windows: Sequence[tuple[clock_time, clock_time]] = DEPLOY_BLACKOUT_WINDOWS,
) -> timedelta:
    """Return how long a deploy must wait before it may converge the VPS.

    A deploy swaps the image tag and host checkout that every scheduled unit
    reads at start. Converging while the open-auction exit or the closing
    decision chain is running would split one trading day's decision across
    two code versions, so convergence is deferred until the blackout ends.
    Weekends carry no blackout; exchange holidays are treated like weekdays
    because the cost is only a short delay.

    Args:
        now: Timezone-aware current time; converted to Asia/Seoul.
        windows: Half-open [start, end) KST wall-clock windows on Mon-Fri.

    Returns:
        timedelta(0) outside every window, otherwise end-of-window minus now.

    Raises:
        ValueError: now is naive.
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    seoul = now.astimezone(_SEOUL)
    if seoul.weekday() >= 5:
        return timedelta(0)
    current = seoul.time()
    for start, end in windows:
        if start <= current < end:
            return datetime.combine(seoul.date(), end, tzinfo=_SEOUL) - seoul
    return timedelta(0)


def _hhmm_floor(value: clock_time) -> str:
    return f"{value.hour:02d}:{value.minute:02d}"


def _hhmm_ceil(value: clock_time) -> str:
    total = value.hour * 60 + value.minute + (1 if (value.second or value.microsecond) else 0)
    total %= _MINUTES_PER_DAY
    return f"{total // 60:02d}:{total % 60:02d}"


def windows_document(
    windows: Sequence[tuple[clock_time, clock_time]] = DEPLOY_BLACKOUT_WINDOWS,
) -> dict[str, Any]:
    """Return the C3 calendar document of the blackout windows (Asia/Seoul weekdays, minute-widened).

    Raises:
        ValueError: The window count differs from the named windows.
    """
    if len(windows) != len(_WINDOW_NAMES):
        raise ValueError(f"expected {len(_WINDOW_NAMES)} blackout windows, got {len(windows)}")
    return {
        "project": VPS_WINDOWS_PROJECT,
        "windows": [
            {"name": name, "tz": "Asia/Seoul", "days": "weekdays", "start": _hhmm_floor(start), "end": _hhmm_ceil(end)}
            for name, (start, end) in zip(_WINDOW_NAMES, windows, strict=True)
        ],
    }


def publish_windows(path: Path = VPS_WINDOWS_PATH) -> Path:
    """Atomically write the C3 calendar document to path (parents created) and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, json.dumps(windows_document(), indent=1, sort_keys=True) + "\n", mode=0o644)
    return target


def _now() -> datetime:
    return datetime.now(_SEOUL)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: `python -m src.tools.deploy_window [--wait | --publish PATH]`.

    With --publish: write the C3 window calendar and exit 0.
    Without --wait: exit 0 outside a blackout, exit 3 inside one.
    With --wait: sleep until the blackout ends, emitting a heartbeat log
    line every DEPLOY_WAIT_HEARTBEAT_SECONDS, then exit 0.
    """
    parser = argparse.ArgumentParser(description="Deploy blackout gate for VPS convergence")
    parser.add_argument("--wait", action="store_true", help="sleep until the blackout ends")
    parser.add_argument("--publish", type=Path, default=None, help="write the C3 window calendar to this path and exit")
    args = parser.parse_args(argv)
    if args.publish is not None:
        written = publish_windows(args.publish)
        logger.info("[SYS] stage=deploy_window status=PUBLISHED path=%s", written)
        return 0
    remaining = blackout_remaining(_now())
    if not args.wait:
        if remaining > timedelta(0):
            logger.warning(
                "[SYS] stage=deploy_window status=BLACKOUT remaining_s=%d",
                int(remaining.total_seconds()),
            )
            return 3
        logger.info("[SYS] stage=deploy_window status=CLEAR remaining_s=0")
        return 0
    while remaining > timedelta(0):
        logger.info(
            "[SYS] stage=deploy_window status=WAIT remaining_s=%d",
            int(remaining.total_seconds()),
        )
        time.sleep(min(DEPLOY_WAIT_HEARTBEAT_SECONDS, remaining.total_seconds()))
        remaining = blackout_remaining(_now())
    logger.info("[SYS] stage=deploy_window status=CLEAR remaining_s=0")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging(CLI_LOG_FORMAT_TIMESTAMPED)
    raise SystemExit(main())
