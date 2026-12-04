"""Morning backfill of LS sector-index 1-minute bars for recent trading days (research only, no orders)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd

from src import settings
from src.config.collection import CollectionSettings
from src.data.capture_contracts import SEOUL, CaptureContext, CaptureDataset, CapturedResponse, CaptureStatus
from src.data.capture_store import CaptureStore, resolve_capture_root
from src.data.partition_eviction import is_evicted
from src.data.research_store import research_partition_path, write_research_partition
from src.tools.run_outcome import RUN_OUTCOME_DEGRADED, RUN_OUTCOME_OK, RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

SECTOR_MINUTE_DATASET: str = "sector_minute_bars"
_JOB = "sector_minute"
_CAPTURE_REASON = "sector-minute"
_VENDOR_ENDPOINT = "t8409"
_LS_OK_RSP_CD = "00000"
_MARKETS: tuple[str, ...] = ("1", "2")
_HHMMSS_RE = re.compile(r"^\d{6}$")
_COLUMNS: tuple[str, ...] = (
    "upcode",
    "date",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "value",
    "observed_at",
    "run_id",
)


def _now() -> datetime:
    return datetime.now(SEOUL)


def _parse_float(raw: Any) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _parse_int(raw: Any) -> int | None:
    value = _parse_float(raw)
    if value is None or not value.is_integer():
        return None
    return int(value)


def sector_bar_rows(
    upcode: str,
    trading_date: str,
    body: Mapping[str, Any],
    *,
    observed_at: datetime,
    run_id: str,
) -> list[dict[str, Any]]:
    """Return the 1-minute bars of one sector for one ISO trading date, ascending by time.

    Args:
        upcode: Three-digit sector index code of the request.
        trading_date: ISO ``YYYY-MM-DD`` session date; bars of other dates in the vendor tail are dropped.
        body: Vendor t8409 body; ``t8409OutBlock1`` holds the bars.
        observed_at: Aware time the response was received.
        run_id: Capture run identifier.

    Returns:
        One dict per distinct ``time``; fields that fail to parse are None. Bars without a valid ``time`` are dropped.
    """
    ymd = date.fromisoformat(trading_date).strftime("%Y%m%d")
    iso = date.fromisoformat(trading_date).isoformat()
    by_time: dict[str, dict[str, Any]] = {}
    for item in body.get("t8409OutBlock1") or []:
        if str(item.get("date", "")).strip() != ymd:
            continue
        hhmmss = str(item.get("time", "") or "").strip()
        if not _HHMMSS_RE.fullmatch(hhmmss) or hhmmss in by_time:
            continue
        by_time[hhmmss] = {
            "upcode": upcode,
            "date": iso,
            "time": hhmmss,
            "open": _parse_float(item.get("open")),
            "high": _parse_float(item.get("high")),
            "low": _parse_float(item.get("low")),
            "close": _parse_float(item.get("close")),
            "volume": _parse_int(item.get("jdiff_vol")),
            "value": _parse_int(item.get("value")),
            "observed_at": observed_at,
            "run_id": run_id,
        }
    return [by_time[key] for key in sorted(by_time)]


def pending_dates(
    trading_days: Sequence[str],
    *,
    today: date,
    lookback_days: int,
    exists: Callable[[str], bool],
) -> list[str]:
    """Return ISO trading days inside the lookback window that lack a partition, newest first.

    Args:
        trading_days: ISO trading dates from the price calendar.
        today: Run date; only dates strictly before it qualify.
        lookback_days: Calendar-day window ending at ``today``.
        exists: Predicate telling whether a partition for an ISO date is already published.

    Returns:
        Qualifying dates sorted in descending order, without duplicates.
    """
    start = today - timedelta(days=lookback_days)
    selected = {raw for raw in trading_days if start <= date.fromisoformat(raw) < today and not exists(raw)}
    return sorted(selected, reverse=True)


def _deadline_at(day: date, hhmmss: str) -> datetime:
    return datetime.combine(day, time(int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6])), tzinfo=SEOUL)


def _context(trading_day: date, run_id: str, upcode: str) -> CaptureContext:
    return CaptureContext(
        trading_date=trading_day,
        run_id=run_id,
        dataset=CaptureDataset.SECTOR_MINUTE_BARS,
        vendor="ls",
        endpoint=_VENDOR_ENDPOINT,
        symbol=upcode,
        venue="KRX",
        session="regular",
        capture_reason=_CAPTURE_REASON,
        cohort_id=None,
        scheduled_at=None,
    )


def _published(path: Path) -> bool:
    # An evicted partition was published and moved offsite; refetching it would fail at write time.
    return path.exists() or is_evicted(path)


async def run_sector_minute(
    *,
    profile: CollectionSettings,
    store: CaptureStore,
    ls: Any,
    today: date,
    trading_days: Sequence[str],
    now_fn: Callable[[], datetime] | None = None,
) -> dict[str, int]:
    """Backfill missing sector-minute partitions, newest date first, all-or-nothing per date.

    Args:
        profile: Lookback window and the morning deadline.
        store: Owner-local capture store receiving every raw response.
        ls: LS client exposing ``get_sector_codes`` and ``get_sector_minute_bars``.
        today: Run date in Seoul time.
        trading_days: ISO trading dates available from the price calendar.
        now_fn: Aware clock; None selects the KST wall clock.

    Returns:
        Counts ``dates_done``, ``dates_failed`` and ``calls`` (every LS request issued).

    Raises:
        OSError: Raw or partition persistence failed.
    """
    clock = now_fn or _now
    deadline = _deadline_at(today, profile.COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS)
    pending = pending_dates(
        trading_days,
        today=today,
        lookback_days=profile.COLLECTION_SECTOR_MINUTE_LOOKBACK_DAYS,
        exists=lambda raw: _published(research_partition_path(SECTOR_MINUTE_DATASET, raw)),
    )
    counts = {"dates_done": 0, "dates_failed": 0, "calls": 0}
    if not pending:
        return counts
    run_id = f"sector-minute-{today.isoformat()}-{uuid.uuid4().hex[:8]}"

    async with aiohttp.ClientSession() as session:
        codes: list[dict[str, str]] = []
        try:
            for market in _MARKETS:
                counts["calls"] += 1
                codes.extend(await ls.get_sector_codes(session, market))
        except Exception as exc:
            logger.warning("[DATA] stage=sector_minute status=FAILED reason=%s", type(exc).__name__)
            counts["dates_failed"] = len(pending)
            return counts

        for raw in pending:
            if clock() >= deadline:
                break
            trading_day = date.fromisoformat(raw)
            day_ok = True
            day_rows: list[dict[str, Any]] = []
            for item in codes:
                if clock() >= deadline:
                    day_ok = False
                    break
                upcode = item["upcode"]
                started = clock()
                counts["calls"] += 1
                body: dict[str, Any] | None = None
                error_type: str | None = None
                try:
                    body = await ls.get_sector_minute_bars(session, upcode, trading_day.strftime("%Y%m%d"))
                except Exception as exc:
                    error_type = type(exc).__name__
                received = clock()
                succeeded = body is not None and str(body.get("rsp_cd", "")) == _LS_OK_RSP_CD
                store.append_response(
                    CapturedResponse(
                        context=_context(trading_day, run_id, upcode),
                        request_started_at=started,
                        received_at=received,
                        payload=dict(body) if body is not None else None,
                        status=CaptureStatus.COMPLETE if succeeded else CaptureStatus.FAILED,
                        source_timestamp=None,
                        source_published_at=None,
                        page_index=0,
                        attempt_index=0,
                        continuation={},
                        error_type=error_type,
                    )
                )
                if body is None or not succeeded:
                    day_ok = False
                    break
                day_rows.extend(sector_bar_rows(upcode, raw, body, observed_at=received, run_id=run_id))
            if not day_ok or not day_rows:
                counts["dates_failed"] += 1
                logger.info("[DATA] stage=sector_minute status=FAILED date=%s", raw)
                continue
            frame = pd.DataFrame(sorted(day_rows, key=lambda row: (row["upcode"], row["time"])), columns=list(_COLUMNS))
            write_research_partition(frame, SECTOR_MINUTE_DATASET, raw, overwrite=False)
            counts["dates_done"] += 1
            logger.info("[DATA] stage=sector_minute status=OK date=%s rows=%d", raw, len(frame))
    return counts


def _trading_days_from_price_history() -> list[str] | None:
    path = settings.PRICE_HISTORY_PARQUET_PATH
    if not path.exists():
        return None
    frame = pd.read_parquet(path, columns=["date"])
    days = pd.to_datetime(frame["date"], errors="coerce").dropna().dt.strftime("%Y-%m-%d").unique()
    return sorted(str(day) for day in days)


def main(argv: list[str] | None = None) -> None:
    """CLI entry: ``python -m src.daily.sector_minute [--date YYYY-MM-DD]``."""
    parser = argparse.ArgumentParser(description="KCA sector-index minute backfill (research, no orders)")
    parser.add_argument("--date", default=None)
    args = parser.parse_args(argv)
    profile = CollectionSettings()
    today = date.fromisoformat(args.date) if args.date else _now().date()
    if today.weekday() >= 5:
        record_run_outcome(_JOB, RUN_OUTCOME_SKIPPED, run_date=today.isoformat(), reason="weekend")
        logger.info("[DATA] stage=sector_minute status=SKIP reason=weekend date=%s", today.isoformat())
        return
    trading_days = _trading_days_from_price_history()
    if trading_days is None:
        record_run_outcome(_JOB, RUN_OUTCOME_DEGRADED, run_date=today.isoformat(), reason="calendar_missing")
        logger.warning("[DATA] stage=sector_minute status=DEGRADED reason=calendar_missing")
        return

    from src.api.ls.client import LsApiClient

    try:
        counts = asyncio.run(
            run_sector_minute(
                profile=profile,
                store=CaptureStore(resolve_capture_root(profile)),
                ls=LsApiClient(),
                today=today,
                trading_days=trading_days,
            )
        )
    except (RuntimeError, ValueError, OSError) as exc:
        reason = type(exc).__name__
        record_run_outcome(_JOB, RUN_OUTCOME_DEGRADED, run_date=today.isoformat(), reason=reason)
        logger.warning("[DATA] stage=sector_minute status=FAILED reason=%s date=%s", reason, today.isoformat())
        return
    outcome = RUN_OUTCOME_DEGRADED if counts["dates_failed"] > 0 else RUN_OUTCOME_OK
    record_run_outcome(_JOB, outcome, run_date=today.isoformat(), metrics=counts)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
