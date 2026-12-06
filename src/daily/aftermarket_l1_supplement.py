"""LS t1471 level-1 order-book supplement for the evening aftermarket capture."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.market_session import NXT_AFTERMARKET_HOUR_CEIL, NXT_AFTERMARKET_HOUR_FLOOR
from src.data.capture_contracts import SEOUL
from src.data.io_utils import atomic_write_parquet
from src.data.orderbook_store import orderbook_partition_path

logger = logging.getLogger(__name__)

L1_SUPPLEMENT_SESSION = "aftermarket_l1_ls"
L1_SUPPLEMENT_SOURCE = "ls:t1471:1m"
L1_SUPPLEMENT_COLUMNS: tuple[str, ...] = (
    "trading_date",
    "symbol",
    "ts_hms",
    "offerho1",
    "bidho1",
    "offerrem1",
    "bidrem1",
    "preoffercha1",
    "prebidcha1",
    "totofferrem",
    "totbidrem",
    "totsun",
    "close",
    "source",
    "fetched_at",
)
_NUMERIC_COLUMNS: tuple[str, ...] = L1_SUPPLEMENT_COLUMNS[3:13]
_VENDOR_OK_RSP_CD = "00000"


def _now_seoul() -> datetime:
    return datetime.now(SEOUL)


def build_l1_supplement_frame(
    rows_by_symbol: Mapping[str, Sequence[Mapping[str, Any]]],
    trading_date: str,
    fetched_at: datetime,
) -> pd.DataFrame:
    """Normalize raw t1471 slices into the supplement schema inside the aftermarket window.

    Args:
        rows_by_symbol: Vendor ``t1471OutBlock1`` rows keyed by zero-padded 6-char symbol.
        trading_date: ISO date stamped on every row.
        fetched_at: Aware fetch instant, stored as ISO text.

    Returns:
        Frame with exactly ``L1_SUPPLEMENT_COLUMNS``, sorted by (symbol, ts_hms), one row per (symbol, ts_hms).
    """
    floor = int(NXT_AFTERMARKET_HOUR_FLOOR)
    ceil = int(NXT_AFTERMARKET_HOUR_CEIL)
    fetched = fetched_at.isoformat()
    records: list[dict[str, Any]] = []
    for symbol, rows in rows_by_symbol.items():
        for row in rows:
            ts_hms = int(row["time"])
            if not floor <= ts_hms <= ceil:
                continue
            record: dict[str, Any] = {
                "trading_date": trading_date,
                "symbol": symbol,
                "ts_hms": ts_hms,
                "source": L1_SUPPLEMENT_SOURCE,
                "fetched_at": fetched,
            }
            record.update({column: row.get(column) for column in _NUMERIC_COLUMNS})
            records.append(record)
    frame = pd.DataFrame(records, columns=list(L1_SUPPLEMENT_COLUMNS))
    if frame.empty:
        return frame
    for column in _NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["ts_hms"] = frame["ts_hms"].astype("int64")
    frame = frame.sort_values(["symbol", "ts_hms"], kind="stable")
    frame = frame.drop_duplicates(subset=["symbol", "ts_hms"], keep="last")
    return frame.reset_index(drop=True)


async def _fetch_series(
    client: Any,
    session: Any,
    symbols: Sequence[str],
    deadline: datetime,
    now_clock: Callable[[], datetime],
) -> tuple[dict[str, list[Mapping[str, Any]]], int, int, int]:
    rows_by_symbol: dict[str, list[Mapping[str, Any]]] = {}
    ok = failed = skipped = 0
    for index, symbol in enumerate(symbols):
        if now_clock() >= deadline:
            skipped = len(symbols) - index
            break
        try:
            body = await client.get_orderbook_l1_series(session, symbol)
        except Exception:
            failed += 1
            continue
        rows = body.get("t1471OutBlock1") or []
        if str(body.get("rsp_cd", "")) != _VENDOR_OK_RSP_CD or not rows:
            failed += 1
            continue
        rows_by_symbol[symbol] = rows
        ok += 1
    return rows_by_symbol, ok, failed, skipped


async def _run_l1_supplement(
    snapshot_date: str,
    symbols: Sequence[str],
    *,
    client: Any,
    session: Any,
    not_before: datetime,
    deadline: datetime,
    sleep: Callable[[float], Awaitable[None]],
    now_clock: Callable[[], datetime],
) -> Path | None:
    target = orderbook_partition_path(snapshot_date, L1_SUPPLEMENT_SESSION)
    if target.exists():
        logger.info("[DATA] stage=aftermarket_l1_supplement status=SKIP reason=exists date=%s", snapshot_date)
        return target
    wait_seconds = (not_before - now_clock()).total_seconds()
    if wait_seconds > 0:
        await sleep(wait_seconds)
    rows_by_symbol, ok, failed, skipped = await _fetch_series(client, session, symbols, deadline, now_clock)
    frame = build_l1_supplement_frame(rows_by_symbol, snapshot_date, now_clock())
    logger.info(
        "[DATA] stage=aftermarket_l1_supplement date=%s symbols=%d ok=%d failed=%d skipped=%d rows=%d",
        snapshot_date,
        len(symbols),
        ok,
        failed,
        skipped,
        len(frame),
    )
    if frame.empty:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(frame, target)
    return target


async def run_l1_supplement(
    snapshot_date: str,
    symbols: Sequence[str],
    *,
    client: Any,
    session: Any,
    not_before: datetime,
    deadline: datetime,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now_clock: Callable[[], datetime] = _now_seoul,
) -> Path | None:
    """Fetch the t1471 L1 series for ``symbols`` and publish the supplement partition.

    Args:
        snapshot_date: ISO trading date.
        symbols: Symbols to request, in priority order.
        client: LS client exposing ``get_orderbook_l1_series``.
        session: Open HTTP session passed to the client.
        not_before: Earliest instant to start fetching.
        deadline: No new request is issued at or after this instant.
        sleep: Awaitable sleep used for the wait to ``not_before``.
        now_clock: Aware clock source.

    Returns:
        Partition path when written or already present, else None. Never raises except cancellation.
    """
    try:
        return await _run_l1_supplement(
            snapshot_date,
            symbols,
            client=client,
            session=session,
            not_before=not_before,
            deadline=deadline,
            sleep=sleep,
            now_clock=now_clock,
        )
    except Exception as exc:
        logger.warning(
            "[DATA] stage=aftermarket_l1_supplement status=FAIL date=%s error=%s",
            snapshot_date,
            type(exc).__name__,
        )
        return None


def read_l1_supplement_symbols(snapshot_date: str) -> frozenset[str]:
    """Return symbols whose supplement series reaches the NXT aftermarket ceiling.

    Args:
        snapshot_date: ISO trading date.

    Returns:
        Covered symbols; empty when the partition is missing or unreadable.
    """
    target = orderbook_partition_path(snapshot_date, L1_SUPPLEMENT_SESSION)
    if not target.exists():
        return frozenset()
    try:
        frame = pd.read_parquet(target, columns=["symbol", "ts_hms"])
    except Exception as exc:
        logger.warning(
            "[DATA] stage=aftermarket_l1_supplement status=READ_FAIL date=%s error=%s",
            snapshot_date,
            type(exc).__name__,
        )
        return frozenset()
    if frame.empty:
        return frozenset()
    latest = frame.groupby("symbol")["ts_hms"].max()
    return frozenset(str(symbol) for symbol in latest.index[latest == int(NXT_AFTERMARKET_HOUR_CEIL)])
