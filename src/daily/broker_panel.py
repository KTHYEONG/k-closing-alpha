"""Broker post-close daily panel captured in shadow mode and compared with the KRX row (no orders, no price_history writes)."""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any, Final

import aiohttp
import numpy as np
import pandas as pd

from src import settings
from src.api.dbsec.client import DB_MULTIPRICE_BATCH_MAX, DbsecApiClient
from src.api.kiwoom.client import KiwoomApiClient
from src.api.ls.client import LsApiClient
from src.data.capture_contracts import (
    SEOUL,
    CaptureContext,
    CaptureDataset,
    CapturedResponse,
    CaptureStatus,
    SessionClock,
)
from src.data.capture_store import CaptureStore
from src.data.capture_store import resolve_capture_root as _capture_root
from src.data.research_store import (
    read_research_partition,
    research_partition_path,
    write_research_partition,
)
from src.data.session_calendar import SessionKind, resolve_session_day
from src.tools.run_outcome import RUN_OUTCOME_DEGRADED, RUN_OUTCOME_OK, RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

BROKER_PANEL_DATASET: Final = "broker_daily_panel"
BROKER_COMPARE_DATASET: Final = "broker_daily_compare"
BROKER_VOLUME_DATASET: Final = "broker_daily_volume"

_JOB: Final = "broker_panel"
_FAILED: Final = "FAILED"
_KIWOOM_VENDOR: Final = "kiwoom"
_LS_VENDOR: Final = "ls"
_KIWOOM_ENDPOINT: Final = "ka10095"
_LS_ENDPOINT: Final = "t8407"
_MASTER_ENDPOINT: Final = "t8436"
_DB_VENDOR: Final = "db"
_DB_ENDPOINT: Final = "MULTIPRICE"
_DB_ROWS_KEY: Final = "Out"
_CAPTURE_REASON: Final = "broker-panel"
_KIWOOM_ROWS_KEY: Final = "atn_stk_infr"
_LS_ROWS_KEY: Final = "t8407OutBlock1"
_MASTER_ROWS_KEY: Final = "t8436OutBlock"
_LS_MARKETS: Final[Mapping[str, str]] = {"1": "KOSPI", "2": "KOSDAQ"}
_LS_ETF_GUBUN_STOCK: Final = "0"
# t8436 bu12gubun groups that KRX daily stock rows (stk/ksq_bydd_trd) carry; an empty or unknown group
# (e.g. listed public funds) is not a KRX stock-daily issue and never enters the panel from the master.
_LS_STOCK_DAILY_GROUPS: Final[frozenset[str]] = frozenset({"01", "03", "04", "06", "10", "12", "14"})
_VENDOR_FAILURES: Final = (RuntimeError, ValueError, aiohttp.ClientError, TimeoutError)


class PanelStatus(StrEnum):
    CONFIRMED = "CONFIRMED"
    SINGLE_SOURCE = "SINGLE_SOURCE"
    CONFLICT = "CONFLICT"
    MISSING = "MISSING"


@dataclass(frozen=True)
class BrokerPanelSpec:
    capture_after_close: timedelta = timedelta(minutes=3)
    postclose_open_after_close: timedelta = timedelta(minutes=10)
    batch_size: int = 50
    min_confirmed_share: float = 0.98
    volume_rtol: float = 0.02
    value_rtol: float = 0.02
    # KST wall times: 20:00 is KRX_AFTERMARKET_HOUR_CEIL and kca aftermarket units end by 20:20; kca-tape-sweep starts 20:35.
    final_capture_from: time = time(20, 22)
    final_capture_until: time = time(20, 34)
    # DB MULTIPRICE is limited to 2 TPS on a shared 3/s quote scope; the 0.5 s gap keeps the capture under it.
    db_min_interval_s: float = 0.5


BROKER_PANEL_SPEC: Final = BrokerPanelSpec()

BROKER_PANEL_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "symbol",
    "market",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "ls_base",
    "db_base",
    "db_present",
    "volume",
    "trade_value_100m",
    "market_cap_100m",
    "kiwoom_present",
    "ls_present",
    "close_agree",
    "base_agree",
    "corporate_action_suspect",
    "panel_status",
    "kiwoom_cntr_tm",
    "kiwoom_received_at",
    "ls_received_at",
    "run_id",
)

BROKER_VOLUME_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "symbol",
    "volume",
    "trade_value_100m",
    "volume_source",
    "kiwoom_cntr_tm",
    "received_at",
    "run_id",
)


def _now() -> datetime:
    return datetime.now(SEOUL)


def _magnitude(raw: Any) -> float | None:
    """Parse a vendor number, dropping its sign; blank or non-finite values map to None."""
    text = "" if raw is None else str(raw).strip()
    if not text:
        return None
    try:
        value = abs(float(text))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_kiwoom_row(row: Mapping[str, Any]) -> dict[str, float | str | None]:
    """Map one ka10095 row to panel units: absolute KRW prices, shares, and 100-million KRW amounts."""
    close = _magnitude(row.get("close_pric"))
    stock_count = _magnitude(row.get("stkcnt"))
    market_cap = None if close is None or stock_count is None else stock_count * 1000 * close / 1e8
    trade_value = _magnitude(row.get("trde_prica"))
    cntr_tm = str(row.get("cntr_tm") or "").strip() or None
    return {
        "open": _magnitude(row.get("open_pric")),
        "high": _magnitude(row.get("high_pric")),
        "low": _magnitude(row.get("low_pric")),
        "close": close,
        "prev_close": _magnitude(row.get("base_pric")),
        "volume": _magnitude(row.get("trde_qty")),
        "trade_value_100m": None if trade_value is None else trade_value / 100,
        "market_cap_100m": market_cap,
        "cntr_tm": cntr_tm,
    }


def parse_ls_row(row: Mapping[str, Any]) -> dict[str, float | str | None]:
    """Map one t8407 row to panel units; jnilclose is a diagnostic only (the base comes from Kiwoom in part 1)."""
    trade_value = _magnitude(row.get("value"))
    return {
        "open": _magnitude(row.get("open")),
        "high": _magnitude(row.get("high")),
        "low": _magnitude(row.get("low")),
        "close": _magnitude(row.get("price")),
        "volume": _magnitude(row.get("volume")),
        "trade_value_100m": None if trade_value is None else trade_value / 100,
        "jnilclose": _magnitude(row.get("jnilclose")),
    }


def parse_db_row(row: Mapping[str, Any]) -> dict[str, float | str | None]:
    """Map one MULTIPRICE row to panel units; Sdpr is the DB base (prior close) and carries no volume."""
    return {
        "open": _magnitude(row.get("Oprc")),
        "high": _magnitude(row.get("Hprc")),
        "low": _magnitude(row.get("Lprc")),
        "close": _magnitude(row.get("Prpr")),
        "prev_close": _magnitude(row.get("Sdpr")),
    }


def capture_window(clock: SessionClock, spec: BrokerPanelSpec = BROKER_PANEL_SPEC) -> tuple[datetime, datetime]:
    """Return the capture interval [close + capture_after_close, close + postclose_open_after_close)."""
    return clock.close_at + spec.capture_after_close, clock.close_at + spec.postclose_open_after_close


def _or_nan(value: Any) -> Any:
    return np.nan if value is None else value


def build_broker_panel(
    trading_day: date,
    universe: pd.DataFrame,
    kiwoom: Mapping[str, dict[str, Any]],
    db: Mapping[str, dict[str, Any]],
    ls: Mapping[str, dict[str, Any]],
    *,
    run_id: str,
    ls_base: Mapping[str, float] | None = None,
    spec: BrokerPanelSpec = BROKER_PANEL_SPEC,
) -> pd.DataFrame:
    """Build one row per universe symbol from the parsed vendor rows, with per-row source provenance.

    Args:
        trading_day: Trading date stamped on every row.
        universe: Columns symbol, market and close (previous price_history close, for the corporate-action suspect test).
        kiwoom: Parsed Kiwoom rows keyed by symbol (see parse_kiwoom_row, plus received_at). Primary for prices and volume.
        db: Parsed DB MULTIPRICE rows keyed by symbol (see parse_db_row, plus received_at); the second close and base.
        ls: Parsed LS t8407 rows keyed by symbol (see parse_ls_row, plus received_at); fills symbols DB did not resolve.
        run_id: Capture run identifier.
        ls_base: Second base keyed by symbol (t8436 recprice), used only when DB has no base; None leaves it unknown.
        spec: Panel thresholds; the row build does not apply them.

    Returns:
        Frame with BROKER_PANEL_COLUMNS. Symbols no source returned are MISSING with NaN prices. A row without Kiwoom
        is never CONFIRMED; its DB/LS values are evidence only.
    """
    day = pd.Timestamp(trading_day).normalize()
    records: list[dict[str, Any]] = []
    for symbol, market, hist_close in zip(
        universe["symbol"].astype(str), universe["market"], universe["close"], strict=True
    ):
        k = kiwoom.get(symbol)
        d = db.get(symbol)
        l_row = ls.get(symbol)
        kiwoom_close = None if k is None else k.get("close")
        if k is not None:
            second = d if d is not None else l_row
            second_close = None if second is None else second.get("close")
            if kiwoom_close is None or second_close is None:
                close_agree: Any = pd.NA
                status = PanelStatus.SINGLE_SOURCE
            else:
                close_agree = bool(kiwoom_close == second_close)
                status = PanelStatus.CONFIRMED if close_agree else PanelStatus.CONFLICT
        else:
            close_agree = pd.NA
            db_close = None if d is None else d.get("close")
            ls_close = None if l_row is None else l_row.get("close")
            if d is not None and l_row is not None and db_close is not None and ls_close is not None and db_close != ls_close:
                status = PanelStatus.CONFLICT
            elif d is not None or l_row is not None:
                status = PanelStatus.SINGLE_SOURCE
            else:
                status = PanelStatus.MISSING
        primary = k if k is not None else (l_row if l_row is not None else d)
        prev_close = None if k is None else k.get("prev_close")
        db_base = None if d is None else d.get("prev_close")
        ls_base_value = None if ls_base is None else ls_base.get(symbol)
        base_ref = db_base if db_base is not None else ls_base_value
        base_agree: Any = pd.NA if prev_close is None or base_ref is None else bool(prev_close == base_ref)
        suspect = prev_close is not None and not pd.isna(hist_close) and float(prev_close) != float(hist_close)
        records.append(
            {
                "date": day,
                "symbol": symbol,
                "market": market,
                "open": _or_nan(None if primary is None else primary.get("open")),
                "high": _or_nan(None if primary is None else primary.get("high")),
                "low": _or_nan(None if primary is None else primary.get("low")),
                "close": _or_nan(None if primary is None else primary.get("close")),
                "prev_close": _or_nan(prev_close),
                "ls_base": _or_nan(ls_base_value),
                "db_base": _or_nan(db_base),
                "db_present": d is not None,
                "volume": _or_nan(None if primary is None else primary.get("volume")),
                "trade_value_100m": _or_nan(None if primary is None else primary.get("trade_value_100m")),
                "market_cap_100m": _or_nan(None if k is None else k.get("market_cap_100m")),
                "kiwoom_present": k is not None,
                "ls_present": l_row is not None,
                "close_agree": close_agree,
                "base_agree": base_agree,
                "corporate_action_suspect": bool(suspect),
                "panel_status": status.value,
                "kiwoom_cntr_tm": None if k is None else k.get("cntr_tm"),
                "kiwoom_received_at": None if k is None else k.get("received_at"),
                "ls_received_at": None if l_row is None else l_row.get("received_at"),
                "run_id": run_id,
            }
        )
    frame = pd.DataFrame.from_records(records, columns=list(BROKER_PANEL_COLUMNS))
    for column in ("kiwoom_present", "ls_present", "db_present", "corporate_action_suspect"):
        frame[column] = frame[column].astype(bool)
    frame["close_agree"] = frame["close_agree"].astype("boolean")
    frame["base_agree"] = frame["base_agree"].astype("boolean")
    return frame


def _count_status(frame: pd.DataFrame, status: PanelStatus) -> int:
    return int((frame["panel_status"] == status.value).sum())


def _count_base(frame: pd.DataFrame, agree: bool) -> int:
    return int((frame["base_agree"].dropna().astype(bool) == agree).sum())


def _confirmed_share(frame: pd.DataFrame) -> float:
    return _count_status(frame, PanelStatus.CONFIRMED) / len(frame) if len(frame) else 0.0


def _rate(values: Any) -> float | None:
    series = pd.Series(values).dropna()
    return float(series.astype(float).mean()) if len(series) else None


def _quantile(values: Any, q: float) -> float | None:
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    return float(series.quantile(q)) if len(series) else None


def _equal(left: pd.Series, right: pd.Series) -> pd.Series:
    result = pd.Series(pd.NA, index=left.index, dtype="boolean")
    known = left.notna() & right.notna()
    result[known] = (left[known] == right[known]).astype(bool)
    return result


def _relative(broker: pd.Series, krx: pd.Series) -> pd.Series:
    return (broker - krx).abs() / krx.clip(lower=1)


def compare_with_krx(
    trading_day: date,
    krx_rows: pd.DataFrame,
    *,
    spec: BrokerPanelSpec = BROKER_PANEL_SPEC,
) -> dict[str, Any] | None:
    """Compare one KRX-normalized day with the stored broker partition and publish the comparison once.

    Args:
        trading_day: Trading date of krx_rows.
        krx_rows: KRX-normalized raw rows (not adjusted) with symbol, prev_close, OHLC, volume, trade_value_100m, market_cap_100m.
        spec: Tolerances for the within-rtol shares.

    Returns:
        Summary dict, or None when the broker partition is absent or the compare partition already exists.
        Parity gaps never raise; they are evidence.
    """
    iso = trading_day.isoformat()
    if not research_partition_path(BROKER_PANEL_DATASET, iso).exists():
        return None
    if research_partition_path(BROKER_COMPARE_DATASET, iso).exists():
        return None
    broker = read_research_partition(BROKER_PANEL_DATASET, iso).set_index("symbol")
    krx = krx_rows.assign(symbol=krx_rows["symbol"].astype(str)).set_index("symbol")
    index = krx.index.union(broker.index)
    k = krx.reindex(index)
    b = broker.reindex(index)
    in_krx = pd.Series(index.isin(krx.index), index=index)
    in_broker = pd.Series(index.isin(broker.index), index=index)
    both = in_krx & in_broker
    confirmed = both & (b["panel_status"] == PanelStatus.CONFIRMED.value)
    volume_rel = _relative(b["volume"].astype(float), k["volume"].astype(float))
    value_rel = _relative(b["trade_value_100m"].astype(float), k["trade_value_100m"].astype(float))
    mcap_rel = _relative(b["market_cap_100m"].astype(float), k["market_cap_100m"].astype(float))
    frame = pd.DataFrame(
        {
            "in_krx": in_krx.to_numpy(),
            "in_broker": in_broker.to_numpy(),
            "panel_status": b["panel_status"].to_numpy(),
            "base_eq": _equal(b["prev_close"], k["prev_close"]).to_numpy(),
            "close_eq": _equal(b["close"], k["close"]).to_numpy(),
            "open_eq": _equal(b["open"], k["open"]).to_numpy(),
            "high_eq": _equal(b["high"], k["high"]).to_numpy(),
            "low_eq": _equal(b["low"], k["low"]).to_numpy(),
            "volume_rel": volume_rel.to_numpy(),
            "value_rel": value_rel.to_numpy(),
            "mcap_rel": mcap_rel.to_numpy(),
        },
        index=pd.Index(index, name="symbol"),
    ).reset_index()
    summary: dict[str, Any] = {
        "n_krx": int(in_krx.sum()),
        "n_broker": int(in_broker.sum()),
        "krx_only": int((in_krx & ~in_broker).sum()),
        "broker_only": int((~in_krx & in_broker).sum()),
        "base_eq_rate": _rate(frame.loc[both.to_numpy(), "base_eq"]),
        "close_eq_rate_all": _rate(frame.loc[both.to_numpy(), "close_eq"]),
        "close_eq_rate_confirmed": _rate(frame.loc[confirmed.to_numpy(), "close_eq"]),
        "open_eq_rate": _rate(frame.loc[both.to_numpy(), "open_eq"]),
        "high_eq_rate": _rate(frame.loc[both.to_numpy(), "high_eq"]),
        "low_eq_rate": _rate(frame.loc[both.to_numpy(), "low_eq"]),
        "volume_rel_p50": _quantile(volume_rel[both], 0.50),
        "volume_rel_p99": _quantile(volume_rel[both], 0.99),
        "value_rel_p50": _quantile(value_rel[both], 0.50),
        "value_rel_p99": _quantile(value_rel[both], 0.99),
        "mcap_rel_p99": _quantile(mcap_rel[both], 0.99),
        "share_within_volume_rtol": _rate(volume_rel[both] <= spec.volume_rtol),
        "share_within_value_rtol": _rate(value_rel[both] <= spec.value_rtol),
        "corporate_action_suspects": int(broker["corporate_action_suspect"].astype(bool).sum()),
    }
    frame["date"] = pd.Timestamp(trading_day)
    write_research_partition(frame, BROKER_COMPARE_DATASET, iso, overwrite=False)
    logger.info(
        "[DATA] stage=broker_panel_compare date=%s base_eq=%s close_eq=%s volume_p99=%s value_p99=%s "
        "krx_only=%d broker_only=%d suspects=%d",
        iso,
        summary["base_eq_rate"],
        summary["close_eq_rate_all"],
        summary["volume_rel_p99"],
        summary["value_rel_p99"],
        summary["krx_only"],
        summary["broker_only"],
        summary["corporate_action_suspects"],
    )
    return summary


@dataclass
class _CaptureTally:
    kiwoom_bad_date: int = 0
    failed_batches: int = 0
    ls_calls: int = 0
    stop_reason: str = ""


def _persist(
    store: CaptureStore,
    *,
    trading_day: date,
    run_id: str,
    vendor: str,
    endpoint: str,
    started: datetime,
    received: datetime,
    payload: dict[str, Any],
    page_index: int,
) -> None:
    store.append_response(
        CapturedResponse(
            context=CaptureContext(
                trading_date=trading_day,
                run_id=run_id,
                dataset=CaptureDataset.PRICE,
                vendor=vendor,
                endpoint=endpoint,
                symbol=None,
                venue="KRX",
                session="regular",
                capture_reason=_CAPTURE_REASON,
                cohort_id=None,
                scheduled_at=None,
            ),
            request_started_at=started,
            received_at=received,
            payload=payload,
            status=CaptureStatus.COMPLETE,
            source_timestamp=None,
            source_published_at=None,
            page_index=page_index,
            attempt_index=0,
            continuation={},
            error_type=None,
        )
    )


def _batches(symbols: Sequence[str], size: int) -> list[list[str]]:
    return [list(symbols[i : i + size]) for i in range(0, len(symbols), size)]


async def _capture_kiwoom(
    client: Any,
    session: aiohttp.ClientSession,
    symbols: Sequence[str],
    *,
    store: CaptureStore,
    trading_day: date,
    run_id: str,
    batch_size: int,
    window_end: datetime,
    clock: Callable[[], datetime],
    tally: _CaptureTally,
) -> dict[str, dict[str, Any]]:
    expected_dt = trading_day.strftime("%Y%m%d")
    parsed: dict[str, dict[str, Any]] = {}
    for batch_no, batch in enumerate(_batches(symbols, batch_size)):
        if clock() >= window_end:
            tally.stop_reason = "window_closed"
            break
        started = clock()
        try:
            rows = await client.get_stock_info_batch(session, batch)
        except _VENDOR_FAILURES as exc:
            tally.failed_batches += 1
            logger.warning(
                "[DATA] stage=broker_panel_batch status=FAILED vendor=%s first=%s error=%s",
                _KIWOOM_VENDOR,
                batch[0],
                type(exc).__name__,
            )
            continue
        received = clock()
        _persist(
            store,
            trading_day=trading_day,
            run_id=run_id,
            vendor=_KIWOOM_VENDOR,
            endpoint=_KIWOOM_ENDPOINT,
            started=started,
            received=received,
            payload={_KIWOOM_ROWS_KEY: rows},
            page_index=batch_no,
        )
        for row in rows:
            if str(row.get("dt", "")).strip() != expected_dt:
                tally.kiwoom_bad_date += 1
                continue
            symbol = str(row.get("stk_cd", "")).strip()
            parsed[symbol] = {**parse_kiwoom_row(row), "received_at": received}
    return parsed


async def _capture_ls(
    client: Any,
    session: aiohttp.ClientSession,
    symbols: Sequence[str],
    *,
    store: CaptureStore,
    trading_day: date,
    run_id: str,
    batch_size: int,
    window_end: datetime,
    clock: Callable[[], datetime],
    tally: _CaptureTally,
) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for batch_no, batch in enumerate(_batches(symbols, batch_size)):
        if clock() >= window_end:
            tally.stop_reason = "window_closed"
            break
        started = clock()
        tally.ls_calls += 1
        try:
            rows = await client.get_multi_quotes(session, batch)
        except _VENDOR_FAILURES as exc:
            tally.failed_batches += 1
            logger.warning(
                "[DATA] stage=broker_panel_batch status=FAILED vendor=%s first=%s error=%s",
                _LS_VENDOR,
                batch[0],
                type(exc).__name__,
            )
            continue
        received = clock()
        _persist(
            store,
            trading_day=trading_day,
            run_id=run_id,
            vendor=_LS_VENDOR,
            endpoint=_LS_ENDPOINT,
            started=started,
            received=received,
            payload={_LS_ROWS_KEY: rows},
            page_index=batch_no,
        )
        for row in rows:
            symbol = str(row.get("shcode", "")).strip()
            parsed[symbol] = {**parse_ls_row(row), "received_at": received}
    return parsed


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _resolved_by_kiwoom_and_db(kiwoom_row: dict[str, Any] | None, db_row: dict[str, Any] | None) -> bool:
    if kiwoom_row is None or db_row is None:
        return False
    close = kiwoom_row.get("close")
    return close is not None and close == db_row.get("close")


async def _capture_db(
    client: Any,
    session: aiohttp.ClientSession,
    symbols: Sequence[str],
    *,
    store: CaptureStore,
    trading_day: date,
    run_id: str,
    batch_size: int,
    window_end: datetime,
    clock: Callable[[], datetime],
    tally: _CaptureTally,
) -> dict[str, dict[str, Any]]:
    parsed: dict[str, dict[str, Any]] = {}
    for batch_no, batch in enumerate(_batches(symbols, batch_size)):
        if clock() >= window_end:
            tally.stop_reason = "window_closed"
            break
        if batch_no:
            await _pause(BROKER_PANEL_SPEC.db_min_interval_s)
        started = clock()
        try:
            rows = await client.get_multi_price(session, batch)
        except _VENDOR_FAILURES as exc:
            tally.failed_batches += 1
            logger.warning(
                "[DATA] stage=broker_panel_batch status=FAILED vendor=%s first=%s error=%s",
                _DB_VENDOR,
                batch[0],
                type(exc).__name__,
            )
            continue
        received = clock()
        _persist(
            store,
            trading_day=trading_day,
            run_id=run_id,
            vendor=_DB_VENDOR,
            endpoint=_DB_ENDPOINT,
            started=started,
            received=received,
            payload={_DB_ROWS_KEY: rows},
            page_index=batch_no,
        )
        for row in rows:
            symbol = str(row.get("Iscd", "")).strip()
            parsed[symbol] = {**parse_db_row(row), "received_at": received}
    return parsed


def _load_universe(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=["date", "symbol", "market", "close"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = frame["symbol"].astype(str)
    latest = frame["date"].max()
    latest_rows = frame.loc[frame["date"] == latest, ["symbol", "market", "close"]]
    return latest_rows.drop_duplicates("symbol").reset_index(drop=True)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _master_stocks(master: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Keep KOSPI/KOSDAQ non-ETF t8436 rows whose security group is a KRX stock-daily group, keyed by symbol."""
    return {
        _text(row.get("shcode")): row
        for row in master
        if _text(row.get("gubun")) in _LS_MARKETS
        and _text(row.get("etfgubun")) == _LS_ETF_GUBUN_STOCK
        and _text(row.get("bu12gubun")) in _LS_STOCK_DAILY_GROUPS
    }


def _build_universe(history: pd.DataFrame, master: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Union the price_history latest-date symbols with the t8436 stock master so new listings enter the panel.

    Args:
        history: Latest-date rows with columns symbol, market and close.
        master: t8436 rows; an empty master returns history unchanged so a vendor failure cannot shrink the panel.

    Returns:
        Frame with columns symbol, market and close, sorted by symbol and unique. Market follows the master when
        the symbol is a master stock; close is NaN for symbols absent from history.
    """
    if not master:
        return history
    stocks = _master_stocks(master)
    markets = {symbol: _LS_MARKETS[_text(row.get("gubun"))] for symbol, row in stocks.items()}
    known = history.assign(symbol=history["symbol"].astype(str))
    known = known.assign(market=[markets.get(s, m) for s, m in zip(known["symbol"], known["market"], strict=True)])
    added = sorted(set(markets) - set(known["symbol"]))
    new_rows = pd.DataFrame(
        {"symbol": added, "market": [markets[s] for s in added], "close": np.nan},
    )
    combined = pd.concat([known[["symbol", "market", "close"]], new_rows], ignore_index=True)
    return combined.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)


async def _capture_master(
    client: Any,
    session: aiohttp.ClientSession,
    *,
    store: CaptureStore,
    trading_day: date,
    run_id: str,
    clock: Callable[[], datetime],
    tally: _CaptureTally,
) -> list[dict[str, Any]]:
    started = clock()
    try:
        rows = await client.get_stock_master(session)
    except _VENDOR_FAILURES as exc:
        tally.failed_batches += 1
        logger.warning("[DATA] stage=broker_panel_master status=FAILED error=%s", type(exc).__name__)
        return []
    _persist(
        store,
        trading_day=trading_day,
        run_id=run_id,
        vendor=_LS_VENDOR,
        endpoint=_MASTER_ENDPOINT,
        started=started,
        received=clock(),
        payload={_MASTER_ROWS_KEY: rows},
        page_index=0,
    )
    return list(rows)


async def run_broker_panel(
    *,
    now: datetime | None = None,
    kiwoom: Any | None = None,
    ls: Any | None = None,
    db: Any | None = None,
    history_path: Path | None = None,
    on_outcome: Callable[..., Any] | None = None,
) -> str:
    """Capture the broker post-close panel for today's session and publish it atomically.

    Args:
        now: Aware instant of the run; None selects the KST wall clock.
        kiwoom: Kiwoom client; None builds one.
        ls: LS client; None builds one.
        db: DB client; None builds one.
        history_path: price_history parquet read for the universe; None selects the configured path.
        on_outcome: Run outcome recorder.

    Returns:
        OK, DEGRADED, SKIPPED or FAILED. FAILED means both vendors returned no rows; nothing is written.

    Raises:
        OSError: Raw capture or partition persistence failed; the run stops rather than publish partial evidence.
    """
    moment = _now() if now is None else (now if now.tzinfo is not None else now.replace(tzinfo=SEOUL))
    moment = moment.astimezone(SEOUL)
    today = moment.date()
    run_date = today.isoformat()
    day = resolve_session_day(today)

    def _skip(reason: str) -> str:
        logger.info("[DATA] stage=broker_panel status=SKIP reason=%s date=%s", reason, run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_SKIPPED, run_date=run_date, reason=reason)
        return RUN_OUTCOME_SKIPPED

    if day.kind in (SessionKind.CLOSED, SessionKind.UNKNOWN) or day.clock is None:
        return _skip("non_trading_day")
    window_start, window_end = capture_window(day.clock)
    if moment < window_start:
        return _skip("before_window")
    if moment >= window_end:
        return _skip("after_window")

    panel_path = research_partition_path(BROKER_PANEL_DATASET, run_date)
    if panel_path.exists() and _confirmed_share(read_research_partition(BROKER_PANEL_DATASET, run_date)) >= (
        BROKER_PANEL_SPEC.min_confirmed_share
    ):
        return _skip("already_captured")

    clock: Callable[[], datetime] = _now if now is None else (lambda: moment)
    started_mono = monotonic()
    history = _load_universe(Path(settings.PRICE_HISTORY_PARQUET_PATH if history_path is None else history_path))
    run_id = f"broker-panel-{run_date}-{uuid.uuid4().hex[:8]}"
    store = CaptureStore(_capture_root())
    kiwoom_client = KiwoomApiClient() if kiwoom is None else kiwoom
    ls_client = LsApiClient() if ls is None else ls
    db_client = DbsecApiClient() if db is None else db
    tally = _CaptureTally()
    batch_size = BROKER_PANEL_SPEC.batch_size
    async with aiohttp.ClientSession() as session:
        master = await _capture_master(
            ls_client,
            session,
            store=store,
            trading_day=day.trading_date,
            run_id=run_id,
            clock=clock,
            tally=tally,
        )
        universe = _build_universe(history, master)
        symbols = list(universe["symbol"])
        kiwoom_rows = await _capture_kiwoom(
            kiwoom_client,
            session,
            symbols,
            store=store,
            trading_day=day.trading_date,
            run_id=run_id,
            batch_size=batch_size,
            window_end=window_end,
            clock=clock,
            tally=tally,
        )
        db_rows = await _capture_db(
            db_client,
            session,
            symbols,
            store=store,
            trading_day=day.trading_date,
            run_id=run_id,
            batch_size=DB_MULTIPRICE_BATCH_MAX,
            window_end=window_end,
            clock=clock,
            tally=tally,
        )
        unresolved = [s for s in symbols if not _resolved_by_kiwoom_and_db(kiwoom_rows.get(s), db_rows.get(s))]
        ls_rows = await _capture_ls(
            ls_client,
            session,
            unresolved,
            store=store,
            trading_day=day.trading_date,
            run_id=run_id,
            batch_size=batch_size,
            window_end=window_end,
            clock=clock,
            tally=tally,
        )
    if not kiwoom_rows and not db_rows and not ls_rows:
        logger.error("[DATA] stage=broker_panel status=FAILED reason=both_sources_absent date=%s", run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_DEGRADED, run_date=run_date, reason="both_sources_absent")
        return _FAILED

    ls_base = {symbol: base for symbol, row in _master_stocks(master).items() if (base := _magnitude(row.get("recprice"))) is not None}
    frame = build_broker_panel(day.trading_date, universe, kiwoom_rows, db_rows, ls_rows, run_id=run_id, ls_base=ls_base)
    confirmed = _count_status(frame, PanelStatus.CONFIRMED)
    partition = research_partition_path(BROKER_PANEL_DATASET, run_date)
    overwrite = False
    if partition.exists():
        existing = read_research_partition(BROKER_PANEL_DATASET, run_date)
        existing_confirmed = int((existing["panel_status"] == PanelStatus.CONFIRMED.value).sum())
        if existing_confirmed >= confirmed:
            logger.info("[DATA] stage=broker_panel status=SKIP reason=already_captured date=%s", run_date)
            if on_outcome is not None:
                on_outcome(RUN_OUTCOME_SKIPPED, run_date=run_date, reason="already_captured")
            return RUN_OUTCOME_SKIPPED
        overwrite = True
    write_research_partition(frame, BROKER_PANEL_DATASET, run_date, overwrite=overwrite)

    rows_total = len(frame)
    outcome, reason = RUN_OUTCOME_OK, ""
    if _confirmed_share(frame) < BROKER_PANEL_SPEC.min_confirmed_share:
        outcome, reason = RUN_OUTCOME_DEGRADED, "confirmed_share_below_min"
    single = _count_status(frame, PanelStatus.SINGLE_SOURCE)
    conflict = _count_status(frame, PanelStatus.CONFLICT)
    missing = _count_status(frame, PanelStatus.MISSING)
    metrics: dict[str, Any] = {
        "rows": rows_total,
        "confirmed": confirmed,
        "single": single,
        "conflict": conflict,
        "missing": missing,
        "base_agree": _count_base(frame, True),
        "base_disagree": _count_base(frame, False),
        "new_symbols": int((~universe["symbol"].isin(history["symbol"])).sum()),
        "master_rows": len(master),
        "ls_fill_calls": tally.ls_calls,
        "kiwoom_bad_date": tally.kiwoom_bad_date,
        "failed_batches": tally.failed_batches,
        "corporate_action_suspect": int(frame["corporate_action_suspect"].sum()),
        "stop_reason": tally.stop_reason,
        "elapsed_s": round(monotonic() - started_mono, 3),
    }
    logger.info(
        "[DATA] stage=broker_panel status=%s date=%s rows=%d confirmed=%d single=%d conflict=%d missing=%d",
        outcome,
        run_date,
        rows_total,
        confirmed,
        single,
        conflict,
        missing,
    )
    if on_outcome is not None:
        on_outcome(outcome, run_date=run_date, reason=reason, metrics=metrics)
    return outcome


def _volume_targets(panel: pd.DataFrame) -> list[str]:
    sourced = panel["kiwoom_present"].astype(bool) | panel["ls_present"].astype(bool)
    return [str(symbol) for symbol in panel.loc[sourced, "symbol"]]


def _volume_frame(
    trading_day: date,
    targets: Sequence[str],
    kiwoom: Mapping[str, dict[str, Any]],
    ls: Mapping[str, dict[str, Any]],
    *,
    run_id: str,
) -> pd.DataFrame:
    day = pd.Timestamp(trading_day).normalize()
    records: list[dict[str, Any]] = []
    for symbol in targets:
        k = kiwoom.get(symbol)
        l_row = ls.get(symbol)
        if k is not None:
            source, row, cntr = _KIWOOM_VENDOR, k, k.get("cntr_tm")
        elif l_row is not None:
            source, row, cntr = _LS_VENDOR, l_row, None
        else:
            continue
        records.append(
            {
                "date": day,
                "symbol": symbol,
                "volume": _or_nan(row.get("volume")),
                "trade_value_100m": _or_nan(row.get("trade_value_100m")),
                "volume_source": source,
                "kiwoom_cntr_tm": cntr,
                "received_at": row.get("received_at"),
                "run_id": run_id,
            }
        )
    return pd.DataFrame.from_records(records, columns=list(BROKER_VOLUME_COLUMNS))


async def _capture_volume(
    kiwoom_client: Any,
    ls_client: Any,
    targets: Sequence[str],
    *,
    store: CaptureStore,
    trading_day: date,
    run_id: str,
    window_end: datetime,
    clock: Callable[[], datetime],
    tally: _CaptureTally,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    batch_size = BROKER_PANEL_SPEC.batch_size
    async with aiohttp.ClientSession() as session:
        kiwoom_rows = await _capture_kiwoom(
            kiwoom_client,
            session,
            targets,
            store=store,
            trading_day=trading_day,
            run_id=run_id,
            batch_size=batch_size,
            window_end=window_end,
            clock=clock,
            tally=tally,
        )
        missing = [symbol for symbol in targets if symbol not in kiwoom_rows]
        ls_rows = await _capture_ls(
            ls_client,
            session,
            missing,
            store=store,
            trading_day=trading_day,
            run_id=run_id,
            batch_size=batch_size,
            window_end=window_end,
            clock=clock,
            tally=tally,
        )
    return kiwoom_rows, ls_rows


def run_broker_volume(
    *,
    now: datetime | None = None,
    kiwoom: Any | None = None,
    ls: Any | None = None,
    on_outcome: Callable[..., Any] | None = None,
) -> str:
    """Capture the aftermarket-inclusive full-day volume and value for today's panel symbols, once.

    Args:
        now: Aware instant of the run; None selects the KST wall clock.
        kiwoom: Kiwoom client; None builds one.
        ls: LS client; None builds one.
        on_outcome: Run outcome recorder.

    Returns:
        OK, DEGRADED, SKIPPED or FAILED. FAILED means both vendors returned no rows; nothing is written.
        The panel partition is never touched.

    Raises:
        OSError: Raw capture or partition persistence failed; the run stops rather than publish partial evidence.
    """
    moment = _now() if now is None else (now if now.tzinfo is not None else now.replace(tzinfo=SEOUL))
    moment = moment.astimezone(SEOUL)
    today = moment.date()
    run_date = today.isoformat()
    day = resolve_session_day(today)
    spec = BROKER_PANEL_SPEC

    def _skip(reason: str) -> str:
        logger.info("[DATA] stage=broker_volume status=SKIP reason=%s date=%s", reason, run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_SKIPPED, run_date=run_date, reason=reason)
        return RUN_OUTCOME_SKIPPED

    if day.kind in (SessionKind.CLOSED, SessionKind.UNKNOWN) or day.clock is None:
        return _skip("non_trading_day")
    if not spec.final_capture_from <= moment.time() < spec.final_capture_until:
        return _skip("outside_window")
    if not research_partition_path(BROKER_PANEL_DATASET, run_date).exists():
        return _skip("no_panel")
    targets = _volume_targets(read_research_partition(BROKER_PANEL_DATASET, run_date))
    volume_exists = research_partition_path(BROKER_VOLUME_DATASET, run_date).exists()
    existing = read_research_partition(BROKER_VOLUME_DATASET, run_date) if volume_exists else None
    if existing is not None and set(targets) <= set(existing["symbol"].astype(str)):
        return _skip("already_captured")

    clock: Callable[[], datetime] = _now if now is None else (lambda: moment)
    started_mono = monotonic()
    run_id = f"broker-volume-{run_date}-{uuid.uuid4().hex[:8]}"
    tally = _CaptureTally()
    kiwoom_client = KiwoomApiClient() if kiwoom is None else kiwoom
    ls_client = LsApiClient() if ls is None else ls
    kiwoom_rows, ls_rows = asyncio.run(
        _capture_volume(
            kiwoom_client,
            ls_client,
            targets,
            store=CaptureStore(_capture_root()),
            trading_day=day.trading_date,
            run_id=run_id,
            window_end=datetime.combine(today, spec.final_capture_until, tzinfo=SEOUL),
            clock=clock,
            tally=tally,
        )
    )
    frame = _volume_frame(day.trading_date, targets, kiwoom_rows, ls_rows, run_id=run_id)
    if frame.empty:
        logger.error("[DATA] stage=broker_volume status=FAILED reason=both_sources_absent date=%s", run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_DEGRADED, run_date=run_date, reason="both_sources_absent")
        return _FAILED
    if existing is None or len(frame) > len(existing):
        write_research_partition(frame, BROKER_VOLUME_DATASET, run_date, overwrite=existing is not None)
        stored = frame
    else:
        stored = existing
    covered = set(stored["symbol"].astype(str))
    missing = sum(1 for symbol in targets if symbol not in covered)
    outcome, reason = (RUN_OUTCOME_DEGRADED, "volume_incomplete") if missing else (RUN_OUTCOME_OK, "")
    kiwoom_count = int((stored["volume_source"] == _KIWOOM_VENDOR).sum())
    ls_count = int((stored["volume_source"] == _LS_VENDOR).sum())
    metrics: dict[str, Any] = {
        "rows": len(stored),
        "kiwoom": kiwoom_count,
        "ls": ls_count,
        "missing": missing,
        "kiwoom_bad_date": tally.kiwoom_bad_date,
        "failed_batches": tally.failed_batches,
        "stop_reason": tally.stop_reason,
        "elapsed_s": round(monotonic() - started_mono, 3),
    }
    logger.info(
        "[DATA] stage=broker_volume status=%s date=%s rows=%d kiwoom=%d ls=%d missing=%d",
        outcome,
        run_date,
        len(stored),
        kiwoom_count,
        ls_count,
        missing,
    )
    if on_outcome is not None:
        on_outcome(outcome, run_date=run_date, reason=reason, metrics=metrics)
    return outcome


def main() -> None:
    """CLI entry: ``python -m src.daily.broker_panel``; exits 1 when both vendors returned no rows."""
    outcome = asyncio.run(run_broker_panel(on_outcome=partial(record_run_outcome, _JOB)))
    if outcome == _FAILED:
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
