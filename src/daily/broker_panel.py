"""Broker post-close daily panel captured in shadow mode and compared with the KRX row (no orders, no price_history writes)."""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any, Final

import aiohttp
import numpy as np
import pandas as pd

from src import settings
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

_JOB: Final = "broker_panel"
_FAILED: Final = "FAILED"
_KIWOOM_VENDOR: Final = "kiwoom"
_LS_VENDOR: Final = "ls"
_KIWOOM_ENDPOINT: Final = "ka10095"
_LS_ENDPOINT: Final = "t8407"
_CAPTURE_REASON: Final = "broker-panel"
_KIWOOM_ROWS_KEY: Final = "atn_stk_infr"
_LS_ROWS_KEY: Final = "t8407OutBlock1"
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


def capture_window(clock: SessionClock, spec: BrokerPanelSpec = BROKER_PANEL_SPEC) -> tuple[datetime, datetime]:
    """Return the capture interval [close + capture_after_close, close + postclose_open_after_close)."""
    return clock.close_at + spec.capture_after_close, clock.close_at + spec.postclose_open_after_close


def _or_nan(value: Any) -> Any:
    return np.nan if value is None else value


def build_broker_panel(
    trading_day: date,
    universe: pd.DataFrame,
    kiwoom: Mapping[str, dict[str, Any]],
    ls: Mapping[str, dict[str, Any]],
    *,
    run_id: str,
    spec: BrokerPanelSpec = BROKER_PANEL_SPEC,
) -> pd.DataFrame:
    """Build one row per universe symbol from the parsed vendor rows, with per-row source provenance.

    Args:
        trading_day: Trading date stamped on every row.
        universe: Columns symbol, market and close (previous price_history close, for the corporate-action suspect test).
        kiwoom: Parsed Kiwoom rows keyed by symbol (see parse_kiwoom_row, plus received_at).
        ls: Parsed LS rows keyed by symbol (see parse_ls_row, plus received_at).
        run_id: Capture run identifier.
        spec: Panel thresholds; the row build does not apply them.

    Returns:
        Frame with BROKER_PANEL_COLUMNS. Symbols no source returned are MISSING with NaN prices.
    """
    day = pd.Timestamp(trading_day).normalize()
    records: list[dict[str, Any]] = []
    for symbol, market, hist_close in zip(
        universe["symbol"].astype(str), universe["market"], universe["close"], strict=True
    ):
        k = kiwoom.get(symbol)
        l_row = ls.get(symbol)
        primary = k if k is not None else l_row
        kiwoom_close = None if k is None else k.get("close")
        ls_close = None if l_row is None else l_row.get("close")
        both = k is not None and l_row is not None
        if both:
            close_agree: Any = pd.NA if kiwoom_close is None or ls_close is None else bool(kiwoom_close == ls_close)
            status = PanelStatus.CONFIRMED if close_agree is True else PanelStatus.CONFLICT
        elif primary is not None:
            close_agree = pd.NA
            status = PanelStatus.SINGLE_SOURCE
        else:
            close_agree = pd.NA
            status = PanelStatus.MISSING
        prev_close = None if k is None else k.get("prev_close")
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
                "volume": _or_nan(None if primary is None else primary.get("volume")),
                "trade_value_100m": _or_nan(None if primary is None else primary.get("trade_value_100m")),
                "market_cap_100m": _or_nan(None if k is None else k.get("market_cap_100m")),
                "kiwoom_present": k is not None,
                "ls_present": l_row is not None,
                "close_agree": close_agree,
                "base_agree": pd.NA,
                "corporate_action_suspect": bool(suspect),
                "panel_status": status.value,
                "kiwoom_cntr_tm": None if k is None else k.get("cntr_tm"),
                "kiwoom_received_at": None if k is None else k.get("received_at"),
                "ls_received_at": None if l_row is None else l_row.get("received_at"),
                "run_id": run_id,
            }
        )
    frame = pd.DataFrame.from_records(records, columns=list(BROKER_PANEL_COLUMNS))
    for column in ("kiwoom_present", "ls_present", "corporate_action_suspect"):
        frame[column] = frame[column].astype(bool)
    frame["close_agree"] = frame["close_agree"].astype("boolean")
    frame["base_agree"] = frame["base_agree"].astype("boolean")
    return frame


def _count_status(frame: pd.DataFrame, status: PanelStatus) -> int:
    return int((frame["panel_status"] == status.value).sum())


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


def _load_universe(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=["date", "symbol", "market", "close"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = frame["symbol"].astype(str)
    latest = frame["date"].max()
    latest_rows = frame.loc[frame["date"] == latest, ["symbol", "market", "close"]]
    return latest_rows.drop_duplicates("symbol").reset_index(drop=True)


async def run_broker_panel(
    *,
    now: datetime | None = None,
    kiwoom: Any | None = None,
    ls: Any | None = None,
    history_path: Path | None = None,
    on_outcome: Callable[..., Any] | None = None,
) -> str:
    """Capture the broker post-close panel for today's session and publish it atomically.

    Args:
        now: Aware instant of the run; None selects the KST wall clock.
        kiwoom: Kiwoom client; None builds one.
        ls: LS client; None builds one.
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

    clock: Callable[[], datetime] = _now if now is None else (lambda: moment)
    started_mono = time.monotonic()
    universe = _load_universe(Path(settings.PRICE_HISTORY_PARQUET_PATH if history_path is None else history_path))
    symbols = list(universe["symbol"])
    run_id = f"broker-panel-{run_date}-{uuid.uuid4().hex[:8]}"
    store = CaptureStore(_capture_root())
    kiwoom_client = KiwoomApiClient() if kiwoom is None else kiwoom
    ls_client = LsApiClient() if ls is None else ls
    tally = _CaptureTally()
    batch_size = BROKER_PANEL_SPEC.batch_size
    async with aiohttp.ClientSession() as session:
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
        ls_rows = await _capture_ls(
            ls_client,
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
    if not kiwoom_rows and not ls_rows:
        logger.error("[DATA] stage=broker_panel status=FAILED reason=both_sources_absent date=%s", run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_DEGRADED, run_date=run_date, reason="both_sources_absent")
        return _FAILED

    frame = build_broker_panel(day.trading_date, universe, kiwoom_rows, ls_rows, run_id=run_id)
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
    confirmed_share = confirmed / rows_total if rows_total else 0.0
    outcome, reason = RUN_OUTCOME_OK, ""
    if confirmed_share < BROKER_PANEL_SPEC.min_confirmed_share:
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
        "kiwoom_bad_date": tally.kiwoom_bad_date,
        "failed_batches": tally.failed_batches,
        "corporate_action_suspect": int(frame["corporate_action_suspect"].sum()),
        "stop_reason": tally.stop_reason,
        "elapsed_s": round(time.monotonic() - started_mono, 3),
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


def main() -> None:
    """CLI entry: ``python -m src.daily.broker_panel``; exits 1 when both vendors returned no rows."""
    outcome = asyncio.run(run_broker_panel(on_outcome=partial(record_run_outcome, _JOB)))
    if outcome == _FAILED:
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
