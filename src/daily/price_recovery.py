"""KIS-sourced recovery of one price_history day when the broker capture is missing and KRX is no longer called.

Each listed stock's unadjusted daily bar is requested from KIS (division J only) and validated for internal
consistency. The KIS base (close - prdy_vrss) is trusted without an event marker: on 52 compared symbol-days it
equalled the KRX base every time, including 9 real base resets, 6 of which carried blank vendor markers.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping
from enum import Enum
from typing import Any, Final

import aiohttp
import pandas as pd

from src.daily.broker_panel import LS_ETF_GUBUN_STOCK, LS_MARKETS, LS_STOCK_DAILY_GROUPS
from src.data.price_rows import KRX_ROW_COLUMNS, MIN_DAILY_ROW_RATIO

logger = logging.getLogger(__name__)

RECOVERY_CONCURRENCY: Final[int] = 8
_REJECTED_LOG_LIMIT: Final[int] = 10
# KisApiClient reports exhausted retries as a body with rt_cd "9" instead of raising.
_CLIENT_FAILURE_CODES: Final[frozenset[str]] = frozenset({"", "9"})
_SIGN_NEGATIVE: Final[frozenset[str]] = frozenset({"4", "5"})
_SIGN_POSITIVE: Final[frozenset[str]] = frozenset({"1", "2", "3"})
_KRW_PER_100M: Final[float] = 1e8


class _Outcome(Enum):
    ROW = "row"
    NO_BAR = "no_bar"
    REJECTED = "rejected"


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _num(value: Any) -> float:
    try:
        return float(_text(value).replace(",", ""))
    except ValueError:
        return math.nan


def _day_item(body: Mapping[str, Any], ymd: str) -> Mapping[str, Any] | None:
    for item in body.get("output2") or []:
        if _text(item.get("stck_bsop_date")) == ymd:
            matched: Mapping[str, Any] = item
            return matched
    return None


def _signed_change(item: Mapping[str, Any]) -> float:
    raw = _num(item.get("prdy_vrss"))
    sign = _text(item.get("prdy_vrss_sign"))
    if sign in _SIGN_NEGATIVE:
        return -abs(raw)
    if sign in _SIGN_POSITIVE:
        return abs(raw)
    return raw


def parse_kis_daily_bar(
    body: Mapping[str, Any],
    *,
    symbol: str,
    market: str,
    trade_date: pd.Timestamp,
) -> dict[str, Any] | None:
    """Turn one FHKST03010100 body into a KRX_ROW_COLUMNS row, or None when the row cannot be trusted.

    Args:
        body: Vendor JSON body with output1 (listing) and output2 (daily bars).
        symbol: Stock code of the request.
        market: KOSPI or KOSDAQ.
        trade_date: The single session date the row must describe.

    Returns:
        One row keyed by KRX_ROW_COLUMNS, or None when the bar is for another date, has no positive close or
        base, or has an inconsistent OHLC.
    """
    ymd = pd.Timestamp(trade_date).strftime("%Y%m%d")
    item = _day_item(body, ymd)
    if item is None:
        return None
    close = _num(item.get("stck_clpr"))
    if not close > 0:
        return None
    prev_close = close - _signed_change(item)
    if not prev_close > 0:
        return None
    volume = _num(item.get("acml_vol"))
    if math.isnan(volume) or volume < 0:
        return None
    if volume > 0:
        open_, high, low = _num(item.get("stck_oprc")), _num(item.get("stck_hgpr")), _num(item.get("stck_lwpr"))
        if not all(v > 0 for v in (open_, high, low)):
            return None
        if not (low <= min(open_, close) and max(open_, close) <= high):
            return None
    else:
        # KIS repeats the close as open/high/low on untraded days; KRX stores 0 there.
        open_ = high = low = 0.0
    output1 = body.get("output1") or {}
    if isinstance(output1, list):
        output1 = output1[0] if output1 else {}
    shares = _num(output1.get("lstn_stcn"))
    market_cap = close * shares / _KRW_PER_100M if shares > 0 else math.nan
    return {
        "date": pd.Timestamp(trade_date).normalize(),
        "symbol": symbol,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "prev_close": prev_close,
        "volume": volume,
        "trade_value_100m": _num(item.get("acml_tr_pbmn")) / _KRW_PER_100M,
        "market_cap_100m": market_cap,
        "market": market,
    }


def _listed_universe(master: list[dict[str, Any]], prior: pd.DataFrame) -> dict[str, str]:
    universe: dict[str, str] = {}
    for row in master:
        market = LS_MARKETS.get(_text(row.get("gubun")))
        if market is None or _text(row.get("etfgubun")) != LS_ETF_GUBUN_STOCK:
            continue
        if _text(row.get("bu12gubun")) not in LS_STOCK_DAILY_GROUPS:
            continue
        universe[_text(row.get("shcode"))] = market
    if prior.empty:
        return universe
    # The master describes today; the previous session's market is the point-in-time value for a known symbol.
    universe.update(zip(prior["symbol"].astype(str), prior["market"].astype(str), strict=True))
    return universe


async def recover_daily_rows(
    *,
    kis: Any,
    ls: Any,
    session: aiohttp.ClientSession,
    trade_date: pd.Timestamp,
    prior: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild one trading day's price_history rows from KIS unadjusted daily bars.

    Args:
        kis: KIS client exposing get_unadjusted_daily_bar.
        ls: LS client exposing get_stock_master.
        session: Open aiohttp session.
        trade_date: The session date to rebuild.
        prior: Rows of the previous session (KRX_ROW_COLUMNS); its symbols join the universe so names
            delisted since remain covered. Empty prior disables the row-count floor.

    Returns:
        KRX_ROW_COLUMNS rows, one per symbol that has a trusted bar on trade_date.

    Raises:
        RuntimeError: Either market has no row, or the row count is below MIN_DAILY_ROW_RATIO * len(prior).
            Transport failures are raised as RuntimeError as well.
    """
    day = pd.Timestamp(trade_date).normalize()
    ymd = day.strftime("%Y%m%d")
    try:
        master = await ls.get_stock_master(session)
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"LS stock master failed for KIS recovery on {ymd}") from exc
    universe = _listed_universe(master, prior)
    semaphore = asyncio.Semaphore(RECOVERY_CONCURRENCY)

    async def _one(symbol: str) -> tuple[str, _Outcome, dict[str, Any] | None]:
        async with semaphore:
            try:
                body = await kis.get_unadjusted_daily_bar(session, symbol, ymd)
            except (aiohttp.ClientError, TimeoutError, OSError) as exc:
                raise RuntimeError(f"KIS daily bar transport failed symbol={symbol} date={ymd}") from exc
        rt_cd = _text(body.get("rt_cd"))
        if rt_cd in _CLIENT_FAILURE_CODES:
            raise RuntimeError(f"KIS daily bar request failed after retries symbol={symbol} date={ymd}")
        if rt_cd != "0":
            return symbol, _Outcome.REJECTED, None
        if _day_item(body, ymd) is None:
            return symbol, _Outcome.NO_BAR, None
        row = parse_kis_daily_bar(body, symbol=symbol, market=universe[symbol], trade_date=day)
        if row is None:
            return symbol, _Outcome.REJECTED, None
        return symbol, _Outcome.ROW, row

    results = await asyncio.gather(*(_one(symbol) for symbol in sorted(universe)))
    rows = [row for _, outcome, row in results if outcome is _Outcome.ROW and row is not None]
    no_bar = sum(1 for _, outcome, _ in results if outcome is _Outcome.NO_BAR)
    rejected = [symbol for symbol, outcome, _ in results if outcome is _Outcome.REJECTED]
    markets = {row["market"] for row in rows}
    if not {"KOSPI", "KOSDAQ"} <= markets:
        raise RuntimeError(f"KIS recovery on {ymd} has no row for a market: markets={sorted(markets)}")
    if len(prior) > 0 and len(rows) < MIN_DAILY_ROW_RATIO * len(prior):
        raise RuntimeError(
            f"KIS recovery on {ymd} below row floor: rows={len(rows)} prior={len(prior)} ratio={MIN_DAILY_ROW_RATIO}"
        )
    logger.info(
        "[DATA] stage=price_recovery source=kis date=%s listed=%d rows=%d no_bar=%d rejected=%d rejected_symbols=%s status=OK",
        day.date(),
        len(universe),
        len(rows),
        no_bar,
        len(rejected),
        rejected[:_REJECTED_LOG_LIMIT],
    )
    return pd.DataFrame(rows, columns=list(KRX_ROW_COLUMNS))
