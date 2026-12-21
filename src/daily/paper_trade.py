"""페이퍼 트레이딩 일간 세션 (실주문 없이 실행경로 리허설).

주문 전송 TR을 어떤 형태로도 참조하지 않는다. 진입(entry)은 15:21에 영속된
top-k 결정을 소비해 아카이브 종가를 조인해 시장가 등가 주문을 만들고, 청산(exit)은 미청산
포지션을 D+1 KRX 시가단일가(현재가 API stck_oprc, 데이터 계좌)로 시장가 청산한다.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd

from src import settings
from src.api.kis.client import KisApiClient, kis_data_client_kwargs
from src.config.market_session import (
    DECISION_WINDOW_END_HHMMSS,
    KRX_CLOSE_MARKET_DIV_CODE,
    PAPER_ENTRY_CATCHUP_DEADLINE_HHMMSS,
    PAPER_ENTRY_EARLIEST_HHMMSS,
    PAPER_ENTRY_HHMMSS,
    PAPER_EXIT_MAX_PRESTART_WAIT_SECONDS,
    PAPER_EXIT_OPEN_AUCTION_HHMMSS,
    PAPER_EXIT_OPEN_QUOTE_EARLIEST_HHMMSS,
    PAPER_EXIT_WINDOW_END_HHMMSS,
)
from src.daily.archive import fetch_archive_snapshot
from src.daily.predict import load_topk_decision
from src.data.session_calendar import SessionDay, SessionKind, resolve_session_day, trading_session_gate
from src.data.trading_calendar import is_kis_trading_day
from src.execution.order_contract import EntryPick, buffered_limit_price, size_entry_orders
from src.execution.paper_broker import (
    ORDER_STATUS_FILLED,
    ORDER_STATUS_INSUFFICIENT_CASH,
    ORDER_STATUS_MISSED_AUCTION,
    ORDER_STATUS_NO_SNAPSHOT_ROW,
    ORDER_STATUS_UNCONFIRMED,
    ORDER_STATUS_UNFILLED,
    ORDER_STATUS_ZERO_QTY,
    PaperFill,
    PaperLedger,
    PaperOrder,
    build_auction_fill,
    build_continuous_1519_fill,
    build_nav_snapshot,
    build_open_auction_fill,
    order_record,
    refresh_trade_ledgers,
    side_fee_krw,
)
from src.strategy.capital_tiers import CAPITAL_TIERS, CapitalTierSpec, load_tier_decision, tier_paper_dir
from src.strategy.regime_sizing import DEFAULT_REGIME_SIZING_SPEC, ExecutionRoute
from src.tools.run_outcome import RUN_OUTCOME_DEGRADED, RUN_OUTCOME_NO_DECISION, RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging
from src.utils.numeric import safe_float

logger = logging.getLogger(__name__)

# Retry budget covers an extended opening auction (about 2 minutes after 09:00) and stays
# below PAPER_LEDGER_LOCK_TIMEOUT_SECONDS: (24 - 1) * 10 s = 230 s < 300 s.
PAPER_EXIT_OPEN_QUOTE_MAX_ATTEMPTS: int = 24
PAPER_EXIT_OPEN_QUOTE_RETRY_SECONDS: float = 10.0
# 휴장 연휴(추석 등 최대 ~10 달력일)에도 직전 세션 행이 포함되도록 하는 조회 창 — 빈 응답(장애)과 휴장을 구분한다
PAPER_EXIT_DATED_QUOTE_LOOKBACK_DAYS: int = 14


def _placed_at(date_str: str, hhmmss: str) -> pd.Timestamp:
    return pd.Timestamp(
        f"{date_str} {hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]}", tz="Asia/Seoul"
    )


def _resolve_session_day(
    decision_date: pd.Timestamp, session_day_fn: Callable[[date], SessionDay] | None
) -> SessionDay:
    resolve = session_day_fn if session_day_fn is not None else resolve_session_day
    return resolve(decision_date.date())


class WindowState(StrEnum):
    """Wall-clock admissibility of a paper phase run relative to its session."""

    EARLY_SKIP = "EARLY_SKIP"
    WAIT = "WAIT"
    OPEN = "OPEN"
    EXPIRED = "EXPIRED"


def exit_window_state(decision_date: pd.Timestamp, now: pd.Timestamp) -> WindowState:
    """Classify an exit run against the open-auction booking window.

    A live book can only sell at the open auction while the open is current;
    booking the open hours later would record an execution no live account
    could have obtained.

    Args:
        decision_date: Exit date (KST, normalized).
        now: Aware KST wall clock.

    Returns:
        EARLY_SKIP when the wait to PAPER_EXIT_OPEN_QUOTE_EARLIEST_HHMMSS exceeds
        PAPER_EXIT_MAX_PRESTART_WAIT_SECONDS; WAIT when a shorter wait is needed;
        OPEN within [earliest, PAPER_EXIT_WINDOW_END_HHMMSS]; EXPIRED after it.

    Raises:
        ValueError: now is naive or not on decision_date.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be tz-aware, got {now!r}")
    now_kst = now.tz_convert("Asia/Seoul")
    if now_kst.date() != decision_date.date():
        raise ValueError(
            f"paper exit open quote is same-day only: decision_date={decision_date.date()} now={now_kst.date()}"
        )
    date_str = decision_date.strftime("%Y-%m-%d")
    earliest = _placed_at(date_str, PAPER_EXIT_OPEN_QUOTE_EARLIEST_HHMMSS)
    if now_kst < earliest:
        wait_s = (earliest - now_kst).total_seconds()
        if wait_s > PAPER_EXIT_MAX_PRESTART_WAIT_SECONDS:
            return WindowState.EARLY_SKIP
        return WindowState.WAIT
    if now_kst <= _placed_at(date_str, PAPER_EXIT_WINDOW_END_HHMMSS):
        return WindowState.OPEN
    return WindowState.EXPIRED


def resolve_entry_decision_date(now: pd.Timestamp) -> pd.Timestamp:
    """Resolve which decision date an entry run is booking.

    A run at or after PAPER_ENTRY_EARLIEST_HHMMSS books today's decision; an
    earlier run is a catch-up of the previous weekday's missed booking and must
    never write records dated today.

    Args:
        now: Aware KST wall clock.

    Returns:
        Normalized naive date: today, or the previous weekday (Mon -> Fri).
    """
    now_kst = now.tz_convert("Asia/Seoul")
    today = now_kst.normalize().tz_localize(None)
    if now_kst >= _placed_at(now_kst.strftime("%Y-%m-%d"), PAPER_ENTRY_EARLIEST_HHMMSS):
        return today
    prev = today - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return prev


def entry_window_state(decision_date: pd.Timestamp, now: pd.Timestamp) -> WindowState:
    """Classify an entry booking against [D 15:30:00, D+1 08:30:00).

    Returns:
        WAIT before the earliest bound, OPEN inside, EXPIRED at/after the deadline.
        Never EARLY_SKIP.

    Raises:
        ValueError: now is naive.
    """
    if now.tzinfo is None:
        raise ValueError(f"now must be tz-aware, got {now!r}")
    now_kst = now.tz_convert("Asia/Seoul")
    date_str = decision_date.strftime("%Y-%m-%d")
    earliest = _placed_at(date_str, PAPER_ENTRY_EARLIEST_HHMMSS)
    deadline = _placed_at(
        (decision_date + timedelta(days=1)).strftime("%Y-%m-%d"), PAPER_ENTRY_CATCHUP_DEADLINE_HHMMSS
    )
    if now_kst < earliest:
        return WindowState.WAIT
    if now_kst >= deadline:
        return WindowState.EXPIRED
    return WindowState.OPEN


def _entry_picks(picks: pd.DataFrame) -> list[EntryPick]:
    """결정 픽을 실주문 경로와 같은 지정가(결정 종가 + ORDER_ENTRY_LIMIT_BUFFER_BP)로 가격화한다.

    결정 종가가 없거나 0 이하인 픽, 그리고 지정가를 만들 수 없는 픽(격자 밖 종가 등)은 로그를 남기고 제외한다.
    제외된 픽은 호출부가 ZERO_QTY 주문 행으로 기록한다.
    """
    entry_picks: list[EntryPick] = []
    for _, row in picks.iterrows():
        allocation = safe_float(row.get("allocation", 0.0), 0.0)
        if not math.isfinite(allocation) or allocation <= 0.0:
            continue
        raw_close = row.get("close", float("nan"))
        try:
            decision_price = int(raw_close) if pd.notna(raw_close) else 0
        except (TypeError, ValueError):
            decision_price = 0
        symbol = str(row["symbol"])
        if decision_price <= 0:
            logger.warning("[DATA] stage=paper_entry status=ZERO_QTY reason=no_decision_price symbol=%s", symbol)
            continue
        try:
            limit_price = buffered_limit_price(decision_price, settings.ORDER_ENTRY_LIMIT_BUFFER_BP)
        except ValueError:
            logger.warning("[DATA] stage=paper_entry status=ZERO_QTY reason=invalid_limit_price symbol=%s", symbol)
            continue
        try:
            pred = float(row.get("pred", float("nan")))
        except (TypeError, ValueError):
            pred = float("nan")
        raw_route = row.get("execution_route", ExecutionRoute.AUCTION_1530.value)
        execution_route = (
            str(raw_route)
            if raw_route is not None and pd.notna(raw_route) and str(raw_route) != ""
            else ExecutionRoute.AUCTION_1530.value
        )
        # 상한가 캡 없음: 단일가 종가는 상한가를 넘지 못해 체결 판정이 같고, 상한 근처 종목만 실주문보다 수량이 작다
        entry_picks.append(
            EntryPick(
                symbol=symbol,
                allocation=allocation,
                pred=pred,
                decision_price=decision_price,
                limit_price=limit_price,
                execution_route=execution_route,
            )
        )
    return entry_picks


def _causal_routes(
    route_by_symbol: Mapping[str, str], picks: pd.DataFrame, placed_at: pd.Timestamp
) -> dict[str, str]:
    """Send CONTINUOUS_1519 picks to the closing auction unless the decision existed by the continuous fill time.

    A continuous fill is stamped at ``placed_at``; a decision made after it would fill on a price the model could not
    have acted on (2026-12-21: fills 15:20:00, decided 15:21:49). Missing or naive timestamps fail closed the same way.
    """
    routes = dict(route_by_symbol)
    continuous = [s for s, r in routes.items() if r == ExecutionRoute.CONTINUOUS_1519.value]
    if not continuous:
        return routes
    latest: pd.Timestamp | None = None
    causal = "decided_at" in picks.columns and len(picks) > 0
    if causal:
        for raw_ts in picks["decided_at"].tolist():
            try:
                decided = pd.Timestamp(raw_ts)
            except (TypeError, ValueError):
                causal = False
                break
            if pd.isna(decided) or decided.tzinfo is None:
                causal = False
                break
            latest = decided if latest is None or decided > latest else latest
    if causal and latest is not None and latest <= placed_at:
        return routes
    for symbol in continuous:
        routes[symbol] = ExecutionRoute.AUCTION_1530.value
    logger.warning(
        "[DATA] stage=paper_entry status=ROUTE_DOWNGRADED reason=decided_after_continuous_fill n=%d decided_at=%s placed_at=%s",
        len(continuous),
        latest.isoformat() if latest is not None else "-",
        placed_at.isoformat(),
    )
    return routes


def build_entry_orders(
    picks: list[EntryPick],
    decision_date: str,
    seed_capital: int,
    placed_at: pd.Timestamp,
    *,
    cash_buffer_ratio: float = 0.0,
    max_notional_per_order_krw: int | None = None,
) -> list[PaperOrder]:
    """실주문 경로와 같은 size_entry_orders 규칙으로 지정가 진입 주문을 만든다. 0주 종목은 제외한다."""
    if not picks:
        return []
    eff_cap = (
        settings.ORDER_MAX_NOTIONAL_PER_ORDER_KRW
        if max_notional_per_order_krw is None
        else int(max_notional_per_order_krw)
    )
    quantities = size_entry_orders(
        picks,
        seed_capital,
        eff_cap,
        cash_buffer_ratio=cash_buffer_ratio,
    )
    orders: list[PaperOrder] = []
    for pick in picks:
        qty = quantities[pick.symbol]
        if qty == 0:
            logger.warning("[DATA] stage=paper_entry status=ZERO_QTY symbol=%s", pick.symbol)
            continue
        orders.append(
            PaperOrder(
                order_id=_entry_order_id(decision_date, pick.symbol),
                decision_date=decision_date,
                symbol=pick.symbol,
                side="buy",
                qty=qty,
                limit_price=pick.limit_price,
                placed_at=placed_at,
                reason="entry",
            )
        )
    return orders


def build_exit_orders(
    open_positions: pd.DataFrame, decision_date: str, placed_at: pd.Timestamp
) -> list[PaperOrder]:
    """미청산 포지션을 D+1 KRX 시가단일가로 청산하는 시장가 매도 주문을 만든다."""
    # Opening cohort includes symbols with outstanding paper positions via the
    # existing PaperLedger/positions contract; no order is sent or amended.
    if open_positions is None or len(open_positions) == 0:
        return []
    orders: list[PaperOrder] = []
    for _, row in open_positions.iterrows():
        orders.append(
            PaperOrder(
                order_id=f"{row['entry_order_id']}:exit:{decision_date}",
                decision_date=decision_date,
                symbol=str(row["symbol"]),
                side="sell",
                qty=int(row["qty"]),
                limit_price=None,
                placed_at=placed_at,
                reason="open_exit",
                entry_order_id=str(row["entry_order_id"]),
            )
        )
    return orders


@dataclass(frozen=True)
class DatedOpenQuote:
    """Open-auction price with the business date of the session it belongs to.

    Attributes:
        symbol: 6-digit code.
        business_date: KST session date (YYYY-MM-DD) of the attesting daily-chart
            row, or "" when no row was returned.
        open_price: KRX open-auction price in KRW; 0 when unavailable or when the
            two sources disagree.
    """

    symbol: str
    business_date: str
    open_price: int


def load_open_lot_marks(open_positions: pd.DataFrame, as_of_date: str, path: Path | None = None) -> dict[str, int]:
    """Latest daily close before `as_of_date` for symbols with lots carried from earlier sessions.

    Lots entered on `as_of_date` need no mark (their entry fill is the close). A missing panel or symbol
    yields no mark, which the NAV snapshot surfaces as `n_open_unmarked` instead of a silent zero loss.

    Args:
        open_positions: Open lots with symbol and decision_date columns.
        as_of_date: Snapshot date (YYYY-MM-DD, KST).
        path: Price panel parquet; None reads the configured price_history panel.

    Returns:
        Symbol to close in KRW.
    """
    if open_positions is None or len(open_positions) == 0:
        return {}
    carried = open_positions[open_positions["decision_date"].astype(str) < as_of_date]
    symbols = sorted({str(code) for code in carried["symbol"]})
    if not symbols:
        return {}
    try:
        panel = pd.read_parquet(
            settings.PRICE_HISTORY_PARQUET_PATH if path is None else path,
            columns=["symbol", "date", "close"],
            filters=[("symbol", "in", symbols)],
        )
    except (OSError, ValueError) as exc:
        logger.warning("[PORTFOLIO] stage=paper_marks status=UNAVAILABLE symbols=%d error=%s", len(symbols), exc)
        return {}
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel[panel["date"] < pd.Timestamp(as_of_date)].sort_values("date")
    last = panel.groupby(panel["symbol"].astype(str))["close"].last()
    return {code: int(close) for code, close in last.items() if pd.notna(close) and float(close) > 0}


async def fetch_krx_dated_open_quote(client: Any, session: Any, code: str, decision_date: str) -> DatedOpenQuote:
    """Read today's KRX open with an independent business-date attestation.

    The inquire-price TR (FHKST01010100) answers on holidays with the previous
    session's stck_oprc and carries no date, so its price alone cannot prove
    the session opened today. The daily chart TR (FHKST03010100) over a
    trailing window ending at decision_date supplies the date of the latest
    session; the quote is attested only when that row is dated decision_date
    and its stck_oprc equals the inquire-price open.

    Args:
        client: KisApiClient on the data account.
        session: aiohttp session.
        code: 6-digit symbol.
        decision_date: Exit date (YYYY-MM-DD, KST).

    Returns:
        DatedOpenQuote; open_price is 0 when either TR failed, the chart row is
        missing, or the two opens differ. Each swallowed vendor or parse failure
        is logged at WARNING with the exception type only.
    """
    try:
        res = await client.get_current_price(
            session, code, market_div_code=KRX_CLOSE_MARKET_DIV_CODE, allow_market_div_fallback=False
        )
        output = res.get("output") if isinstance(res, dict) and res.get("rt_cd") == "0" else None
        inquire_open = int(safe_float(output.get("stck_oprc"), 0.0)) if isinstance(output, dict) else 0
    except Exception as exc:
        logger.warning(
            "[EXEC] stage=paper_exit_quote status=DEGRADED source=inquire_price symbol=%s date=%s error_type=%s",
            code,
            decision_date,
            type(exc).__name__,
        )
        inquire_open = 0
    start = (pd.Timestamp(decision_date) - timedelta(days=PAPER_EXIT_DATED_QUOTE_LOOKBACK_DAYS)).strftime("%Y%m%d")
    end = pd.Timestamp(decision_date).strftime("%Y%m%d")
    business_date = ""
    chart_open = 0
    try:
        chart = await client.get_stock_ohlcv_history(
            session,
            code,
            start_date=start,
            end_date=end,
            period_code="D",
            adj_price="1",
            market_div_code=KRX_CLOSE_MARKET_DIV_CODE,
        )
        rows = chart.get("output2") if isinstance(chart, dict) and chart.get("rt_cd") == "0" else None
        if isinstance(rows, list):
            best_date = ""
            for row in rows:
                if not isinstance(row, dict):
                    continue
                raw_date = str(row.get("stck_bsop_date", ""))
                row_open = int(safe_float(row.get("stck_oprc"), 0.0))
                if row_open > 0 and raw_date > best_date:
                    best_date = raw_date
                    chart_open = row_open
            if best_date:
                business_date = f"{best_date[:4]}-{best_date[4:6]}-{best_date[6:8]}"
    except Exception as exc:
        logger.warning(
            "[EXEC] stage=paper_exit_quote status=DEGRADED source=daily_chart symbol=%s date=%s error_type=%s",
            code,
            decision_date,
            type(exc).__name__,
        )
        business_date = ""
        chart_open = 0
    logger.debug(
        "[EXEC] stage=paper_exit_quote symbol=%s business_date=%s inquire_open=%d chart_open=%d",
        code,
        business_date,
        inquire_open,
        chart_open,
    )
    if inquire_open > 0 and business_date == decision_date and inquire_open == chart_open:
        return DatedOpenQuote(symbol=code, business_date=business_date, open_price=inquire_open)
    return DatedOpenQuote(symbol=code, business_date=business_date, open_price=0)


def _read_clock(now_fn: Callable[[], pd.Timestamp] | None) -> pd.Timestamp:
    """Read the session wall clock: the injected clock when given, else the aware KST system clock."""
    return now_fn() if now_fn is not None else pd.Timestamp.now(tz="Asia/Seoul")


def _entry_order_id(decision_date: str, symbol: object) -> str:
    """Return the deterministic entry order id "<decision_date>:<symbol>:entry".

    The id is the idempotency key of an entry decision in the append-only orders/fills ledgers and the parent
    key that exit order ids ("<entry_order_id>:exit:<date>") extend, so every entry path must build it here.
    symbol is formatted with str(), which equals the f-string formatting used historically.
    """
    return f"{decision_date}:{symbol}:entry"


def _zero_qty_entry_order(decision_date: str, symbol: str, placed_at: pd.Timestamp) -> PaperOrder:
    """Build the audit placeholder for a pick that produced no sized order.

    Recorded with ORDER_STATUS_MISSED_AUCTION or ORDER_STATUS_ZERO_QTY so that every pick of the decision leaves
    exactly one orders row, which is also what makes a second entry trigger idempotent.

    Returns:
        PaperOrder(order_id=_entry_order_id(decision_date, symbol), decision_date=decision_date, symbol=symbol,
        side="buy", qty=0, limit_price=None, placed_at=placed_at, reason="entry").
    """
    return PaperOrder(
        order_id=_entry_order_id(decision_date, symbol),
        decision_date=decision_date,
        symbol=symbol,
        side="buy",
        qty=0,
        limit_price=None,
        placed_at=placed_at,
        reason="entry",
    )


def _normalize_kst_date(value: object) -> str:
    if isinstance(value, datetime) and value.tzinfo is not None:
        return str(pd.Timestamp(value).tz_convert("Asia/Seoul").strftime("%Y-%m-%d"))
    if isinstance(value, str) and (value.endswith(("Z", "z")) or "+" in value[10:] or "-" in value[10:]):
        return str(pd.Timestamp(value).tz_convert("Asia/Seoul").strftime("%Y-%m-%d"))
    return str(value)[:10]


def _entry_already_recorded(orders: pd.DataFrame, decision_date: str) -> bool:
    """Return True when the orders ledger already holds an entry row for decision_date."""
    if orders is None or orders.empty:
        return False
    target = _normalize_kst_date(decision_date)
    dates = orders["decision_date"].map(_normalize_kst_date)
    reasons = orders["reason"].astype(str)
    return bool(((dates == target) & (reasons == "entry")).any())


def _fill_row(fill: PaperFill, order: PaperOrder) -> dict[str, Any]:
    """Build one fills-ledger row from a fill and the order it executed.

    Returns:
        Keys in this exact order: order_id, symbol, side, qty, fill_price, filled_at (from fill),
        decision_date (from order), trigger (from fill), and entry_order_id (from order) appended last only when
        order.entry_order_id is not None (exit orders). Key order is preserved because a fresh ledger file takes
        its column order from the first batch.
    """
    row: dict[str, Any] = {
        "order_id": fill.order_id,
        "symbol": fill.symbol,
        "side": fill.side,
        "qty": fill.qty,
        "fill_price": fill.fill_price,
        "filled_at": fill.filled_at,
        "decision_date": order.decision_date,
        "trigger": fill.trigger,
    }
    if order.entry_order_id is not None:
        row["entry_order_id"] = order.entry_order_id
    return row


async def _run_entry(
    decision_date: pd.Timestamp,
    date_str: str,
    now: pd.Timestamp,
    *,
    ledger: PaperLedger,
    trading_day_fn: Callable[[str], Awaitable[bool]] | None,
    record_fn: Callable[..., Any] | None,
    session_day_fn: Callable[[date], SessionDay] | None,
    seed_capital: int | None = None,
    load_picks_fn: Callable[[pd.Timestamp], pd.DataFrame] | None = None,
    max_notional_per_order_krw: int | None = None,
) -> int:
    """Book the entry of decision_date's persisted top-k picks at the confirmed closing auction.

    Body moved verbatim from run_paper_session's entry branch (paper_trade.py:396-613 at spec time),
    including its rationale comments (window [D 15:30, D+1 08:30), idempotency under double triggering,
    host-wide lock across sizing and recording).

    Returns:
        Number of entry fills recorded (0 on every skip path).

    Raises:
        TimeoutError: The ledger lock was not acquired.
        RuntimeError: The default trading-day oracle fails.
    """
    eff_seed_capital = settings.PAPER_SEED_CAPITAL if seed_capital is None else int(seed_capital)
    eff_load_picks = load_topk_decision if load_picks_fn is None else load_picks_fn
    # kca-paper-entry는 kca-finalize-close의 ExecStopPost 체인과 독립 백스톱
    # 타이머(15:34 KST) 양쪽에서 매일 트리거된다. 이미 오늘자 entry를 기록한
    # 뒤 재실행되면 cash가 첫 실행분만큼 줄어든 상태로 재사이징해 포지션이
    # 실제보다 작게 재체결되고 orders 감사기록도 덮어써진다(실측: 2026-09-21
    # 017900이 301주에서 50주로 축소, 402340/009150 orders가 ZERO_QTY로
    # 오기록). 오늘자 entry 시도 흔적이 있으면 두 번째 트리거는 조용히 스킵한다.
    # entry와 exit는 바인드 마운트를 공유하는 별도 컨테이너에서 동시에 fire할 수
    # 있으므로 사이징-기록 전 구간을 호스트 전역 락 안에서 수행한다.
    # 진입 기록은 [당일 15:30, 익일 08:30) 창 안에서만 허용된다. 창 이전 기동은
    # 대기하지 않고 스킵하고, 마감 이후 기동은 미기록 알림 후 종료한다.
    state = entry_window_state(decision_date, now)
    if state is WindowState.WAIT:
        logger.info("[DATA] stage=paper_entry status=SKIP reason=before_window date=%s", date_str)
        return 0
    if state is WindowState.EXPIRED:
        logger.info("[DATA] stage=paper_entry status=SKIP reason=entry_window_expired date=%s", date_str)
        if record_fn is not None:
            expired_picks = eff_load_picks(decision_date)
            if not expired_picks.empty:
                recorded = ledger.load("orders")
                if not _entry_already_recorded(recorded, date_str):
                    record_fn(
                        RUN_OUTCOME_NO_DECISION,
                        run_date=date_str,
                        reason="entry_window_expired",
                        metrics={"n_picks": len(expired_picks)},
                    )
        return 0
    session_day = _resolve_session_day(decision_date, session_day_fn)
    session_gate = trading_session_gate(session_day)
    if session_day.kind is SessionKind.CLOSED:
        if record_fn is not None:
            record_fn(
                RUN_OUTCOME_SKIPPED,
                run_date=date_str,
                reason="non_trading_day",
                metrics={"session": "CLOSED"},
            )
        logger.info("[DATA] stage=paper_entry status=SKIP reason=non_trading_day date=%s", date_str)
        return 0
    with ledger.exclusive():
        existing_orders = ledger.load("orders")
        if _entry_already_recorded(existing_orders, date_str):
            logger.info("[DATA] stage=paper_entry status=SKIP reason=already_recorded date=%s", date_str)
            return 0
        picks = eff_load_picks(decision_date)
        if picks.empty:
            if trading_day_fn is None:
                async with aiohttp.ClientSession() as entry_session:
                    entry_client = KisApiClient(**kis_data_client_kwargs())
                    trading_open = await is_kis_trading_day(entry_client, entry_session, date_str)
            else:
                trading_open = await trading_day_fn(date_str)
            if not trading_open:
                if record_fn is not None:
                    record_fn(
                        RUN_OUTCOME_SKIPPED,
                        run_date=date_str,
                        reason="non_trading_day",
                        metrics={"session": "CLOSED"},
                    )
                logger.info("[DATA] stage=paper_entry status=SKIP reason=non_trading_day date=%s", date_str)
                return 0
            ledger.record_no_decision(date_str, reason="no_persisted_decision")
            return 0
        if "allocation" in picks.columns:
            allocations = pd.to_numeric(picks["allocation"], errors="coerce").fillna(0.0)
            if bool((allocations <= 0.0).all()):
                ledger.record_no_decision(date_str, reason="regime_gate_closed")
                if record_fn is not None:
                    record_fn(RUN_OUTCOME_NO_DECISION, run_date=date_str, reason="regime_gate_closed")
                return 0
        snap = fetch_archive_snapshot(date_str)
        entry_picks = _entry_picks(picks)
        limit_by_symbol = {pick.symbol: pick.limit_price for pick in entry_picks}
        route_by_symbol = {pick.symbol: pick.execution_route for pick in entry_picks}
        auction_close = _placed_at(date_str, DECISION_WINDOW_END_HHMMSS)
        missed_auction = False
        if "decided_at" in picks.columns:
            for raw_ts in picks["decided_at"].tolist():
                try:
                    decided = pd.Timestamp(raw_ts)
                except (TypeError, ValueError):
                    missed_auction = True
                    break
                if pd.isna(decided) or decided.tzinfo is None or decided >= auction_close:
                    missed_auction = True
                    break
        else:
            missed_auction = True
        if session_day.kind in (SessionKind.SHIFTED, SessionKind.UNKNOWN):
            missed_auction = True
        placed_at = _placed_at(date_str, PAPER_ENTRY_HHMMSS)
        route_by_symbol = _causal_routes(route_by_symbol, picks, placed_at)
        cash = int(build_nav_snapshot(ledger.load_effective_fills(), eff_seed_capital, date_str).iloc[0]["cash"])
        capital = max(0, cash)
        cash_buffer_ratio = DEFAULT_REGIME_SIZING_SPEC.cash_buffer_ratio
        if missed_auction:
            missed_orders = build_entry_orders(
                entry_picks,
                date_str,
                seed_capital=capital,
                placed_at=placed_at,
                cash_buffer_ratio=cash_buffer_ratio,
                max_notional_per_order_krw=max_notional_per_order_krw,
            )
            missed_rows: list[dict[str, Any]] = [
                order_record(o, ORDER_STATUS_MISSED_AUCTION) for o in missed_orders
            ]
            missed_symbols = {o.symbol for o in missed_orders}
            for _, pick_row in picks.iterrows():
                sym = str(pick_row["symbol"])
                if sym not in missed_symbols:
                    missed_rows.append(
                        order_record(
                            _zero_qty_entry_order(date_str, sym, placed_at),
                            ORDER_STATUS_MISSED_AUCTION,
                        )
                    )
            if missed_rows:
                ledger.record(missed_rows, kind="orders")
            if record_fn is not None:
                record_fn(
                    RUN_OUTCOME_NO_DECISION,
                    run_date=date_str,
                    reason=session_gate or "decided_after_auction_close",
                )
            return 0
        orders = build_entry_orders(
            entry_picks,
            date_str,
            seed_capital=capital,
            placed_at=placed_at,
            cash_buffer_ratio=cash_buffer_ratio,
            max_notional_per_order_krw=max_notional_per_order_krw,
        )
        order_rows: list[dict[str, Any]] = []
        order_symbols = {o.symbol for o in orders}
        for _, pick_row in picks.iterrows():
            sym = str(pick_row["symbol"])
            if sym not in order_symbols:
                order_rows.append(
                    order_record(
                        _zero_qty_entry_order(date_str, sym, placed_at),
                        ORDER_STATUS_ZERO_QTY,
                    )
                )
        pred_by_symbol: dict[str, float] = {}
        if "pred" in picks.columns:
            for _, pred_row in picks.iterrows():
                sym = str(pred_row["symbol"])
                try:
                    pred_value = float(pred_row["pred"])
                except (TypeError, ValueError):
                    pred_value = float("-inf")
                if pd.isna(pred_value):
                    pred_value = float("-inf")
                pred_by_symbol[sym] = pred_value
        ranked_orders = sorted(
            orders, key=lambda o: (-pred_by_symbol.get(o.symbol, float("-inf")), o.symbol)
        )
        by_code = snap.set_index("종목코드").to_dict("index") if not snap.empty else {}
        fills: list[dict[str, Any]] = []
        remaining_cash = cash
        n_insufficient = 0
        n_unfilled = 0
        for order in ranked_orders:
            row = by_code.get(order.symbol)
            if row is None:
                logger.warning("[DATA] stage=paper_entry symbol=%s status=NO_SNAPSHOT_ROW", order.symbol)
                order_rows.append(order_record(order, ORDER_STATUS_NO_SNAPSHOT_ROW))
                continue
            if route_by_symbol.get(order.symbol) == ExecutionRoute.CONTINUOUS_1519.value:
                fill = build_continuous_1519_fill(order, row)
            else:
                fill = build_auction_fill(order, row)
            if fill is None:
                logger.warning("[DATA] stage=paper_entry symbol=%s status=UNCONFIRMED", order.symbol)
                order_rows.append(order_record(order, ORDER_STATUS_UNCONFIRMED))
                continue
            if fill.fill_price > limit_by_symbol[order.symbol]:
                logger.warning("[DATA] stage=paper_entry symbol=%s status=UNFILLED", order.symbol)
                order_rows.append(order_record(order, ORDER_STATUS_UNFILLED))
                n_unfilled += 1
                continue
            notional = fill.fill_price * fill.qty
            fill_cost = notional + side_fee_krw(notional)
            if fill_cost > remaining_cash:
                logger.warning("[DATA] stage=paper_entry symbol=%s status=INSUFFICIENT_CASH", order.symbol)
                order_rows.append(order_record(order, ORDER_STATUS_INSUFFICIENT_CASH))
                n_insufficient += 1
                continue
            remaining_cash -= fill_cost
            fills.append(_fill_row(fill, order))
            order_rows.append(order_record(order, ORDER_STATUS_FILLED))
        logger.info(
            "[PORTFOLIO] stage=paper_entry_sizing date=%s n_orders=%d limit_buffer_bp=%s n_insufficient=%d n_unfilled=%d",
            date_str,
            len(orders),
            settings.ORDER_ENTRY_LIMIT_BUFFER_BP,
            n_insufficient,
            n_unfilled,
        )
        if fills:
            ledger.record(fills, kind="fills")
        if order_rows:
            ledger.record(order_rows, kind="orders")
        refresh_trade_ledgers(
            ledger,
            eff_seed_capital,
            date_str,
            marks=load_open_lot_marks(ledger.load_open_positions(), date_str),
        )
        return len(fills)

async def _run_exit(
    decision_date: pd.Timestamp,
    date_str: str,
    now: pd.Timestamp,
    *,
    ledger: PaperLedger,
    quote_fn: Callable[[str], Awaitable[DatedOpenQuote]] | None,
    session: aiohttp.ClientSession | None,
    now_fn: Callable[[], pd.Timestamp] | None,
    sleep_fn: Callable[[float], Awaitable[None]],
    trading_day_fn: Callable[[str], Awaitable[bool]] | None,
    record_fn: Callable[..., Any] | None,
    session_day_fn: Callable[[date], SessionDay] | None,
    seed_capital: int | None = None,
) -> int:
    """Exit every open lot at decision_date's KRX open auction, attested to that session.

    Body moved verbatim from run_paper_session's exit branch (paper_trade.py:614-791 at spec time), including
    the owned-session try/finally and its rationale comments (holiday quotes, lock-free pre-checks, wait before
    the open quote is trusted).

    Returns:
        Number of exit fills recorded (0 on every skip/hold path).

    Raises:
        ValueError: now is not on decision_date (exit_window_state).
        TimeoutError: The ledger lock was not acquired.
    """
    placed_at = _placed_at(date_str, PAPER_EXIT_OPEN_AUCTION_HHMMSS)
    owned_session: aiohttp.ClientSession | None = None
    try:
        if quote_fn is None or trading_day_fn is None:
            if session is None:  # pragma: no cover - live KIS boundary
                owned_session = aiohttp.ClientSession()
                session = owned_session
            client = KisApiClient(**kis_data_client_kwargs())
            if trading_day_fn is None:

                async def trading_day_fn(day: str) -> bool:
                    return await is_kis_trading_day(client, session, day)

            if quote_fn is None:

                async def quote_fn(code: str) -> DatedOpenQuote:
                    return await fetch_krx_dated_open_quote(client, session, code, date_str)

        # 휴장일에도 현재가 API는 직전 거래일 stck_oprc를 정상 응답한다. 판정 없이 조회하면
        # 존재하지 않는 시가로 가상 청산이 기록된다(실측: 2026-09-24 추석 연휴 3건).
        # 락 전에 가볍게 읽어 포지션이 없으면 종료하고, 창 판정과 휴장일 판정, 시가 신뢰대기도
        # 락 밖에서 수행한다. 락 안에서는 미청산 로트를 다시 읽어 권위 있게 청산한다.
        open_probe = ledger.load_open_positions()
        if len(open_probe) == 0:
            logger.info("[DATA] stage=paper_exit status=SKIP reason=no_open_positions date=%s", date_str)
            return 0
        exit_state = exit_window_state(decision_date, now)

        def _skip_expired() -> int:
            logger.info(
                "[EXEC] stage=paper_exit status=SKIP reason=exit_window_expired date=%s n_open=%d",
                date_str,
                len(open_probe),
            )
            if record_fn is not None:
                record_fn(
                    RUN_OUTCOME_DEGRADED,
                    run_date=date_str,
                    reason="exit_window_expired",
                    metrics={"n_open": len(open_probe)},
                )
            return 0

        if exit_state is WindowState.EARLY_SKIP:
            logger.info(
                "[EXEC] stage=paper_exit status=SKIP reason=before_window date=%s n_open=%d",
                date_str,
                len(open_probe),
            )
            return 0
        if exit_state is WindowState.EXPIRED:
            return _skip_expired()
        session_day = _resolve_session_day(decision_date, session_day_fn)
        if session_day.kind is SessionKind.SHIFTED:
            logger.info(
                "[EXEC] stage=paper_exit status=HOLD reason=shifted_session_hold date=%s n_open=%d",
                date_str,
                len(open_probe),
            )
            if record_fn is not None:
                record_fn(
                    RUN_OUTCOME_DEGRADED,
                    run_date=date_str,
                    reason="shifted_session_hold",
                    metrics={"n_open": len(open_probe)},
                )
            return 0
        if not await trading_day_fn(date_str):
            if session_day.kind is SessionKind.STANDARD:
                if record_fn is not None:
                    record_fn(
                        RUN_OUTCOME_DEGRADED,
                        run_date=date_str,
                        reason="calendar_disagreement",
                        metrics={"n_open": len(open_probe)},
                    )
                return 0
            logger.info("[EXEC] stage=paper_exit status=SKIP reason=non_trading_day date=%s", date_str)
            if record_fn is not None:
                record_fn(
                    RUN_OUTCOME_SKIPPED,
                    run_date=date_str,
                    reason="non_trading_day",
                    metrics={"session": "CLOSED"},
                )
            return 0
        if session_day.kind is SessionKind.CLOSED:
            if record_fn is not None:
                record_fn(
                    RUN_OUTCOME_DEGRADED,
                    run_date=date_str,
                    reason="calendar_disagreement",
                    metrics={"n_open": len(open_probe)},
                )
            return 0
        earliest = _placed_at(date_str, PAPER_EXIT_OPEN_QUOTE_EARLIEST_HHMMSS)
        observed_at = max(now, earliest)
        if exit_state is WindowState.WAIT:
            await sleep_fn((earliest - now).total_seconds())
            now = _read_clock(now_fn)
            exit_state = exit_window_state(decision_date, now)
            if exit_state is WindowState.EXPIRED:
                return _skip_expired()
        with ledger.exclusive():
            orders = build_exit_orders(ledger.load_open_positions(), date_str, placed_at)
            if not orders:
                logger.info("[DATA] stage=paper_exit status=SKIP reason=no_open_positions date=%s", date_str)
                return 0
            open_prices: dict[str, int] = {}
            seen_quotes: dict[str, DatedOpenQuote] = {}
            pending = sorted({o.symbol for o in orders})
            for attempt in range(PAPER_EXIT_OPEN_QUOTE_MAX_ATTEMPTS):
                for code in pending:
                    quote = await quote_fn(code)
                    seen_quotes[code] = quote
                    if quote.open_price > 0 and quote.business_date == date_str:
                        open_prices[code] = quote.open_price
                pending = [c for c in pending if c not in open_prices]
                if not pending:
                    break
                if attempt < PAPER_EXIT_OPEN_QUOTE_MAX_ATTEMPTS - 1:
                    await sleep_fn(PAPER_EXIT_OPEN_QUOTE_RETRY_SECONDS)
            fills = []
            filled_ids: set[str] = set()
            window_end = _placed_at(date_str, PAPER_EXIT_WINDOW_END_HHMMSS)
            late_now = _read_clock(now_fn)
            if late_now > window_end:
                open_prices = {}
            for order in orders:
                fill = build_open_auction_fill(order, open_prices.get(order.symbol, 0), observed_at)
                if fill is not None:
                    filled_ids.add(order.order_id)
                    fills.append(_fill_row(fill, order))
            if not filled_ids and seen_quotes and all(
                q.business_date and q.business_date < date_str for q in seen_quotes.values()
            ):
                logger.info(
                    "[EXEC] stage=paper_exit status=SKIP reason=session_not_opened date=%s n_open=%d",
                    date_str,
                    len(orders),
                )
                if record_fn is not None:
                    record_fn(
                        RUN_OUTCOME_DEGRADED,
                        run_date=date_str,
                        reason="session_not_opened",
                        metrics={"n_open": len(orders)},
                    )
                return 0
            if fills:
                ledger.record(fills, kind="fills")
            ledger.record(
                [
                    order_record(o, ORDER_STATUS_FILLED if o.order_id in filled_ids else ORDER_STATUS_UNFILLED)
                    for o in orders
                ],
                kind="orders",
            )
            if len(filled_ids) < len(orders):
                unfilled_symbols = sorted({o.symbol for o in orders if o.order_id not in filled_ids})
                logger.warning(
                    "[EXEC] stage=paper_exit status=OPEN_UNAVAILABLE date=%s symbols=%s", date_str, unfilled_symbols
                )
            refresh_trade_ledgers(
                ledger,
                settings.PAPER_SEED_CAPITAL if seed_capital is None else int(seed_capital),
                date_str,
                marks=load_open_lot_marks(ledger.load_open_positions(), date_str),
            )
            return len(fills)
    finally:
        if owned_session is not None:
            await owned_session.close()  # pragma: no cover - live KIS boundary

async def run_paper_session(
    decision_date: pd.Timestamp,
    phase: str,
    ledger: PaperLedger | None = None,
    quote_fn: Callable[[str], Awaitable[DatedOpenQuote]] | None = None,
    session: aiohttp.ClientSession | None = None,
    now_fn: Callable[[], pd.Timestamp] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    trading_day_fn: Callable[[str], Awaitable[bool]] | None = None,
    record_fn: Callable[..., Any] | None = None,
    session_day_fn: Callable[[date], SessionDay] | None = None,
    *,
    seed_capital: int | None = None,
    load_picks_fn: Callable[[pd.Timestamp], pd.DataFrame] | None = None,
    max_notional_per_order_krw: int | None = None,
) -> int:
    """페이퍼 세션을 실행하고 체결 건수를 반환한다. 체결은 원장에 즉시 flush한다. 청산은 미청산 포지션을 D+1 KRX 시가단일가로 시장가 청산한다.

    Exit on a KRX holiday records nothing and keeps every lot open, so the lots
    exit at the next real open auction. ``trading_day_fn`` defaults to the KIS
    trading-day oracle on the data account.

    Exit fills only lots whose open quote is attested to decision_date's
    session; the calendar oracle is a pre-filter, not the proof. When every lot
    returns a quote dated before decision_date the session did not open today:
    nothing is recorded and a DEGRADED outcome ("session_not_opened") is emitted
    through record_fn.

    Raises:
        ValueError: unknown phase or non-same-day exit.
        RuntimeError: the trading-day oracle fails (fail-closed, no fills).
    """
    if phase not in ("entry", "exit"):
        raise ValueError(f"unknown phase {phase!r}")
    ledger = ledger or PaperLedger()
    date_str = decision_date.strftime("%Y-%m-%d")
    sleep_fn = sleep_fn or asyncio.sleep
    now = _read_clock(now_fn)
    if phase == "entry":
        return await _run_entry(
            decision_date,
            date_str,
            now,
            ledger=ledger,
            trading_day_fn=trading_day_fn,
            record_fn=record_fn,
            session_day_fn=session_day_fn,
            seed_capital=seed_capital,
            load_picks_fn=load_picks_fn,
            max_notional_per_order_krw=max_notional_per_order_krw,
        )
    return await _run_exit(
        decision_date,
        date_str,
        now,
        ledger=ledger,
        quote_fn=quote_fn,
        session=session,
        now_fn=now_fn,
        sleep_fn=sleep_fn,
        trading_day_fn=trading_day_fn,
        record_fn=record_fn,
        session_day_fn=session_day_fn,
        seed_capital=seed_capital,
    )


def _has_any_open_positions(tiers: Sequence[CapitalTierSpec]) -> bool:
    for tier in tiers:
        try:
            if len(PaperLedger(tier_paper_dir(tier.tier_id)).load_open_positions()) > 0:
                return True
        except Exception:
            continue
    return False


def _cached_trading_day_wrapper(
    trading_day_fn: Callable[[str], Awaitable[bool]],
) -> Callable[[str], Awaitable[bool]]:
    cache: dict[str, bool] = {}

    async def _wrapped(day: str) -> bool:
        if day not in cache:
            cache[day] = await trading_day_fn(day)
        return cache[day]

    return _wrapped


def _cached_exit_quote_wrapper(
    quote_fn: Callable[[str], Awaitable[DatedOpenQuote]],
    date_str: str,
) -> Callable[[str], Awaitable[DatedOpenQuote]]:
    cache: dict[str, DatedOpenQuote] = {}

    async def _wrapped(code: str) -> DatedOpenQuote:
        cached = cache.get(code)
        if cached is not None:
            return cached
        quote = await quote_fn(code)
        if quote.open_price > 0 and quote.business_date == date_str:
            cache[code] = quote
        return quote

    return _wrapped


async def run_tier_paper_sessions(
    decision_date: pd.Timestamp,
    phase: str,
    *,
    tiers: Sequence[CapitalTierSpec] = CAPITAL_TIERS,
    quote_fn: Callable[[str], Awaitable[DatedOpenQuote]] | None = None,
    session: aiohttp.ClientSession | None = None,
    now_fn: Callable[[], pd.Timestamp] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    trading_day_fn: Callable[[str], Awaitable[bool]] | None = None,
    session_day_fn: Callable[[date], SessionDay] | None = None,
) -> dict[str, int]:
    """Run ``run_paper_session`` for each tier against its isolated ledger with shared exit quote caching."""
    if phase not in ("entry", "exit"):
        raise ValueError(f"unknown phase {phase!r}")
    date_str = decision_date.strftime("%Y-%m-%d")
    results: dict[str, int] = {}
    owned_session: aiohttp.ClientSession | None = None
    try:
        effective_session = session
        cached_quote_fn = quote_fn
        if phase == "exit":
            base_quote_fn = quote_fn
            base_trading_day_fn = trading_day_fn
            if base_quote_fn is None or base_trading_day_fn is None:
                if _has_any_open_positions(tiers):
                    if effective_session is None:  # pragma: no cover - live KIS boundary
                        owned_session = aiohttp.ClientSession()
                        effective_session = owned_session
                    client = KisApiClient(**kis_data_client_kwargs())
                    if base_quote_fn is None:

                        async def _default_exit_quote(code: str) -> DatedOpenQuote:
                            return await fetch_krx_dated_open_quote(client, effective_session, code, date_str)

                        base_quote_fn = _default_exit_quote
                    if base_trading_day_fn is None:

                        async def _default_exit_trading_day(day: str) -> bool:
                            return await is_kis_trading_day(client, effective_session, day)

                        base_trading_day_fn = _default_exit_trading_day
                else:
                    if base_quote_fn is None:

                        async def _unused_quote(code: str) -> DatedOpenQuote:  # pragma: no cover
                            raise RuntimeError(f"unexpected quote request without open positions: {code}")

                        base_quote_fn = _unused_quote
                    if base_trading_day_fn is None:

                        async def _unused_trading_day(day: str) -> bool:  # pragma: no cover
                            raise RuntimeError(f"unexpected trading_day request without open positions: {day}")

                        base_trading_day_fn = _unused_trading_day
            cached_quote_fn = _cached_exit_quote_wrapper(base_quote_fn, date_str)
            cached_trading_day_fn = _cached_trading_day_wrapper(base_trading_day_fn)
        else:
            if trading_day_fn is None:

                async def _default_entry_trading_day(day: str) -> bool:
                    async with aiohttp.ClientSession() as entry_session:
                        entry_client = KisApiClient(**kis_data_client_kwargs())
                        return await is_kis_trading_day(entry_client, entry_session, day)

                cached_trading_day_fn = _cached_trading_day_wrapper(_default_entry_trading_day)
            else:
                cached_trading_day_fn = _cached_trading_day_wrapper(trading_day_fn)

        for tier in tiers:
            try:
                tier_ledger = PaperLedger(tier_paper_dir(tier.tier_id))
                n_fills = await run_paper_session(
                    decision_date,
                    phase=phase,
                    ledger=tier_ledger,
                    quote_fn=cached_quote_fn,
                    session=effective_session,
                    now_fn=now_fn,
                    sleep_fn=sleep_fn,
                    trading_day_fn=cached_trading_day_fn,
                    record_fn=None,
                    session_day_fn=session_day_fn,
                    seed_capital=tier.seed_capital_krw,
                    load_picks_fn=functools.partial(load_tier_decision, tier_id=tier.tier_id),
                    max_notional_per_order_krw=tier.max_notional_per_order_krw,
                )
                results[tier.tier_id] = n_fills
            except Exception as exc:
                logger.exception(
                    "[EXEC] stage=tier_paper_%s tier_id=%s status=ERROR reason=%s: %s",
                    phase,
                    tier.tier_id,
                    type(exc).__name__,
                    exc,
                )
                results[tier.tier_id] = 0
        return results
    finally:
        if owned_session is not None:
            await owned_session.close()  # pragma: no cover - live KIS boundary


def main() -> None:  # pragma: no cover - CLI entry; logic covered via run_paper_session scenarios
    parser = argparse.ArgumentParser(description="Paper-trading daily session (no real orders)")
    parser.add_argument("--phase", choices=["entry", "exit"], required=True)
    parser.add_argument("--date", default=None, help="Decision date YYYY-MM-DD (default today)")
    args = parser.parse_args()
    now = pd.Timestamp.now(tz="Asia/Seoul")
    if args.date:
        decision_date = pd.Timestamp(args.date)
    elif args.phase == "entry":
        decision_date = resolve_entry_decision_date(now)
    else:
        decision_date = now.normalize().tz_localize(None)
    asyncio.run(
        run_paper_session(
            decision_date, phase=args.phase, record_fn=functools.partial(record_run_outcome, f"paper_{args.phase}")
        )
    )
    try:
        asyncio.run(run_tier_paper_sessions(decision_date, phase=args.phase))
    except Exception as exc:
        logger.exception(
            "[EXEC] stage=tier_paper_%s status=ERROR reason=%s: %s",
            args.phase,
            type(exc).__name__,
            exc,
        )


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
