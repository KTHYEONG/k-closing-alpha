from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from src.daily import paper_trade
from src.data.capture_contracts import SessionClock
from src.data.session_calendar import SessionDay, SessionKind
from src.execution.cost_model import krx_tick_size_asof
from src.execution.order_contract import EntryPick, size_entry_orders
from src.execution.paper_broker import PaperLedger, PaperOrder, build_continuous_1519_fill, side_fee_krw
from src.strategy.regime_sizing import ExecutionRoute
from src.tools.run_outcome import RUN_OUTCOME_NO_DECISION


@pytest.fixture(autouse=True)
def _standard_session(monkeypatch) -> None:
    def _resolve(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    monkeypatch.setattr(paper_trade, "resolve_session_day", _resolve)


def test_size_entry_orders_cash_buffer_bounds_and_conservation() -> None:
    picks = [
        EntryPick(symbol="005930", allocation=0.5, pred=0.9, decision_price=10_000, limit_price=10_300),
        EntryPick(symbol="000660", allocation=0.5, pred=0.8, decision_price=20_000, limit_price=20_600),
    ]
    qty_buffered = size_entry_orders(
        picks, capital_krw=10_000_000, max_notional_per_order_krw=10_000_000, cash_buffer_ratio=0.02
    )
    total_cost = sum(
        qty_buffered[p.symbol] * p.limit_price + side_fee_krw(qty_buffered[p.symbol] * p.limit_price)
        for p in picks
    )
    assert total_cost <= 9_800_000
    assert qty_buffered["005930"] == 4_900_000 // 10_300
    assert qty_buffered["000660"] == 4_900_000 // 20_600

    # Default cash_buffer_ratio=0.0 preserves full capital sizing.
    qty_unbuffered = size_entry_orders(picks, capital_krw=10_000_000, max_notional_per_order_krw=10_000_000)
    assert qty_unbuffered["005930"] > qty_buffered["005930"]

    for bad_ratio in (-0.01, 1.0, 1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cash_buffer_ratio"):
            size_entry_orders(
                picks, capital_krw=10_000_000, max_notional_per_order_krw=10_000_000, cash_buffer_ratio=bad_ratio
            )


def test_build_continuous_1519_fill_adds_one_tick_and_ignores_close() -> None:
    placed = pd.Timestamp("2026-09-10 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="2026-09-10:005930:entry",
        decision_date="2026-09-10",
        symbol="005930",
        side="buy",
        qty=10,
        limit_price=10_300,
        placed_at=placed,
        reason="entry",
    )
    snapshot_row = {
        "종목코드": "005930",
        "결정_종가": 10_000.0,
        "종가": 99_999.0,
        "종가_확정": False,
        "시장구분": "KOSPI",
    }
    fill = build_continuous_1519_fill(order, snapshot_row)
    expected_tick = int(
        krx_tick_size_asof(
            np.array([10_000.0]),
            np.array([pd.Timestamp("2026-09-10")]),
            np.array(["KOSPI"]),
        )[0]
    )
    assert fill is not None
    assert fill.fill_price == 10_000 + expected_tick
    assert fill.trigger == "continuous_1519"
    assert fill.filled_at == placed
    assert fill.order_id == order.order_id
    assert fill.qty == 10


def test_build_continuous_1519_fill_fail_closed_on_missing_decision_price() -> None:
    placed = pd.Timestamp("2026-09-10 15:20:00", tz="Asia/Seoul")
    buy_order = PaperOrder(
        order_id="2026-09-10:005930:entry",
        decision_date="2026-09-10",
        symbol="005930",
        side="buy",
        qty=10,
        limit_price=10_300,
        placed_at=placed,
        reason="entry",
    )
    for bad_row in (
        {"종가": 10_000},
        {"결정_종가": None},
        {"결정_종가": 0},
        {"결정_종가": 0.4},
        {"결정_종가": -500},
        {"결정_종가": "bad"},
        {"결정_종가": float("nan")},
        {"결정_종가": float("inf")},
    ):
        assert build_continuous_1519_fill(buy_order, bad_row) is None

    bad_date_order = PaperOrder(
        order_id="bad:005930:entry",
        decision_date="",
        symbol="005930",
        side="buy",
        qty=10,
        limit_price=10_300,
        placed_at=placed,
        reason="entry",
    )
    assert build_continuous_1519_fill(bad_date_order, {"결정_종가": 10_000}) is None

    sell_order = PaperOrder(
        order_id="2026-09-10:005930:exit",
        decision_date="2026-09-10",
        symbol="005930",
        side="sell",
        qty=10,
        limit_price=None,
        placed_at=placed,
        reason="open_exit",
    )
    assert build_continuous_1519_fill(sell_order, {"결정_종가": 10_000}) is None

    zero_qty_order = PaperOrder(
        order_id="2026-09-10:005930:entry",
        decision_date="2026-09-10",
        symbol="005930",
        side="buy",
        qty=0,
        limit_price=10_300,
        placed_at=placed,
        reason="entry",
    )
    assert build_continuous_1519_fill(zero_qty_order, {"결정_종가": 10_000}) is None


def test_paper_entry_regime_gate_closed_records_no_decision(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)
    monkeypatch.setattr(
        paper_trade,
        "load_topk_decision",
        lambda _d: pd.DataFrame(
            {
                "symbol": ["005930", "000660"],
                "allocation": [0.0, 0.0],
                "close": [70_000, 200_000],
                "pred": [0.4, 0.2],
                "execution_route": [ExecutionRoute.CONTINUOUS_1519.value, ExecutionRoute.AUCTION_1530.value],
                "decided_at": [pd.Timestamp("2026-09-10 15:23:00", tz="Asia/Seoul")] * 2,
            }
        ),
    )
    outcomes: list[tuple[str, dict[str, object]]] = []
    ledger = PaperLedger(root=tmp_path)

    n = asyncio.run(
        paper_trade.run_paper_session(
            pd.Timestamp("2026-09-10"),
            phase="entry",
            ledger=ledger,
            session=None,
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
            record_fn=lambda outcome, **kwargs: outcomes.append((outcome, kwargs)),
        )
    )

    assert n == 0
    assert not (tmp_path / "orders.parquet").exists()
    assert not (tmp_path / "fills.parquet").exists()
    decisions = pd.read_parquet(tmp_path / "decisions.parquet")
    assert len(decisions) == 1
    assert decisions.iloc[0]["reason"] == "regime_gate_closed"
    assert outcomes == [(RUN_OUTCOME_NO_DECISION, {"run_date": "2026-09-10", "reason": "regime_gate_closed"})]


def test_paper_entry_hybrid_routes_continuous_and_auction_separately(tmp_path, monkeypatch) -> None:
    kst = "Asia/Seoul"
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 5_000_000)
    monkeypatch.setattr(
        paper_trade,
        "load_topk_decision",
        lambda _d: pd.DataFrame(
            {
                "symbol": ["005930", "000660"],
                "allocation": [0.5, 0.5],
                "close": [10_000, 20_000],
                "pred": [0.9, 0.5],
                "execution_route": [ExecutionRoute.CONTINUOUS_1519.value, ExecutionRoute.AUCTION_1530.value],
                "decided_at": [pd.Timestamp("2026-09-10 15:19:30", tz=kst)] * 2,
            }
        ),
    )
    ts = pd.Timestamp("2026-09-10 15:30:20", tz=kst)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda _d: pd.DataFrame(
            {
                "종목코드": ["005930", "000660"],
                "결정_종가": [10_000.0, 20_000.0],
                "종가": [99_999.0, 20_200.0],
                "종가_확정": [False, True],
                "시장구분": ["KOSPI", "KOSPI"],
                "execution_timestamp": [ts, ts],
            }
        ),
    )
    ledger = PaperLedger(root=tmp_path)

    n = asyncio.run(
        paper_trade.run_paper_session(
            pd.Timestamp("2026-09-10"),
            phase="entry",
            ledger=ledger,
            session=None,
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz=kst),
        )
    )

    assert n == 2
    fills = pd.read_parquet(tmp_path / "fills.parquet").set_index("symbol")
    tick_10k = int(
        krx_tick_size_asof(
            np.array([10_000.0]),
            np.array([pd.Timestamp("2026-09-10")]),
            np.array(["KOSPI"]),
        )[0]
    )
    assert fills.loc["005930", "trigger"] == "continuous_1519"
    assert int(fills.loc["005930", "fill_price"]) == 10_000 + tick_10k
    assert fills.loc["000660", "trigger"] == "auction_close"
    assert int(fills.loc["000660", "fill_price"]) == 20_200


def test_paper_entry_compounds_above_seed_capital(tmp_path, monkeypatch) -> None:
    kst = "Asia/Seoul"
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 20_000_000)

    ledger = PaperLedger(root=tmp_path)
    prior_buy = {
        "order_id": "2026-09-09:005930:entry",
        "symbol": "005930",
        "side": "buy",
        "qty": 100,
        "fill_price": 50_000,
        "filled_at": pd.Timestamp("2026-09-09 15:30:20", tz=kst),
        "decision_date": "2026-09-09",
        "trigger": "auction_close",
        "entry_order_id": None,
    }
    prior_sell = {
        "order_id": "2026-09-09:005930:entry:exit:2026-09-10",
        "symbol": "005930",
        "side": "sell",
        "qty": 100,
        "fill_price": 100_000,
        "filled_at": pd.Timestamp("2026-09-10 09:00:00", tz=kst),
        "decision_date": "2026-09-10",
        "trigger": "auction_open",
        "entry_order_id": "2026-09-09:005930:entry",
    }
    ledger.record([prior_buy, prior_sell], kind="fills")

    monkeypatch.setattr(
        paper_trade,
        "load_topk_decision",
        lambda _d: pd.DataFrame(
            {
                "symbol": ["000660"],
                "allocation": [1.0],
                "close": [10_000],
                "pred": [0.8],
                "decided_at": [pd.Timestamp("2026-09-10 15:23:00", tz=kst)],
            }
        ),
    )
    ts = pd.Timestamp("2026-09-10 15:30:20", tz=kst)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda _d: pd.DataFrame(
            {
                "종목코드": ["000660"],
                "종가": [10_000],
                "종가_확정": [True],
                "execution_timestamp": [ts],
            }
        ),
    )

    n = asyncio.run(
        paper_trade.run_paper_session(
            pd.Timestamp("2026-09-10"),
            phase="entry",
            ledger=ledger,
            session=None,
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz=kst),
        )
    )

    assert n == 1
    fills = pd.read_parquet(tmp_path / "fills.parquet")
    new_buy = fills[fills["order_id"] == "2026-09-10:000660:entry"].iloc[0]
    # Uncompounded seed cap (10M) would buy <= 10M / 10,300 = 970 shares; compounded cash (~14.98M) * 0.98 buys > 1,400 shares.
    assert int(new_buy["qty"]) > 1_000
    assert int(new_buy["qty"]) * 10_300 <= int(14_980_000 * 0.98) + 10_300


def test_paper_entry_mixed_zero_allocation_skips_zero_pick(tmp_path, monkeypatch) -> None:
    kst = "Asia/Seoul"
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 5_000_000)
    monkeypatch.setattr(
        paper_trade,
        "load_topk_decision",
        lambda _d: pd.DataFrame(
            {
                "symbol": ["005930", "000660"],
                "allocation": [0.5, 0.0],
                "close": [10_000, 20_000],
                "pred": [0.9, 0.1],
                "execution_route": [ExecutionRoute.CONTINUOUS_1519.value, ExecutionRoute.AUCTION_1530.value],
                "decided_at": [pd.Timestamp("2026-09-10 15:19:30", tz=kst)] * 2,
            }
        ),
    )
    ts = pd.Timestamp("2026-09-10 15:30:20", tz=kst)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda _d: pd.DataFrame(
            {
                "종목코드": ["005930", "000660"],
                "결정_종가": [10_000.0, 20_000.0],
                "종가": [10_100.0, 20_100.0],
                "종가_확정": [False, True],
                "시장구분": ["KOSPI", "KOSPI"],
                "execution_timestamp": [ts, ts],
            }
        ),
    )
    ledger = PaperLedger(root=tmp_path)

    n = asyncio.run(
        paper_trade.run_paper_session(
            pd.Timestamp("2026-09-10"),
            phase="entry",
            ledger=ledger,
            session=None,
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz=kst),
        )
    )

    assert n == 1
    orders = pd.read_parquet(tmp_path / "orders.parquet").set_index("symbol")
    assert orders.loc["005930", "status"] == "FILLED"
    assert orders.loc["000660", "status"] == "ZERO_QTY"
    assert int(orders.loc["000660", "qty"]) == 0


@pytest.mark.parametrize(
    "decided_at",
    [pd.Timestamp("2026-09-10 15:21:49", tz="Asia/Seoul"), pd.NaT, pd.Timestamp("2026-09-10 15:19:30"), "not-a-time"],
    ids=["decided_after_fill", "missing", "naive", "unparseable"],
)
def test_paper_entry_continuous_route_downgrades_when_not_decided_by_fill_time(tmp_path, monkeypatch, decided_at) -> None:
    # 2026-12-21: CONTINUOUS_1519 fills were stamped 15:20:00 while the decision was made 15:21:49 (lookahead).
    kst = "Asia/Seoul"
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 5_000_000)
    monkeypatch.setattr(
        paper_trade,
        "load_topk_decision",
        lambda _d: pd.DataFrame(
            {
                "symbol": ["005930"],
                "allocation": [1.0],
                "close": [10_000],
                "pred": [0.9],
                "execution_route": [ExecutionRoute.CONTINUOUS_1519.value],
                "decided_at": [decided_at],
            }
        ),
    )
    ts = pd.Timestamp("2026-09-10 15:30:20", tz=kst)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda _d: pd.DataFrame(
            {
                "종목코드": ["005930"],
                "결정_종가": [10_000.0],
                "종가": [10_100.0],
                "종가_확정": [True],
                "시장구분": ["KOSPI"],
                "execution_timestamp": [ts],
            }
        ),
    )
    ledger = PaperLedger(root=tmp_path)

    asyncio.run(
        paper_trade.run_paper_session(
            pd.Timestamp("2026-09-10"),
            phase="entry",
            ledger=ledger,
            session=None,
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz=kst),
        )
    )

    fills_path = tmp_path / "fills.parquet"
    triggers = set(pd.read_parquet(fills_path)["trigger"]) if fills_path.exists() else set()
    assert "continuous_1519" not in triggers
