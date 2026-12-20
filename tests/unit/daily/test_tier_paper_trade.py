from __future__ import annotations

import asyncio
import logging

import pandas as pd
import pytest

from src.daily import paper_trade
from src.data.capture_contracts import SessionClock
from src.data.session_calendar import SessionDay, SessionKind
from src.execution.paper_broker import PaperLedger, side_fee_krw
from src.strategy.capital_tiers import (
    CAPITAL_TIERS,
    TIER_10M_M2,
    TIER_100M,
    TIER_500M,
    persist_tier_decision,
    tier_decision_path,
    tier_paper_dir,
)


async def _open_day(_day: str) -> bool:
    return True


@pytest.fixture(autouse=True)
def _isolated_tier_env(tmp_path, monkeypatch) -> None:
    """Isolate tier decision/ledger/price paths and force STANDARD session in unit tests."""
    monkeypatch.setattr(paper_trade.settings, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(paper_trade.settings, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(paper_trade.settings, "PAPER_DIR", tmp_path / "data" / "paper")
    monkeypatch.setattr(
        paper_trade.settings,
        "PRICE_HISTORY_PARQUET_PATH",
        tmp_path / "parquet" / "price_history.parquet",
    )

    def _resolve(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    monkeypatch.setattr(paper_trade, "resolve_session_day", _resolve)


def _persist_deterministic_tier_decision(
    decision_date: pd.Timestamp,
    tier_id: str,
    picks: pd.DataFrame,
) -> None:
    persist_tier_decision(decision_date, tier_id, picks, bundle_dir=f"models/tiers/{tier_id}")
    target = tier_decision_path(tier_id)
    df = pd.read_parquet(target)
    df["decided_at"] = pd.Timestamp(f"{decision_date.strftime('%Y-%m-%d')} 15:21:00", tz="Asia/Seoul")
    df.to_parquet(target, index=False)


def _five_pick_frame(close: int = 50_000) -> pd.DataFrame:
    symbols = ["005930", "000660", "035420", "051910", "005380"]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "allocation": [0.2] * 5,
            "close": [close] * 5,
            "pred": [0.5, 0.4, 0.3, 0.2, 0.1],
            "execution_route": ["AUCTION_1530"] * 5,
        }
    )


def _archive_snapshot_for(symbols: list[str], close: int, date_str: str) -> pd.DataFrame:
    ts = pd.Timestamp(f"{date_str} 15:30:20", tz="Asia/Seoul")
    return pd.DataFrame(
        {
            "종목코드": symbols,
            "종가": [close] * len(symbols),
            "종가_확정": [True] * len(symbols),
            "execution_timestamp": [ts] * len(symbols),
        }
    )


def test_tier_entry_uses_tier_seed_capital_and_high_order_cap(monkeypatch) -> None:
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 5_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)

    decision_date = pd.Timestamp("2026-09-10")
    date_str = "2026-09-10"
    picks = _five_pick_frame(close=50_000)
    _persist_deterministic_tier_decision(decision_date, TIER_100M.tier_id, picks)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(picks["symbol"].tolist(), 50_000, d),
    )

    results = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            decision_date,
            "entry",
            tiers=(TIER_100M,),
            now_fn=lambda: pd.Timestamp(f"{date_str} 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    assert results == {TIER_100M.tier_id: 5}
    tier_dir = tier_paper_dir(TIER_100M.tier_id)
    fills = pd.read_parquet(tier_dir / "fills.parquet")
    assert len(fills) == 5
    notionals = (fills["fill_price"] * fills["qty"]).tolist()
    # 100M * 0.98 * 0.2 = 19.6M target; at limit 51,500 -> 380 shares * 50,000 = 19,000,000 (> 5M Tier 1 cap).
    assert all(18_000_000 <= n <= 19_600_000 for n in notionals)
    assert not paper_trade.settings.PAPER_DIR.exists()


def test_tier_entry_conserves_cash_and_nav_for_500m(monkeypatch) -> None:
    monkeypatch.setattr(paper_trade.settings, "ORDER_MAX_NOTIONAL_PER_ORDER_KRW", 5_000_000)
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    monkeypatch.setattr(paper_trade.settings, "PAPER_SEED_CAPITAL", 10_000_000)

    decision_date = pd.Timestamp("2026-09-10")
    date_str = "2026-09-10"
    picks = _five_pick_frame(close=100_000)
    _persist_deterministic_tier_decision(decision_date, TIER_500M.tier_id, picks)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(picks["symbol"].tolist(), 100_000, d),
    )

    results = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            decision_date,
            "entry",
            tiers=(TIER_500M,),
            now_fn=lambda: pd.Timestamp(f"{date_str} 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    assert results == {TIER_500M.tier_id: 5}
    tier_dir = tier_paper_dir(TIER_500M.tier_id)
    fills = pd.read_parquet(tier_dir / "fills.parquet")
    nav_df = pd.read_parquet(tier_dir / "nav.parquet")
    assert len(nav_df) == 1
    row = nav_df.iloc[0]

    expected_cost_basis = int((fills["fill_price"] * fills["qty"]).sum())
    expected_buy_fees = sum(side_fee_krw(int(r["fill_price"]) * int(r["qty"])) for _, r in fills.iterrows())

    assert int(row["seed_capital"]) == 500_000_000
    assert int(row["open_cost_basis"]) == expected_cost_basis
    assert int(row["open_buy_fees"]) == expected_buy_fees
    assert int(row["cash"]) + int(row["open_cost_basis"]) + int(row["open_buy_fees"]) == 500_000_000
    assert int(row["nav"]) == 500_000_000 - int(row["open_buy_fees"])


def test_tier_exit_deduplicates_open_quotes_across_tiers(monkeypatch) -> None:
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    entry_date = pd.Timestamp("2026-09-10")
    exit_date = pd.Timestamp("2026-09-11")

    for tier in (TIER_10M_M2, TIER_100M):
        picks = pd.DataFrame(
            {
                "symbol": ["005930"],
                "allocation": [1.0],
                "close": [70_000],
                "pred": [0.5],
                "execution_route": ["AUCTION_1530"],
            }
        )
        _persist_deterministic_tier_decision(entry_date, tier.tier_id, picks)

    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(["005930"], 70_000, d),
    )

    entry_res = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            entry_date,
            "entry",
            tiers=(TIER_10M_M2, TIER_100M),
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )
    assert entry_res == {TIER_10M_M2.tier_id: 1, TIER_100M.tier_id: 1}

    quote_calls: dict[str, int] = {}

    async def _counting_quote(code: str) -> paper_trade.DatedOpenQuote:
        quote_calls[code] = quote_calls.get(code, 0) + 1
        return paper_trade.DatedOpenQuote(symbol=code, business_date="2026-09-11", open_price=72_000)

    exit_res = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            exit_date,
            "exit",
            tiers=(TIER_10M_M2, TIER_100M),
            quote_fn=_counting_quote,
            now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    assert exit_res == {TIER_10M_M2.tier_id: 1, TIER_100M.tier_id: 1}
    assert quote_calls == {"005930": 1}

    for tier in (TIER_10M_M2, TIER_100M):
        tdir = tier_paper_dir(tier.tier_id)
        fills = pd.read_parquet(tdir / "fills.parquet")
        trades = pd.read_parquet(tdir / "trades.parquet")
        assert set(fills["side"]) == {"buy", "sell"}
        assert len(trades) == 1
        assert int(trades.iloc[0]["exit_price"]) == 72_000
        assert len(PaperLedger(tdir).load_open_positions()) == 0


def test_tier_exit_does_not_cache_unformed_quotes(monkeypatch) -> None:
    monkeypatch.setattr(paper_trade.settings, "ORDER_ENTRY_LIMIT_BUFFER_BP", 300.0)
    entry_date = pd.Timestamp("2026-09-10")
    exit_date = pd.Timestamp("2026-09-11")

    for tier in (TIER_10M_M2, TIER_100M):
        picks = pd.DataFrame(
            {
                "symbol": ["005930"],
                "allocation": [1.0],
                "close": [70_000],
                "pred": [0.5],
                "execution_route": ["AUCTION_1530"],
            }
        )
        _persist_deterministic_tier_decision(entry_date, tier.tier_id, picks)

    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(["005930"], 70_000, d),
    )
    asyncio.run(
        paper_trade.run_tier_paper_sessions(
            entry_date,
            "entry",
            tiers=(TIER_10M_M2, TIER_100M),
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    attempts = 0

    async def _flaky_then_valid_quote(code: str) -> paper_trade.DatedOpenQuote:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return paper_trade.DatedOpenQuote(symbol=code, business_date="2026-09-11", open_price=0)
        return paper_trade.DatedOpenQuote(symbol=code, business_date="2026-09-11", open_price=71_500)

    async def _no_sleep(_sec: float) -> None:
        return None

    exit_res = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            exit_date,
            "exit",
            tiers=(TIER_10M_M2, TIER_100M),
            quote_fn=_flaky_then_valid_quote,
            sleep_fn=_no_sleep,
            now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    assert exit_res == {TIER_10M_M2.tier_id: 1, TIER_100M.tier_id: 1}
    # First attempt returned open_price=0 (uncached), second returned valid open_price (cached for tier 2).
    assert attempts == 2


def test_tier_exit_skips_http_when_no_open_positions(monkeypatch) -> None:
    async def _fail_quote(_code: str) -> paper_trade.DatedOpenQuote:
        raise AssertionError("quote_fn must not be called when no tier has open positions")

    res_with_fn = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            pd.Timestamp("2026-09-11"),
            "exit",
            quote_fn=_fail_quote,
            now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )
    assert res_with_fn == {t.tier_id: 0 for t in CAPITAL_TIERS}

    monkeypatch.setattr(
        paper_trade,
        "kis_data_client_kwargs",
        lambda: (_ for _ in ()).throw(AssertionError("KIS client must not be built without open positions")),
    )
    monkeypatch.setattr(
        paper_trade.aiohttp,
        "ClientSession",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("HTTP session must not be opened without open positions")),
    )
    res_default = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            pd.Timestamp("2026-09-11"),
            "exit",
            now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
        )
    )
    assert res_default == {t.tier_id: 0 for t in CAPITAL_TIERS}


def test_tier_fault_isolation_continues_remaining_tiers(monkeypatch, caplog) -> None:
    decision_date = pd.Timestamp("2026-09-10")
    picks = pd.DataFrame(
        {
            "symbol": ["005930"],
            "allocation": [1.0],
            "close": [70_000],
            "pred": [0.5],
            "execution_route": ["AUCTION_1530"],
        }
    )
    _persist_deterministic_tier_decision(decision_date, TIER_10M_M2.tier_id, picks)
    _persist_deterministic_tier_decision(decision_date, TIER_100M.tier_id, picks)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(["005930"], 70_000, d),
    )

    real_ledger = PaperLedger
    broken_dir = tier_paper_dir(TIER_10M_M2.tier_id)

    def _failing_first_ledger(root=None, **kwargs):
        if root is not None and str(root) == str(broken_dir):
            raise RuntimeError("simulated ledger corruption")
        return real_ledger(root=root, **kwargs)

    monkeypatch.setattr(paper_trade, "PaperLedger", _failing_first_ledger)

    with caplog.at_level(logging.ERROR):
        results = asyncio.run(
            paper_trade.run_tier_paper_sessions(
                decision_date,
                "entry",
                tiers=(TIER_10M_M2, TIER_100M),
                now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
                trading_day_fn=_open_day,
            )
        )

    assert results == {TIER_10M_M2.tier_id: 0, TIER_100M.tier_id: 1}
    assert any(
        "stage=tier_paper_entry" in rec.message and f"tier_id={TIER_10M_M2.tier_id}" in rec.message
        for rec in caplog.records
    )
    fills = pd.read_parquet(tier_paper_dir(TIER_100M.tier_id) / "fills.parquet")
    assert len(fills) == 1


def test_tier_sessions_rejects_unknown_phase() -> None:
    with pytest.raises(ValueError, match="unknown phase"):
        asyncio.run(paper_trade.run_tier_paper_sessions(pd.Timestamp("2026-09-10"), "rebalance"))


def test_tier_exit_default_client_shares_session_and_caches_oracles(monkeypatch) -> None:
    entry_date = pd.Timestamp("2026-09-10")
    exit_date = pd.Timestamp("2026-09-11")
    picks = pd.DataFrame(
        {
            "symbol": ["005930"],
            "allocation": [1.0],
            "close": [70_000],
            "pred": [0.5],
            "execution_route": ["AUCTION_1530"],
        }
    )
    for tier in (TIER_10M_M2, TIER_100M):
        _persist_deterministic_tier_decision(entry_date, tier.tier_id, picks)

    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(["005930"], 70_000, d),
    )
    asyncio.run(
        paper_trade.run_tier_paper_sessions(
            entry_date,
            "entry",
            tiers=(TIER_10M_M2, TIER_100M),
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    client_builds = 0
    quote_calls = 0
    day_calls = 0
    sentinel_session = object()

    class _DummyClient:
        pass

    def _build_client(**_kwargs):
        nonlocal client_builds
        client_builds += 1
        return _DummyClient()

    async def _fake_quote(_client, session, code: str, date_str: str) -> paper_trade.DatedOpenQuote:
        nonlocal quote_calls
        assert session is sentinel_session
        quote_calls += 1
        return paper_trade.DatedOpenQuote(symbol=code, business_date=date_str, open_price=72_500)

    async def _fake_trading_day(_client, session, _day: str) -> bool:
        nonlocal day_calls
        assert session is sentinel_session
        day_calls += 1
        return True

    monkeypatch.setattr(paper_trade, "kis_data_client_kwargs", lambda: {"app_key": "k"})
    monkeypatch.setattr(paper_trade, "KisApiClient", _build_client)
    monkeypatch.setattr(paper_trade, "fetch_krx_dated_open_quote", _fake_quote)
    monkeypatch.setattr(paper_trade, "is_kis_trading_day", _fake_trading_day)

    exit_res = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            exit_date,
            "exit",
            tiers=(TIER_10M_M2, TIER_100M),
            session=sentinel_session,  # type: ignore[arg-type]
            now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
        )
    )

    assert exit_res == {TIER_10M_M2.tier_id: 1, TIER_100M.tier_id: 1}
    assert client_builds == 1
    assert quote_calls == 1
    assert day_calls == 1


def test_tier_entry_caches_default_trading_day_when_decisions_empty(monkeypatch) -> None:
    day_calls = 0

    class _DummySession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def _fake_trading_day(_client, _session, _day: str) -> bool:
        nonlocal day_calls
        day_calls += 1
        return False

    monkeypatch.setattr(paper_trade.aiohttp, "ClientSession", lambda: _DummySession())
    monkeypatch.setattr(paper_trade, "kis_data_client_kwargs", lambda: {"app_key": "k"})
    monkeypatch.setattr(paper_trade, "KisApiClient", lambda **_kw: object())
    monkeypatch.setattr(paper_trade, "is_kis_trading_day", _fake_trading_day)

    res = asyncio.run(
        paper_trade.run_tier_paper_sessions(
            pd.Timestamp("2026-09-10"),
            "entry",
            tiers=(TIER_10M_M2, TIER_100M),
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
        )
    )

    assert res == {TIER_10M_M2.tier_id: 0, TIER_100M.tier_id: 0}
    assert day_calls == 1


def test_tier_exit_probe_fault_isolation_continues_remaining_tiers(monkeypatch, caplog) -> None:
    entry_date = pd.Timestamp("2026-09-10")
    exit_date = pd.Timestamp("2026-09-11")
    picks = pd.DataFrame(
        {
            "symbol": ["005930"],
            "allocation": [1.0],
            "close": [70_000],
            "pred": [0.5],
            "execution_route": ["AUCTION_1530"],
        }
    )
    _persist_deterministic_tier_decision(entry_date, TIER_100M.tier_id, picks)
    monkeypatch.setattr(
        paper_trade,
        "fetch_archive_snapshot",
        lambda d: _archive_snapshot_for(["005930"], 70_000, d),
    )
    asyncio.run(
        paper_trade.run_tier_paper_sessions(
            entry_date,
            "entry",
            tiers=(TIER_100M,),
            now_fn=lambda: pd.Timestamp("2026-09-10 15:34:00", tz="Asia/Seoul"),
            trading_day_fn=_open_day,
        )
    )

    real_ledger = PaperLedger
    broken_dir = tier_paper_dir(TIER_10M_M2.tier_id)

    def _failing_first_ledger(root=None, **kwargs):
        if root is not None and str(root) == str(broken_dir):
            raise RuntimeError("simulated exit ledger corruption")
        return real_ledger(root=root, **kwargs)

    async def _valid_quote(code: str) -> paper_trade.DatedOpenQuote:
        return paper_trade.DatedOpenQuote(symbol=code, business_date="2026-09-11", open_price=72_000)

    async def _fake_trading_day(_client, _session, _day: str) -> bool:
        return True

    monkeypatch.setattr(paper_trade, "PaperLedger", _failing_first_ledger)
    monkeypatch.setattr(paper_trade, "kis_data_client_kwargs", lambda: {"app_key": "k"})
    monkeypatch.setattr(paper_trade, "KisApiClient", lambda **_kw: object())
    monkeypatch.setattr(paper_trade, "is_kis_trading_day", _fake_trading_day)

    with caplog.at_level(logging.ERROR):
        exit_res = asyncio.run(
            paper_trade.run_tier_paper_sessions(
                exit_date,
                "exit",
                tiers=(TIER_10M_M2, TIER_100M),
                quote_fn=_valid_quote,
                session=object(),  # type: ignore[arg-type]
                now_fn=lambda: pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul"),
            )
        )

    assert exit_res == {TIER_10M_M2.tier_id: 0, TIER_100M.tier_id: 1}
    assert any(
        "stage=tier_paper_exit" in rec.message and f"tier_id={TIER_10M_M2.tier_id}" in rec.message
        for rec in caplog.records
    )
