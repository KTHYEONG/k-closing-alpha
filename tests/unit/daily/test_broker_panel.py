"""Invariant guards for the shadow broker post-close panel and its KRX comparison."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.daily import broker_panel as mod
from src.data import research_store
from src.data.capture_contracts import SessionClock

_SEOUL = ZoneInfo("Asia/Seoul")
_REAL_PAUSE = mod._pause
_DAY = date(2026, 12, 11)
_DAY_YMD = "20261211"
_PREV = pd.Timestamp("2026-12-10")
_IN_WINDOW = datetime(2026, 12, 11, 15, 35, tzinfo=_SEOUL)


class _Recorder:
    def __init__(self) -> None:
        self.outcomes: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, outcome: str, *, run_date: str, reason: str = "", metrics: dict[str, Any] | None = None) -> None:
        self.outcomes.append((outcome, {"run_date": run_date, "reason": reason, "metrics": metrics or {}}))


class _FakeKiwoom:
    def __init__(self, rows: dict[str, dict[str, Any]], *, fail_batches: frozenset[int] = frozenset()) -> None:
        self.rows = rows
        self.fail_batches = fail_batches
        self.batches: list[list[str]] = []

    async def get_stock_info_batch(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        index = len(self.batches)
        self.batches.append(list(codes))
        if index in self.fail_batches:
            raise RuntimeError("Kiwoom ka10095 failed: return_code=7")
        return [self.rows[c] for c in codes if c in self.rows]


class _FakeLs:
    def __init__(
        self,
        rows: dict[str, dict[str, Any]],
        *,
        fail_batches: frozenset[int] = frozenset(),
        master: list[dict[str, Any]] | None = None,
        master_error: Exception | None = None,
    ) -> None:
        self.rows = rows
        self.fail_batches = fail_batches
        self.batches: list[list[str]] = []
        self.master = [] if master is None else master
        self.master_error = master_error

    async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
        if self.master_error is not None:
            raise self.master_error
        return list(self.master)

    async def get_multi_quotes(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        index = len(self.batches)
        self.batches.append(list(codes))
        if index in self.fail_batches:
            raise RuntimeError("LS t8407 failed: rsp_cd=IGW00201")
        return [self.rows[c] for c in codes if c in self.rows]


class _SilentKiwoom:
    async def get_stock_info_batch(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        raise AssertionError("no vendor call expected")


class _SilentLs:
    async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
        raise AssertionError("no vendor call expected")

    async def get_multi_quotes(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        raise AssertionError("no vendor call expected")


class _FakeDb:
    def __init__(self, rows: dict[str, dict[str, Any]], *, fail_batches: frozenset[int] = frozenset()) -> None:
        self.rows = rows
        self.fail_batches = fail_batches
        self.batches: list[list[str]] = []

    async def get_multi_price(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        index = len(self.batches)
        self.batches.append(list(codes))
        if index in self.fail_batches:
            raise RuntimeError("DB MULTIPRICE failed: rsp_cd=99999")
        return [self.rows[c] for c in codes if c in self.rows]


class _RecordingStore:
    def __init__(self) -> None:
        self.responses: list[Any] = []

    def append_response(self, response: Any) -> None:
        self.responses.append(response)


def _d_row(code: str, close: int, *, base: int = 5000) -> dict[str, Any]:
    return {"Iscd": code, "Prpr": str(close), "Sdpr": str(base), "Oprc": str(close), "Hprc": str(close), "Lprc": str(close)}


def _k_row(code: str, close: int, *, base: int | None = 5000, dt: str = _DAY_YMD, qty: int = 100) -> dict[str, Any]:
    return {
        "stk_cd": code,
        "dt": dt,
        "open_pric": str(close),
        "high_pric": str(close),
        "low_pric": str(close),
        "close_pric": str(close),
        "base_pric": "" if base is None else str(base),
        "trde_qty": str(qty),
        "trde_prica": "182",
        "stkcnt": "27931",
        "cntr_tm": f"{_DAY_YMD}153000",
    }


def _l_row(code: str, close: int, *, qty: int = 100) -> dict[str, Any]:
    return {
        "shcode": code,
        "price": str(close),
        "open": str(close),
        "high": str(close),
        "low": str(close),
        "volume": str(qty),
        "value": "182",
        "jnilclose": "5000",
    }


def _universe(symbols: list[str], closes: list[float] | None = None) -> pd.DataFrame:
    closes = closes or [5000.0] * len(symbols)
    return pd.DataFrame({"symbol": symbols, "market": ["KOSPI"] * len(symbols), "close": closes})


@pytest.fixture(autouse=True)
def pauses(monkeypatch) -> list[float]:
    recorded: list[float] = []

    async def _record(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(mod, "_pause", _record)
    return recorded


@pytest.fixture
def env(monkeypatch, tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=history))
    monkeypatch.setattr(mod, "_capture_root", lambda *a, **k: tmp_path / "capture")
    return tmp_path


def _write_history(tmp_path, symbols: list[str]) -> object:
    path = tmp_path / "price_history.parquet"
    frame = pd.DataFrame(
        {
            "date": [_PREV] * len(symbols),
            "symbol": symbols,
            "market": ["KOSPI"] * len(symbols),
            "close": [5000.0] * len(symbols),
        }
    )
    frame.to_parquet(path)
    return path


def _run(env, *, now: datetime, symbols, kiwoom, ls, recorder=None, db=None) -> str:
    history = _write_history(env, symbols)
    return asyncio.run(
        mod.run_broker_panel(
            now=now, kiwoom=kiwoom, db=_FakeDb({}) if db is None else db, ls=ls, history_path=history, on_outcome=recorder
        )
    )


def _partition_path(dataset: str) -> Any:
    return research_store.research_partition_path(dataset, _DAY.isoformat())


def test_window_follows_session_clock() -> None:
    close = datetime(2026, 12, 11, 16, 30, tzinfo=_SEOUL)
    clock = SessionClock(
        trading_date=_DAY,
        open_at=datetime(2026, 12, 11, 9, 0, tzinfo=_SEOUL),
        close_at=close,
        close_confirmation_deadline=close + timedelta(minutes=10),
        provenance="test",
    )
    start, end = mod.capture_window(clock)
    assert start == datetime(2026, 12, 11, 16, 33, tzinfo=_SEOUL)
    assert end == datetime(2026, 12, 11, 16, 40, tzinfo=_SEOUL)


def test_after_window_skips_without_vendor_calls(env) -> None:
    recorder = _Recorder()
    outcome = _run(
        env,
        now=datetime(2026, 12, 11, 15, 40, tzinfo=_SEOUL),
        symbols=["000001"],
        kiwoom=_SilentKiwoom(),
        ls=_SilentLs(),
        recorder=recorder,
    )
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "after_window"
    assert not _partition_path(mod.BROKER_PANEL_DATASET).exists()


def test_before_window_skips_without_vendor_calls(env) -> None:
    recorder = _Recorder()
    outcome = _run(
        env,
        now=datetime(2026, 12, 11, 15, 32, tzinfo=_SEOUL),
        symbols=["000001"],
        kiwoom=_SilentKiwoom(),
        ls=_SilentLs(),
        recorder=recorder,
    )
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "before_window"


def test_non_numeric_vendor_field_maps_to_none() -> None:
    parsed = mod.parse_ls_row({"price": "N/A", "open": "", "high": "1", "low": "1", "volume": "1", "value": "0", "jnilclose": "1"})
    assert parsed["close"] is None and parsed["open"] is None


def test_kiwoom_signed_strings_parse_to_absolute_ints() -> None:
    parsed = mod.parse_kiwoom_row(
        {"close_pric": "-5200", "open_pric": "+5240", "base_pric": "+5240", "trde_prica": "182", "stkcnt": "27931", "trde_qty": "10"}
    )
    assert parsed["close"] == 5200
    assert parsed["open"] == 5240
    assert parsed["prev_close"] == 5240
    assert parsed["trade_value_100m"] == pytest.approx(1.82)
    assert parsed["market_cap_100m"] == 27931 * 1000 * 5200 / 1e8


def test_status_rules_cover_confirmed_conflict_single_and_missing() -> None:
    universe = _universe(["A", "B", "C", "D"])
    kiwoom = {
        "A": {**mod.parse_kiwoom_row(_k_row("A", 5000)), "received_at": None},
        "B": {**mod.parse_kiwoom_row(_k_row("B", 5100)), "received_at": None},
        "C": {**mod.parse_kiwoom_row(_k_row("C", 5200)), "received_at": None},
    }
    ls = {
        "A": {**mod.parse_ls_row(_l_row("A", 5000)), "received_at": None},
        "B": {**mod.parse_ls_row(_l_row("B", 5000)), "received_at": None},
    }
    raw = mod.build_broker_panel(_DAY, universe, kiwoom, {}, ls, run_id="r")
    assert list(raw.columns) == list(mod.BROKER_PANEL_COLUMNS)
    frame = raw.set_index("symbol")
    assert list(frame.loc[["A", "B", "C", "D"], "panel_status"]) == ["CONFIRMED", "CONFLICT", "SINGLE_SOURCE", "MISSING"]
    assert frame.loc["D", ["open", "high", "low", "close", "prev_close"]].isna().all()


def test_ls_batch_failure_is_partial_not_fatal(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 52)]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols})
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols}, fail_batches=frozenset({0}))
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, recorder=recorder)
    assert recorder.outcomes[0][1]["metrics"]["failed_batches"] == 1
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert not bool(panel.loc["000001", "ls_present"])
    assert panel.loc["000051", "panel_status"] == "CONFIRMED"


def test_window_closing_mid_run_stops_remaining_batches(env, monkeypatch) -> None:
    symbols = [f"{i:06d}" for i in range(1, 52)]
    state = {"after": False}
    monkeypatch.setattr(mod, "_now", lambda: datetime(2026, 12, 11, 15, 41, tzinfo=_SEOUL) if state["after"] else _IN_WINDOW)

    class _ClosingKiwoom(_FakeKiwoom):
        async def get_stock_info_batch(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
            rows = await super().get_stock_info_batch(session, codes)
            state["after"] = True
            return rows

    recorder = _Recorder()
    kiwoom = _ClosingKiwoom({s: _k_row(s, 5000) for s in symbols})
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols})
    history = _write_history(env, symbols)
    asyncio.run(mod.run_broker_panel(kiwoom=kiwoom, db=_FakeDb({}), ls=ls, history_path=history, on_outcome=recorder))
    assert len(kiwoom.batches) == 1
    assert ls.batches == []
    assert recorder.outcomes[0][1]["metrics"]["stop_reason"] == "window_closed"


def test_clock_helper_is_aware_seoul() -> None:
    assert mod._now().utcoffset() == timedelta(hours=9)


def test_halted_row_keeps_zero_ohlc() -> None:
    halted = {"stk_cd": "A", "dt": _DAY_YMD, "open_pric": "0", "high_pric": "0", "low_pric": "0", "close_pric": "5000", "base_pric": "5000", "trde_qty": "0", "trde_prica": "0", "stkcnt": "1", "cntr_tm": ""}
    parsed = {**mod.parse_kiwoom_row(halted), "received_at": None}
    frame = mod.build_broker_panel(_DAY, _universe(["A"]), {"A": parsed}, {}, {}, run_id="r")
    assert frame.loc[0, ["open", "high", "low", "volume"]].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_bad_dt_row_dropped_and_counted(env) -> None:
    symbols = ["A", "B"]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000, dt="20261210"), "B": _k_row("B", 5000)})
    ls = _FakeLs({"A": _l_row("A", 5000), "B": _l_row("B", 5000)})
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, recorder=recorder)
    metrics = recorder.outcomes[0][1]["metrics"]
    assert metrics["kiwoom_bad_date"] == 1
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert bool(panel.loc["A", "kiwoom_present"]) is False
    assert panel.loc["A", "panel_status"] == "SINGLE_SOURCE"
    assert panel.loc["B", "panel_status"] == "CONFIRMED"


def test_batch_failure_is_partial_not_fatal(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 52)]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols}, fail_batches=frozenset({1}))
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols})
    outcome = _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, recorder=recorder)
    assert outcome in ("OK", "DEGRADED")
    assert recorder.outcomes[0][1]["metrics"]["failed_batches"] == 1
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert not bool(panel.loc["000051", "kiwoom_present"])
    assert bool(panel.loc["000001", "kiwoom_present"])


def test_both_sources_absent_writes_nothing(env) -> None:
    recorder = _Recorder()
    outcome = _run(
        env,
        now=_IN_WINDOW,
        symbols=["A"],
        kiwoom=_FakeKiwoom({}),
        ls=_FakeLs({}),
        recorder=recorder,
    )
    assert outcome == "FAILED"
    assert recorder.outcomes[0][0] == "DEGRADED"
    assert recorder.outcomes[0][1]["reason"] == "both_sources_absent"
    assert not _partition_path(mod.BROKER_PANEL_DATASET).exists()


def test_rerun_keeps_better_partition(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 13)]

    def _vendors(n_confirmed: int) -> tuple[_FakeKiwoom, _FakeLs]:
        covered = symbols[:n_confirmed]
        return (
            _FakeKiwoom({s: _k_row(s, 5000) for s in covered}),
            _FakeLs({s: _l_row(s, 5000) for s in covered}),
        )

    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=_vendors(10)[0], ls=_vendors(10)[1])
    path = _partition_path(mod.BROKER_PANEL_DATASET)
    before = path.read_bytes()
    recorder = _Recorder()
    outcome = _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=_vendors(8)[0], ls=_vendors(8)[1], recorder=recorder)
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "already_captured"
    assert path.read_bytes() == before

    kiwoom, ls = _vendors(12)
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls)
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat())
    assert int((panel["panel_status"] == "CONFIRMED").sum()) == 12


def test_raw_responses_captured_before_parse(env, monkeypatch) -> None:
    store = _RecordingStore()
    monkeypatch.setattr(mod, "CaptureStore", lambda root: store)
    malformed = _k_row("A", 5000, dt="20261210")
    kiwoom = _FakeKiwoom({"A": malformed})
    ls = _FakeLs({"A": _l_row("A", 5000)})
    _run(env, now=_IN_WINDOW, symbols=["A"], kiwoom=kiwoom, ls=ls)
    kiwoom_payloads = [r.payload for r in store.responses if r.context.vendor == "kiwoom"]
    assert kiwoom_payloads == [{"atn_stk_infr": [malformed]}]
    assert {r.context.endpoint for r in store.responses} == {"ka10095", "t8407", "t8436", "MULTIPRICE"}


def test_compare_summary_rates(env) -> None:
    broker_rows = {
        "A": {"open": 5000.0, "high": 5000.0, "low": 5000.0, "close": 5000.0, "prev_close": 5000.0, "volume": 100.0, "trade_value_100m": 1.0, "market_cap_100m": 10.0, "received_at": None, "cntr_tm": None},
        "B": {"open": 5000.0, "high": 5000.0, "low": 5000.0, "close": 5100.0, "prev_close": 5000.0, "volume": 110.0, "trade_value_100m": 1.0, "market_cap_100m": 10.0, "received_at": None, "cntr_tm": None},
    }
    kiwoom = {"A": broker_rows["A"], "B": broker_rows["B"], "C": {**broker_rows["A"]}}
    frame = mod.build_broker_panel(_DAY, _universe(["A", "B", "C"]), kiwoom, {}, {}, run_id="r")
    research_store.write_research_partition(frame, mod.BROKER_PANEL_DATASET, _DAY.isoformat(), overwrite=False)
    krx = pd.DataFrame(
        {
            "date": [pd.Timestamp(_DAY)] * 3,
            "symbol": ["A", "B", "D"],
            "market": ["KOSPI"] * 3,
            "open": [5000.0, 5000.0, 1.0],
            "high": [5000.0, 5000.0, 1.0],
            "low": [5000.0, 5000.0, 1.0],
            "close": [5000.0, 5000.0, 1.0],
            "prev_close": [5000.0, 5000.0, 1.0],
            "volume": [100.0, 100.0, 1.0],
            "trade_value_100m": [1.0, 1.0, 1.0],
            "market_cap_100m": [10.0, 10.0, 1.0],
        }
    )
    summary = mod.compare_with_krx(_DAY, krx)
    assert summary is not None
    assert summary["krx_only"] == 1 and summary["broker_only"] == 1
    assert summary["close_eq_rate_all"] == pytest.approx(0.5)
    assert summary["volume_rel_p99"] == pytest.approx(0.099)
    assert mod.compare_with_krx(_DAY, krx) is None
    assert _partition_path(mod.BROKER_COMPARE_DATASET).exists()


def test_non_trading_day_skips(env) -> None:
    recorder = _Recorder()
    outcome = _run(
        env,
        now=datetime(2026, 12, 12, 15, 35, tzinfo=_SEOUL),
        symbols=["000001"],
        kiwoom=_SilentKiwoom(),
        ls=_SilentLs(),
        recorder=recorder,
    )
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "non_trading_day"


@pytest.mark.parametrize(("outcome", "exit_code"), [("FAILED", 1), ("OK", None)])
def test_main_exit_code_follows_outcome(monkeypatch, outcome: str, exit_code: int | None) -> None:
    async def _fake_run(**kwargs: Any) -> str:
        return outcome

    monkeypatch.setattr(mod, "run_broker_panel", _fake_run)
    if exit_code is None:
        mod.main()
    else:
        with pytest.raises(SystemExit) as info:
            mod.main()
        assert info.value.code == exit_code


def _seed_panel(symbols: list[str], *, confirmed: int) -> None:
    kiwoom = {s: {**mod.parse_kiwoom_row(_k_row(s, 5000)), "received_at": None} for s in symbols[:confirmed]}
    ls = {s: {**mod.parse_ls_row(_l_row(s, 5000)), "received_at": None} for s in symbols[:confirmed]}
    frame = mod.build_broker_panel(_DAY, _universe(symbols), kiwoom, {}, ls, run_id="seed")
    research_store.write_research_partition(frame, mod.BROKER_PANEL_DATASET, _DAY.isoformat(), overwrite=False)


def test_base_agree_from_two_sources() -> None:
    universe = _universe(["A", "B", "C"])
    kiwoom = {s: {**mod.parse_kiwoom_row(_k_row(s, 5000, base=1000)), "received_at": None} for s in ("A", "B", "C")}
    frame = mod.build_broker_panel(
        _DAY, universe, kiwoom, {}, {}, run_id="r", ls_base={"A": 1000.0, "B": 990.0}
    ).set_index("symbol")
    assert bool(frame.loc["A", "base_agree"]) is True
    assert bool(frame.loc["B", "base_agree"]) is False
    assert frame.loc["C", "base_agree"] is pd.NA
    assert frame.loc["A", "ls_base"] == 1000.0 and frame.loc["B", "ls_base"] == 990.0
    assert pd.isna(frame.loc["C", "ls_base"])


def test_universe_adds_new_listing_and_skips_etf_and_other_gubun() -> None:
    history = pd.DataFrame({"symbol": ["A", "B"], "market": ["KOSPI", "KOSDAQ"], "close": [5000.0, 3000.0]})
    master = [
        {"shcode": "A", "gubun": "1", "etfgubun": "0", "bu12gubun": "01"},
        {"shcode": "B", "gubun": "2", "etfgubun": "0", "bu12gubun": "01"},
        {"shcode": "N", "gubun": "1", "etfgubun": "0", "bu12gubun": "01"},
        {"shcode": "E", "gubun": "1", "etfgubun": "1", "bu12gubun": "01"},
        {"shcode": "X", "gubun": "3", "etfgubun": "0", "bu12gubun": "01"},
    ]
    universe = mod._build_universe(history, master).set_index("symbol")
    assert list(universe.index) == ["A", "B", "N"]
    assert pd.isna(universe.loc["N", "close"])
    assert universe.loc["N", "market"] == "KOSPI"


def test_universe_market_follows_master() -> None:
    history = pd.DataFrame({"symbol": ["A"], "market": ["KOSDAQ"], "close": [5000.0]})
    universe = mod._build_universe(history, [{"shcode": "A", "gubun": "1", "etfgubun": "0", "bu12gubun": "01"}])
    assert universe.loc[0, "market"] == "KOSPI"
    assert universe.loc[0, "close"] == 5000.0


def test_universe_skips_master_rows_outside_krx_stock_groups() -> None:
    history = pd.DataFrame({"symbol": ["A"], "market": ["KOSPI"], "close": [5000.0]})
    master = [
        {"shcode": "A", "gubun": "1", "etfgubun": "0", "bu12gubun": "01"},
        {"shcode": "F", "gubun": "1", "etfgubun": "0", "bu12gubun": ""},
        {"shcode": "G", "gubun": "2", "etfgubun": "0", "bu12gubun": "99"},
        {"shcode": "R", "gubun": "2", "etfgubun": "0", "bu12gubun": "06"},
        {"shcode": "D", "gubun": "1", "etfgubun": "0", "bu12gubun": "03"},
    ]
    universe = mod._build_universe(history, master)
    assert list(universe["symbol"]) == ["A", "D", "R"]


def test_history_symbol_with_empty_group_master_row_stays_in_universe() -> None:
    history = pd.DataFrame({"symbol": ["F"], "market": ["KOSPI"], "close": [5000.0]})
    master = [{"shcode": "F", "gubun": "1", "etfgubun": "0", "bu12gubun": ""}]
    universe = mod._build_universe(history, master)
    assert list(universe["symbol"]) == ["F"]
    assert universe.loc[0, "close"] == 5000.0


def test_master_stocks_excludes_empty_group_for_ls_base() -> None:
    master = [
        {"shcode": "A", "gubun": "1", "etfgubun": "0", "bu12gubun": "01", "recprice": "1000"},
        {"shcode": "F", "gubun": "1", "etfgubun": "0", "bu12gubun": "", "recprice": "2000"},
    ]
    assert list(mod._master_stocks(master)) == ["A"]


def test_empty_master_returns_history_unchanged() -> None:
    history = pd.DataFrame({"symbol": ["A"], "market": ["KOSDAQ"], "close": [5000.0]})
    assert mod._build_universe(history, []) is history


def test_master_failure_keeps_history_universe(env) -> None:
    symbols = ["A", "B"]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols})
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols}, master_error=RuntimeError("LS t8436 failed: rsp_cd=IGW00201"))
    outcome = _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, recorder=recorder)
    assert outcome == "OK"
    metrics = recorder.outcomes[0][1]["metrics"]
    assert metrics["failed_batches"] == 1
    assert metrics["master_rows"] == 0
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat())
    assert list(panel["symbol"]) == symbols
    assert panel["base_agree"].isna().all()


def test_retry_slot_skips_without_vendor_calls(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 101)]
    _seed_panel(symbols, confirmed=99)
    recorder = _Recorder()
    outcome = _run(
        env,
        now=datetime(2026, 12, 11, 15, 37, tzinfo=_SEOUL),
        symbols=symbols,
        kiwoom=_SilentKiwoom(),
        ls=_SilentLs(),
        recorder=recorder,
    )
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "already_captured"


def test_retry_slot_recaptures_when_incomplete(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 101)]
    _seed_panel(symbols, confirmed=50)
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols})
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols})
    outcome = _run(
        env,
        now=datetime(2026, 12, 11, 15, 37, tzinfo=_SEOUL),
        symbols=symbols,
        kiwoom=kiwoom,
        ls=ls,
    )
    assert outcome == "OK"
    assert kiwoom.batches and ls.batches
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat())
    assert int((panel["panel_status"] == "CONFIRMED").sum()) == 100


def test_kiwoom_db_confirm_without_ls(env) -> None:
    symbols = ["A"]
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000)})
    db = _FakeDb({"A": _d_row("A", 5000)})
    ls = _FakeLs({})
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, db=db)
    assert ls.batches == []
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert panel.loc["A", "panel_status"] == "CONFIRMED"
    assert bool(panel.loc["A", "db_present"]) is True
    assert panel.loc["A", "db_base"] == 5000.0


def test_db_missing_ls_fills_confirm(env) -> None:
    symbols = ["A"]
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000)})
    ls = _FakeLs({"A": _l_row("A", 5000)})
    recorder = _Recorder()
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, db=_FakeDb({}), recorder=recorder)
    assert ls.batches == [["A"]]
    assert recorder.outcomes[0][1]["metrics"]["ls_fill_calls"] == 1
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert panel.loc["A", "panel_status"] == "CONFIRMED"
    assert bool(panel.loc["A", "db_present"]) is False


def test_kiwoom_missing_never_confirmed() -> None:
    universe = _universe(["A"])
    db = {"A": {**mod.parse_db_row(_d_row("A", 5000)), "received_at": None}}
    ls = {"A": {**mod.parse_ls_row(_l_row("A", 5000)), "received_at": None}}
    frame = mod.build_broker_panel(_DAY, universe, {}, db, ls, run_id="r")
    assert frame.loc[0, "panel_status"] == "SINGLE_SOURCE"
    assert frame.loc[0, "close"] == 5000.0


def test_zero_volume_keeps_kiwoom_zero_ohl() -> None:
    halted = {"stk_cd": "A", "dt": _DAY_YMD, "open_pric": "0", "high_pric": "0", "low_pric": "0", "close_pric": "5000", "base_pric": "5000", "trde_qty": "0", "trde_prica": "0", "stkcnt": "1", "cntr_tm": ""}
    kiwoom = {"A": {**mod.parse_kiwoom_row(halted), "received_at": None}}
    db = {"A": {**mod.parse_db_row(_d_row("A", 5000)), "received_at": None}}
    frame = mod.build_broker_panel(_DAY, _universe(["A"]), kiwoom, db, {}, run_id="r")
    assert frame.loc[0, ["open", "high", "low", "volume"]].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert frame.loc[0, "panel_status"] == "CONFIRMED"


def test_db_pacing_0_5s(env, pauses) -> None:
    symbols = [f"{i:06d}" for i in range(1, 52)]
    db = _FakeDb({s: _d_row(s, 5000) for s in symbols})
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols})
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=_FakeLs({}), db=db)
    assert len(db.batches) == 2
    assert pauses == [mod.BROKER_PANEL_SPEC.db_min_interval_s] == [0.5]


def test_ls_t8407_only_for_unresolved(env) -> None:
    symbols = ["A", "B", "C"]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000), "C": _k_row("C", 5000)})
    db = _FakeDb({"A": _d_row("A", 5000), "B": _d_row("B", 5000)})
    ls = _FakeLs({"B": _l_row("B", 5000), "C": _l_row("C", 5000)})
    _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, db=db, recorder=recorder)
    assert ls.batches == [["B", "C"]]
    assert recorder.outcomes[0][1]["metrics"]["ls_fill_calls"] == 1


def test_db_and_ls_disagreeing_without_kiwoom_is_conflict() -> None:
    db = {"A": {**mod.parse_db_row(_d_row("A", 5000)), "received_at": None}}
    ls = {"A": {**mod.parse_ls_row(_l_row("A", 5100)), "received_at": None}}
    frame = mod.build_broker_panel(_DAY, _universe(["A"]), {}, db, ls, run_id="r")
    assert frame.loc[0, "panel_status"] == "CONFLICT"
    assert frame.loc[0, "close_agree"] is pd.NA


def test_real_pause_sleeps_without_error() -> None:
    asyncio.run(_REAL_PAUSE(0.0))


def test_db_batch_failure_is_partial_not_fatal(env) -> None:
    symbols = [f"{i:06d}" for i in range(1, 52)]
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({s: _k_row(s, 5000) for s in symbols})
    db = _FakeDb({s: _d_row(s, 5000) for s in symbols}, fail_batches=frozenset({0}))
    ls = _FakeLs({s: _l_row(s, 5000) for s in symbols})
    outcome = _run(env, now=_IN_WINDOW, symbols=symbols, kiwoom=kiwoom, ls=ls, db=db, recorder=recorder)
    assert outcome == "OK"
    assert recorder.outcomes[0][1]["metrics"]["failed_batches"] == 1
    assert ls.batches == [symbols[:50]]
    panel = research_store.read_research_partition(mod.BROKER_PANEL_DATASET, _DAY.isoformat()).set_index("symbol")
    assert not bool(panel.loc["000001", "db_present"])
    assert bool(panel.loc["000051", "db_present"])
