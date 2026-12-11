"""Invariant guards for the aftermarket-inclusive broker volume capture that completes the shadow panel."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.daily import broker_panel as mod
from src.daily import broker_volume as cli
from src.data import research_store

_SEOUL = ZoneInfo("Asia/Seoul")
_DAY = "2026-12-11"
_DAY_YMD = "20261211"
_CAPTURE_AT = datetime(2026, 12, 11, 20, 25, tzinfo=_SEOUL)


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
    def __init__(self, rows: dict[str, dict[str, Any]], *, fail_batches: frozenset[int] = frozenset()) -> None:
        self.rows = rows
        self.fail_batches = fail_batches
        self.batches: list[list[str]] = []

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
    async def get_multi_quotes(self, session: Any, codes: list[str]) -> list[dict[str, Any]]:
        raise AssertionError("no vendor call expected")


def _k_row(code: str, close: int, *, dt: str = _DAY_YMD, qty: int = 100) -> dict[str, Any]:
    return {
        "stk_cd": code,
        "dt": dt,
        "open_pric": str(close),
        "high_pric": str(close),
        "low_pric": str(close),
        "close_pric": str(close),
        "base_pric": str(close),
        "trde_qty": str(qty),
        "trde_prica": "182",
        "stkcnt": "27931",
        "cntr_tm": f"{_DAY_YMD}200000",
    }


def _l_row(code: str, close: int, *, qty: int = 200) -> dict[str, Any]:
    return {
        "shcode": code,
        "price": str(close),
        "open": str(close),
        "high": str(close),
        "low": str(close),
        "volume": str(qty),
        "value": "364",
        "jnilclose": str(close),
    }


@pytest.fixture
def env(monkeypatch, tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=history))
    monkeypatch.setattr(mod, "_capture_root", lambda *a, **k: tmp_path / "capture")
    return tmp_path


def _seed_panel(kiwoom_symbols: list[str], ls_symbols: list[str] = ()) -> None:
    universe = pd.DataFrame(
        {"symbol": kiwoom_symbols + list(ls_symbols), "market": "KOSPI", "close": 5000.0}
    )
    kiwoom = {s: {**mod.parse_kiwoom_row(_k_row(s, 5000)), "received_at": None} for s in kiwoom_symbols}
    ls = {s: {**mod.parse_ls_row(_l_row(s, 5000)), "received_at": None} for s in ls_symbols}
    frame = mod.build_broker_panel(pd.Timestamp(_DAY).date(), universe, kiwoom, {}, ls, run_id="seed")
    research_store.write_research_partition(frame, mod.BROKER_PANEL_DATASET, _DAY, overwrite=False)


def _run(*, now: datetime, kiwoom: Any, ls: Any, recorder: _Recorder | None = None) -> str:
    return mod.run_broker_volume(now=now, kiwoom=kiwoom, ls=ls, on_outcome=recorder)


def _volume() -> pd.DataFrame:
    return research_store.read_research_partition(mod.BROKER_VOLUME_DATASET, _DAY).set_index("symbol")


def test_outside_window_skips_without_vendor_calls(env) -> None:
    _seed_panel(["A"])
    for moment in (datetime(2026, 12, 11, 20, 21, tzinfo=_SEOUL), datetime(2026, 12, 11, 20, 34, tzinfo=_SEOUL)):
        recorder = _Recorder()
        outcome = _run(now=moment, kiwoom=_SilentKiwoom(), ls=_SilentLs(), recorder=recorder)
        assert outcome == "SKIPPED"
        assert recorder.outcomes[0][1]["reason"] == "outside_window"
    assert not research_store.research_partition_path(mod.BROKER_VOLUME_DATASET, _DAY).exists()


def test_window_opens_at_2022_and_captures(env) -> None:
    _seed_panel(["A"])
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000)})
    outcome = _run(now=datetime(2026, 12, 11, 20, 22, tzinfo=_SEOUL), kiwoom=kiwoom, ls=_SilentLs())
    assert outcome == "OK"
    assert kiwoom.batches == [["A"]]


def test_kiwoom_then_ls_for_missing_symbols(env) -> None:
    _seed_panel(["A", "B", "M"])
    panel_path = research_store.research_partition_path(mod.BROKER_PANEL_DATASET, _DAY)
    panel_before = panel_path.read_bytes()
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000), "B": _k_row("B", 5000)})
    ls = _FakeLs({"M": _l_row("M", 5000)})
    recorder = _Recorder()
    outcome = _run(now=_CAPTURE_AT, kiwoom=kiwoom, ls=ls, recorder=recorder)
    assert outcome == "OK"
    assert ls.batches == [["M"]]
    volume = _volume()
    assert list(volume.index) == ["A", "B", "M"]
    assert list(volume["volume_source"]) == ["kiwoom", "kiwoom", "ls"]
    assert recorder.outcomes[0][1]["metrics"]["missing"] == 0
    assert panel_path.read_bytes() == panel_before


def test_wrong_dt_row_is_not_used_and_ls_is_asked(env) -> None:
    _seed_panel(["A", "B"])
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000, dt="20261210"), "B": _k_row("B", 5000)})
    ls = _FakeLs({"A": _l_row("A", 5000)})
    outcome = _run(now=_CAPTURE_AT, kiwoom=kiwoom, ls=ls)
    assert outcome == "OK"
    assert ls.batches == [["A"]]
    assert _volume().loc["A", "volume_source"] == "ls"


def test_both_absent_fails_and_writes_nothing(env) -> None:
    _seed_panel(["A"])
    recorder = _Recorder()
    kiwoom = _FakeKiwoom({"A": _k_row("A", 5000)}, fail_batches=frozenset({0}))
    ls = _FakeLs({"A": _l_row("A", 5000)}, fail_batches=frozenset({0}))
    outcome = _run(now=_CAPTURE_AT, kiwoom=kiwoom, ls=ls, recorder=recorder)
    assert outcome == "FAILED"
    assert recorder.outcomes[0][0] == "DEGRADED"
    assert recorder.outcomes[0][1]["reason"] == "both_sources_absent"
    assert not research_store.research_partition_path(mod.BROKER_VOLUME_DATASET, _DAY).exists()


@pytest.mark.parametrize(("outcome", "exit_code"), [("FAILED", 1), ("OK", None)])
def test_cli_exit_code_follows_outcome(monkeypatch, outcome: str, exit_code: int | None) -> None:
    monkeypatch.setattr(cli, "run_broker_volume", lambda **kwargs: outcome)
    if exit_code is None:
        cli.main()
    else:
        with pytest.raises(SystemExit) as info:
            cli.main()
        assert info.value.code == exit_code


def test_needs_panel_partition(env) -> None:
    recorder = _Recorder()
    outcome = _run(now=_CAPTURE_AT, kiwoom=_SilentKiwoom(), ls=_SilentLs(), recorder=recorder)
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "no_panel"


def test_complete_volume_partition_is_idempotent(env) -> None:
    _seed_panel(["A", "B"])
    first = _run(now=_CAPTURE_AT, kiwoom=_FakeKiwoom({"A": _k_row("A", 5000), "B": _k_row("B", 5000)}), ls=_SilentLs())
    assert first == "OK"
    recorder = _Recorder()
    second = _run(now=_CAPTURE_AT, kiwoom=_SilentKiwoom(), ls=_SilentLs(), recorder=recorder)
    assert second == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "already_captured"


def test_non_trading_day_skips(env) -> None:
    _seed_panel(["A"])
    recorder = _Recorder()
    saturday = datetime(2026, 12, 12, 20, 25, tzinfo=_SEOUL)
    outcome = _run(now=saturday, kiwoom=_SilentKiwoom(), ls=_SilentLs(), recorder=recorder)
    assert outcome == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "non_trading_day"


def test_rerun_never_replaces_partition_with_no_larger_capture(env) -> None:
    _seed_panel(["A", "B"])
    first = _run(now=_CAPTURE_AT, kiwoom=_FakeKiwoom({"A": _k_row("A", 5000)}), ls=_FakeLs({}))
    assert first == "DEGRADED"
    recorder = _Recorder()
    second = _run(now=_CAPTURE_AT, kiwoom=_FakeKiwoom({"B": _k_row("B", 5000)}), ls=_FakeLs({}), recorder=recorder)
    assert second == "DEGRADED"
    assert list(_volume().index) == ["A"]
    assert recorder.outcomes[0][1]["reason"] == "volume_incomplete"
    assert recorder.outcomes[0][1]["metrics"]["missing"] == 1
