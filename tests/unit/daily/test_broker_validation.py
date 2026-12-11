"""Invariant guards for the time-boxed KRX validation of broker-sourced rows and classification."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.config.broker_source import BROKER_KRX_VALIDATION_DATASET, BROKER_VALIDATION_SPEC
from src.daily import broker_validation as mod
from src.daily.broker_classification import BROKER_CLASSIFICATION_DATASET
from src.daily.broker_panel import BROKER_PANEL_COLUMNS, BROKER_PANEL_DATASET, BROKER_VOLUME_DATASET
from src.data import research_store
from src.data.price_rows import KRX_ROW_COLUMNS

_SEOUL = ZoneInfo("Asia/Seoul")
_DAY = "2026-12-15"
_RUN_1040 = datetime(2026, 12, 16, 10, 40, tzinfo=_SEOUL)
_RUN_1310 = datetime(2026, 12, 16, 13, 10, tzinfo=_SEOUL)


class _Recorder:
    def __init__(self) -> None:
        self.outcomes: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, outcome: str, *, run_date: str, reason: str = "", metrics: dict[str, Any] | None = None) -> None:
        self.outcomes.append((outcome, {"run_date": run_date, "reason": reason, "metrics": metrics or {}}))


@pytest.fixture(autouse=True)
def _isolated_history(monkeypatch, tmp_path):
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=tmp_path / "history"))


def _panel_row(symbol: str, close: float, prev: float, volume: float, value: float, mcap: float) -> dict[str, Any]:
    row = dict.fromkeys(BROKER_PANEL_COLUMNS)
    row.update({
        "date": pd.Timestamp(_DAY), "symbol": symbol, "market": "KOSPI", "open": close, "high": close, "low": close,
        "close": close, "prev_close": prev, "volume": volume, "trade_value_100m": value, "market_cap_100m": mcap,
        "kiwoom_present": True, "ls_present": True, "db_present": True, "close_agree": True, "base_agree": True,
        "corporate_action_suspect": False, "panel_status": "CONFIRMED", "run_id": "r",
    })
    return row


def _broker_classification(symbols: dict[str, bool]) -> pd.DataFrame:
    rows = [{
        "date": pd.Timestamp(_DAY), "symbol": sym, "market": "KOSPI", "security_group_code": "01", "spac": False,
        "etf_code": "0", "is_common_code": True, "designated_admin": False, "designated_caution": False,
        "is_screenable": flag, "run_id": "r", "received_at": pd.Timestamp(_DAY),
    } for sym, flag in symbols.items()]
    return pd.DataFrame(rows)


def _seed_broker_day(*, broker_close: float = 70000.0) -> None:
    panel = pd.DataFrame([
        _panel_row("005930", broker_close, 69000.0, 1000.0, 70.0, 4000.0),
        _panel_row("000660", 200000.0, 198000.0, 500.0, 100.0, 1500.0),
    ])
    volume = pd.DataFrame([
        {"date": pd.Timestamp(_DAY), "symbol": "005930", "volume": 1000.0, "trade_value_100m": 70.0},
        {"date": pd.Timestamp(_DAY), "symbol": "000660", "volume": 500.0, "trade_value_100m": 100.0},
    ])
    research_store.write_research_partition(panel, BROKER_PANEL_DATASET, _DAY, overwrite=False)
    research_store.write_research_partition(volume, BROKER_VOLUME_DATASET, _DAY, overwrite=False)
    research_store.write_research_partition(
        _broker_classification({"005930": True, "000660": True}), BROKER_CLASSIFICATION_DATASET, _DAY, overwrite=False
    )


def _krx_rows(close_005930: float = 70000.0, *, extra: str | None = None) -> pd.DataFrame:
    symbols = [
        ("005930", close_005930, 69000.0, 1000.0, 70.0, 4000.0),
        ("000660", 200000.0, 198000.0, 500.0, 100.0, 1500.0),
    ]
    if extra:
        symbols.append((extra, 1000.0, 1000.0, 10.0, 0.1, 100.0))
    rows = [{
        "date": pd.Timestamp(_DAY), "symbol": s, "open": c, "high": c, "low": c, "close": c, "prev_close": p,
        "volume": v, "trade_value_100m": val, "market_cap_100m": m, "market": "KOSPI",
    } for s, c, p, v, val, m in symbols]
    return pd.DataFrame(rows, columns=list(KRX_ROW_COLUMNS))


def _krx_class(flags: dict[str, bool]) -> pd.DataFrame:
    return pd.DataFrame([{
        "date": pd.Timestamp(_DAY), "symbol": s, "security_group": "주권", "security_kind": "보통주",
        "section_type": "", "is_screenable": f,
    } for s, f in flags.items()])


def _patch_krx(monkeypatch, rows: pd.DataFrame | Exception, classes: pd.DataFrame | None = None) -> list[str]:
    calls: list[str] = []

    def _fetch(day, cfg, *, on_page=None):
        calls.append("krx_prices")
        if isinstance(rows, Exception):
            raise rows
        return rows

    def _classify(day, cfg, *, on_page=None):
        calls.append("krx_classification")
        return classes if classes is not None else _krx_class({"005930": True, "000660": True})

    monkeypatch.setattr(mod, "fetch_krx_daily", _fetch)
    monkeypatch.setattr(mod, "fetch_security_classification", _classify)
    return calls


def test_pass_writes_verdict_once(monkeypatch) -> None:
    # Given: identical broker and KRX rows for 12-15
    _seed_broker_day()
    _patch_krx(monkeypatch, _krx_rows())
    recorder = _Recorder()

    # When
    first = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))
    second = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))

    # Then: the day passes, the verdict partition is written once, and the rerun has nothing to validate
    assert first == "OK"
    assert second == "SKIPPED"
    stored = research_store.read_research_partition(BROKER_KRX_VALIDATION_DATASET, _DAY)
    assert stored["verdict"].tolist() == ["PASS"]
    assert recorder.outcomes[-1][1]["reason"] == "nothing_to_validate"


def test_mismatch_fails_with_sample(monkeypatch) -> None:
    # Given: the broker close for 005930 differs from KRX
    _seed_broker_day(broker_close=70100.0)
    _patch_krx(monkeypatch, _krx_rows(close_005930=70000.0))
    recorder = _Recorder()

    # When
    outcome = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))

    # Then: the day fails with the close reason and the mismatching symbol is listed as evidence
    assert outcome == "DEGRADED"
    stored = research_store.read_research_partition(BROKER_KRX_VALIDATION_DATASET, _DAY)
    assert stored["verdict"].tolist() == ["FAIL"]
    assert "close_eq=" in stored["reasons"].iloc[0]
    assert recorder.outcomes[-1][1]["reason"] == "broker_krx_mismatch"
    assert recorder.outcomes[-1][1]["metrics"]["samples"]["close"] == ["005930"]


def test_broker_only_symbol_fails() -> None:
    # Given: an eligible broker symbol (999999) that KRX does not list
    broker = _krx_rows().iloc[:1].copy()
    extra = broker.copy()
    extra["symbol"] = "999999"
    broker = pd.concat([broker, extra], ignore_index=True)
    krx = _krx_rows().iloc[:1].copy()

    # When
    verdict, reasons, _metrics = mod.judge_broker_rows(broker, krx, {"eligible": 2}, BROKER_VALIDATION_SPEC)

    # Then
    assert verdict == "FAIL"
    assert "broker_only=1>0" in reasons


def test_value_within_one_million_krw_tolerance() -> None:
    # Given: one symbol whose broker value differs from KRX by 900,000 KRW, then by 1,100,000 KRW
    def _judge(delta_krw: float):
        broker = _krx_rows().iloc[:1].copy()
        krx = _krx_rows().iloc[:1].copy()
        broker["trade_value_100m"] = krx["trade_value_100m"].iloc[0] + delta_krw / 1e8
        return mod.judge_broker_rows(broker, krx, {"eligible": 1}, BROKER_VALIDATION_SPEC)

    # When
    _, within_reasons, within_metrics = _judge(900_000.0)
    _, outside_reasons, outside_metrics = _judge(1_100_000.0)

    # Then
    assert within_metrics["value_within"] == 1.0
    assert not any(r.startswith("value_within") for r in within_reasons)
    assert outside_metrics["value_within"] == 0.0
    assert any(r.startswith("value_within") for r in outside_reasons)


def test_krx_outage_before_last_slot_is_skipped_and_after_is_degraded(monkeypatch) -> None:
    # Given: KRX raises on every call
    _seed_broker_day()
    _patch_krx(monkeypatch, RuntimeError("KRX read timed out"))
    recorder = _Recorder()

    # When
    early = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))
    late = asyncio.run(mod.run_broker_validation(now=_RUN_1310, krx_cfg=object(), on_outcome=recorder))

    # Then: before 13:10 the outage is only a skip; at 13:10 it is degraded; no verdict is written either time
    assert early == "SKIPPED"
    assert late == "DEGRADED"
    assert recorder.outcomes[-1][1]["reason"] == "krx_unavailable"
    assert research_store.list_research_partition_dates(BROKER_KRX_VALIDATION_DATASET) == []


def test_main_exits_zero_on_krx_outage(monkeypatch) -> None:
    # Given: KRX is down at 10:40
    _seed_broker_day()
    _patch_krx(monkeypatch, RuntimeError("KRX read timed out"))
    monkeypatch.setattr(mod, "_now", lambda: _RUN_1040)
    monkeypatch.setattr(mod, "record_run_outcome", lambda *args, **kwargs: None)

    # When / Then: an outage is evidence, so the CLI returns normally
    assert mod.main() is None


def test_coverage_and_market_cap_thresholds_fail_with_reasons() -> None:
    # Given: the broker covers one of the two KRX symbols, and its market cap differs by 10 percent
    broker = _krx_rows().iloc[:1].copy()
    broker["market_cap_100m"] = broker["market_cap_100m"] * 1.1
    krx = _krx_rows()

    # When
    verdict, reasons, metrics = mod.judge_broker_rows(broker, krx, {"eligible": 1}, BROKER_VALIDATION_SPEC)

    # Then
    assert verdict == "FAIL"
    assert metrics["coverage"] == 0.5
    assert any(r.startswith("coverage=0.5<") for r in reasons)
    assert any(r.startswith("mcap_rel_p99=") for r in reasons)


def test_missing_broker_classification_fails(monkeypatch) -> None:
    # Given: the broker classification snapshot is absent for 12-15
    _seed_broker_day()
    research_store.research_partition_path(BROKER_CLASSIFICATION_DATASET, _DAY).unlink()
    _patch_krx(monkeypatch, _krx_rows())
    recorder = _Recorder()

    # When
    outcome = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))

    # Then
    assert outcome == "DEGRADED"
    stored = research_store.read_research_partition(BROKER_KRX_VALIDATION_DATASET, _DAY)
    assert "classification_agree=0<" in stored["reasons"].iloc[0]


def test_empty_krx_day_is_unavailable_not_a_verdict(monkeypatch) -> None:
    # Given: KRX publishes no rows for 12-15
    _seed_broker_day()
    _patch_krx(monkeypatch, pd.DataFrame(columns=list(KRX_ROW_COLUMNS)))
    recorder = _Recorder()

    # When
    outcome = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=recorder))

    # Then: before 13:10 this is a skip with no verdict written
    assert outcome == "SKIPPED"
    assert research_store.list_research_partition_dates(BROKER_KRX_VALIDATION_DATASET) == []


def test_non_trading_day_skips_without_krx_call(monkeypatch) -> None:
    # Given: a Saturday run with a broker day waiting
    _seed_broker_day()
    calls = _patch_krx(monkeypatch, _krx_rows())
    recorder = _Recorder()

    # When
    outcome = asyncio.run(mod.run_broker_validation(
        now=datetime(2026, 12, 19, 10, 40, tzinfo=_SEOUL), krx_cfg=object(), on_outcome=recorder
    ))

    # Then
    assert outcome == "SKIPPED"
    assert recorder.outcomes[-1][1]["reason"] == "non_trading_day"
    assert calls == []


def test_only_in_period_days_with_both_captures_are_candidates(monkeypatch) -> None:
    # Given: 12-10 is before the first broker date, 12-14 has no volume capture, 12-15 is complete
    _seed_broker_day()
    for iso in ("2026-12-10", "2026-12-14"):
        research_store.write_research_partition(
            pd.DataFrame([_panel_row("005930", 70000.0, 69000.0, 1000.0, 70.0, 4000.0)]),
            BROKER_PANEL_DATASET,
            iso,
            overwrite=False,
        )
    _patch_krx(monkeypatch, _krx_rows())

    # When
    outcome = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=_Recorder()))

    # Then: only 12-15 is validated
    assert outcome == "OK"
    assert research_store.list_research_partition_dates(BROKER_KRX_VALIDATION_DATASET) == [_DAY]


def test_clock_default_is_kst() -> None:
    assert mod._now().utcoffset() == _SEOUL.utcoffset(datetime(2026, 12, 15))


def test_period_over_skips_without_krx_call(monkeypatch) -> None:
    # Given: the run is on 2027-01-04, after the validation period
    _seed_broker_day()
    calls = _patch_krx(monkeypatch, _krx_rows())
    recorder = _Recorder()

    # When
    outcome = asyncio.run(mod.run_broker_validation(
        now=datetime(2027, 1, 4, 10, 40, tzinfo=_SEOUL), krx_cfg=object(), on_outcome=recorder
    ))

    # Then
    assert outcome == "SKIPPED"
    assert recorder.outcomes[-1][1]["reason"] == "validation_period_over"
    assert calls == []


def test_disjoint_krx_classification_fails(monkeypatch) -> None:
    # Given: KRX classification lists no symbol the broker snapshot has
    _seed_broker_day()
    _patch_krx(monkeypatch, _krx_rows(), classes=_krx_class({"999999": True}))

    # When
    asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=_Recorder()))

    # Then
    stored = research_store.read_research_partition(BROKER_KRX_VALIDATION_DATASET, _DAY)
    assert "classification_agree=0<" in stored["reasons"].iloc[0]


def test_shadow_compare_failure_does_not_change_verdict(monkeypatch) -> None:
    # Given: the shadow comparison writer raises; the verdict must still be written
    _seed_broker_day()
    _patch_krx(monkeypatch, _krx_rows())

    def _boom(*args, **kwargs):
        raise OSError("compare store unavailable")

    monkeypatch.setattr(mod, "compare_with_krx", _boom)

    # When
    outcome = asyncio.run(mod.run_broker_validation(now=_RUN_1040, krx_cfg=object(), on_outcome=_Recorder()))

    # Then
    assert outcome == "OK"
    assert research_store.read_research_partition(BROKER_KRX_VALIDATION_DATASET, _DAY)["verdict"].tolist() == ["PASS"]
