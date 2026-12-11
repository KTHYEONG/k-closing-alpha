"""Invariant guards for the broker-sourced price_history rows and the KRX-versus-broker source switch."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from src.config.broker_source import BROKER_KRX_VALIDATION_DATASET
from src.daily import broker_rows as mod
from src.daily.broker_panel import BROKER_PANEL_DATASET, BROKER_VOLUME_DATASET
from src.data import research_store
from src.data.price_rows import KRX_ROW_COLUMNS

_DAY = date(2026, 12, 15)
_ISO = "2026-12-15"


@pytest.fixture(autouse=True)
def _isolated_research_root(monkeypatch, tmp_path):
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=tmp_path / "history"))


def _panel(**overrides) -> dict:
    row = {
        "date": pd.Timestamp(_DAY), "symbol": "A", "market": "KOSPI",
        "open": 100.0, "high": 110.0, "low": 95.0, "close": 105.0, "prev_close": 100.0,
        "volume": 100.0, "trade_value_100m": 1.0, "market_cap_100m": 5000.0,
        "panel_status": "CONFIRMED", "base_agree": True,
    }
    row.update(overrides)
    return row


def _volume(symbol: str, volume: float = 130.0, value: float = 7.0) -> dict:
    return {"date": pd.Timestamp(_DAY), "symbol": symbol, "volume": volume, "trade_value_100m": value}


def _write(dataset: str, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    research_store.write_research_partition(frame, dataset, _ISO, overwrite=False)


def test_eligible_requires_both_sources_and_base() -> None:
    # Given: A confirmed with base agreement; B single-source; C conflicting; D base disagrees; E base unknown
    _write(BROKER_PANEL_DATASET, [
        _panel(symbol="A"),
        _panel(symbol="B", panel_status="SINGLE_SOURCE"),
        _panel(symbol="C", panel_status="CONFLICT"),
        _panel(symbol="D", base_agree=False),
        _panel(symbol="E", base_agree=pd.NA),
    ])
    _write(BROKER_VOLUME_DATASET, [_volume(s) for s in "ABCDE"])

    # When
    rows, counts = mod.load_broker_rows(_DAY)

    # Then: only A is returned; B and C are not confirmed, D and E lack a verified base
    assert rows["symbol"].tolist() == ["A"]
    assert counts["not_confirmed"] == 2
    assert counts["base_unverified"] == 2
    assert counts["eligible"] == 1


def test_volume_from_final_capture() -> None:
    # Given: the 15:33 panel volume is 100 and the final 20:22 volume partition is 130
    _write(BROKER_PANEL_DATASET, [_panel(symbol="A", volume=100.0)])
    _write(BROKER_VOLUME_DATASET, [_volume("A", volume=130.0, value=7.0)])

    # When
    rows, _ = mod.load_broker_rows(_DAY)

    # Then: the row carries the final volume and value
    assert list(rows.columns) == list(KRX_ROW_COLUMNS)
    assert rows.iloc[0]["volume"] == 130.0
    assert rows.iloc[0]["trade_value_100m"] == 7.0


def test_missing_volume_excludes() -> None:
    # Given: A is confirmed but has no volume row
    _write(BROKER_PANEL_DATASET, [_panel(symbol="A")])
    _write(BROKER_VOLUME_DATASET, [_volume("Z")])

    # When
    rows, counts = mod.load_broker_rows(_DAY)

    # Then
    assert rows.empty
    assert counts["no_volume"] == 1


def test_ohlc_inconsistent_excludes_and_zero_volume_zero_ohl_is_kept() -> None:
    # Given: A traded with high below close; Z did not trade and carries open/high/low 0 (Kiwoom convention)
    _write(BROKER_PANEL_DATASET, [
        _panel(symbol="A", high=101.0),
        _panel(symbol="Z", open=0.0, high=0.0, low=0.0, close=105.0, volume=0.0),
    ])
    _write(BROKER_VOLUME_DATASET, [_volume("A"), _volume("Z", volume=0.0, value=0.0)])

    # When
    rows, counts = mod.load_broker_rows(_DAY)

    # Then
    assert rows["symbol"].tolist() == ["Z"]
    assert counts["ohlc_inconsistent"] == 1


def test_absent_partition_yields_empty_krx_shaped_frame() -> None:
    # Given: the panel exists but the volume partition does not
    _write(BROKER_PANEL_DATASET, [_panel(symbol="A")])

    # When
    rows, counts = mod.load_broker_rows(_DAY)

    # Then
    assert rows.empty
    assert list(rows.columns) == list(KRX_ROW_COLUMNS)
    assert counts == {"absent": 1}


def test_invalid_price_and_duplicate_symbols() -> None:
    # Given: A traded with a zero open; B appears twice in the panel
    _write(BROKER_PANEL_DATASET, [_panel(symbol="A", open=0.0), _panel(symbol="B"), _panel(symbol="B")])
    _write(BROKER_VOLUME_DATASET, [_volume("A"), _volume("B")])

    # When / Then: the duplicate panel symbol fails closed
    with pytest.raises(ValueError, match="panel repeats 1 symbols"):
        mod.load_broker_rows(_DAY)

    # Given: the duplicate is removed; A traded with a zero open is excluded as an invalid price
    _write_over(BROKER_PANEL_DATASET, [_panel(symbol="A", open=0.0)])
    rows, counts = mod.load_broker_rows(_DAY)
    assert rows.empty
    assert counts["invalid_price"] == 1


def _write_over(dataset: str, rows: list[dict]) -> None:
    research_store.write_research_partition(pd.DataFrame(rows), dataset, _ISO, overwrite=True)


def test_source_active_rules() -> None:
    # Given: no validation yet
    assert mod.broker_source_active(date(2026, 12, 11), date(2026, 12, 11)) is False
    assert mod.broker_source_active(date(2026, 12, 15), date(2026, 12, 15)) is False

    # When: the first validation passes
    _write_validation("2026-12-15", "PASS")

    # Then: a PASS switches the source to broker
    assert mod.broker_source_active(date(2026, 12, 16), date(2026, 12, 16)) is True
    # Then: after the validation period KRX is no longer on the daily path
    assert mod.broker_source_active(date(2026, 12, 30), date(2027, 1, 4)) is True

    # When: a later validation fails
    _write_validation("2026-12-16", "FAIL")

    # Then: the latest verdict decides and KRX is used again
    assert mod.broker_source_active(date(2026, 12, 17), date(2026, 12, 17)) is False


def _write_validation(iso: str, verdict: str) -> None:
    research_store.write_research_partition(
        pd.DataFrame([{"date": pd.Timestamp(iso), "verdict": verdict, "reasons": ""}]),
        BROKER_KRX_VALIDATION_DATASET,
        iso,
        overwrite=False,
    )


def test_non_positive_close_is_invalid_price() -> None:
    # Given: A is confirmed but its close is zero
    _write(BROKER_PANEL_DATASET, [_panel(symbol="A", close=0.0, open=0.0, high=0.0, low=0.0)])
    _write(BROKER_VOLUME_DATASET, [_volume("A", volume=0.0, value=0.0)])

    # When
    rows, counts = mod.load_broker_rows(_DAY)

    # Then
    assert rows.empty
    assert counts["invalid_price"] == 1


def test_thresholds_and_row_schema_are_shared_constants() -> None:
    from src.config.broker_source import BROKER_VALIDATION_SPEC, BROKER_VALIDATION_LAST_SLOT
    from src.daily import price_ingest
    from src.data.price_rows import MIN_DAILY_ROW_RATIO

    # Then: the leaf constants are the ones the ingest imports, and the coverage floor is not a copy
    assert price_ingest.KRX_ROW_COLUMNS is KRX_ROW_COLUMNS
    assert price_ingest.MIN_DAILY_ROW_RATIO == MIN_DAILY_ROW_RATIO
    assert BROKER_VALIDATION_SPEC.coverage_min == MIN_DAILY_ROW_RATIO
    assert BROKER_VALIDATION_SPEC.value_abs_tol_krw == 1_000_000.0
    assert BROKER_VALIDATION_LAST_SLOT.hour == 13 and BROKER_VALIDATION_LAST_SLOT.minute == 10
