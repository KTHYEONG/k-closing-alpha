from __future__ import annotations

import pandas as pd
import pytest

from src.data.market_halts import (
    HALT_REFERENCE_SYMBOL_COUNT,
    MarketHalt,
    confirm_halt_minutes,
    halt_evidence_path,
    halt_minutes_for_day,
    load_halt_registry,
    write_halt_evidence,
)
from src.data.pit1520_panel import Pit1520PanelConfig


def _next_minute(hms: int) -> int:
    hours, minutes = divmod(hms // 100, 100)
    minutes += 1
    if minutes == 60:
        hours, minutes = hours + 1, 0
    return hours * 10000 + minutes * 100


def _minute_starts() -> list[int]:
    starts = []
    minute = 90000
    while minute < 152000:
        starts.append(minute)
        minute = _next_minute(minute)
    return starts


def _family_bars(vendor: str, n_symbols: int, silent_starts: frozenset[int]) -> pd.DataFrame:
    rows = []
    for i in range(n_symbols):
        symbol = f"{i + 1:06d}"
        for start in _minute_starts():
            if start in silent_starts:
                continue
            stamp = _next_minute(start) if vendor == "ls" else start
            rows.append({
                "symbol": symbol, "ts_hms": stamp, "open": 10000.0, "high": 10010.0, "low": 9990.0,
                "close": 10000.0, "volume": 10.0, "value_krw": 100000, "has_trade": True, "vendor": vendor,
            })
    return pd.DataFrame(rows)


def test_registry_seed_loads_exactly_the_reviewed_days(tmp_path) -> None:
    halts = load_halt_registry()
    assert [h.date for h in halts] == ["2024-08-05", "2026-03-04", "2026-07-29", "2026-10-15"]
    assert {h.evidence for h in halts} == {"exchange_record", "cross_family"}
    assert halt_minutes_for_day("2024-08-05", root=tmp_path) == frozenset(
        {141500, 141600, 141700, 141800, 141900, 142000, 142100, 142200, 142300, 142400, 142500}
    )
    expected_0304 = frozenset(
        m for m in _minute_starts() if 112000 <= m <= 114500
    )
    assert len(expected_0304) == 26
    assert halt_minutes_for_day("2026-03-04", root=tmp_path) == expected_0304
    expected_0729 = frozenset(
        m for m in _minute_starts() if 123300 <= m <= 124800
    )
    assert len(expected_0729) == 16
    assert halt_minutes_for_day("2026-07-29", root=tmp_path) == expected_0729
    assert halt_minutes_for_day("2026-03-05", root=tmp_path) == frozenset()


def test_halt_minutes_step_by_clock_minute_across_the_hour(tmp_path) -> None:
    halt = MarketHalt(date="2026-01-02", first_minute=125900, last_minute=130100,
                      evidence="cross_family", source="test")
    assert halt_minutes_for_day("2026-01-02", registry=[halt], root=tmp_path) == frozenset(
        {125900, 130000, 130100}
    )


def test_registry_rejects_invalid_entries(tmp_path) -> None:
    with pytest.raises(ValueError, match="not a calendar date"):
        MarketHalt(date="2026-02-30", first_minute=90000, last_minute=90100, evidence="cross_family", source="s")
    with pytest.raises(ValueError, match="not a minute-start"):
        MarketHalt(date="2026-01-02", first_minute=90030, last_minute=90100, evidence="cross_family", source="s")
    with pytest.raises(ValueError, match="range reversed"):
        MarketHalt(date="2026-01-02", first_minute=91000, last_minute=90100, evidence="cross_family", source="s")
    with pytest.raises(ValueError, match="unknown halt evidence"):
        MarketHalt(date="2026-01-02", first_minute=90000, last_minute=90100, evidence="guess", source="s")
    with pytest.raises(ValueError, match="empty source"):
        MarketHalt(date="2026-01-02", first_minute=90000, last_minute=90100, evidence="cross_family", source=" ")

    overlapping = tmp_path / "halts.toml"
    overlapping.write_text(
        '[[halt]]\ndate = "2026-01-02"\nfirst_minute = 90000\nlast_minute = 91000\n'
        'evidence = "cross_family"\nsource = "a"\n\n'
        '[[halt]]\ndate = "2026-01-02"\nfirst_minute = 90500\nlast_minute = 92000\n'
        'evidence = "cross_family"\nsource = "b"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlapping market halts"):
        load_halt_registry(overlapping)


def test_confirm_requires_both_families() -> None:
    config = Pit1520PanelConfig()
    silent = frozenset({124900})
    both = confirm_halt_minutes(
        _family_bars("kis", 30, silent), _family_bars("ls", 30, silent), config=config,
    )
    assert both == [124900]
    only_ls = confirm_halt_minutes(
        _family_bars("kis", 30, frozenset()), _family_bars("ls", 30, silent), config=config,
    )
    assert only_ls == []
    only_primary = confirm_halt_minutes(
        _family_bars("kis", 30, silent), _family_bars("ls", 30, frozenset()), config=config,
    )
    assert only_primary == []


def test_confirm_rejects_non_independent_or_thin_reference() -> None:
    config = Pit1520PanelConfig()
    silent = frozenset({124900})
    primary = _family_bars("kis", 30, silent)
    mixed = pd.concat([_family_bars("ls", 30, silent), _family_bars("kis", 1, frozenset())], ignore_index=True)
    assert confirm_halt_minutes(primary, mixed, config=config) == []
    thin = _family_bars("ls", HALT_REFERENCE_SYMBOL_COUNT - 35, silent)
    assert confirm_halt_minutes(primary, thin, config=config) == []
    assert config.minute_gap_min_symbols <= HALT_REFERENCE_SYMBOL_COUNT


def test_evidence_roundtrip_and_malformed_raises(tmp_path) -> None:
    day = "2026-10-15"
    path = write_halt_evidence(
        day, gap_minutes=[124900], confirmed_minutes=[124900], reference_symbols=40, root=tmp_path,
    )
    assert path == halt_evidence_path(day, root=tmp_path)
    assert halt_minutes_for_day(day, registry=[], root=tmp_path) == frozenset({124900})
    assert halt_minutes_for_day("2026-10-16", registry=[], root=tmp_path) == frozenset()

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed market halt evidence"):
        halt_minutes_for_day(day, registry=[], root=tmp_path)
    path.write_text('{"date": "2026-10-15", "confirmed_minutes": [124930]}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a minute-start"):
        halt_minutes_for_day(day, registry=[], root=tmp_path)



def test_registry_and_evidence_shape_errors(tmp_path) -> None:
    scalar_halts = tmp_path / "scalar.toml"
    scalar_halts.write_text('halt = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="array of tables"):
        load_halt_registry(scalar_halts)

    extra_key = tmp_path / "extra.toml"
    extra_key.write_text(
        '[[halt]]\ndate = "2026-01-02"\nfirst_minute = 90000\nlast_minute = 90100\n'
        'evidence = "cross_family"\nsource = "a"\nnote = "x"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected keys"):
        load_halt_registry(extra_key)

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        halt_evidence_path("2026/10/15", root=tmp_path)

    path = halt_evidence_path("2026-10-15", root=tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed market halt evidence"):
        halt_minutes_for_day("2026-10-15", registry=[], root=tmp_path)
    path.write_text('{"date": "2026-10-15", "confirmed_minutes": ["124900"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="expected an integer"):
        halt_minutes_for_day("2026-10-15", registry=[], root=tmp_path)
