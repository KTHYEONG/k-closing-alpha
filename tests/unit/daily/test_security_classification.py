"""Security classification capture invariant tests."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.backfill.altdata.config import AltDataFetchConfig
from src.daily.security_classification import (
    SECURITY_CLASSIFICATION_COLUMNS,
    fetch_security_classification,
    load_security_classification,
    merge_security_classification,
    normalize_security_classification,
    run_security_classification_ingest,
)


def _raw(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _row(code="005930", group="주권", kind="보통주", section=""):
    return {"ISU_SRT_CD": code, "SECUGRP_NM": group, "KIND_STKCERT_TP_NM": kind, "SECT_TP_NM": section}


def _cfg() -> AltDataFetchConfig:
    return AltDataFetchConfig(
        start=pd.Timestamp("2026-09-18"),
        end=pd.Timestamp("2026-09-19"),
        out_dir=Path("."),
        krx_api_key="test-key",
    )


def test_normalize_empty_raw_yields_empty_schema():
    out = normalize_security_classification(pd.DataFrame(), pd.Timestamp("2026-09-18"))
    assert list(out.columns) == list(SECURITY_CLASSIFICATION_COLUMNS)
    assert out.empty


def test_normalize_missing_required_column_fails_closed():
    raw = _raw([_row()])
    raw = raw.drop(columns=["KIND_STKCERT_TP_NM"])
    with pytest.raises(ValueError, match="KIND_STKCERT_TP_NM"):
        normalize_security_classification(raw, pd.Timestamp("2026-09-18"))


def test_normalize_plain_common_stock_is_screenable():
    out = normalize_security_classification(_raw([_row()]), pd.Timestamp("2026-09-18"))
    assert bool(out.loc[0, "is_screenable"]) is True


def test_normalize_preferred_excluded_via_kind_field():
    out = normalize_security_classification(
        _raw([_row(code="005931", kind="구형우선주")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_kind_stock_excluded():
    out = normalize_security_classification(
        _raw([_row(code="37550K", kind="종류주권")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_administrative_issue_excluded():
    out = normalize_security_classification(
        _raw([_row(section="관리종목(소속부없음)")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_investment_alert_excluded():
    out = normalize_security_classification(
        _raw([_row(section="투자주의환기종목(소속부없음)")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_spac_excluded():
    out = normalize_security_classification(
        _raw([_row(section="SPAC(소속부없음)")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_non_stock_group_excluded():
    out = normalize_security_classification(
        _raw([_row(group="부동산투자회사")]), pd.Timestamp("2026-09-18")
    )
    assert bool(out.loc[0, "is_screenable"]) is False


def test_normalize_duplicate_symbol_fails_closed():
    raw = _raw([_row(code="005930"), _row(code="005930")])
    with pytest.raises(ValueError, match="1"):
        normalize_security_classification(raw, pd.Timestamp("2026-09-18"))


def test_fetch_partial_publication_fails_closed():
    kospi = _raw([_row(code="005930")])
    with (
        patch(
            "src.daily.security_classification.fetch_krx_openapi_day_strict",
            side_effect=[kospi, pd.DataFrame()],
        ),
        pytest.raises(RuntimeError, match="partial"),
    ):
        fetch_security_classification(pd.Timestamp("2026-09-18"), _cfg())


def test_fetch_both_markets_empty_is_clean_holiday():
    with patch(
        "src.daily.security_classification.fetch_krx_openapi_day_strict",
        return_value=pd.DataFrame(),
    ):
        out = fetch_security_classification(pd.Timestamp("2026-09-18"), _cfg())
    assert list(out.columns) == list(SECURITY_CLASSIFICATION_COLUMNS)
    assert out.empty


def test_merge_recapture_upserts():
    day = pd.Timestamp("2026-09-18")
    existing = pd.DataFrame([{
        "date": day, "symbol": "X", "security_group": "주권",
        "security_kind": "보통주", "section_type": "", "is_screenable": True,
    }])
    new_rows = pd.DataFrame([{
        "date": day, "symbol": "X", "security_group": "주권",
        "security_kind": "보통주", "section_type": "관리종목(소속부없음)", "is_screenable": False,
    }])
    merged = merge_security_classification(existing, new_rows)
    assert len(merged) == 1
    assert merged.loc[0, "section_type"] == "관리종목(소속부없음)"


def test_run_ingest_confirmed_date_without_classification_fails_closed(tmp_path):
    target = tmp_path / "security_classification.parquet"
    with (
        patch(
            "src.daily.security_classification.fetch_security_classification",
            return_value=pd.DataFrame(columns=list(SECURITY_CLASSIFICATION_COLUMNS)),
        ),
        pytest.raises(RuntimeError, match="2026-09-18"),
    ):
        run_security_classification_ingest(
            [pd.Timestamp("2026-09-18")], path=target, krx_cfg=_cfg()
        )
    assert not target.exists()


def test_run_ingest_empty_trade_dates_noop(tmp_path):
    target = tmp_path / "security_classification.parquet"
    out = run_security_classification_ingest([], path=target, krx_cfg=_cfg())
    assert out == {"n_fetched": 0, "n_written": 0, "n_admin": 0, "n_alert": 0, "n_spac": 0, "n_non_common": 0}
    assert not target.exists()


def _panel_frame() -> pd.DataFrame:
    day = pd.Timestamp("2026-09-17")
    return pd.DataFrame([
        {"date": day, "symbol": "A", "security_group": "주권", "security_kind": "보통주",
         "section_type": "", "is_screenable": True},
        {"date": day, "symbol": "B", "security_group": "주권", "security_kind": "보통주",
         "section_type": "관리종목(소속부없음)", "is_screenable": False},
    ])


def test_load_rejects_non_past_prev_trading_day(tmp_path):
    target = tmp_path / "security_classification.parquet"
    _panel_frame().to_parquet(target, index=False)
    with pytest.raises(ValueError, match="must be before"):
        load_security_classification(
            pd.Timestamp("2026-09-18"), prev_trading_day=pd.Timestamp("2026-09-18"), path=target
        )


def test_load_fails_closed_on_coverage_gap(tmp_path):
    target = tmp_path / "security_classification.parquet"
    _panel_frame().to_parquet(target, index=False)
    with pytest.raises(ValueError, match="no rows"):
        load_security_classification(
            pd.Timestamp("2026-09-18"), prev_trading_day=pd.Timestamp("2026-09-16"), path=target
        )


def test_load_returns_only_screenable_set(tmp_path):
    target = tmp_path / "security_classification.parquet"
    _panel_frame().to_parquet(target, index=False)
    out = load_security_classification(
        pd.Timestamp("2026-09-18"), prev_trading_day=pd.Timestamp("2026-09-17"), path=target
    )
    assert out == frozenset({"A"})


def test_fetch_both_markets_concatenated():
    kospi = _raw([_row(code="005930")])
    kosdaq = _raw([_row(code="035720")])
    with patch(
        "src.daily.security_classification.fetch_krx_openapi_day_strict",
        side_effect=[kospi, kosdaq],
    ):
        out = fetch_security_classification(pd.Timestamp("2026-09-18"), _cfg())
    assert sorted(out["symbol"]) == ["005930", "035720"]
    assert bool(out["is_screenable"].all()) is True


def test_merge_empty_branches_preserve_without_mutation():
    full = pd.DataFrame([{
        "date": pd.Timestamp("2026-09-18"), "symbol": "A", "security_group": "주권",
        "security_kind": "보통주", "section_type": "", "is_screenable": True,
    }])
    empty = pd.DataFrame(columns=["date", "symbol", "security_group", "security_kind", "section_type", "is_screenable"])
    out_new = merge_security_classification(empty, full)
    assert out_new.equals(full)
    assert out_new is not full
    out_existing = merge_security_classification(full, empty)
    assert out_existing.equals(full)
    assert out_existing is not full


def test_run_ingest_success_writes_panel(tmp_path):
    target = tmp_path / "nested" / "security_classification.parquet"
    day = pd.Timestamp("2026-09-18")
    batch = pd.DataFrame([
        {"date": day, "symbol": "A", "security_group": "주권", "security_kind": "보통주",
         "section_type": "", "is_screenable": True},
        {"date": day, "symbol": "B", "security_group": "주권", "security_kind": "구형우선주",
         "section_type": "관리종목(소속부없음)", "is_screenable": False},
        {"date": day, "symbol": "C", "security_group": "주권", "security_kind": "보통주",
         "section_type": "SPAC(소속부없음)", "is_screenable": False},
        {"date": day, "symbol": "D", "security_group": "주권", "security_kind": "보통주",
         "section_type": "투자주의환기종목(소속부없음)", "is_screenable": False},
    ])
    with patch(
        "src.daily.security_classification.fetch_security_classification",
        return_value=batch,
    ):
        out = run_security_classification_ingest([day], path=target, krx_cfg=_cfg())
    assert out == {"n_fetched": 4, "n_written": 4, "n_admin": 1, "n_alert": 1, "n_spac": 1, "n_non_common": 1}
    assert target.exists()
    stored = pd.read_parquet(target)
    assert len(stored) == 4
    with patch(
        "src.daily.security_classification.fetch_security_classification",
        return_value=batch,
    ):
        rerun = run_security_classification_ingest([day], path=target, krx_cfg=_cfg())
    assert rerun["n_fetched"] == 4
    assert len(pd.read_parquet(target)) == 4


def test_load_missing_panel_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="security_classification"):
        load_security_classification(
            pd.Timestamp("2026-09-18"),
            prev_trading_day=pd.Timestamp("2026-09-17"),
            path=tmp_path / "missing.parquet",
        )


def test_price_ingest_main_triggers_classification_capture(monkeypatch):
    import src.daily.price_ingest as price_ingest

    seen: dict = {}

    async def fake_ingest(**_kwargs):
        seen["ingest"] = True

        class _Report:
            ingested_dates = ["2026-09-18"]
            stale_panel = False

        return _Report()

    def fake_classification(dates):
        seen["dates"] = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
        return {"n_fetched": 1, "n_written": 1, "n_admin": 0, "n_alert": 0, "n_spac": 0, "n_non_common": 0}

    import sys

    import src.daily.security_classification as classification

    monkeypatch.setattr(price_ingest, "run_price_ingest", fake_ingest)
    monkeypatch.setattr(classification, "run_security_classification_ingest", fake_classification)
    monkeypatch.setitem(sys.modules, "src.daily.security_classification", classification)
    monkeypatch.setattr("src.strategy.growth_shadow.run_growth_shadow", lambda: None)
    monkeypatch.setattr("src.strategy.t1_attribution.run_t1_attribution", lambda: None)
    price_ingest.main()
    assert seen["dates"] == ["2026-09-18"]


def test_classification_gap_dates_lists_missing_dates_inside_coverage(tmp_path) -> None:
    from src.daily.security_classification import classification_gap_dates

    path = tmp_path / "security_classification.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-08", "2026-09-10"]), "symbol": ["000001", "000001"]}).to_parquet(path)
    calendar = pd.to_datetime(["2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11"])

    gaps = classification_gap_dates(list(calendar), path=path, limit=5)

    assert gaps == [pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-11")]
    assert classification_gap_dates(list(calendar), path=path, limit=1) == [pd.Timestamp("2026-09-09")]
    assert classification_gap_dates(list(calendar), path=tmp_path / "absent.parquet") == []


def test_classification_gap_dates_empty_panel_has_no_gaps(tmp_path) -> None:
    from src.daily.security_classification import classification_gap_dates

    path = tmp_path / "security_classification.parquet"
    pd.DataFrame({"date": pd.to_datetime([]), "symbol": pd.Series([], dtype=str)}).to_parquet(path)

    assert classification_gap_dates([pd.Timestamp("2026-09-08")], path=path) == []


def test_classification_ingest_unchanged_by_compare_failure(tmp_path):
    day = pd.Timestamp("2026-09-18")
    batch = pd.DataFrame([
        {"date": day, "symbol": "A", "security_group": "주권", "security_kind": "보통주",
         "section_type": "", "is_screenable": True},
        {"date": day, "symbol": "B", "security_group": "주권", "security_kind": "보통주",
         "section_type": "SPAC(소속부없음)", "is_screenable": False},
    ])
    results = {}
    for label, hook in (("failing", {"side_effect": OSError("disk")}), ("absent", {"return_value": None})):
        target = tmp_path / label / "security_classification.parquet"
        with patch("src.daily.security_classification.fetch_security_classification", return_value=batch), patch(
            "src.daily.security_classification.compare_classification", **hook
        ):
            out = run_security_classification_ingest([day], path=target, krx_cfg=_cfg())
        results[label] = (out, pd.read_parquet(target))
    assert results["failing"][0] == results["absent"][0]
    pd.testing.assert_frame_equal(results["failing"][1], results["absent"][1])


@pytest.fixture
def isolated_history(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from src.data import research_store

    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=tmp_path / "history"))
    return research_store


def _broker_classification_day(research_store, iso: str) -> None:
    from src.daily.broker_classification import BROKER_CLASSIFICATION_DATASET

    rows = [
        {"date": pd.Timestamp(iso), "symbol": "005930", "market": "KOSPI", "security_group_code": "01",
         "spac": False, "etf_code": "0", "is_common_code": True, "designated_admin": False,
         "designated_caution": False, "is_screenable": True, "run_id": "r", "received_at": pd.Timestamp(iso)},
        {"date": pd.Timestamp(iso), "symbol": "000020", "market": "KOSDAQ", "security_group_code": "01",
         "spac": False, "etf_code": "0", "is_common_code": True, "designated_admin": True,
         "designated_caution": False, "is_screenable": False, "run_id": "r", "received_at": pd.Timestamp(iso)},
        {"date": pd.Timestamp(iso), "symbol": "123457", "market": "KOSDAQ", "security_group_code": "01",
         "spac": True, "etf_code": "0", "is_common_code": False, "designated_admin": False,
         "designated_caution": True, "is_screenable": False, "run_id": "r", "received_at": pd.Timestamp(iso)},
    ]
    research_store.write_research_partition(pd.DataFrame(rows), BROKER_CLASSIFICATION_DATASET, iso, overwrite=False)


def test_classification_from_broker_mapping(isolated_history):
    from src.daily.security_classification import SECURITY_CLASSIFICATION_COLUMNS, classification_from_broker

    # Given: one broker snapshot with a common stock, a designated-admin KOSDAQ common and a SPAC/caution row
    _broker_classification_day(isolated_history, "2026-12-15")

    # When
    out = classification_from_broker(pd.Timestamp("2026-12-15"))

    # Then: columns follow the KRX schema and the KRX verdict vocabulary
    assert list(out.columns) == list(SECURITY_CLASSIFICATION_COLUMNS)
    by_symbol = out.set_index("symbol")
    assert by_symbol.loc["005930", "security_group"] == "주권"
    assert by_symbol.loc["005930", "security_kind"] == "보통주"
    assert by_symbol.loc["005930", "is_screenable"]
    assert by_symbol.loc["000020", "section_type"] == "관리종목"
    assert not by_symbol.loc["000020", "is_screenable"]
    assert by_symbol.loc["123457", "section_type"] == "투자주의환기|SPAC"
    assert by_symbol.loc["123457", "security_kind"] == "기타"


@pytest.mark.usefixtures("isolated_history")
def test_classification_from_broker_absent_partition_is_empty():
    from src.daily.security_classification import classification_from_broker

    assert classification_from_broker(pd.Timestamp("2026-12-16")).empty


def test_active_date_uses_broker_no_krx(monkeypatch, tmp_path, isolated_history):
    import src.daily.broker_rows as broker_rows
    from src.config.broker_source import BROKER_KRX_VALIDATION_DATASET
    # Given: the broker source is active for 2026-09-18 by a passing validation; the broker snapshot exists
    monkeypatch.setattr(broker_rows, "BROKER_PRICE_SOURCE_FIRST_DATE", pd.Timestamp("2026-09-01").date())
    isolated_history.write_research_partition(
        pd.DataFrame([{"date": pd.Timestamp("2026-09-07"), "verdict": "PASS", "reasons": ""}]),
        BROKER_KRX_VALIDATION_DATASET,
        "2026-09-07",
        overwrite=False,
    )
    _broker_classification_day(isolated_history, "2026-09-18")
    target = tmp_path / "security_classification.parquet"
    calls: list[str] = []

    def _krx(*args, **kwargs):
        calls.append("krx")
        return pd.DataFrame()

    monkeypatch.setattr("src.daily.security_classification.fetch_security_classification", _krx)

    # When
    out = run_security_classification_ingest([pd.Timestamp("2026-09-18")], path=target, krx_cfg=_cfg())

    # Then: KRX is never fetched and the panel is written from the broker snapshot
    assert calls == []
    assert out["n_fetched"] == 3
    stored = pd.read_parquet(target).set_index("symbol")
    assert bool(stored.loc["005930", "is_screenable"]) is True


def _kst(mod, iso_stamp: str):
    return pd.Timestamp(iso_stamp)


def _carry_panel(path, rows: list[tuple[str, str, bool]]) -> None:
    frame = pd.DataFrame([{
        "date": pd.Timestamp(d), "symbol": sym, "security_group": "주권", "security_kind": "보통주",
        "section_type": "", "is_screenable": ok,
    } for d, sym, ok in rows])
    frame.to_parquet(path, index=False)


def test_missed_previous_day_uses_late_capture(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: run day 2026-12-23 before the open; 12-22 is the previous session and has no broker snapshot
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 08:30"))
    captured: list = []

    async def _capture(*, now=None, ls=None, on_outcome=None):
        captured.append(now)
        return 0

    monkeypatch.setattr(mod, "run_broker_classification", _capture)
    frame = pd.DataFrame([{
        "date": pd.Timestamp("2026-12-22"), "symbol": "A", "security_group": "주권", "security_kind": "보통주",
        "section_type": "", "is_screenable": True,
    }])
    monkeypatch.setattr(mod, "classification_from_broker", lambda d: frame.copy() if d == pd.Timestamp("2026-12-22") else pd.DataFrame(columns=frame.columns))

    # When
    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=tmp_path / "missing.parquet")

    # Then: the 18:45 KST snapshot of the missed day is captured once and used
    assert source == "late_capture"
    assert len(captured) == 1
    assert captured[0].astimezone(mod.SEOUL).replace(tzinfo=None) == pd.Timestamp("2026-12-22 18:45")
    assert out["symbol"].tolist() == ["A"]


def test_after_open_uses_carry(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: run day after the open; the late capture must not run
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 10:00"))

    async def _capture(**_kw):
        raise AssertionError("late capture must not run after the open")

    monkeypatch.setattr(mod, "run_broker_classification", _capture)
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-21", "A", True), ("2026-12-21", "B", False)])

    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=path)

    assert source == "carried"
    assert sorted(out["symbol"]) == ["A", "B"]
    assert (out["date"] == pd.Timestamp("2026-12-22")).all()


def test_carry_never_uses_later_date(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 10:00"))
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-21", "A", True), ("2026-12-23", "A", False)])

    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=path)

    assert source == "carried"
    assert out["is_screenable"].tolist() == [True]
    assert out["date"].iloc[0] == pd.Timestamp("2026-12-22")


def test_nothing_to_carry_raises(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 10:00"))
    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=tmp_path / "none.parquet")
    assert source == "missing" and out.empty

    # Given: after the validation period, so the ingest must not fall back to KRX
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2027-01-04 10:00"))
    monkeypatch.setattr(mod, "fetch_security_classification", lambda *a, **k: pytest.fail("KRX must not be called"))
    with pytest.raises(RuntimeError, match="2026-12-22"):
        run_security_classification_ingest([pd.Timestamp("2026-12-22")], path=tmp_path / "none.parquet", krx_cfg=_cfg())


def test_after_cutoff_never_calls_krx(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: run day 2027-01-04 (after validation) and a stale date before the broker start date
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2027-01-04 10:00"))
    monkeypatch.setattr(mod, "fetch_security_classification", lambda *a, **k: pytest.fail("KRX must not be called"))
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-09", "A", True)])

    counters = run_security_classification_ingest([pd.Timestamp("2026-12-10")], path=path, krx_cfg=_cfg())

    assert counters["n_written"] == 1
    stored = pd.read_parquet(path)
    assert set(stored.loc[stored["date"] == pd.Timestamp("2026-12-10"), "symbol"]) == {"A"}


@pytest.mark.parametrize("failure", ["rc", "oserror"])
def test_failed_late_capture_falls_back_to_carry(monkeypatch, tmp_path, isolated_history, failure):
    import src.daily.security_classification as mod

    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 08:30"))

    async def _capture(**_kw):
        if failure == "oserror":
            raise OSError("capture root unavailable")
        return 1

    monkeypatch.setattr(mod, "run_broker_classification", _capture)
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-21", "A", True)])

    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=path)

    assert source == "carried"
    assert out["symbol"].tolist() == ["A"]


def test_stored_rows_of_the_date_win(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: the date itself is already classified as not screenable, the day before as screenable
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-23 08:30"))

    async def _capture(**_kw):
        raise AssertionError("a stored date must not be captured again")

    monkeypatch.setattr(mod, "run_broker_classification", _capture)
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-21", "A", True), ("2026-12-22", "A", False)])

    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=path)

    assert source == "stored"
    assert out["is_screenable"].tolist() == [False]


def test_carry_uses_dates_resolved_in_the_same_run(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: 12-21 has a broker snapshot with a new designation, 12-22 has none, disk only knows 12-18
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-12-24 10:00"))
    monkeypatch.setattr(mod, "broker_source_active", lambda d, r: True)
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-18", "A", True)])
    monday = pd.read_parquet(path).assign(date=pd.Timestamp("2026-12-21"), is_screenable=False)
    monkeypatch.setattr(
        mod, "classification_from_broker", lambda d: monday.copy() if d == pd.Timestamp("2026-12-21") else monday.iloc[0:0]
    )

    run_security_classification_ingest([pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22")], path=path, krx_cfg=_cfg())

    stored = pd.read_parquet(path).set_index("date")["is_screenable"]
    assert not stored.loc[pd.Timestamp("2026-12-22")]


def test_capture_finishing_after_open_is_not_used(monkeypatch, tmp_path, isolated_history):
    import src.daily.security_classification as mod

    # Given: the capture starts at 08:59 and completes after the open
    clock = {"now": pd.Timestamp("2026-12-23 08:59")}
    monkeypatch.setattr(mod, "_kst_now", lambda: clock["now"])
    path = tmp_path / "sc.parquet"
    _carry_panel(path, [("2026-12-21", "A", True)])

    async def _capture(**_kw):
        clock["now"] = pd.Timestamp("2026-12-23 09:01")
        return 0

    monkeypatch.setattr(mod, "run_broker_classification", _capture)
    late = pd.read_parquet(path).assign(date=pd.Timestamp("2026-12-22"), is_screenable=False)
    monkeypatch.setattr(mod, "classification_from_broker", lambda d: late.copy())

    out, source = mod.classification_recovery(pd.Timestamp("2026-12-22"), run_day=pd.Timestamp("2026-12-23"), path=path)

    assert source == "carried"
    assert out["is_screenable"].tolist() == [True]
