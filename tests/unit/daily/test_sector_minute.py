"""Invariant guards for the sector-index minute backfill (all-or-nothing per date, deadline, lookback)."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src import settings
from src.config.collection import CollectionSettings
from src.daily import sector_minute
from src.daily.sector_minute import SECTOR_MINUTE_DATASET, pending_dates, run_sector_minute, sector_bar_rows
from src.data.capture_store import CaptureStore
from src.data.research_store import read_research_partition, research_partition_path

SEOUL = ZoneInfo("Asia/Seoul")
TODAY = date(2026, 11, 30)
TRADING_DAYS = ["2026-11-25", "2026-11-26", "2026-11-27"]
BEFORE_DEADLINE = datetime(2026, 11, 30, 7, 30, 0, tzinfo=SEOUL)
AFTER_DEADLINE = datetime(2026, 11, 30, 7, 55, 0, tzinfo=SEOUL)
OBSERVED = BEFORE_DEADLINE


@pytest.fixture(autouse=True)
def _history(monkeypatch: Any, tmp_path: Path) -> Path:
    history = tmp_path / "history"
    monkeypatch.setattr(settings, "HISTORY_DIR", history)
    return history


def _profile(**overrides: Any) -> CollectionSettings:
    return CollectionSettings(_env_file=None, **overrides)


def _bar(day: str, hhmmss: str, close: str = "100.5") -> dict[str, str]:
    return {"date": day, "time": hhmmss, "open": "100", "high": "101", "low": "99", "close": close, "jdiff_vol": "10", "value": "1000"}


def _body(*items: dict[str, str]) -> dict[str, Any]:
    return {"rsp_cd": "00000", "rsp_msg": "", "t8409OutBlock1": list(items)}


class _FakeLs:
    def __init__(
        self,
        *,
        codes: tuple[str, ...] = ("001", "002"),
        fail_codes_call: bool = False,
        fail_upcode_on: tuple[str, str] | None = None,
    ) -> None:
        self.codes = codes
        self.fail_codes_call = fail_codes_call
        self.fail_upcode_on = fail_upcode_on
        self.bar_calls: list[tuple[str, str]] = []

    async def get_sector_codes(self, session: Any, market: str) -> list[dict[str, str]]:
        if self.fail_codes_call:
            raise RuntimeError("t8424 boom")
        return [{"upcode": code, "hname": f"s{code}"} for code in self.codes] if market == "1" else []

    async def get_sector_minute_bars(self, session: Any, upcode: str, trading_date: str) -> dict[str, Any]:
        self.bar_calls.append((upcode, trading_date))
        if self.fail_upcode_on == (upcode, trading_date):
            return {"rsp_cd": "IGW00006", "t8409OutBlock1": []}
        day = trading_date
        return _body(_bar(day, "090100"), _bar(day, "090200"), _bar(day, "090100"))


def _run(store: CaptureStore, ls: Any, now: datetime, **overrides: Any) -> dict[str, int]:
    return asyncio.run(
        run_sector_minute(
            profile=_profile(**overrides),
            store=store,
            ls=ls,
            today=TODAY,
            trading_days=TRADING_DAYS,
            now_fn=lambda: now,
        )
    )


def test_rows_keep_only_target_date_unique_and_ascending() -> None:
    body = _body(
        _bar("20261127", "152600"),
        _bar("20261127", "152500"),
        _bar("20261126", "152500"),
        _bar("20261126", "100000"),
        _bar("20261126", "090100"),
    )
    rows = sector_bar_rows("001", "2026-11-26", body, observed_at=OBSERVED, run_id="r")
    assert [row["time"] for row in rows] == ["090100", "100000", "152500"]
    assert {row["date"] for row in rows} == {"2026-11-26"}


def test_parse_failure_is_none_not_zero() -> None:
    body = _body(_bar("20261127", "090100", close="n/a"))
    (row,) = sector_bar_rows("001", "2026-11-27", body, observed_at=OBSERVED, run_id="r")
    assert row["close"] is None
    assert row["open"] == 100.0
    assert row["volume"] == 10


def test_pending_dates_window_excludes_existing_and_today_newest_first() -> None:
    days = ["2026-08-01", "2026-09-01", "2026-11-27", "2026-11-30"]
    pending = pending_dates(
        days,
        today=TODAY,
        lookback_days=90,
        exists=lambda raw: raw == "2026-11-27",
    )
    assert pending == ["2026-09-01"]
    assert pending_dates(days, today=TODAY, lookback_days=150, exists=lambda raw: False) == [
        "2026-11-27",
        "2026-09-01",
        "2026-08-01",
    ]
    assert pending_dates(days, today=TODAY, lookback_days=120, exists=lambda raw: False) == [
        "2026-11-27",
        "2026-09-01",
    ]


def test_partial_date_is_not_written_and_next_date_still_attempted(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls = _FakeLs(fail_upcode_on=("002", "20261127"))
    counts = _run(store, ls, BEFORE_DEADLINE)
    assert not research_partition_path(SECTOR_MINUTE_DATASET, "2026-11-27").exists()
    assert research_partition_path(SECTOR_MINUTE_DATASET, "2026-11-26").exists()
    assert counts["dates_done"] == 2
    assert counts["dates_failed"] == 1


def test_written_partition_holds_both_codes_sorted(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    _run(store, _FakeLs(), BEFORE_DEADLINE)
    frame = read_research_partition(SECTOR_MINUTE_DATASET, "2026-11-27")
    assert frame["upcode"].tolist() == ["001", "001", "002", "002"]
    assert frame["time"].tolist() == ["090100", "090200", "090100", "090200"]


def test_deadline_stops_before_any_bar_request(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls = _FakeLs()
    counts = _run(store, ls, AFTER_DEADLINE)
    assert ls.bar_calls == []
    assert counts["dates_done"] == 0


def test_code_list_failure_stops_with_zero_bar_calls_and_degraded_count(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls = _FakeLs(fail_codes_call=True)
    counts = _run(store, ls, BEFORE_DEADLINE)
    assert ls.bar_calls == []
    assert counts["dates_failed"] > 0
    assert counts["dates_done"] == 0


def test_idempotent_rerun_makes_no_requests(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    _run(store, _FakeLs(), BEFORE_DEADLINE)
    ls = _FakeLs()
    counts = _run(store, ls, BEFORE_DEADLINE)
    assert ls.bar_calls == []
    assert counts == {"dates_done": 0, "dates_failed": 0, "calls": 0}


def test_evicted_partition_is_not_refetched(tmp_path: Path) -> None:
    from src.data.partition_eviction import tombstone_path

    store = CaptureStore(tmp_path / "capture")
    _run(store, _FakeLs(), BEFORE_DEADLINE)
    for day in ("2026-11-27", "2026-11-30"):
        path = research_partition_path(SECTOR_MINUTE_DATASET, day)
        if path.exists():
            tombstone_path(path).write_text("{}", encoding="utf-8")
            path.unlink()
    ls = _FakeLs()
    counts = _run(store, ls, BEFORE_DEADLINE)
    assert ls.bar_calls == []
    assert counts == {"dates_done": 0, "dates_failed": 0, "calls": 0}


def test_non_integer_volume_is_none() -> None:
    body = _body({**_bar("20261127", "090100"), "jdiff_vol": "10.5"})
    (row,) = sector_bar_rows("001", "2026-11-27", body, observed_at=OBSERVED, run_id="r")
    assert row["volume"] is None


def test_bar_exception_is_recorded_and_date_not_written(tmp_path: Path) -> None:
    class _Raising(_FakeLs):
        async def get_sector_minute_bars(self, session: Any, upcode: str, trading_date: str) -> dict[str, Any]:
            if (upcode, trading_date) == ("002", "20261127"):
                raise RuntimeError("socket reset")
            return await super().get_sector_minute_bars(session, upcode, trading_date)

    store = CaptureStore(tmp_path / "capture")
    counts = _run(store, _Raising(), BEFORE_DEADLINE)
    assert not research_partition_path(SECTOR_MINUTE_DATASET, "2026-11-27").exists()
    assert counts["dates_failed"] == 1


def test_deadline_reached_mid_date_fails_that_date_only(tmp_path: Path) -> None:
    clock_state = {"now": BEFORE_DEADLINE}

    class _StopAfterFirstBar(_FakeLs):
        async def get_sector_minute_bars(self, session: Any, upcode: str, trading_date: str) -> dict[str, Any]:
            clock_state["now"] = AFTER_DEADLINE
            return await super().get_sector_minute_bars(session, upcode, trading_date)

    store = CaptureStore(tmp_path / "capture")
    ls = _StopAfterFirstBar()
    counts = asyncio.run(
        run_sector_minute(
            profile=_profile(),
            store=store,
            ls=ls,
            today=TODAY,
            trading_days=TRADING_DAYS,
            now_fn=lambda: clock_state["now"],
        )
    )
    assert ls.bar_calls == [("001", "20261127")]
    assert not research_partition_path(SECTOR_MINUTE_DATASET, "2026-11-27").exists()
    assert counts == {"dates_done": 0, "dates_failed": 1, "calls": 3}


def test_default_clock_is_used_when_none_given(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls = _FakeLs()
    counts = asyncio.run(
        run_sector_minute(
            profile=_profile(COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS="000000"),
            store=store,
            ls=ls,
            today=TODAY,
            trading_days=TRADING_DAYS,
        )
    )
    assert ls.bar_calls == []
    assert counts["dates_done"] == 0


def test_trading_days_read_only_date_column(tmp_path: Path, monkeypatch: Any) -> None:
    price_path = tmp_path / "price_history.parquet"
    monkeypatch.setattr(sector_minute.settings, "PRICE_HISTORY_PARQUET_PATH", price_path)
    assert sector_minute._trading_days_from_price_history() is None
    pd.DataFrame({"date": ["2026-11-27", "2026-11-26", "2026-11-26"], "close": [1.0, 2.0, 3.0]}).to_parquet(price_path)
    assert sector_minute._trading_days_from_price_history() == ["2026-11-26", "2026-11-27"]


@pytest.fixture
def outcomes(monkeypatch: Any, tmp_path: Path) -> list[tuple[str, str, dict[str, Any]]]:
    recorded: list[tuple[str, str, dict[str, Any]]] = []

    def _record(job: str, outcome: str, *, run_date: str, reason: str = "", metrics: Any = None, **_: Any) -> None:
        recorded.append((job, outcome, {"reason": reason, "metrics": metrics, "run_date": run_date}))

    monkeypatch.setattr(sector_minute, "record_run_outcome", _record)
    monkeypatch.setattr(sector_minute, "resolve_capture_root", lambda profile=None: tmp_path / "capture")
    monkeypatch.setattr(sector_minute, "_now", lambda: BEFORE_DEADLINE)
    return recorded


def test_main_skips_weekend(outcomes: list[tuple[str, str, dict[str, Any]]]) -> None:
    sector_minute.main(["--date", "2026-11-28"])
    assert [(job, outcome) for job, outcome, _ in outcomes] == [("sector_minute", "SKIPPED")]


def test_main_degrades_when_price_calendar_missing(
    tmp_path: Path, monkeypatch: Any, outcomes: list[tuple[str, str, dict[str, Any]]]
) -> None:
    monkeypatch.setattr(sector_minute.settings, "PRICE_HISTORY_PARQUET_PATH", tmp_path / "absent.parquet")
    sector_minute.main(["--date", "2026-11-30"])
    assert outcomes[-1][1] == "DEGRADED"
    assert outcomes[-1][2]["reason"] == "calendar_missing"


def test_main_records_ok_and_writes_partitions(
    tmp_path: Path, monkeypatch: Any, outcomes: list[tuple[str, str, dict[str, Any]]]
) -> None:
    price_path = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": TRADING_DAYS, "close": [1.0, 2.0, 3.0]}).to_parquet(price_path)
    monkeypatch.setattr(sector_minute.settings, "PRICE_HISTORY_PARQUET_PATH", price_path)
    monkeypatch.setattr("src.api.ls.client.LsApiClient", _FakeLs)
    sector_minute.main(["--date", "2026-11-30"])
    _, outcome, detail = outcomes[-1]
    assert outcome == "OK"
    assert detail["metrics"] == {"dates_done": 3, "dates_failed": 0, "calls": 2 + 3 * 2}
    assert research_partition_path(SECTOR_MINUTE_DATASET, "2026-11-25").exists()


def test_main_degrades_on_partial_date(
    tmp_path: Path, monkeypatch: Any, outcomes: list[tuple[str, str, dict[str, Any]]]
) -> None:
    price_path = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": TRADING_DAYS, "close": [1.0, 2.0, 3.0]}).to_parquet(price_path)
    monkeypatch.setattr(sector_minute.settings, "PRICE_HISTORY_PARQUET_PATH", price_path)
    monkeypatch.setattr("src.api.ls.client.LsApiClient", lambda: _FakeLs(fail_upcode_on=("002", "20261127")))
    sector_minute.main(["--date", "2026-11-30"])
    assert outcomes[-1][1] == "DEGRADED"
    assert outcomes[-1][2]["metrics"]["dates_failed"] == 1


def test_main_degrades_on_run_error(
    tmp_path: Path, monkeypatch: Any, outcomes: list[tuple[str, str, dict[str, Any]]]
) -> None:
    price_path = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": TRADING_DAYS, "close": [1.0, 2.0, 3.0]}).to_parquet(price_path)
    monkeypatch.setattr(sector_minute.settings, "PRICE_HISTORY_PARQUET_PATH", price_path)
    monkeypatch.setattr("src.api.ls.client.LsApiClient", _FakeLs)

    async def _boom(**_: Any) -> dict[str, int]:
        raise OSError("disk full")

    monkeypatch.setattr(sector_minute, "run_sector_minute", _boom)
    sector_minute.main(["--date", "2026-11-30"])
    assert outcomes[-1][1] == "DEGRADED"
    assert outcomes[-1][2]["reason"] == "OSError"
