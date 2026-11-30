"""Invariant guards for the post-close market context capture (expected-index paths, program trend)."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src import settings
from src.config.collection import CollectionSettings
from src.daily import market_context
from src.daily.market_context import (
    EXPECTED_INDEX_DATASET,
    PROGRAM_DATASET,
    expected_index_rows,
    parse_signed,
    program_rows,
    run_market_context,
)
from src.data.capture_contracts import CaptureDataset, CaptureStatus
from src.data.capture_store import CaptureStore
from src.data.research_store import read_research_partition

SEOUL = ZoneInfo("Asia/Seoul")
DATE = "2026-11-04"
OBSERVED = datetime(2026, 11, 4, 15, 31, 0, tzinfo=SEOUL)
BEFORE_DEADLINE = datetime(2026, 11, 4, 15, 31, 30, tzinfo=SEOUL)
AFTER_DEADLINE = datetime(2026, 11, 4, 15, 39, 30, tzinfo=SEOUL)


@pytest.fixture(autouse=True)
def _history(monkeypatch: Any, tmp_path: Path) -> Path:
    history = tmp_path / "history"
    monkeypatch.setattr(settings, "HISTORY_DIR", history)
    return history


def _profile(**overrides: Any) -> CollectionSettings:
    return CollectionSettings(_env_file=None, **overrides)


def _index_body(*rows: dict[str, str]) -> dict[str, Any]:
    return {"rsp_cd": "00000", "rsp_msg": "", "t1485OutBlock1": list(rows)}


def _index_item(chetime: str, jisu: str = "734.96") -> dict[str, str]:
    return {"chetime": chetime, "jisu": jisu, "sign": "2", "change": "25.97", "volume": "489149", "volcha": "0", "diff": "3.66"}


class _FakeLs:
    def __init__(self, *, fail_upcode: str | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_upcode = fail_upcode

    async def get_expected_index_path(self, session: Any, upcode: str, phase: str) -> dict[str, Any]:
        self.calls.append((upcode, phase))
        if upcode == self.fail_upcode:
            raise RuntimeError("t1485 boom")
        return _index_body(_index_item("152000"), _index_item("장종료", "736.47"))


class _FakeKiwoom:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def get_program_trend_intraday(
        self,
        session: Any,
        *,
        trading_date: str,
        market_code: str,
        exchange: str,
        max_pages: int,
        on_page: Any = None,
    ) -> list[dict[str, Any]]:
        self.calls.append(market_code)
        page = {"return_code": 0, "return_msg": "", "prm_trde_trnsn": [{"cntr_tm": "153000", "basis": "-1.81"}]}
        if on_page is not None:
            on_page(page, {"cont-yn": "N", "next-key": ""}, OBSERVED, OBSERVED, 0, 0)
        return list(page["prm_trde_trnsn"])


def _run(store: CaptureStore, ls: Any, kiwoom: Any, now: datetime, **overrides: Any) -> Any:
    return asyncio.run(
        run_market_context(
            DATE,
            profile=_profile(**overrides),
            store=store,
            ls=ls,
            kiwoom=kiwoom,
            now_fn=lambda: now,
        )
    )


def test_parse_signed_cases() -> None:
    assert parse_signed("--177294") == -177294
    assert parse_signed("+2288373") == 2288373
    assert parse_signed("-5") == -5
    assert parse_signed("1,234") == 1234
    assert parse_signed("-1.81") == pytest.approx(-1.81)
    assert parse_signed("") is None
    assert parse_signed(None) is None
    assert parse_signed("abc") is None
    assert parse_signed("--") is None


def test_expected_rows_mark_final_and_parse_failures_as_none() -> None:
    body = _index_body(_index_item("152000"), _index_item("장종료", "bad"))
    rows = expected_index_rows("001", "close", body, observed_at=OBSERVED, run_id="r")
    assert rows[0]["is_final"] is False
    assert rows[0]["chetime"] == "152000"
    assert rows[1]["is_final"] is True
    assert rows[1]["chetime"] is None
    assert rows[1]["jisu"] is None


def test_program_rows_dedupe_and_sort_overlapping_pages() -> None:
    raw = [
        {"cntr_tm": "153000", "all_netprps": "--5"},
        {"cntr_tm": "152900", "all_netprps": "+7"},
        {"cntr_tm": "153000", "all_netprps": "--5"},
    ]
    rows = program_rows("P00101", "1", raw, observed_at=OBSERVED, run_id="r")
    assert [row["cntr_tm"] for row in rows] == ["152900", "153000"]
    assert rows[1]["all_netprps"] == -5
    assert rows[0]["exchange"] == "1"


def test_deadline_blocks_requests_and_marks_partial(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls, kiwoom = _FakeLs(), _FakeKiwoom()
    manifest = _run(store, ls, kiwoom, AFTER_DEADLINE)
    assert ls.calls == []
    assert kiwoom.calls == []
    assert manifest.status is CaptureStatus.PARTIAL
    assert all(entry.reason == "deadline" and entry.status is CaptureStatus.PARTIAL for entry in manifest.entries)


def test_ls_failure_is_isolated_per_request(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls, kiwoom = _FakeLs(fail_upcode="301"), _FakeKiwoom()
    manifest = _run(store, ls, kiwoom, BEFORE_DEADLINE, COLLECTION_MARKET_CONTEXT_INDEX_CODES=("001", "301"))
    failed = [e for e in manifest.entries if e.status is CaptureStatus.FAILED]
    assert {e.symbol for e in failed} == {"301"}
    index_complete = {e.symbol for e in manifest.entries if e.status is CaptureStatus.COMPLETE and e.dataset is CaptureDataset.EXPECTED_INDEX_PATH}
    assert index_complete == {"001"}
    assert kiwoom.calls == ["P00101", "P10102"]
    assert manifest.status is CaptureStatus.PARTIAL


def test_rows_carry_observed_at_and_partitions_are_written_once(tmp_path: Path) -> None:
    store = CaptureStore(tmp_path / "capture")
    ls, kiwoom = _FakeLs(), _FakeKiwoom()
    manifest = _run(store, ls, kiwoom, BEFORE_DEADLINE)
    assert manifest.status is CaptureStatus.COMPLETE
    index_frame = read_research_partition(EXPECTED_INDEX_DATASET, DATE)
    program_frame = read_research_partition(PROGRAM_DATASET, DATE)
    assert index_frame["observed_at"].notna().all()
    assert program_frame["observed_at"].notna().all()
    assert set(index_frame["phase"]) == {"open", "close"}
    before = index_frame.copy()

    second_ls, second_kiwoom = _FakeLs(), _FakeKiwoom()
    with pytest.raises(FileExistsError):
        _run(store, second_ls, second_kiwoom, BEFORE_DEADLINE)
    assert second_ls.calls == []
    assert second_kiwoom.calls == []
    pd.testing.assert_frame_equal(read_research_partition(EXPECTED_INDEX_DATASET, DATE), before)


def test_market_context_module_has_no_kis_dependency() -> None:
    source = Path(market_context.__file__).read_text(encoding="utf-8")
    assert "src.api.kis" not in source
    assert "KisApiClient" not in source


def test_index_vendor_failure_and_empty_path_are_failed_entries(tmp_path: Path) -> None:
    class _VendorLs:
        async def get_expected_index_path(self, session: Any, upcode: str, phase: str) -> dict[str, Any]:
            if upcode == "301":
                return {"rsp_cd": "IGW00121", "rsp_msg": "denied", "t1485OutBlock1": []}
            return _index_body()

    store = CaptureStore(tmp_path / "capture")
    manifest = _run(store, _VendorLs(), _FakeKiwoom(), BEFORE_DEADLINE, COLLECTION_MARKET_CONTEXT_INDEX_CODES=("001", "301"))
    reasons = {(e.symbol, e.reason) for e in manifest.entries if e.status is CaptureStatus.FAILED}
    assert ("301", "vendor_failure") in reasons
    assert ("001", "no_rows") in reasons
    assert manifest.status is CaptureStatus.PARTIAL


def test_program_exception_and_empty_series_are_failed_entries(tmp_path: Path) -> None:
    class _BrokenKiwoom:
        def __init__(self) -> None:
            self.calls = 0

        async def get_program_trend_intraday(self, session: Any, **kwargs: Any) -> list[dict[str, Any]]:
            self.calls += 1
            if kwargs["market_code"] == "P00101":
                raise RuntimeError("ka90005 boom")
            return []

    store = CaptureStore(tmp_path / "capture")
    manifest = _run(store, _FakeLs(), _BrokenKiwoom(), BEFORE_DEADLINE)
    reasons = {(e.symbol, e.reason) for e in manifest.entries if e.status is CaptureStatus.FAILED}
    assert ("P00101", "RuntimeError") in reasons
    assert ("P10102", "no_rows") in reasons
    assert manifest.status is CaptureStatus.PARTIAL


def test_parse_signed_rejects_non_finite() -> None:
    assert parse_signed("nan") is None
    assert parse_signed("inf") is None


def test_default_clock_is_seoul_aware() -> None:
    now = market_context._now()
    assert now.utcoffset() is not None


def test_main_skips_non_standard_day_and_records_success(monkeypatch: Any, tmp_path: Path) -> None:
    from src.data.session_calendar import SessionDay, SessionKind

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(
        market_context,
        "record_run_outcome",
        lambda job, outcome, **kwargs: recorded.append((job, outcome)),
    )
    monkeypatch.setattr(
        market_context,
        "resolve_session_day",
        lambda day, overrides=None: SessionDay(
            trading_date=day, kind=SessionKind.CLOSED, clock=None, provenance="weekend"
        ),
    )
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "SKIPPED")]

    recorded.clear()
    from src.data.capture_contracts import SessionClock
    from datetime import date as _date

    clock = SessionClock.standard(_date(2026, 11, 4))
    monkeypatch.setattr(
        market_context,
        "resolve_session_day",
        lambda day, overrides=None: SessionDay(
            trading_date=day, kind=SessionKind.STANDARD, clock=clock, provenance="standard"
        ),
    )

    async def _fake_execute(snapshot_date: str, profile: Any) -> Any:
        store = CaptureStore(tmp_path / "capture")
        return await run_market_context(
            snapshot_date,
            profile=profile,
            store=store,
            ls=_FakeLs(),
            kiwoom=_FakeKiwoom(),
            now_fn=lambda: BEFORE_DEADLINE,
        )

    monkeypatch.setattr(market_context, "_execute", _fake_execute)
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "OK")]
    assert read_research_partition(PROGRAM_DATASET, DATE).shape[0] == 2

    recorded.clear()
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "SKIPPED")]


def _standard_day(kind: Any, clock: Any = None) -> Any:
    from src.data.session_calendar import SessionDay

    return lambda day, overrides=None: SessionDay(trading_date=day, kind=kind, clock=clock, provenance="test")


def test_main_runs_real_execute_wiring_and_records_outcomes(monkeypatch: Any, tmp_path: Path) -> None:
    from datetime import date as _date

    from src.api.kiwoom import client as kiwoom_client_mod
    from src.api.ls import client as ls_client_mod
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(market_context, "record_run_outcome", lambda job, outcome, **kw: recorded.append((job, outcome)))
    monkeypatch.setattr(market_context, "_now", lambda: BEFORE_DEADLINE)
    monkeypatch.setattr(ls_client_mod, "LsApiClient", lambda: _FakeLs())
    monkeypatch.setattr(kiwoom_client_mod, "KiwoomApiClient", lambda: _FakeKiwoom())
    clock = SessionClock.standard(_date(2026, 11, 4))

    monkeypatch.setattr(market_context, "resolve_session_day", _standard_day(SessionKind.SHIFTED, clock))
    market_context.main(["--date", DATE])
    monkeypatch.setattr(market_context, "resolve_session_day", _standard_day(SessionKind.UNKNOWN))
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "SKIPPED"), ("market_context", "SKIPPED")]

    recorded.clear()
    monkeypatch.setattr(market_context, "resolve_session_day", _standard_day(SessionKind.STANDARD, clock))
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "OK")]


def test_main_partial_run_records_degraded_and_vendor_error_is_recorded(monkeypatch: Any) -> None:
    from datetime import date as _date

    from src.api.kiwoom import client as kiwoom_client_mod
    from src.api.ls import client as ls_client_mod
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(market_context, "record_run_outcome", lambda job, outcome, **kw: recorded.append((job, outcome)))
    monkeypatch.setattr(market_context, "_now", lambda: BEFORE_DEADLINE)
    monkeypatch.setattr(ls_client_mod, "LsApiClient", lambda: _FakeLs(fail_upcode="001"))
    monkeypatch.setattr(kiwoom_client_mod, "KiwoomApiClient", lambda: _FakeKiwoom())
    monkeypatch.setattr(
        market_context, "resolve_session_day", _standard_day(SessionKind.STANDARD, SessionClock.standard(_date(2026, 11, 4)))
    )
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "DEGRADED")]


def test_main_execution_errors_record_degraded_and_race_skips(monkeypatch: Any) -> None:
    from datetime import date as _date

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind

    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(market_context, "record_run_outcome", lambda job, outcome, **kw: recorded.append((job, outcome)))
    monkeypatch.setattr(
        market_context, "resolve_session_day", _standard_day(SessionKind.STANDARD, SessionClock.standard(_date(2026, 11, 4)))
    )

    async def _raise_runtime(snapshot_date: str, profile: Any) -> Any:
        raise RuntimeError("LS token issuance failed")

    monkeypatch.setattr(market_context, "_execute", _raise_runtime)
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "DEGRADED")]

    recorded.clear()

    async def _race(snapshot_date: str, profile: Any) -> Any:
        raise FileExistsError("market context already captured")

    monkeypatch.setattr(market_context, "_execute", _race)
    market_context.main(["--date", DATE])
    assert recorded == [("market_context", "SKIPPED")]
