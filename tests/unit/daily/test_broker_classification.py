"""Invariant guards for the shadow broker security classification and its KRX comparison."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.daily import broker_classification as mod
from src.data import research_store
from src.tools.run_outcome import RUN_OUTCOME_DEGRADED, RUN_OUTCOME_OK

_SEOUL = ZoneInfo("Asia/Seoul")
_NOW = datetime(2026, 12, 11, 18, 50, tzinfo=_SEOUL)
_ISO = "2026-12-11"
_RECEIVED = datetime(2026, 12, 11, 18, 50, tzinfo=_SEOUL)


class _Recorder:
    def __init__(self) -> None:
        self.outcomes: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, outcome: str, *, run_date: str, reason: str = "", metrics: dict[str, Any] | None = None) -> None:
        self.outcomes.append((outcome, {"run_date": run_date, "reason": reason, "metrics": metrics or {}}))


class _RecordingStore:
    def __init__(self) -> None:
        self.responses: list[Any] = []

    def append_response(self, response: Any) -> None:
        self.responses.append(response)


class _FakeLs:
    def __init__(
        self,
        master: list[dict[str, Any]],
        admin: list[str] | None = None,
        caution: list[str] | None = None,
        *,
        fail_check: str | None = None,
    ) -> None:
        self.master = master
        self.designations = {"1": admin or [], "4": caution or []}
        self.fail_check = fail_check

    async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
        return self.master

    async def get_designated_issues(
        self, session: Any, *, market: str, check: str, max_pages: int
    ) -> list[dict[str, Any]]:
        assert market == "2"
        assert max_pages == mod.T1404_MAX_PAGES
        if check == self.fail_check:
            raise RuntimeError("LS t1404 page cap reached")
        return [{"shcode": code, "cts_shcode": code} for code in self.designations[check]]


def _master_row(code: str, gubun: str = "2", *, group: str = "01", spac: str = "N", etf: str = "0") -> dict[str, Any]:
    return {"shcode": code, "gubun": gubun, "bu12gubun": group, "spac_gubun": spac, "etfgubun": etf}


def _measured_master() -> list[dict[str, Any]]:
    return [
        _master_row("123450"),
        _master_row("223450"),
        _master_row("323450", spac="Y"),
        _master_row("423450", etf="1"),
        _master_row("523450", group="06"),
        _master_row("623455"),
        _master_row("0001A0"),
        _master_row("723450", gubun="1"),
    ]


@pytest.fixture
def env(monkeypatch, tmp_path):
    history = tmp_path / "history"
    history.mkdir()
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=history))
    monkeypatch.setattr(mod, "_capture_root", lambda *a, **k: tmp_path / "capture")
    monkeypatch.setattr(mod, "CaptureStore", lambda *_a, **_k: _RecordingStore())
    return tmp_path


def _run(ls: _FakeLs, recorder: _Recorder | None = None) -> int:
    return asyncio.run(mod.run_broker_classification(now=_NOW, ls=ls, on_outcome=recorder))


def test_rule_matches_measured_examples(env) -> None:
    frame = mod.derive_broker_classification(
        _NOW.date(),
        _measured_master(),
        admin=["723450"],
        caution=["223450"],
        run_id="r",
        received_at=_RECEIVED,
    )
    assert frame["is_screenable"].tolist() == [True, False, False, False, False, False, True, True]
    assert list(frame.columns) == list(mod.BROKER_CLASSIFICATION_COLUMNS)
    kospi = frame.loc[frame["symbol"] == "723450"].iloc[0]
    assert kospi["market"] == "KOSPI"
    assert not kospi["designated_admin"]
    kosdaq = frame.loc[frame["symbol"] == "223450"].iloc[0]
    assert bool(kosdaq["designated_caution"]) and not bool(kosdaq["designated_admin"])


def test_duplicate_shcode_raises(env) -> None:
    master = [_master_row("123450"), _master_row("123450")]
    with pytest.raises(ValueError, match="repeats 1 symbols"):
        mod.derive_broker_classification(_NOW.date(), master, [], [], run_id="r", received_at=_RECEIVED)


def test_vendor_failure_writes_nothing(env) -> None:
    recorder = _Recorder()
    rc = _run(_FakeLs(_measured_master(), fail_check="4"), recorder)
    assert rc == 1
    assert recorder.outcomes[0][0] == RUN_OUTCOME_DEGRADED
    assert recorder.outcomes[0][1]["reason"] == "vendor_error:RuntimeError"
    assert not research_store.research_partition_path(mod.BROKER_CLASSIFICATION_DATASET, _ISO).exists()


def test_run_publishes_ok_and_rerun_replaces_atomically(env) -> None:
    recorder = _Recorder()
    assert _run(_FakeLs(_measured_master(), admin=["723450"], caution=["223450"]), recorder) == 0
    assert recorder.outcomes[0][0] == RUN_OUTCOME_OK
    assert recorder.outcomes[0][1]["metrics"] == {"rows": 8, "screenable": 3, "admin_rows": 0, "caution_rows": 1}
    partition = research_store.research_partition_path(mod.BROKER_CLASSIFICATION_DATASET, _ISO)
    assert int(pd.read_parquet(partition)["is_screenable"].sum()) == 3

    assert _run(_FakeLs(_measured_master()[:1])) == 0
    stored = pd.read_parquet(partition)
    assert len(stored) == 1
    assert list(partition.parent.iterdir()) == [partition]


def test_compare_counts_disagreements(env) -> None:
    frame = mod.derive_broker_classification(
        _NOW.date(), _measured_master(), admin=[], caution=[], run_id="r", received_at=_RECEIVED
    )
    research_store.write_research_partition(frame, mod.BROKER_CLASSIFICATION_DATASET, _ISO, overwrite=False)
    krx = pd.DataFrame(
        {
            "date": [pd.Timestamp(_ISO)] * 4,
            "symbol": ["123450", "623455", "223450", "999999"],
            "is_screenable": [False, True, True, False],
        }
    )
    summary = mod.compare_classification(_NOW.date(), krx)
    assert summary is not None
    assert summary["n_krx"] == 4
    assert summary["n_broker"] == 8
    assert summary["screenable_krx"] == 2
    assert summary["screenable_broker"] == 4
    assert summary["krx_only_screenable"] == ["623455"]
    assert summary["broker_only_screenable"] == ["0001A0", "123450", "723450"]
    assert summary["agree_rate"] == pytest.approx(5 / 9)
    assert mod.compare_classification(_NOW.date(), krx) is None


def test_derive_ignores_rows_outside_kospi_and_kosdaq(env) -> None:
    master = [_master_row("123450"), _master_row("900000", gubun="0")]
    frame = mod.derive_broker_classification(_NOW.date(), master, [], [], run_id="r", received_at=_RECEIVED)
    assert frame["symbol"].tolist() == ["123450"]


def test_non_trading_day_skips_without_vendor_call(env) -> None:
    recorder = _Recorder()

    class _SilentLs:
        async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
            raise AssertionError("no vendor call expected on a closed day")

    rc = asyncio.run(
        mod.run_broker_classification(
            now=datetime(2026, 12, 12, 18, 50, tzinfo=_SEOUL), ls=_SilentLs(), on_outcome=recorder
        )
    )
    assert rc == 0
    assert recorder.outcomes[0][0] == "SKIPPED"
    assert recorder.outcomes[0][1]["reason"] == "non_trading_day"


def test_empty_master_is_a_vendor_failure(env) -> None:
    recorder = _Recorder()
    rc = _run(_FakeLs([_master_row("900000", gubun="0")]), recorder)
    assert rc == 1
    assert recorder.outcomes[0][1]["reason"] == "vendor_error:RuntimeError"
    assert not research_store.research_partition_path(mod.BROKER_CLASSIFICATION_DATASET, _ISO).exists()


def test_main_exits_nonzero_on_vendor_failure(monkeypatch) -> None:
    async def failing(**_: Any) -> int:
        return 1

    monkeypatch.setattr(mod, "run_broker_classification", failing)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


def test_main_returns_quietly_on_success(monkeypatch) -> None:
    async def succeeding(**_: Any) -> int:
        return 0

    monkeypatch.setattr(mod, "run_broker_classification", succeeding)
    assert mod.main() is None


def test_real_capture_store_keeps_one_artifact_per_designation_list(monkeypatch, tmp_path) -> None:
    from src.data.capture_store import CaptureStore

    history = tmp_path / "history"
    history.mkdir()
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=history))
    root = tmp_path / "capture"
    monkeypatch.setattr(mod, "CaptureStore", lambda *_a, **_k: CaptureStore(root))
    recorder = _Recorder()
    assert _run(_FakeLs(_measured_master(), admin=["723450"], caution=["223450"]), recorder) == 0
    assert recorder.outcomes[0][0] == RUN_OUTCOME_OK
    dirs = {p.name for p in root.rglob("*") if p.is_dir()}
    assert {"t8436", f"t1404-jongchk{mod._ADMIN_CHECK}", f"t1404-jongchk{mod._CAUTION_CHECK}"} <= dirs
