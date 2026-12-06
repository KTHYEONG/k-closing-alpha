"""Aftermarket LS L1 supplement invariant guards."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.daily.aftermarket_l1_supplement import (
    L1_SUPPLEMENT_COLUMNS,
    L1_SUPPLEMENT_SESSION,
    build_l1_supplement_frame,
    read_l1_supplement_symbols,
    run_l1_supplement,
)
from src.data.capture_contracts import SEOUL
from src.data.orderbook_store import orderbook_partition_path

_DATE = "2026-12-04"
_NOW = dt.datetime(2026, 12, 4, 20, 2, tzinfo=SEOUL)


def _row(time: str, offer: str = "70100") -> dict[str, str]:
    return {
        "time": time,
        "offerho1": offer,
        "bidho1": "70000",
        "offerrem1": "120",
        "bidrem1": "300",
        "preoffercha1": "-100",
        "prebidcha1": "0",
        "totofferrem": "9000",
        "totbidrem": "8000",
        "totsun": "1000",
        "close": "70000",
    }


class _FakeClient:
    def __init__(self, outcomes: dict[str, Any], on_call: Any = None) -> None:
        self._outcomes = outcomes
        self._on_call = on_call
        self.calls: list[str] = []

    async def get_orderbook_l1_series(self, session: Any, symbol: str) -> dict[str, Any]:
        self.calls.append(symbol)
        if self._on_call is not None:
            self._on_call()
        outcome = self._outcomes[symbol]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def history_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from src import settings

    monkeypatch.setattr(settings, "HISTORY_DIR", tmp_path / "history")
    return tmp_path / "history"


def _run(client: _FakeClient, symbols: list[str], **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "client": client,
        "session": None,
        "not_before": _NOW,
        "deadline": _NOW + dt.timedelta(seconds=900),
        "now_clock": lambda: _NOW,
    }
    kwargs.update(overrides)
    return asyncio.run(run_l1_supplement(_DATE, symbols, **kwargs))


def test_frame_filters_window_and_schema() -> None:
    rows = {"005930": [_row("153900"), _row("160100"), _row("200000"), _row("200100")]}
    frame = build_l1_supplement_frame(rows, _DATE, _NOW)
    assert list(frame.columns) == list(L1_SUPPLEMENT_COLUMNS)
    assert frame["ts_hms"].tolist() == [160100, 200000]
    assert frame["symbol"].tolist() == ["005930", "005930"]
    assert pd.api.types.is_numeric_dtype(frame["offerho1"])
    assert pd.api.types.is_integer_dtype(frame["ts_hms"])


def test_frame_empty_input() -> None:
    frame = build_l1_supplement_frame({}, _DATE, _NOW)
    assert frame.empty
    assert list(frame.columns) == list(L1_SUPPLEMENT_COLUMNS)


def test_run_writes_partition(history_dir: Path) -> None:
    client = _FakeClient(
        {
            "005930": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]},
            "000660": {"rsp_cd": "00000", "t1471OutBlock1": [_row("200000")]},
        }
    )
    path = _run(client, ["000660", "005930"])
    expected = orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION)
    assert path == expected
    assert expected == history_dir / "orderbook" / L1_SUPPLEMENT_SESSION / "2026-12" / f"{_DATE}.parquet"
    assert sorted(pd.read_parquet(expected)["symbol"].unique()) == ["000660", "005930"]


def test_run_symbol_failure_continues(history_dir: Path) -> None:
    client = _FakeClient(
        {
            "000001": RuntimeError("boom"),
            "000002": {"rsp_cd": "IGW00006", "t1471OutBlock1": []},
            "000003": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]},
        }
    )
    _run(client, ["000001", "000002", "000003"])
    assert client.calls == ["000001", "000002", "000003"]
    assert pd.read_parquet(orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION))["symbol"].unique().tolist() == [
        "000003"
    ]


def test_run_deadline_skips_rest(history_dir: Path) -> None:
    state = {"now": _NOW}
    deadline = _NOW + dt.timedelta(seconds=900)

    def _pass_deadline() -> None:
        state["now"] = deadline + dt.timedelta(seconds=1)

    client = _FakeClient(
        {
            "000001": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]},
            "000002": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]},
        },
        on_call=_pass_deadline,
    )
    _run(client, ["000001", "000002"], deadline=deadline, now_clock=lambda: state["now"])
    assert client.calls == ["000001"]


def test_run_existing_partition_untouched(history_dir: Path) -> None:
    target = orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing")
    client = _FakeClient({"005930": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]}})
    assert _run(client, ["005930"]) == target
    assert client.calls == []
    assert target.read_bytes() == b"existing"


def test_read_symbols_requires_ceil(history_dir: Path) -> None:
    client = _FakeClient(
        {
            "000001": {"rsp_cd": "00000", "t1471OutBlock1": [_row("200000")]},
            "000002": {"rsp_cd": "00000", "t1471OutBlock1": [_row("191200")]},
        }
    )
    _run(client, ["000001", "000002"])
    assert read_l1_supplement_symbols(_DATE) == frozenset({"000001"})


def test_read_symbols_missing_partition_is_empty(history_dir: Path) -> None:
    assert read_l1_supplement_symbols(_DATE) == frozenset()


def test_run_waits_until_not_before(history_dir: Path) -> None:
    waits: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        waits.append(seconds)

    client = _FakeClient({"005930": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]}})
    _run(client, ["005930"], not_before=_NOW + dt.timedelta(seconds=120), sleep=_record_sleep)
    assert waits == [120.0]


def test_run_unexpected_error_returns_none(history_dir: Path) -> None:
    async def _broken_sleep(seconds: float) -> None:
        raise RuntimeError("clock broke")

    client = _FakeClient({"005930": {"rsp_cd": "00000", "t1471OutBlock1": [_row("160100")]}})
    result = _run(client, ["005930"], not_before=_NOW + dt.timedelta(seconds=5), sleep=_broken_sleep)
    assert result is None
    assert client.calls == []
    assert not orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION).exists()


def test_run_all_failed_writes_nothing(history_dir: Path) -> None:
    client = _FakeClient({"000001": RuntimeError("down"), "000002": {"rsp_cd": "IGW00006", "t1471OutBlock1": []}})
    assert _run(client, ["000001", "000002"]) is None
    assert not orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION).exists()


def test_read_symbols_unreadable_partition_is_empty(history_dir: Path) -> None:
    target = orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not parquet")
    assert read_l1_supplement_symbols(_DATE) == frozenset()


def test_read_symbols_empty_partition_is_empty(history_dir: Path) -> None:
    target = orderbook_partition_path(_DATE, L1_SUPPLEMENT_SESSION)
    target.parent.mkdir(parents=True)
    pd.DataFrame(columns=["symbol", "ts_hms"]).to_parquet(target, index=False)
    assert read_l1_supplement_symbols(_DATE) == frozenset()
