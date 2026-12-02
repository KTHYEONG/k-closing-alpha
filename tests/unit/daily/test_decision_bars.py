from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

import src.daily.decision_bars as db
from src.data.capture_contracts import SEOUL

DECISION = pd.Timestamp("2026-09-09")
DATE_YMD = "20260909"
MINUTE_VOLUME = 100
ALL_MINUTE_STARTS = [f"{t // 60:02d}{t % 60:02d}00" for t in range(540, 920)]  # 09:00 .. 15:19 start stamps


def _ref(ratio: float, starts: list[str] = ALL_MINUTE_STARTS) -> float:
    return MINUTE_VOLUME * len(starts) / ratio


def _payload(
    vendor: str, *, starts: list[str] = ALL_MINUTE_STARTS, minute_volume: int = MINUTE_VOLUME
) -> dict[str, Any]:
    per_minute = str(minute_volume)
    if vendor == "kiwoom":
        rows = [
            {
                "cntr_tm": f"{DATE_YMD}{hms}",
                "open_pric": "10000",
                "high_pric": "10005",
                "low_pric": "9995",
                "cur_prc": "10000",
                "trde_qty": per_minute,
            }
            for hms in starts
        ]
    else:
        rows = [
            {
                "Date": DATE_YMD,
                "Hour": hms,
                "Oprc": "10000",
                "Hprc": "10005",
                "Lprc": "9995",
                "Prpr": "10000",
                "CntgVol": per_minute,
            }
            for hms in starts
        ]
    return {"rt_cd": "0", "output2": rows, "vendor": vendor}


class FakeVendor:
    def __init__(self, payloads: dict[str, dict[str, Any]] | None = None, *, errors=(), hang=()) -> None:
        self.payloads = payloads or {}
        self.errors = set(errors)
        self.hang = set(hang)
        self.calls: list[tuple[str, str]] = []

    async def _respond(self, code: str, ymd: str) -> dict[str, Any]:
        self.calls.append((code, ymd))
        if code in self.hang:
            await asyncio.Event().wait()
        if code in self.errors:
            raise RuntimeError("boom")
        return self.payloads.get(code, {"rt_cd": "0", "output2": []})

    async def get_krx_minute_chart(self, session, code, ymd):
        return await self._respond(code, ymd)

    async def get_minute_chart(self, session, code, ymd):
        return await self._respond(code, ymd)


def _clock(hh: int = 15, mm: int = 21, ss: int = 0, micro: int = 0):
    return lambda: datetime(2026, 9, 9, hh, mm, ss, micro, tzinfo=SEOUL)


class _SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _run(
    clients: dict[str, Any],
    symbols: list[str],
    *,
    reference=None,
    now_fn=None,
    config=None,
    sleep_fn=None,
) -> pd.DataFrame:
    kwargs: dict[str, Any] = {
        "reference_volume": {"000001": _ref(1.0), "000002": _ref(1.0), "000003": _ref(1.0)}
        if reference is None
        else reference,
        "now_fn": now_fn or _clock(),
        "sleep_fn": sleep_fn or _SleepRecorder(),
    }
    if config is not None:
        kwargs["config"] = config
    return asyncio.run(db.fetch_decision_bars(clients, object(), symbols, DECISION, **kwargs))


def _accepted(bars: pd.DataFrame) -> pd.DataFrame:
    return bars[bars["accepted"]]


def test_verdict_no_bars_and_missing_reference() -> None:
    config = db.DecisionBarsConfig()
    window = db._empty_window()

    verdict, ratio = db.evaluate_bar_basis(window, _ref(1.0), config=config)
    assert verdict == "no_bars" and math.isnan(ratio)

    full = db._window_bars(_payload("kiwoom"), "kiwoom", DECISION, "000001")
    for reference in (None, math.nan, 0.0, -5.0):
        verdict, ratio = db.evaluate_bar_basis(full, reference, config=config)
        assert verdict == "reference_unavailable" and math.isnan(ratio)


@pytest.mark.parametrize(
    ("ratio", "starts", "expected"),
    [
        (1.4, ALL_MINUTE_STARTS, "over_reference"),
        (0.98, ALL_MINUTE_STARTS, "short"),
        (0.997, ALL_MINUTE_STARTS[:-1], "stale_tail"),
        (0.9995, ALL_MINUTE_STARTS[:-1], "ok"),
        (0.995, ALL_MINUTE_STARTS, "ok"),
    ],
)
def test_verdict_boundaries(ratio: float, starts: list[str], expected: str) -> None:
    window = db._window_bars(_payload("kiwoom", starts=starts), "kiwoom", DECISION, "000001")

    verdict, measured = db.evaluate_bar_basis(window, _ref(ratio, starts), config=db.DecisionBarsConfig())

    assert verdict == expected
    assert measured == pytest.approx(ratio, rel=1e-9)


def test_consolidated_rejected_then_fallback() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom", minute_volume=140)})
    dbsec = FakeVendor({"000001": _payload("dbsec")})

    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)})

    assert set(bars["vendor"]) == {"dbsec"}
    assert bars["accepted"].all()
    assert bars["volume_ratio"].iloc[0] == pytest.approx(1.0, rel=1e-9)


def test_all_vendors_consolidated_unverified_keeps_last_rejected_rows() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom", minute_volume=140)})
    dbsec = FakeVendor({"000001": _payload("dbsec", minute_volume=130)})

    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)})

    assert set(bars["vendor"]) == {"dbsec"}
    assert not bars["accepted"].any()
    assert bars["volume_ratio"].iloc[0] == pytest.approx(1.3, rel=1e-9)


@pytest.mark.parametrize("field", ["open_pric", "high_pric", "low_pric", "cur_prc"])
def test_nonpositive_price_rejected_then_fallback(field: str) -> None:
    primary = _payload("kiwoom")
    primary["output2"][100][field] = "0"
    kiwoom = FakeVendor({"000001": primary})
    dbsec = FakeVendor({"000001": _payload("dbsec")})

    window = db._window_bars(primary, "kiwoom", DECISION, "000001")
    verdict, ratio = db.evaluate_bar_basis(window, _ref(1.0), config=db.DecisionBarsConfig())
    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)})

    assert verdict == "invalid_price" and math.isnan(ratio)
    assert set(bars["vendor"]) == {"dbsec"}
    assert bars["accepted"].all()


def test_exact_volume_accepted_without_fallback() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})
    dbsec = FakeVendor({})

    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)})

    assert set(bars["vendor"]) == {"kiwoom"}
    assert bars["accepted"].all()
    assert dbsec.calls == []


def test_short_series_rejected_with_verdict_short() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(0.98)})

    assert not bars["accepted"].any()
    assert bars["volume_ratio"].iloc[0] == pytest.approx(0.98, rel=1e-9)


def test_stale_tail_rejected_and_quiet_last_minute_accepted() -> None:
    short_starts = ALL_MINUTE_STARTS[:-1]
    stale = FakeVendor({"000001": _payload("kiwoom", starts=short_starts)})
    quiet = FakeVendor({"000002": _payload("kiwoom", starts=short_starts)})

    bars = _run({"kiwoom": stale}, ["000001"], reference={"000001": _ref(0.997, short_starts)})
    assert not bars["accepted"].any()
    assert bars["end_min"].max() == 919

    bars = _run({"kiwoom": quiet}, ["000002"], reference={"000002": _ref(0.9995, short_starts)})
    assert bars["accepted"].all()


def test_preopen_shortfall_with_full_tail_accepted() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(0.995)})

    assert bars["accepted"].all()
    assert bars["end_min"].max() == 920


def test_reference_unavailable_rejected() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": math.nan})

    assert not bars["accepted"].any()
    assert math.isnan(bars["volume_ratio"].iloc[0])


def test_window_and_zero_volume_filtered() -> None:
    rows = [
        {
            "cntr_tm": f"{DATE_YMD}083000",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "100",
        },
        {
            "cntr_tm": f"{DATE_YMD}090000",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "100",
        },
        {
            "cntr_tm": f"{DATE_YMD}151800",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "0",
        },
        {
            "cntr_tm": f"{DATE_YMD}151900",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "100",
        },
        {
            "cntr_tm": f"{DATE_YMD}152000",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "100",
        },
        {
            "cntr_tm": f"{DATE_YMD}153000",
            "open_pric": "1",
            "high_pric": "1",
            "low_pric": "1",
            "cur_prc": "1",
            "trde_qty": "100",
        },
    ]
    kiwoom = FakeVendor({"000001": {"rt_cd": "0", "output2": rows}})

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": 200.0})

    assert bars["end_min"].tolist() == [541, 920]
    assert bars["accepted"].all()


def test_vendor_error_isolated() -> None:
    kiwoom = FakeVendor(
        {"000001": _payload("kiwoom"), "000003": {"rt_cd": "1", "msg1": "vendor down", "output2": []}},
        errors={"000002"},
    )

    bars = _run({"kiwoom": kiwoom}, ["000001", "000002", "000003"])

    assert bars["symbol"].unique().tolist() == ["000001"]
    assert bars["accepted"].all()


def test_deadline_keeps_completed(caplog) -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")}, hang={"000002"})
    late = _clock(15, 25, 59, 950_000)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run({"kiwoom": kiwoom}, ["000001", "000002"], now_fn=late)

    assert bars["symbol"].unique().tolist() == ["000001"]
    assert bars["accepted"].all()
    assert any("deadline_hit=True" in r.getMessage() for r in caplog.records)


def test_no_stage_after_deadline() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})
    dbsec = FakeVendor({"000001": _payload("dbsec")})

    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], now_fn=_clock(15, 26, 0))

    assert kiwoom.calls == [] and dbsec.calls == []
    assert bars.empty


def test_fetch_passes_yyyymmdd_and_plain_code() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    _run({"kiwoom": kiwoom}, ["000001"])

    assert kiwoom.calls == [("000001", DATE_YMD)]


def test_summary_and_unverified_warning_logged(caplog) -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(1.4)})

    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("[DATA] stage=decision_bars_gate date=2026-09-09 requested=1 accepted=0") for m in messages)
    assert any("symbol=000001 status=UNVERIFIED verdict=over_reference" in m for m in messages)


def test_vendor_exception_logged_by_type_only(caplog) -> None:
    kiwoom = FakeVendor(errors={"000002"})

    with caplog.at_level(logging.WARNING, logger=db.logger.name):
        _run({"kiwoom": kiwoom}, ["000002"])

    assert any(
        "symbol=000002 vendor=kiwoom status=FAILED reason=RuntimeError" in r.getMessage() for r in caplog.records
    )


def test_clock_preconditions() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom")})

    with pytest.raises(ValueError, match="not final"):
        _run({"kiwoom": kiwoom}, ["000001"], now_fn=_clock(15, 19, 59))
    with pytest.raises(ValueError, match="not on decision date"):
        _run({"kiwoom": kiwoom}, ["000001"], now_fn=lambda: datetime(2026, 9, 10, 15, 30, tzinfo=SEOUL))
    assert kiwoom.calls == []


def test_fetch_with_no_symbols_returns_empty_frame() -> None:
    bars = _run({"kiwoom": FakeVendor()}, [])

    assert bars.empty
    assert list(bars.columns) == list(db.DECISION_BARS_COLUMNS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vendor_chain": ()},
        {"vendor_chain": ("kiwoom", "kiwoom")},
        {"vendor_chain": ("toss",)},
        {"volume_ratio_min": 0.0},
        {"volume_ratio_min": 1.0, "volume_ratio_complete": 0.999},
        {"volume_ratio_complete": 1.01},
        {"volume_ratio_max": 0.999},
        {"fallback_reserve_seconds": 0.0},
        {"fallback_reserve_seconds": math.nan},
        {"max_retry_rounds": -1},
        {"max_retry_rounds": True},
        {"retry_pause_seconds": 0.0},
        {"retry_pause_seconds": -1.0},
        {"retry_pause_seconds": math.nan},
        {"retry_pause_seconds": math.inf},
        {"stage_timeout_seconds": 0.0},
        {"stage_timeout_seconds": -1.0},
        {"stage_timeout_seconds": math.nan},
        {"stage_timeout_seconds": math.inf},
        {"stage_timeout_seconds": True},
    ],
)
def test_config_bounds_rejected(kwargs: dict[str, Any]) -> None:
    with pytest.raises(
        ValueError,
        match=r"vendor_chain|volume ratio|fallback_reserve|max_retry_rounds|retry_pause_seconds|stage_timeout_seconds",
    ):
        db.DecisionBarsConfig(**kwargs)


def test_persist_replaces_day(tmp_path) -> None:
    first = pd.DataFrame({"symbol": ["000001"], "end_min": [920], "volume_ratio": [1.0], "accepted": [True]})
    second = pd.DataFrame(
        {"symbol": ["000001", "000002"], "end_min": [919, 920], "volume_ratio": [1.4, 1.4], "accepted": [False, False]}
    )

    db.persist_decision_bars(DECISION, first, root=tmp_path)
    path = db.persist_decision_bars(DECISION, second, root=tmp_path)

    assert path == tmp_path / "2026-09-09.parquet"
    assert pd.read_parquet(path).equals(second)


def test_build_clients_requires_a_key(monkeypatch) -> None:
    import src.api.dbsec.client as dbsec_module
    import src.api.kiwoom.client as kiwoom_module

    monkeypatch.setattr(kiwoom_module, "KiwoomApiClient", lambda: SimpleNamespace(app_key=""))
    monkeypatch.setattr(dbsec_module, "DbsecApiClient", lambda: SimpleNamespace(app_key=None))

    with pytest.raises(ValueError, match="app key"):
        db.build_decision_bars_clients()


def test_build_clients_keeps_only_keyed_vendors(monkeypatch) -> None:
    import src.api.dbsec.client as dbsec_module
    import src.api.kiwoom.client as kiwoom_module

    kiwoom = SimpleNamespace(app_key="configured")
    monkeypatch.setattr(kiwoom_module, "KiwoomApiClient", lambda: kiwoom)
    monkeypatch.setattr(dbsec_module, "DbsecApiClient", lambda: SimpleNamespace(app_key=""))

    assert db.build_decision_bars_clients() == {"kiwoom": kiwoom}


def test_window_builder_yields_empty_for_unusable_payloads() -> None:
    other_day = {
        "cntr_tm": "20260908151900",
        "open_pric": "1",
        "high_pric": "1",
        "low_pric": "1",
        "cur_prc": "1",
        "trde_qty": "100",
    }
    zero_volume = {**other_day, "cntr_tm": f"{DATE_YMD}151900", "trde_qty": "0"}
    payloads = [
        {"rt_cd": "0", "output2": []},
        {"rt_cd": "0", "output2": [other_day]},
        {"rt_cd": "0", "output2": [zero_volume]},
    ]

    for payload in payloads:
        window = db._window_bars(payload, "kiwoom", DECISION, "000001")
        assert window.empty
        assert list(window.columns) == list(db._WINDOW_COLUMNS)


def _real_clock(seconds_before_deadline: float):
    start = time.monotonic()
    base = datetime(2026, 9, 9, 15, 26, 0, tzinfo=SEOUL) - timedelta(seconds=seconds_before_deadline)
    return lambda: base + timedelta(seconds=time.monotonic() - start)


class _SlowVendor(FakeVendor):
    async def _respond(self, code: str, ymd: str) -> dict[str, Any]:
        await asyncio.sleep(1.5)
        return await super()._respond(code, ymd)


def test_hung_primary_call_still_reaches_fallback() -> None:
    kiwoom = FakeVendor({"000001": _payload("kiwoom", minute_volume=140)}, hang={"000002"})
    dbsec = FakeVendor({"000001": _payload("dbsec"), "000002": _payload("dbsec")})
    config = db.DecisionBarsConfig(fallback_reserve_seconds=1.0)

    bars = _run(
        {"kiwoom": kiwoom, "dbsec": dbsec},
        ["000001", "000002"],
        now_fn=_real_clock(3.0),
        config=config,
    )

    assert set(_accepted(bars)["symbol"]) == {"000001", "000002"}
    assert set(_accepted(bars)["vendor"]) == {"dbsec"}


def test_stage_wait_without_later_vendor_uses_all_remaining() -> None:
    slow = _SlowVendor({"000001": _payload("kiwoom")})
    config = db.DecisionBarsConfig(vendor_chain=("kiwoom",), fallback_reserve_seconds=100.0)

    bars = _run({"kiwoom": slow}, ["000001"], now_fn=_real_clock(3.0), config=config)

    assert set(_accepted(bars)["symbol"]) == {"000001"}
    assert len(_accepted(bars)) == len(ALL_MINUTE_STARTS)


def test_duplicate_minute_cannot_hide_missing_minute() -> None:
    starts = ALL_MINUTE_STARTS[:10] + ALL_MINUTE_STARTS[11:] + [ALL_MINUTE_STARTS[20]]
    payload = _payload("kiwoom", starts=starts)
    reference = _ref(1.0)
    config = db.DecisionBarsConfig()

    window = db._window_bars(payload, "kiwoom", DECISION, "000001")
    verdict, ratio = db.evaluate_bar_basis(window, reference, config=config)

    assert window["end_min"].is_unique
    assert len(window) == len(ALL_MINUTE_STARTS) - 1
    assert ratio == pytest.approx((MINUTE_VOLUME * (len(ALL_MINUTE_STARTS) - 1)) / reference, rel=1e-12)
    assert verdict == "ok"


def test_all_vendors_empty_returns_typed_frame() -> None:
    clients = {"kiwoom": FakeVendor(), "dbsec": FakeVendor()}

    bars = _run(clients, ["000001"])

    assert bars.empty
    assert list(bars.columns) == list(db.DECISION_BARS_COLUMNS)
    assert bars["accepted"].dtype == bool
    assert bars["volume_ratio"].dtype == float
    assert bars["end_min"].dtype == "int64"
    assert bars[bars["accepted"]].columns.tolist() == list(db.DECISION_BARS_COLUMNS)


_HANG = object()


class _Scripted:
    """Per-symbol response script: each call pops the next step, the last step repeats."""

    def __init__(self, scripts: dict[str, list[Any]]) -> None:
        self.scripts = {code: list(steps) for code, steps in scripts.items()}
        self.calls: list[tuple[str, str]] = []

    async def _respond(self, code: str, ymd: str) -> dict[str, Any]:
        self.calls.append((code, ymd))
        queue = self.scripts.get(code, [{"rt_cd": "0", "output2": []}])
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        if step is _HANG:
            await asyncio.Event().wait()
        if isinstance(step, Exception):
            raise step
        return step

    async def get_krx_minute_chart(self, session, code, ymd):
        return await self._respond(code, ymd)

    async def get_minute_chart(self, session, code, ymd):
        return await self._respond(code, ymd)


def _short(vendor: str = "kiwoom") -> dict[str, Any]:
    return _payload(vendor, starts=ALL_MINUTE_STARTS[:-30])


def _full(vendor: str = "kiwoom") -> dict[str, Any]:
    return _payload(vendor)


def _rejected_gate(bars: pd.DataFrame, symbol: str) -> dict[str, Any]:
    return bars[bars["symbol"] == symbol].iloc[0].to_dict()


def test_retry_recovers_short_then_full(caplog) -> None:
    kiwoom = _Scripted({"000001": [_short(), _full()]})
    sleeps = _SleepRecorder()

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(1.0)}, sleep_fn=sleeps)

    assert _accepted(bars)["vendor"].tolist() == ["kiwoom"] * len(ALL_MINUTE_STARTS)
    assert kiwoom.calls == [("000001", DATE_YMD)] * 2
    assert sleeps.calls == [5.0]
    assert any("rounds=1" in r.getMessage() for r in caplog.records)


def test_retry_cycles_to_the_other_vendor() -> None:
    kiwoom = _Scripted({"000001": [_short("kiwoom")]})
    dbsec = _Scripted({"000001": [_short("dbsec"), _full("dbsec")]})

    bars = _run(
        {"kiwoom": kiwoom, "dbsec": dbsec},
        ["000001"],
        reference={"000001": _ref(1.0)},
    )

    assert set(_accepted(bars)["vendor"]) == {"dbsec"}
    assert kiwoom.calls == [("000001", DATE_YMD)] * 2
    assert dbsec.calls == [("000001", DATE_YMD)] * 2


def test_non_transient_verdicts_are_not_retried() -> None:
    kiwoom = _Scripted({"000001": [_payload("kiwoom", minute_volume=140)], "000002": [_payload("kiwoom")]})
    dbsec = _Scripted({"000001": [_payload("dbsec", minute_volume=130)], "000002": [_payload("dbsec")]})
    sleeps = _SleepRecorder()

    bars = _run(
        {"kiwoom": kiwoom, "dbsec": dbsec},
        ["000001"],
        reference={"000001": _ref(1.0)},
        sleep_fn=sleeps,
    )
    assert not bars["accepted"].any()
    assert len(kiwoom.calls) == 1 and len(dbsec.calls) == 1
    assert sleeps.calls == []

    bad_price = _payload("kiwoom")
    bad_price["output2"][100]["open_pric"] = "0"
    kiwoom = _Scripted({"000001": [bad_price]})
    reference_gap = _Scripted({"000001": [_payload("dbsec")]})
    sleeps = _SleepRecorder()
    _run({"kiwoom": kiwoom, "dbsec": reference_gap}, ["000001"], reference={"000001": math.nan}, sleep_fn=sleeps)
    assert len(kiwoom.calls) == 1 and len(reference_gap.calls) == 1
    assert sleeps.calls == []


def test_retry_is_vendor_specific() -> None:
    kiwoom = _Scripted({"000001": [_payload("kiwoom", minute_volume=140)]})
    dbsec = _Scripted({"000001": [_short("dbsec"), _full("dbsec")]})

    bars = _run({"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)})

    assert len(kiwoom.calls) == 1
    assert len(dbsec.calls) == 2
    assert set(_accepted(bars)["vendor"]) == {"dbsec"}


def test_rounds_are_bounded() -> None:
    kiwoom = _Scripted({"000001": [_short()]})
    sleeps = _SleepRecorder()
    config = db.DecisionBarsConfig(vendor_chain=("kiwoom",), max_retry_rounds=3)

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(1.0)}, config=config, sleep_fn=sleeps)

    assert len(kiwoom.calls) == 1 + 3
    assert sleeps.calls == [5.0] * 3
    assert not bars["accepted"].any()
    row = _rejected_gate(bars, "000001")
    assert row["volume_ratio"] == pytest.approx(len(ALL_MINUTE_STARTS[:-30]) / len(ALL_MINUTE_STARTS), rel=1e-9)


def test_max_retry_rounds_zero_is_single_pass() -> None:
    kiwoom = _Scripted({"000001": [_short()]})
    dbsec = _Scripted({"000001": [_short("dbsec")]})
    sleeps = _SleepRecorder()
    config = db.DecisionBarsConfig(max_retry_rounds=0)

    _run(
        {"kiwoom": kiwoom, "dbsec": dbsec}, ["000001"], reference={"000001": _ref(1.0)}, config=config, sleep_fn=sleeps
    )

    assert len(kiwoom.calls) == 1 and len(dbsec.calls) == 1
    assert sleeps.calls == []


def test_pause_never_crosses_the_deadline(caplog) -> None:
    kiwoom = _Scripted({"000001": [_short()]})
    sleeps = _SleepRecorder()
    config = db.DecisionBarsConfig(retry_pause_seconds=5.0)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run(
            {"kiwoom": kiwoom},
            ["000001"],
            reference={"000001": _ref(1.0)},
            now_fn=_clock(15, 25, 57),
            config=config,
            sleep_fn=sleeps,
        )

    assert len(kiwoom.calls) == 1
    assert sleeps.calls == []
    assert not bars["accepted"].any()
    assert not any("stage=decision_bars_round" in r.getMessage() for r in caplog.records)


def test_accepted_names_are_never_refetched() -> None:
    kiwoom = _Scripted({"000001": [_full()], "000002": [_short(), _full()]})

    _run({"kiwoom": kiwoom}, ["000001", "000002"], reference={"000001": _ref(1.0), "000002": _ref(1.0)})

    assert kiwoom.calls.count(("000001", DATE_YMD)) == 1
    assert kiwoom.calls.count(("000002", DATE_YMD)) == 2


def test_exception_and_empty_payload_are_transient(caplog) -> None:
    kiwoom = _Scripted({"000001": [RuntimeError("socket reset"), _full()]})
    sleeps = _SleepRecorder()

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run({"kiwoom": kiwoom}, ["000001"], sleep_fn=sleeps)

    assert bars["accepted"].all()
    assert len(kiwoom.calls) == 2
    assert sleeps.calls == [5.0]
    messages = [r.getMessage() for r in caplog.records]
    assert any("reason=RuntimeError" in m for m in messages)
    assert not any("socket reset" in m for m in messages)


def test_hung_retry_call_is_cancelled_at_the_stage_budget(caplog) -> None:
    kiwoom = _Scripted({"000001": [_short(), _full()], "000002": [_short(), _HANG]})
    config = db.DecisionBarsConfig(fallback_reserve_seconds=1.0, retry_pause_seconds=0.5)
    clock = _real_clock(4.0)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run(
            {"kiwoom": kiwoom, "dbsec": FakeVendor()},
            ["000001", "000002"],
            reference={"000001": _ref(1.0), "000002": _ref(1.0)},
            now_fn=clock,
            config=config,
        )

    assert clock() < datetime(2026, 9, 9, 15, 26, 0, tzinfo=SEOUL)
    assert set(_accepted(bars)["symbol"]) == {"000001"}
    assert any("deadline_hit=True" in r.getMessage() for r in caplog.records)


def test_round_and_gate_log_lines(caplog) -> None:
    kiwoom = _Scripted({"000001": [_short(), _full()]})

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": _ref(1.0)})

    messages = [r.getMessage() for r in caplog.records]
    round_lines = [m for m in messages if m.startswith("[DATA] stage=decision_bars_round ")]
    assert len(round_lines) == 1
    assert "date=2026-09-09 round=1 retried=1 accepted=1 remaining_s=" in round_lines[0]
    gate = [m for m in messages if m.startswith("[DATA] stage=decision_bars_gate ")]
    assert len(gate) == 1 and gate[0].endswith("rounds=1")


class _StepClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advancing(self, seconds: float):
        async def sleep(_: float) -> None:
            self.now += timedelta(seconds=seconds)

        return sleep


@pytest.mark.parametrize(
    ("first", "reference"),
    [
        (_short(), _ref(1.0)),
        (_payload("kiwoom", starts=ALL_MINUTE_STARTS[:-1]), _ref(0.997, ALL_MINUTE_STARTS[:-1])),
        ({"rt_cd": "0", "output2": []}, _ref(1.0)),
    ],
    ids=["short", "stale_tail", "no_bars"],
)
def test_transient_verdicts_recover_on_later_round(first: dict[str, Any], reference: float) -> None:
    kiwoom = _Scripted({"000001": [first, _full()]})
    sleeps = _SleepRecorder()

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": reference}, sleep_fn=sleeps)

    assert bars["accepted"].all()
    assert len(kiwoom.calls) == 2
    assert sleeps.calls == [5.0]


def test_missing_reference_is_not_retried_even_for_transient_verdict() -> None:
    kiwoom = _Scripted({"000001": [{"rt_cd": "0", "output2": []}, _full()]})
    sleeps = _SleepRecorder()

    bars = _run({"kiwoom": kiwoom}, ["000001"], reference={"000001": math.nan}, sleep_fn=sleeps)

    assert not bars["accepted"].any()
    assert len(kiwoom.calls) == 1
    assert sleeps.calls == []


def test_hung_call_is_capped_so_retries_still_run(caplog) -> None:
    kiwoom = _Scripted({"000001": [_full()], "000002": [_HANG, _full()]})
    config = db.DecisionBarsConfig(vendor_chain=("kiwoom",), stage_timeout_seconds=1.0)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run(
            {"kiwoom": kiwoom},
            ["000001", "000002"],
            reference={"000001": _ref(1.0), "000002": _ref(1.0)},
            now_fn=_real_clock(30.0),
            config=config,
        )

    assert set(_accepted(bars)["symbol"]) == {"000001", "000002"}
    gate = [r.getMessage() for r in caplog.records if "stage=decision_bars_gate" in r.getMessage()]
    assert len(gate) == 1 and "deadline_hit=False" in gate[0] and gate[0].endswith("rounds=1")


def test_stage_cap_is_not_applied_without_retry_rounds(caplog) -> None:
    kiwoom = _Scripted({"000001": [_HANG]})
    config = db.DecisionBarsConfig(vendor_chain=("kiwoom",), max_retry_rounds=0, stage_timeout_seconds=1.0)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run(
            {"kiwoom": kiwoom},
            ["000001"],
            reference={"000001": _ref(1.0)},
            now_fn=_real_clock(2.0),
            config=config,
        )

    assert not bars["accepted"].any()
    assert any("deadline_hit=True" in r.getMessage() for r in caplog.records)


def test_retry_rows_carry_their_own_attempt_time() -> None:
    start = datetime(2026, 9, 9, 15, 21, 0, tzinfo=SEOUL)
    clock = _StepClock(start)
    kiwoom = _Scripted({"000001": [_short(), _full()]})

    bars = _run(
        {"kiwoom": kiwoom},
        ["000001"],
        reference={"000001": _ref(1.0)},
        now_fn=clock,
        sleep_fn=clock.advancing(10.0),
    )

    accepted = _accepted(bars)
    assert len(accepted) == len(ALL_MINUTE_STARTS)
    assert set(accepted["fetched_at"]) == {start + timedelta(seconds=10)}


def test_round_without_launches_is_not_counted(caplog) -> None:
    start = datetime(2026, 9, 9, 15, 25, 50, tzinfo=SEOUL)
    clock = _StepClock(start)
    kiwoom = _Scripted({"000001": [_short()]})
    config = db.DecisionBarsConfig(vendor_chain=("kiwoom",), retry_pause_seconds=5.0)

    with caplog.at_level(logging.INFO, logger=db.logger.name):
        bars = _run(
            {"kiwoom": kiwoom},
            ["000001"],
            reference={"000001": _ref(1.0)},
            now_fn=clock,
            sleep_fn=clock.advancing(20.0),
            config=config,
        )

    messages = [r.getMessage() for r in caplog.records]
    assert not any("stage=decision_bars_round" in m for m in messages)
    assert any("deadline_hit=True" in m and m.endswith("rounds=0") for m in messages)
    assert not bars["accepted"].any()
    assert len(kiwoom.calls) == 1
