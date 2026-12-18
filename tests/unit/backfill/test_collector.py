from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pandas as pd

from src.backfill.intraday.collector import collect_intraday_bars
from src.data.capture_contracts import SEOUL as _KST


def _kis_bar(hour: str, prpr: str, vol: str, cum: str) -> dict:
    return {
        "stck_cntg_hour": hour,
        "stck_oprc": prpr,
        "stck_hgpr": prpr,
        "stck_lwpr": prpr,
        "stck_prpr": prpr,
        "cntg_vol": vol,
        "acml_tr_pbmn": cum,
    }


def test_backfill_krx_aftermarket_bars_uses_historical_tr_after_launch() -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_krx_aftermarket_bars

    calls: list[tuple] = []

    class _Client:
        async def get_historical_minute_chart(self, session, code, target_date, **kwargs):
            calls.append((code, target_date, kwargs.get("floor_hour"), kwargs.get("end_hour")))
            return {"rt_cd": "0", "output2": []}

    client = _Client()

    empty = asyncio.run(backfill_krx_aftermarket_bars(client, object(), ["005930"], "2026-09-01"))
    assert empty.empty
    assert calls == []

    asyncio.run(backfill_krx_aftermarket_bars(client, object(), ["005930"], "2026-09-15"))
    assert calls == [("005930", "20260915", "160000", "200000")]


def _ls_bar_row(t, close=70000, vol=100, day="20260904"):
    return {"date": day, "time": t, "open": close, "high": close, "low": close, "close": close, "jdiff_vol": vol, "value": 10}


def _kis_bar_row(h, close="70000", vol="100", cum="70000000"):
    return {
        "stck_cntg_hour": h, "stck_oprc": close, "stck_hgpr": close, "stck_lwpr": close,
        "stck_prpr": close, "cntg_vol": vol, "acml_tr_pbmn": cum,
    }


def _ls_tick_row(t, close=70000, vol=10, day="20260904"):
    return {"date": day, "time": t, "close": close, "jdiff_vol": vol}


def _kw_tick_row(dt="20260904153000", prc="+70000", qty="10"):
    return {"cntr_tm": dt, "cur_prc": prc, "trde_qty": qty}


def _kis_tick_row(h="093000", vol="1000", prpr="70000"):
    return {"stck_cntg_hour": h, "cnqn": vol, "stck_prpr": prpr}


def _aware_page_clocks():
    import datetime as _dt

    from src.data.capture_contracts import SEOUL as _SEOUL

    start = _dt.datetime(2026, 9, 4, 15, 30, tzinfo=_SEOUL)
    return start, start + _dt.timedelta(seconds=1)


def _capture_profile(tmp_path, routes=None):
    from src.config.collection import CollectionSettings

    return CollectionSettings(COLLECTION_ROOT=tmp_path / "capture", COLLECTION_VERIFIED_CHART_ROUTES=dict(routes or {}))


def _capture_store(tmp_path):
    from src.data.capture_store import CaptureStore

    return CaptureStore(tmp_path / "capture")


class _LsBars:
    def __init__(self, rows, terminal="exhausted", rt="0", pages=2):
        self._rows = rows
        self._terminal = terminal
        self._rt = rt
        self._pages = pages
        self.calls = []

    async def get_minute_chart(self, session, code, target_date, budget=None, on_page=None):
        self.calls.append({"code": code, "budget": budget})
        if on_page is not None:
            start, received = _aware_page_clocks()
            for idx in range(self._pages):
                on_page({"t8412OutBlock1": self._rows}, {"tr_cont": "N"}, start, received, idx, 0)
        done = self._terminal in ("exhausted", "crossed_target_date")
        return {
            "rt_cd": self._rt, "output2": self._rows if self._rt == "0" else [], "vendor": "ls",
            "truncated": not done, "termination_reason": self._terminal,
            "pages_fetched": self._pages, "continuation": {},
        }


class _KisBars:
    def __init__(self, rows, rt="0", fail=False, floor_reached=True):
        self._rows = rows
        self._rt = rt
        self._fail = fail
        self._floor_reached = floor_reached
        self.historical_calls = []
        self.intraday_calls = []

    async def get_historical_minute_chart(self, session, code, target_date, **kwargs):
        self.historical_calls.append((code, target_date))
        if self._fail:
            raise RuntimeError("KIS unreachable")
        return {"rt_cd": self._rt, "output2": self._rows if self._rt == "0" else []}

    async def get_intraday_minute_chart(self, session, code, **kwargs):
        self.intraday_calls.append(code)
        if self._fail:
            raise RuntimeError("KIS unreachable")
        return {"rt_cd": self._rt, "output2": self._rows if self._rt == "0" else []}

    async def get_intraday_trade_ticks(self, session, code, **kwargs):
        self.intraday_calls.append(code)
        if self._fail:
            raise RuntimeError("KIS unreachable")
        if self._rt != "0":
            return {"rt_cd": self._rt, "output2": []}
        return {"rt_cd": self._rt, "output2": self._rows, "floor_reached": self._floor_reached}


class _LsTicks:
    def __init__(self, rows, terminal="exhausted", truncated=False, fail=False):
        self._rows = rows
        self._terminal = terminal
        self._truncated = truncated
        self._fail = fail
        self.calls = []

    async def get_tick_chart(self, session, code, target_date, max_pages=None, budget=None, on_page=None):
        self.calls.append({"code": code, "max_pages": max_pages, "budget": budget})
        if self._fail:
            raise RuntimeError("LS unreachable")
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"t8411OutBlock1": self._rows}, {"tr_cont": "N"}, start, received, 0, 0)
        return {
            "rt_cd": "0", "output2": self._rows, "vendor": "ls", "truncated": self._truncated,
            "termination_reason": self._terminal, "pages_fetched": 1, "continuation": {},
        }


class _KiwoomTicks:
    def __init__(self, batches, fail=False):
        self._batches = list(batches)
        self._fail = fail
        self.calls = []

    async def get_tick_chart(self, session, code, target_date, max_pages=None, budget=None, on_page=None):
        self.calls.append({"max_pages": max_pages, "budget": budget})
        if self._fail:
            raise RuntimeError("kiwoom unreachable")
        payload = self._batches.pop(0) if self._batches else {"rows": [], "truncated": False, "terminal": "exhausted"}
        if isinstance(payload, BaseException):
            raise payload
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": payload["rows"]}, {"cont-yn": "N"}, start, received, 0, 0)
        return {
            "rt_cd": "0", "output2": payload["rows"], "vendor": "kiwoom",
            "truncated": payload["truncated"], "termination_reason": payload["terminal"],
            "pages_fetched": 1, "continuation": {},
        }


def test_collect_bars_restores_morning_and_excludes_extended(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    ls_client = _LsBars([_ls_bar_row("090100"), _ls_bar_row("160000")])
    delivered = {}

    result = asyncio.run(
        collect_intraday_bars(
            _KisBars([]), None, ["005930"], "2026-09-04", 1, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-morning",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert result.empty
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert frame["ts_hms"].tolist() == [90100]
    assert (store.root / "raw").exists()
    assert list((store.root / "normalized").rglob("*.parquet"))
    manifests = store.read_manifests("2026-09-04")
    assert any(item.status.value == "PENDING" for item in manifests)


def test_collect_bars_unknown_venue_preserves_raw(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    ls_client = _LsBars([_ls_bar_row("090100")])
    delivered = {}

    asyncio.run(
        collect_intraday_bars(
            _KisBars([], rt="1"), None, ["005930"], "2026-09-04", 1, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-unknown",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value in ("UNKNOWN", "PARTIAL")
    assert frame.empty
    assert list((store.root / "raw").rglob("*.json.zst"))


def test_collect_ticks_truncated_triggers_bounded_repair(tmp_path) -> None:
    import asyncio
    import datetime as _dt

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.data.capture_contracts import SEOUL as _SEOUL

    today = _dt.datetime.now(_SEOUL).date().isoformat()
    ymd = today.replace("-", "")
    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8411": "KRX"})
    kiwoom = _KiwoomTicks([
        {"rows": [_kw_tick_row(f"{ymd}093000")], "truncated": True, "terminal": "page_budget"},
        {"rows": [_kw_tick_row(f"{ymd}093000")], "truncated": True, "terminal": "page_budget"},
    ])
    ls_client = _LsTicks([_ls_tick_row("093000", close=71000, day=ymd)])
    delivered = {}

    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930"], today, ls_client=ls_client, kiwoom_client=kiwoom,
            profile=profile, capture_store=store, run_id="run-repair",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert frame["price"].tolist() == [71000]
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["budget"] is not None
    assert kiwoom.calls[1]["budget"].max_pages == profile.COLLECTION_TICK_REPAIR_MAX_PAGES


def test_collect_ticks_whole_source_fallback_avoids_union(tmp_path) -> None:
    import asyncio
    import datetime as _dt

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.data.capture_contracts import SEOUL as _SEOUL

    today = _dt.datetime.now(_SEOUL).date().isoformat()
    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    ls_client = _LsTicks([_ls_tick_row("093000", close=70000)], terminal="page_budget", truncated=True)
    kis = _KisBars([_kis_tick_row("093000", vol="5", prpr="71000")])
    delivered = {}

    asyncio.run(
        collect_intraday_trade_ticks(
            kis, None, ["005930"], today, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-union",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert entry.venue == "KRX"
    assert frame["price"].tolist() == [71000]
    assert frame["vendor"].tolist() == ["kis"]


def test_collect_ticks_kis_without_floor_proof_is_partial(tmp_path) -> None:
    import asyncio
    import datetime as _dt

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.data.capture_contracts import SEOUL as _SEOUL

    today = _dt.datetime.now(_SEOUL).date().isoformat()
    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    ls_client = _LsTicks([_ls_tick_row("093000", close=70000)], terminal="page_budget", truncated=True)
    kis = _KisBars([_kis_tick_row("130000", vol="5", prpr="71000")], floor_reached=False)
    delivered = {}

    asyncio.run(
        collect_intraday_trade_ticks(
            kis, None, ["005930"], today, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-kis-noproof",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value == "PARTIAL"
    assert entry.reason == "kis_floor_not_reached"
    assert frame.empty


def test_collect_bars_sparse_trading_not_synthetic_loss(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    ls_client = _LsBars([_ls_bar_row("090000"), _ls_bar_row("150000")])
    delivered = {}

    asyncio.run(
        collect_intraday_bars(
            _KisBars([]), None, ["005930"], "2026-09-04", 1, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-sparse",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert len(frame) == 2


def test_collect_ticks_observer_mode_stays_bounded(tmp_path) -> None:
    import asyncio

    import pandas as pd

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8411": "KRX"})
    ls_client = _LsTicks([_ls_tick_row("093000")])
    delivered = {}
    real_to_dict = pd.DataFrame.to_dict

    def _forbidden(self, *args, **kwargs):
        raise AssertionError("observer mode must not accumulate global records")

    pd.DataFrame.to_dict = _forbidden
    try:
        result = asyncio.run(
            collect_intraday_trade_ticks(
                _KisBars([]), None, ["005930", "000660", "035420"], "2020-01-02",
                ls_client=ls_client, profile=profile, capture_store=store,
                run_id="run-bounded",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
    finally:
        pd.DataFrame.to_dict = real_to_dict

    assert set(delivered) == {"005930", "000660", "035420"}
    assert "symbol" in result.columns
    assert result.empty


def test_collect_bars_historical_repair_uses_historical_date(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    ls_client = _LsBars([_ls_bar_row("090100", day="20200102")], terminal="page_budget")
    kis = _KisBars([_kis_bar_row("090100")])
    delivered = {}

    asyncio.run(
        collect_intraday_bars(
            kis, None, ["005930"], "2020-01-02", 1, ls_client=ls_client,
            profile=profile, capture_store=store, run_id="run-hist",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert kis.historical_calls == [("005930", "20200102")]
    assert kis.intraday_calls == []


def test_collect_ticks_failed_and_empty_symbols_stay_visible(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8411": "KRX"})

    class _MixedLs:
        async def get_tick_chart(self, session, code, target_date, max_pages=None, budget=None, on_page=None):
            if code == "005930":
                start, received = _aware_page_clocks()
                if on_page is not None:
                    on_page({"t8411OutBlock1": [_ls_tick_row("093000", day="20200102")]}, {"tr_cont": "N"}, start, received, 0, 0)
                return {"rt_cd": "0", "output2": [_ls_tick_row("093000", day="20200102")], "vendor": "ls",
                        "truncated": False, "termination_reason": "exhausted", "pages_fetched": 1, "continuation": {}}
            if code == "000660":
                raise RuntimeError("LS transport boom")
            start, received = _aware_page_clocks()
            if on_page is not None:
                on_page({"t8411OutBlock1": []}, {"tr_cont": "N"}, start, received, 0, 0)
            return {"rt_cd": "0", "output2": [], "vendor": "ls",
                    "truncated": False, "termination_reason": "exhausted", "pages_fetched": 1, "continuation": {}}

    delivered = {}
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930", "000660", "035420"], "2020-01-02",
            ls_client=_MixedLs(), profile=profile, capture_store=store, run_id="run-visible",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert delivered["005930"][1].status.value == "COMPLETE"
    assert delivered["000660"][1].status.value == "FAILED"
    assert delivered["035420"][1].status.value == "UNKNOWN"


def test_collect_bars_nxt_kiwoom_complete_and_empty_not_applicable(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_nxt_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"kiwoom:ka10080": "NXT"})

    class _KwNxt:
        async def get_nxt_minute_chart(self, session, code, target_date):
            if code == "005930":
                return {"rt_cd": "0", "vendor": "kiwoom", "output2": [
                    {"cntr_tm": "20260904160000", "cur_prc": "+70000", "open_pric": "+70000",
                     "high_pric": "+70100", "low_pric": "+69900", "trde_qty": "10"},
                ]}
            return {"rt_cd": "0", "vendor": "kiwoom", "output2": []}

    delivered = {}
    asyncio.run(
        collect_nxt_aftermarket_bars(
            _KisBars([]), None, ["005930", "000660"], "2026-09-04", 1, kiwoom_client=_KwNxt(),
            profile=profile, capture_store=store, run_id="run-nxt",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert delivered["005930"][1].status.value == "COMPLETE"
    assert len(delivered["005930"][0]) == 1
    # 키움·KIS NX 모두 빈 응답 = NXT 미상장 증거(원시 응답 보존) -> NOT_APPLICABLE
    assert delivered["000660"][1].status.value == "NOT_APPLICABLE"
    assert delivered["000660"][1].reason == "nxt_empty"
    assert delivered["000660"][1].raw_refs


def test_collect_krx_aftermarket_capture_before_launch_and_kis_complete(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    delivered = {}
    result = asyncio.run(
        collect_krx_aftermarket_bars(
            _KisBars([]), None, ["005930"], "2026-09-01", 1,
            profile=profile, capture_store=store, run_id="run-krx-na",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert result.empty
    assert delivered["005930"][1].status.value == "UNKNOWN"

    kis = _KisBars([_kis_bar_row("160100")])
    delivered.clear()
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005930"], "2026-09-14", 1,
            profile=profile, capture_store=store, run_id="run-krx",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert delivered["005930"][1].status.value == "COMPLETE"
    assert delivered["005930"][1].venue == "KRX"


def test_collect_capture_boundaries_and_helpers(tmp_path) -> None:
    import asyncio

    import pytest

    from src.backfill.intraday import collector as collector_mod
    from src.backfill.intraday.collector import collect_intraday_bars, collect_intraday_trade_ticks

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    assert collector_mod._redacted_error(RuntimeError("x")) == "RuntimeError"
    assert collector_mod._venue_for(vendor="kis", endpoint="x", market_div_code="J", profile=profile) == "KRX"
    assert collector_mod._venue_for(vendor="zzz", endpoint="x", market_div_code="Q", profile=profile) == "UNKNOWN"
    assert collector_mod._event_key({"cntr_tm": "xx"}, "kiwoom") == ("", "")
    assert collector_mod._is_past_date("2020-01-02") is True
    with pytest.raises(ValueError, match="snapshot_date"):
        asyncio.run(collect_intraday_bars(_KisBars([]), None, ["005930"], "not-a-date", 1, profile=profile, capture_store=store))
    with pytest.raises(ValueError, match="bar_interval"):
        asyncio.run(collect_intraday_bars(_KisBars([]), None, ["005930"], "2026-09-04", 0, profile=profile, capture_store=store))
    with pytest.raises(ValueError, match="ls_max_pages"):
        asyncio.run(collect_intraday_trade_ticks(_KisBars([]), None, ["005930"], "2026-09-04", ls_max_pages=0, profile=profile, capture_store=store))
    with pytest.raises(ValueError, match="run_id"):
        asyncio.run(collect_intraday_bars(_KisBars([]), None, ["005930"], "2026-09-04", 1, profile=profile, capture_store=store, run_id="  "))
    combined = asyncio.run(
        collect_intraday_bars(
            _KisBars([_kis_bar_row("090100")]), None, ["005930"], "2026-09-04", 1,
            profile=profile, capture_store=store, run_id="run-combined",
        )
    )
    assert len(combined) == 1
    assert set(combined["symbol"]) == {"005930"}
    empty = asyncio.run(
        collect_intraday_bars(
            _KisBars([]), None, [], "2026-09-04", 1,
            profile=profile, capture_store=store, run_id="run-emptycodes",
        )
    )
    assert empty.empty
    failed_ls = _LsBars([{"time": "090100"}], terminal="exhausted")
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            _KisBars([], rt="1"), None, ["005930"], "2026-09-04", 1, ls_client=failed_ls,
            profile=profile, capture_store=store, run_id="run-failednorm",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value in ("PARTIAL", "FAILED", "UNKNOWN")


def test_collect_capture_store_resolution_and_run_identity(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday import collector as collector_mod
    from src.backfill.intraday.collector import collect_intraday_bars
    from src.config.collection import CollectionSettings

    profile = CollectionSettings(COLLECTION_ROOT=tmp_path / "cap")
    kis = _KisBars([_kis_bar_row("090100")])
    result = asyncio.run(
        collect_intraday_bars(kis, None, ["005930"], "2020-01-02", 1, profile=profile, run_id=None)
    )
    assert len(result) == 1
    from src.data.capture_store import CaptureStore

    manifests = CaptureStore(tmp_path / "cap").read_manifests("2020-01-02")
    assert any(item.context.run_id.startswith("intraday-2020-01-02-minute_bars-") for item in manifests)
    assert collector_mod._capture_root(CollectionSettings(COLLECTION_ROOT=tmp_path / "cap2")) == tmp_path / "cap2"


def test_collect_capture_default_root_and_split_helpers(tmp_path, monkeypatch) -> None:
    import asyncio

    from src import settings as _settings
    from src.backfill.intraday import collector as collector_mod
    from src.backfill.intraday.collector import collect_intraday_bars
    from src.config.collection import CollectionSettings

    monkeypatch.setattr(_settings, "HISTORY_DIR", tmp_path, raising=False)
    profile = CollectionSettings(COLLECTION_ROOT=None)
    assert collector_mod._capture_root(profile) == tmp_path / "capture"
    regular, other = collector_mod._split_session_window(
        [{"date": "20200102", "time": "090100"}, None, {"date": "20200102", "time": "160000"}],
        "20200102", "090000", "153000", "ls",
    )
    assert regular == [{"date": "20200102", "time": "090100"}]
    assert other == [{"date": "20200102", "time": "160000"}]
    kis = _KisBars([_kis_bar_row("090100")])
    result = asyncio.run(collect_intraday_bars(kis, None, ["005930"], "2020-01-02", 1, profile=profile))
    assert len(result) == 1


def test_collect_bars_kis_transport_and_classification_branches(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    delivered = {}

    async def _run(rows=None, rt="0", fail=False, snap="2026-09-04", codes=("005930",), run="r"):
        delivered.clear()
        kis = _KisBars(rows or [], rt=rt, fail=fail)
        await collect_intraday_bars(
            kis, None, list(codes), snap, 1, profile=profile, capture_store=store, run_id=run,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
        return delivered

    today = __import__("datetime").datetime.now(__import__("src.data.capture_contracts", fromlist=["SEOUL"]).SEOUL).date().isoformat()
    awaitable = asyncio.run(_run(fail=True, snap=today, run="r-fail"))
    assert awaitable["005930"][1].status.value == "FAILED"
    extended = asyncio.run(_run(rows=[_kis_bar_row("090100"), _kis_bar_row("160000")], snap=today, run="r-ext"))
    assert extended["005930"][1].status.value == "COMPLETE"
    assert extended["005930"][0]["ts_hms"].tolist() == [90100]
    norm_fail = asyncio.run(_run(rows=[{"stck_cntg_hour": "090100"}], snap=today, run="r-norm"))
    assert norm_fail["005930"][1].status.value == "FAILED"
    empty = asyncio.run(_run(rows=[], snap=today, run="r-empty"))
    assert empty["005930"][1].status.value == "UNKNOWN"


def test_collect_bars_ls_failure_branches(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    delivered = {}

    class _BoomLs:
        async def get_minute_chart(self, *args, **kwargs):
            raise RuntimeError("LS down")

    asyncio.run(
        collect_intraday_bars(
            _KisBars([], fail=True), None, ["005930"], "2026-09-04", 1, ls_client=_BoomLs(),
            profile=profile, capture_store=store, run_id="r-lsboom",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "PARTIAL"

    delivered.clear()
    asyncio.run(
        collect_intraday_bars(
            _KisBars([_kis_bar_row("090100")]), None, ["005930"], "2026-09-04", 1,
            ls_client=_LsBars([], rt="1"), profile=profile, capture_store=store, run_id="r-lsvfail",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "COMPLETE"
    assert len(delivered["005930"][1].raw_refs) >= 1

    delivered.clear()
    asyncio.run(
        collect_intraday_bars(
            _KisBars([], rt="1"), None, ["005930"], "2026-09-04", 1,
            ls_client=_LsBars([{"time": "090100"}]), profile=profile, capture_store=store, run_id="r-lsnorm",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value in ("PARTIAL", "FAILED", "UNKNOWN")

    delivered.clear()
    asyncio.run(
        collect_intraday_bars(
            _KisBars([], rt="1"), None, ["005930"], "2026-09-04", 1,
            ls_client=_LsBars([{"time": "160000"}]), profile=profile, capture_store=store, run_id="r-lsext",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value in ("PARTIAL", "UNKNOWN")


def test_collect_ticks_uncertified_and_repair_branches(tmp_path) -> None:
    import asyncio
    import datetime as _dt

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.data.capture_contracts import SEOUL as _SEOUL

    today = _dt.datetime.now(_SEOUL).date().isoformat()
    ymd = today.replace("-", "")
    delivered = {}

    async def _run(kiwoom, ls, kis, snap, run, **kwargs):
        delivered.clear()
        store = _capture_store(tmp_path)
        profile = kwargs.pop("profile", _capture_profile(tmp_path, {}))
        await collect_intraday_trade_ticks(
            kis, None, ["005930"], snap, ls_client=ls, kiwoom_client=kiwoom,
            profile=profile, capture_store=store, run_id=run,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
        return delivered["005930"], store

    frame_entry, _ = asyncio.run(_run(None, _LsTicks([_ls_tick_row("093000", day=ymd)]), _KisBars([]), today, "r-tick-unk"))
    assert frame_entry[1].status.value == "UNKNOWN"
    assert frame_entry[0].empty

    # Kiwoom transport failure falls through to LS COMPLETE
    class _BoomKw:
        async def get_tick_chart(self, *args, **kwargs):
            raise RuntimeError("kw down")

    frame_entry, _ = asyncio.run(_run(_BoomKw(), _LsTicks([_ls_tick_row("093000", day=ymd)]), _KisBars([]), today, "r-tick-kwboom",
                                      profile=_capture_profile(tmp_path, {"ls:t8411": "KRX"})))
    assert frame_entry[1].status.value == "COMPLETE"

    # Kiwoom truncated, repair transport failure -> FAILED
    class _KwRepairBoom:
        def __init__(self):
            self.calls = 0

        async def get_tick_chart(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"rt_cd": "0", "output2": [_kw_tick_row(f"{ymd}093000")], "vendor": "kiwoom",
                        "truncated": True, "termination_reason": "page_budget", "pages_fetched": 1, "continuation": {}}
            raise RuntimeError("repair down")

    frame_entry, _ = asyncio.run(_run(_KwRepairBoom(), None, _KisBars([], fail=True), today, "r-tick-repboom"))
    assert frame_entry[1].status.value == "FAILED"

    # Kiwoom truncated then repair COMPLETE (certified venue)
    kw = _KiwoomTicks([
        {"rows": [_kw_tick_row(f"{ymd}093000")], "truncated": True, "terminal": "page_budget"},
        {"rows": [_kw_tick_row(f"{ymd}093100")], "truncated": False, "terminal": "exhausted"},
    ])
    frame_entry, _ = asyncio.run(_run(kw, None, _KisBars([]), today, "r-tick-repok",
                                      profile=_capture_profile(tmp_path, {"kiwoom:ka10079": "NXT"})))
    assert frame_entry[1].status.value == "COMPLETE"
    assert frame_entry[0]["ts_hms"].tolist() == [93100]

    # KIS transport / vendor failure / empty on today date
    frame_entry, _ = asyncio.run(_run(None, _LsTicks([_ls_tick_row("093000", day=ymd)], terminal="page_budget", truncated=True), _KisBars([], fail=True), today, "r-tick-kisfail"))
    assert frame_entry[1].status.value == "FAILED"
    frame_entry, _ = asyncio.run(_run(None, _LsTicks([_ls_tick_row("093000", day=ymd)], terminal="page_budget", truncated=True), _KisBars([], rt="9"), today, "r-tick-kisrt"))
    assert frame_entry[1].status.value == "FAILED"
    frame_entry, _ = asyncio.run(_run(None, _LsTicks([_ls_tick_row("093000", day=ymd)], terminal="page_budget", truncated=True), _KisBars([]), today, "r-tick-kisempty"))
    assert frame_entry[1].status.value == "UNKNOWN"

    # Past date, truncated everywhere -> PARTIAL; no clients at all -> UNKNOWN
    frame_entry, _ = asyncio.run(_run(None, _LsTicks([_ls_tick_row("093000", day="20200102")], terminal="page_budget", truncated=True), _KisBars([]), "2020-01-02", "r-tick-partial"))
    assert frame_entry[1].status.value == "PARTIAL"
    frame_entry, _ = asyncio.run(_run(None, None, _KisBars([]), "2020-01-02", "r-tick-nosrc"))
    assert frame_entry[1].status.value == "UNKNOWN"

    # Truncated LS rows that fail normalization still stage safely -> PARTIAL on past date
    frame_entry, _ = asyncio.run(_run(None, _LsTicks([{"close": 1}], terminal="page_budget", truncated=True), _KisBars([]), "2020-01-02", "r-tick-badnorm"))
    assert frame_entry[1].status.value == "PARTIAL"


def test_collect_extended_branches_and_premarket(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_nxt_aftermarket_bars, collect_nxt_premarket_bars

    delivered = {}

    class _BoomKw:
        async def get_nxt_minute_chart(self, *args, **kwargs):
            raise RuntimeError("kw down")

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    kis = _KisBars([_kis_bar_row("160000")])
    asyncio.run(
        collect_nxt_aftermarket_bars(
            kis, None, ["005930"], "2026-09-04", 1, kiwoom_client=_BoomKw(),
            profile=profile, capture_store=store, run_id="r-nxt-boom",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    # 키움 장애 시 KIS NX 폴백은 시장구분코드로 NXT venue가 인증된다
    assert delivered["005930"][1].status.value == "COMPLETE"
    assert delivered["005930"][1].venue == "NXT"

    class _BadKw:
        async def get_nxt_minute_chart(self, *args, **kwargs):
            return {"rt_cd": "0", "vendor": "kiwoom", "output2": [{"cntr_tm": "20260904160000"}]}

    delivered.clear()
    asyncio.run(
        collect_nxt_aftermarket_bars(
            _KisBars([]), None, ["005930"], "2026-09-04", 1, kiwoom_client=_BadKw(),
            profile=_capture_profile(tmp_path, {"kiwoom:ka10080": "NXT"}), capture_store=store, run_id="r-nxt-bad",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "FAILED"

    class _UncertKw:
        async def get_nxt_minute_chart(self, *args, **kwargs):
            return {"rt_cd": "0", "vendor": "kiwoom", "output2": [
                {"cntr_tm": "20260904160000", "cur_prc": "+70000", "open_pric": "+70000",
                 "high_pric": "+70100", "low_pric": "+69900", "trde_qty": "10"},
            ]}

    delivered.clear()
    asyncio.run(
        collect_nxt_aftermarket_bars(
            _KisBars([]), None, ["005930"], "2026-09-04", 1, kiwoom_client=_UncertKw(),
            profile=profile, capture_store=store, run_id="r-nxt-uncert",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "UNKNOWN"

    class _PreKw:
        async def get_nxt_premarket_chart(self, *args, **kwargs):
            return {"rt_cd": "0", "vendor": "kiwoom", "output2": [
                {"cntr_tm": "20260904083000", "cur_prc": "+70000", "open_pric": "+70000",
                 "high_pric": "+70100", "low_pric": "+69900", "trde_qty": "10"},
            ]}

    delivered.clear()
    asyncio.run(
        collect_nxt_premarket_bars(
            _KisBars([]), None, ["005930"], "2026-09-04", 1, kiwoom_client=_PreKw(),
            profile=_capture_profile(tmp_path, {"kiwoom:ka10080": "NXT"}), capture_store=store, run_id="r-pre",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "COMPLETE"
    assert delivered["005930"][0]["ts_hms"].tolist() == [83000]


def test_collect_ticks_primary_and_vendor_failure_branches(tmp_path) -> None:
    import asyncio
    import datetime as _dt

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.data.capture_contracts import SEOUL as _SEOUL

    today = _dt.datetime.now(_SEOUL).date().isoformat()
    ymd = today.replace("-", "")
    delivered = {}
    store = _capture_store(tmp_path)

    async def _run(kiwoom, ls, kis, snap, run, routes=None):
        delivered.clear()
        await collect_intraday_trade_ticks(
            kis, None, ["005930"], snap, ls_client=ls, kiwoom_client=kiwoom,
            profile=_capture_profile(tmp_path, routes or {}), capture_store=store, run_id=run,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
        return delivered["005930"]

    # Primary Kiwoom COMPLETE short-circuits repair and fallback sources.
    kw = _KiwoomTicks([{"rows": [_kw_tick_row(f"{ymd}093000")], "truncated": False, "terminal": "exhausted"}])
    ls_client = _LsTicks([_ls_tick_row("093000", day=ymd)])
    kis = _KisBars([_kis_tick_row("093000")])
    frame_entry = asyncio.run(_run(kw, ls_client, kis, today, "r-tick-kwfull", {"kiwoom:ka10079": "NXT"}))
    assert frame_entry[1].status.value == "COMPLETE"
    assert frame_entry[1].venue == "NXT"
    assert len(ls_client.calls) == 0
    assert kis.intraday_calls == []

    # Dict vendor failure without transport exception classifies FAILED directly.
    class _RtFailLs:
        async def get_tick_chart(self, *args, **kwargs):
            return {"rt_cd": "9", "msg1": "denied", "output2": []}

    frame_entry = asyncio.run(_run(None, _RtFailLs(), _KisBars([]), "2020-01-02", "r-tick-rtfail"))
    assert frame_entry[1].status.value == "FAILED"


def test_collect_bars_kis_filtered_empty_unknown(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    delivered = {}
    rows = [dict(_kis_bar_row("090100"), stck_bsop_date="20200101")]
    asyncio.run(
        collect_intraday_bars(
            _KisBars(rows), None, ["005930"], "2026-09-04", 1,
            profile=profile, capture_store=store, run_id="r-kis-filtered",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "UNKNOWN"
    assert delivered["005930"][0].empty


def test_publish_pending_manifest_retry_does_not_raise(tmp_path, caplog) -> None:
    """동일 run_id로 재실행 시 completed_at 차이로 인한 immutable identity 충돌을 흡수한다.

    실측: 2026-09-18 archive-intraday 재시도가 이 충돌(ValueError)로 전체 아카이브를
    실패시킴 -- PENDING 매니페스트는 진행 중 체크포인트일 뿐이라 발행 실패해도
    실제 수집은 계속돼야 한다.
    """
    import logging

    from datetime import date

    from src.backfill.intraday.collector import publish_pending_manifest
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    kwargs = {
        "store": store,
        "trading_day": date(2026, 9, 18),
        "run_id": "archive-2026-09-18-regular-bars",
        "dataset": CaptureDataset.MINUTE_BARS,
        "vendor": "owner-local",
        "endpoint": "pending",
        "session": "regular",
        "symbols": ["005930"],
        "stage": "extended_backfill",
    }
    assert publish_pending_manifest(**kwargs) is True
    # 재실행: completed_at이 달라져 동일 경로에 다른 바이트를 쓰려는 충돌이 발생하지만
    # 예외가 밖으로 전파되지 않아야 한다.
    with caplog.at_level(logging.WARNING):
        assert publish_pending_manifest(**kwargs) is False
    assert "stage=extended_backfill" in caplog.text
    assert "stage=intraday_archive" not in caplog.text


def test_backfill_extended_session_bars_skip_pending_writes_no_pending_manifest(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    store = _capture_store(tmp_path)
    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            _KisBars([_kis_bar_row("160000", close="1000", vol="10", cum="10000")]), None, ["005930"],
            "2026-09-15", session_tag="nxt_aftermarket",
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-skip",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            publish_pending=False,
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert entry.raw_refs
    assert all(m.status.value != "PENDING" for m in store.read_manifests("2026-09-15"))


def test_backfill_extended_session_bars_default_still_publishes_one_pending(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    store = _capture_store(tmp_path)
    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            _KisBars([_kis_bar_row("160000", close="1000", vol="10", cum="10000")]), None, ["005930"],
            "2026-09-15", session_tag="nxt_aftermarket",
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-default",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    pending = [m for m in store.read_manifests("2026-09-15") if m.status.value == "PENDING"]
    assert len(pending) == 1
    assert [e.symbol for e in pending[0].entries] == ["005930"]


def test_collect_with_observer_default_stage_is_intraday_archive(tmp_path, caplog) -> None:
    import asyncio
    import logging

    import pandas as pd

    from datetime import date

    from src.backfill.intraday.collector import _collect_with_observer, publish_pending_manifest
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    assert publish_pending_manifest(
        store, trading_day=date(2026, 9, 15), run_id="r-live", dataset=CaptureDataset.MINUTE_BARS,
        vendor="owner-local", endpoint="pending", session="regular", symbols=["000001"],
        stage="intraday_archive",
    ) is True

    async def _acquire(code: str):
        return pd.DataFrame([{"symbol": code}]), None

    delivered = {}
    with caplog.at_level(logging.WARNING):
        asyncio.run(
            _collect_with_observer(
                codes=["000002"], snapshot_date="2026-09-15", dataset=CaptureDataset.MINUTE_BARS,
                session_tag="regular", store=store, run_id="r-live",
                acquire=_acquire, on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
            )
        )
    assert "000002" in delivered
    assert "stage=intraday_archive" in caplog.text


def test_collect_with_observer_default_runs_sequentially(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    codes = ["005930", "000660", "035420"]
    entered: list[str] = []

    async def _acquire(code: str):
        entered.append(code)
        return __import__("pandas").DataFrame(), None

    asyncio.run(
        _collect_with_observer(
            codes=codes, snapshot_date="2026-09-04", dataset=CaptureDataset.MINUTE_BARS,
            session_tag="regular", store=store, run_id="run-seq-default",
            acquire=_acquire, on_symbol=None,
        )
    )

    assert entered == codes


def test_collect_with_observer_default_preserves_observer_and_concat_contracts(tmp_path) -> None:
    import asyncio

    import pandas as pd

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)

    async def _acquire(code: str):
        return pd.DataFrame([{"symbol": code}]), None

    fired: list[str] = []

    def _on_symbol(symbol, frame, entry) -> None:
        fired.append(symbol)

    observed = asyncio.run(
        _collect_with_observer(
            codes=["005930", "000660", "035420"], snapshot_date="2026-09-04",
            dataset=CaptureDataset.MINUTE_BARS, session_tag="regular", store=store,
            run_id="run-seq-observed", acquire=_acquire, on_symbol=_on_symbol,
        )
    )

    assert fired == ["005930", "000660", "035420"]
    assert observed.empty

    combined = asyncio.run(
        _collect_with_observer(
            codes=["005930", "000660", "035420"], snapshot_date="2026-09-04",
            dataset=CaptureDataset.MINUTE_BARS, session_tag="regular", store=store,
            run_id="run-seq-combined", acquire=_acquire, on_symbol=None,
        )
    )

    assert combined["symbol"].tolist() == ["005930", "000660", "035420"]


def test_collect_with_observer_bounds_concurrent_acquire(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    inflight = 0
    peak = 0

    async def _acquire(code: str):
        nonlocal inflight, peak
        inflight += 1
        peak = max(peak, inflight)
        try:
            await asyncio.sleep(0)
            return __import__("pandas").DataFrame(), None
        finally:
            inflight -= 1

    delivered: dict[str, int] = {}

    def _on_symbol(symbol, frame, entry) -> None:
        delivered[symbol] = delivered.get(symbol, 0) + 1

    asyncio.run(
        _collect_with_observer(
            codes=["005930", "000660", "035420", "035720", "051910"], snapshot_date="2026-09-04",
            dataset=CaptureDataset.MINUTE_BARS, session_tag="regular", store=store,
            run_id="run-bound", acquire=_acquire, on_symbol=_on_symbol,
            max_concurrency=2,
        )
    )

    assert peak <= 2
    assert peak == 2
    assert len(delivered) == 5


def test_collect_with_observer_delivers_each_code_once(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    codes = ["005930", "000660", "035420", "035720", "051910"]
    delivered: dict[str, int] = {}

    async def _acquire(code: str):
        await asyncio.sleep(0)
        return __import__("pandas").DataFrame(), None

    def _on_symbol(symbol, frame, entry) -> None:
        delivered[symbol] = delivered.get(symbol, 0) + 1

    asyncio.run(
        _collect_with_observer(
            codes=codes, snapshot_date="2026-09-04", dataset=CaptureDataset.MINUTE_BARS,
            session_tag="regular", store=store, run_id="run-once",
            acquire=_acquire, on_symbol=_on_symbol, max_concurrency=3,
        )
    )

    assert set(delivered) == set(codes)
    assert all(count == 1 for count in delivered.values())


def test_collect_with_observer_rejects_nonpositive_concurrency(tmp_path) -> None:
    import asyncio

    import pytest

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)

    async def _acquire(code: str):
        raise AssertionError("must fail before acquiring")

    with pytest.raises(ValueError, match="0"):
        asyncio.run(
            _collect_with_observer(
                codes=["005930"], snapshot_date="2026-09-04",
                dataset=CaptureDataset.MINUTE_BARS, session_tag="regular",
                store=store, run_id="run-invalid", acquire=_acquire,
                on_symbol=None, max_concurrency=0,
            )
        )


def test_collect_with_observer_concat_covers_all_rows_regardless_of_order(tmp_path) -> None:
    import asyncio

    import pandas as pd

    from src.backfill.intraday.collector import _collect_with_observer
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    codes = ["005930", "000660", "035420"]

    async def _acquire(code: str):
        await asyncio.sleep((len(codes) - 1 - codes.index(code)) * 0.02)
        return pd.DataFrame([{"symbol": code}]), None

    result = asyncio.run(
        _collect_with_observer(
            codes=codes, snapshot_date="2026-09-04", dataset=CaptureDataset.MINUTE_BARS,
            session_tag="regular", store=store, run_id="run-concat",
            acquire=_acquire, on_symbol=None, max_concurrency=3,
        )
    )

    assert set(result["symbol"]) == set(codes)
    assert len(result) == len(codes)


def test_collect_intraday_trade_ticks_bounds_inflight_by_profile(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.config.collection import CollectionSettings

    inflight = 0
    peak = 0

    class _TrackingLs:
        async def get_tick_chart(self, session, code, target_date, max_pages=None, on_page=None):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            try:
                await asyncio.sleep(0.01)
                return {
                    "rt_cd": "0", "output2": [_ls_tick_row("093000", day="20200102")],
                    "vendor": "ls", "truncated": False, "termination_reason": "exhausted",
                    "pages_fetched": 1, "continuation": {},
                }
            finally:
                inflight -= 1

    store = _capture_store(tmp_path)
    profile = CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"ls:t8411": "KRX"},
        COLLECTION_CONCURRENCY_PER_KEY=4,
    )
    delivered = {}
    codes = ["005930", "000660", "035420", "035720", "051910", "068270"]

    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, codes, "2020-01-02", ls_client=_TrackingLs(),
            profile=profile, capture_store=store, run_id="run-tick-conc",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert peak <= 4
    assert set(delivered) == set(codes)


def test_collect_intraday_bars_bounds_inflight_by_profile(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars
    from src.config.collection import CollectionSettings

    inflight = 0
    peak = 0

    class _TrackingLsBars:
        async def get_minute_chart(self, session, code, target_date, budget=None, on_page=None):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            try:
                await asyncio.sleep(0.01)
                return {
                    "rt_cd": "0", "output2": [_ls_bar_row("090100")], "vendor": "ls",
                    "truncated": False, "termination_reason": "exhausted",
                    "pages_fetched": 1, "continuation": {},
                }
            finally:
                inflight -= 1

    store = _capture_store(tmp_path)
    profile = CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"ls:t8412": "KRX"},
        COLLECTION_CONCURRENCY_PER_KEY=2,
    )
    delivered = {}
    codes = ["005930", "000660", "035420", "035720", "051910"]

    asyncio.run(
        collect_intraday_bars(
            _KisBars([]), None, codes, "2026-09-04", 1, ls_client=_TrackingLsBars(),
            profile=profile, capture_store=store, run_id="run-bar-conc",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert peak <= 2
    assert set(delivered) == set(codes)


def test_collect_krx_aftermarket_bars_bounds_inflight_on_both_branches(tmp_path, monkeypatch) -> None:
    import asyncio

    from src.backfill.intraday import collector as collector_mod
    from src.backfill.intraday.collector import collect_krx_aftermarket_bars
    from src.config.collection import CollectionSettings

    real_sleep = asyncio.sleep
    state = {"inflight": 0, "peak": 0}

    async def _tracking_sleep(delay, *args, **kwargs):
        state["inflight"] += 1
        state["peak"] = max(state["peak"], state["inflight"])
        try:
            return await real_sleep(delay, *args, **kwargs)
        finally:
            state["inflight"] -= 1

    monkeypatch.setattr(asyncio, "sleep", _tracking_sleep)
    store = _capture_store(tmp_path)
    profile = CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={},
        COLLECTION_CONCURRENCY_PER_KEY=2,
    )
    delivered = {}
    codes = ["005930", "000660", "035420", "035720", "051910", "068270"]

    asyncio.run(
        collect_krx_aftermarket_bars(
            _KisBars([]), None, codes, "2026-09-01", 1,
            profile=profile, capture_store=store, run_id="run-krx-na-conc",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert state["peak"] <= 2
    assert set(delivered) == set(codes)
    assert collector_mod.KRX_AFTERMARKET_START_DATE == "2026-09-14"

    inflight = 0
    peak = 0

    class _TrackingKis:
        async def get_intraday_minute_chart(self, session, code, **kwargs):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            try:
                await real_sleep(0.01)
                return {"rt_cd": "0", "output2": [_kis_bar_row("160100")]}
            finally:
                inflight -= 1

    delivered.clear()
    asyncio.run(
        collect_krx_aftermarket_bars(
            _TrackingKis(), None, codes[:5], "2026-09-14", 1,
            profile=profile, capture_store=store, run_id="run-krx-conc",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )

    assert peak <= 2
    assert set(delivered) == set(codes[:5])


def test_collect_intraday_bars_without_capture_kwargs_publishes_certified_evidence(tmp_path, monkeypatch) -> None:
    import asyncio

    from src import settings as _settings
    from src.backfill.intraday.collector import collect_intraday_bars
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore
    from src.data.intraday_schema import CANONICAL_BAR_COLUMNS

    monkeypatch.setattr(_settings, "HISTORY_DIR", tmp_path, raising=False)
    frame = asyncio.run(collect_intraday_bars(_KisBars([_kis_bar_row("090100")]), None, ["005930"], "2020-01-02", 1))
    assert list(frame.columns) == list(CANONICAL_BAR_COLUMNS)
    assert frame["symbol"].tolist() == ["005930"]
    store = CaptureStore(tmp_path / "capture")
    manifests = store.read_manifests("2020-01-02")
    pending = [item for item in manifests if item.status.value == "PENDING"]
    assert len(pending) == 1
    assert pending[0].context.dataset == CaptureDataset.MINUTE_BARS
    assert list((tmp_path / "capture" / "raw").rglob("*.json.zst")) != []


def test_empty_universe_returns_canonical_empty_frame_without_vendor_calls(tmp_path, monkeypatch) -> None:
    import asyncio

    from src import settings as _settings
    from src.backfill.intraday.collector import (
        collect_intraday_bars,
        collect_intraday_trade_ticks,
        collect_krx_aftermarket_bars,
        collect_nxt_aftermarket_bars,
        collect_nxt_premarket_bars,
    )
    from src.data.intraday_schema import CANONICAL_BAR_COLUMNS, CANONICAL_TICK_COLUMNS

    monkeypatch.setattr(_settings, "HISTORY_DIR", tmp_path, raising=False)

    class _ExplodingClient:
        def __getattr__(self, name: str) -> object:
            raise AssertionError(f"vendor call made: {name}")

    client = _ExplodingClient()
    bars = asyncio.run(collect_intraday_bars(client, None, [], "2020-01-02", 1))
    assert bars.empty and list(bars.columns) == list(CANONICAL_BAR_COLUMNS)
    nxt_after = asyncio.run(collect_nxt_aftermarket_bars(client, None, [], "2020-01-02", 1))
    assert nxt_after.empty and list(nxt_after.columns) == list(CANONICAL_BAR_COLUMNS)
    nxt_pre = asyncio.run(collect_nxt_premarket_bars(client, None, [], "2020-01-02", 1))
    assert nxt_pre.empty and list(nxt_pre.columns) == list(CANONICAL_BAR_COLUMNS)
    ticks = asyncio.run(collect_intraday_trade_ticks(client, None, [], "2020-01-02"))
    assert ticks.empty and list(ticks.columns) == list(CANONICAL_TICK_COLUMNS)
    krx_after = asyncio.run(collect_krx_aftermarket_bars(client, None, [], "2026-09-15", 1))
    assert krx_after.empty and list(krx_after.columns) == list(CANONICAL_BAR_COLUMNS)


def test_collect_ticks_default_page_limit_follows_profile_chart_budget(tmp_path) -> None:
    import asyncio
    import datetime

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.config.collection import CollectionSettings
    from src.data.capture_store import CaptureStore

    class _RecordingKiwoom:
        def __init__(self) -> None:
            self.seen: list = []

        async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, on_page=None, **kwargs):
            self.seen.append(max_pages)
            return {"rt_cd": "0", "output2": [], "vendor": "kiwoom", "truncated": False}

    today = datetime.datetime.now(_KST).date().isoformat()
    store = CaptureStore(tmp_path / "capture")
    profile = CollectionSettings(COLLECTION_ROOT=tmp_path / "capture", COLLECTION_CHART_MAX_PAGES=7)
    kiwoom = _RecordingKiwoom()
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930"], today, kiwoom_client=kiwoom,
            profile=profile, capture_store=store, run_id="run-tick-default",
        )
    )
    assert kiwoom.seen == [7]


def test_collect_ticks_explicit_page_limit_still_overrides(tmp_path) -> None:
    import asyncio
    import datetime

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.config.collection import CollectionSettings
    from src.data.capture_store import CaptureStore

    class _RecordingKiwoom:
        def __init__(self) -> None:
            self.seen: list = []

        async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, on_page=None, **kwargs):
            self.seen.append(max_pages)
            return {"rt_cd": "0", "output2": [], "vendor": "kiwoom", "truncated": False}

    today = datetime.datetime.now(_KST).date().isoformat()
    store = CaptureStore(tmp_path / "capture")
    profile = CollectionSettings(COLLECTION_ROOT=tmp_path / "capture", COLLECTION_CHART_MAX_PAGES=7)
    kiwoom = _RecordingKiwoom()
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930"], today, kiwoom_client=kiwoom, ls_max_pages=3,
            profile=profile, capture_store=store, run_id="run-tick-explicit",
        )
    )
    assert kiwoom.seen == [3]


def _aftermarket_profile(tmp_path):
    from src.config.collection import CollectionSettings

    return CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10079": "KRX", "kiwoom:ka10079-nx": "NXT"},
    )


def _today() -> tuple[str, str]:
    import datetime

    today = datetime.datetime.now(_KST).date().isoformat()
    return today, today.replace("-", "")


class _AftermarketKiwoom:
    def __init__(self, batches):
        self._batches = list(batches)
        self.calls: list[dict] = []

    async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, budget=None, on_page=None, **kwargs):
        self.calls.append({"code": code, "venue": kwargs.get("venue"), "floor_hms": kwargs.get("floor_hms"), "budget": budget})
        payload = self._batches.pop(0) if self._batches else {"rows": [], "truncated": False, "terminal": "exhausted"}
        if isinstance(payload, BaseException):
            raise payload
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": payload["rows"]}, {"cont-yn": "N"}, start, received, 0, 0)
        return {
            "rt_cd": "0", "output2": payload["rows"], "vendor": "kiwoom",
            "truncated": payload["truncated"], "termination_reason": payload["terminal"],
            "pages_fetched": 1, "continuation": {},
        }


def test_aftermarket_ticks_keep_only_window_and_stage_out_of_window() -> None:
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, ymd = _today()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        kiwoom = _AftermarketKiwoom([{"rows": [
            _kw_tick_row(f"{ymd}153023"), _kw_tick_row(f"{ymd}160001"), _kw_tick_row(f"{ymd}195958"),
        ], "truncated": False, "terminal": "crossed_time_floor"}])
        delivered = {}
        asyncio.run(
            collect_aftermarket_trade_ticks(
                kiwoom, None, ["005930"], today, venue="KRX",
                profile=profile, capture_store=store, run_id="run-am-krx",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        frame, entry = delivered["005930"]
        assert entry.status.value == "COMPLETE"
        assert entry.venue == "KRX"
        assert entry.session == "krx_aftermarket"
        assert len(frame) == 2
        assert (frame["ts_hms"] >= 160000).all()
        assert kiwoom.calls[0]["floor_hms"] == "160000"


def test_aftermarket_ticks_quiet_symbol_certified_no_trades() -> None:
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, _ = _today()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        kiwoom = _AftermarketKiwoom([{"rows": [], "truncated": False, "terminal": "crossed_time_floor"}])
        delivered = {}
        asyncio.run(
            collect_aftermarket_trade_ticks(
                kiwoom, None, ["005930"], today, venue="KRX",
                profile=profile, capture_store=store, run_id="run-am-quiet",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        frame, entry = delivered["005930"]
        assert entry.status.value == "NO_TRADES"
        assert entry.reason == "no_trades_in_window"
        assert len(entry.raw_refs) > 0
        assert frame.empty


def test_aftermarket_ticks_truncated_after_repair_stays_partial() -> None:
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, ymd = _today()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        rows = [_kw_tick_row(f"{ymd}170000")]
        kiwoom = _AftermarketKiwoom([
            {"rows": rows, "truncated": True, "terminal": "page_budget"},
            {"rows": rows, "truncated": True, "terminal": "page_budget"},
        ])
        delivered = {}
        asyncio.run(
            collect_aftermarket_trade_ticks(
                kiwoom, None, ["005930"], today, venue="KRX",
                profile=profile, capture_store=store, run_id="run-am-partial",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        _, entry = delivered["005930"]
        assert entry.status.value == "PARTIAL"
        assert len(entry.raw_refs) > 0
        assert len(kiwoom.calls) == 2


def test_aftermarket_ticks_missing_client_is_explicit() -> None:
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, _ = _today()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        delivered = {}
        asyncio.run(
            collect_aftermarket_trade_ticks(
                None, None, ["005930", "000660"], today, venue="NXT",
                profile=profile, capture_store=store, run_id="run-am-noclient",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        assert set(delivered) == {"005930", "000660"}
        for _, entry in delivered.values():
            assert entry.status.value == "UNKNOWN"
            assert entry.reason == "kiwoom_unavailable"


def test_aftermarket_ticks_past_date_refused() -> None:
    import asyncio
    import datetime
    import tempfile
    from pathlib import Path

    import pytest

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        yesterday = (datetime.datetime.now(_KST).date() - datetime.timedelta(days=1)).isoformat()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        with pytest.raises(ValueError, match="current-day only"):
            asyncio.run(
                collect_aftermarket_trade_ticks(
                    _AftermarketKiwoom([]), None, ["005930"], yesterday, venue="KRX",
                    profile=profile, capture_store=store, run_id="run-am-past",
                )
            )


def test_regular_ticks_behaviour_unchanged() -> None:
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, ymd = _today()
        store = _capture_store(tmp_path)
        profile = _aftermarket_profile(tmp_path)
        kiwoom = _KiwoomTicks([{"rows": [_kw_tick_row(f"{ymd}093000")], "truncated": False, "terminal": "crossed_target_date"}])
        delivered = {}
        asyncio.run(
            collect_intraday_trade_ticks(
                _KisBars([]), None, ["005930"], today, kiwoom_client=kiwoom,
                profile=profile, capture_store=store, run_id="run-regular-unchanged",
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        frame, entry = delivered["005930"]
        assert entry.session == "regular"
        assert entry.status.value == "COMPLETE"
        assert len(frame) == 1


def _run_regular_ticks(kiwoom, run_id):
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, ymd = _today()
        delivered = {}
        asyncio.run(
            collect_intraday_trade_ticks(
                _KisBars([]), None, ["044380"], today, kiwoom_client=kiwoom,
                profile=_aftermarket_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id=run_id,
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        return delivered["044380"], ymd


def test_regular_ticks_halted_symbol_proven_no_trades_by_crossed_date() -> None:
    """Vendor paged past today into an earlier date; the client drops prior-date rows, so rows is empty."""
    kiwoom = _KiwoomTicks([{"rows": [], "truncated": False, "terminal": "crossed_target_date"}])

    (frame, entry), _ = _run_regular_ticks(kiwoom, "run-regular-halted")

    assert entry.status.value == "NO_TRADES"
    assert entry.reason == "no_trades_in_window"
    assert len(entry.raw_refs) > 0
    assert frame.empty


def test_regular_ticks_empty_response_without_paging_proof_stays_unknown() -> None:
    """An empty vendor answer alone is not evidence of a halt."""
    kiwoom = _KiwoomTicks([{"rows": [], "truncated": False, "terminal": "exhausted"}])

    (frame, entry), _ = _run_regular_ticks(kiwoom, "run-regular-empty")

    assert entry.status.value == "UNKNOWN"
    assert entry.reason == "empty_without_proof"
    assert frame.empty


def _run_aftermarket_ticks(kiwoom, run_id, venue="KRX"):
    import asyncio
    import tempfile
    from pathlib import Path

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        today, _ = _today()
        delivered = {}
        asyncio.run(
            collect_aftermarket_trade_ticks(
                kiwoom, None, ["005930"], today, venue=venue,
                profile=_aftermarket_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id=run_id,
                on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
            )
        )
        return delivered["005930"]


def test_aftermarket_ticks_repair_completes_truncated_first_attempt() -> None:
    _, ymd = _today()
    rows = [_kw_tick_row(f"{ymd}170000")]
    kiwoom = _AftermarketKiwoom([
        {"rows": rows, "truncated": True, "terminal": "page_budget"},
        {"rows": rows, "truncated": False, "terminal": "crossed_time_floor"},
    ])
    frame, entry = _run_aftermarket_ticks(kiwoom, "run-am-repair-ok", venue="NXT")
    assert entry.status.value == "COMPLETE"
    assert entry.venue == "NXT"
    assert entry.session == "nxt_aftermarket"
    assert len(frame) == 1
    assert kiwoom.calls[1]["budget"] is not None
    assert kiwoom.calls[1]["venue"] == "NXT"


def test_aftermarket_ticks_transport_failure_is_failed() -> None:
    kiwoom = _AftermarketKiwoom([RuntimeError("kw down")])
    frame, entry = _run_aftermarket_ticks(kiwoom, "run-am-transport")
    assert entry.status.value == "FAILED"
    assert entry.reason.startswith("transport:")
    assert frame.empty


def test_aftermarket_ticks_repair_transport_failure_is_failed() -> None:
    _, ymd = _today()
    kiwoom = _AftermarketKiwoom([
        {"rows": [_kw_tick_row(f"{ymd}170000")], "truncated": True, "terminal": "page_budget"},
        RuntimeError("kw down on repair"),
    ])
    frame, entry = _run_aftermarket_ticks(kiwoom, "run-am-repair-fail")
    assert entry.status.value == "FAILED"
    assert len(entry.raw_refs) > 0
    assert frame.empty


def test_aftermarket_ticks_unknown_venue_refused() -> None:
    import pytest

    with pytest.raises(ValueError, match="venue"):
        _run_aftermarket_ticks(_AftermarketKiwoom([]), "run-am-badvenue", venue="AL")


def test_zero_price_nx_rows_classify_as_not_listed(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_nxt_aftermarket_bars

    store = _capture_store(tmp_path)
    kis = _KisBars([_kis_bar_row("160000", close="0", vol="0", cum="0"), _kis_bar_row("160100", close="0", vol="0", cum="0")])
    delivered = {}
    asyncio.run(
        collect_nxt_aftermarket_bars(
            kis, None, ["255220"], "2026-09-04", 1, kiwoom_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-nx-zero",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["255220"]
    assert entry.status.value == "NOT_APPLICABLE"
    assert entry.reason == "nxt_not_listed"
    assert entry.venue == "NXT"
    assert entry.raw_refs
    assert frame.empty


def test_extended_backfill_rejects_today_unknown_session_and_pre_start_krx(tmp_path) -> None:
    import asyncio
    import datetime

    import pytest

    from src.backfill.intraday.collector import backfill_extended_session_bars

    today = datetime.datetime.now(_KST).date().isoformat()
    kw = {"profile": _capture_profile(tmp_path), "capture_store": _capture_store(tmp_path)}
    with pytest.raises(ValueError, match="past date"):
        asyncio.run(backfill_extended_session_bars(_KisBars([]), None, ["005930"], today, session_tag="nxt_aftermarket", **kw))
    with pytest.raises(ValueError, match="Unknown session_tag"):
        asyncio.run(backfill_extended_session_bars(_KisBars([]), None, ["005930"], "2026-09-15", session_tag="bogus", **kw))
    with pytest.raises(ValueError, match="krx_aftermarket starts"):
        asyncio.run(backfill_extended_session_bars(_KisBars([]), None, ["005930"], "2026-09-01", session_tag="krx_aftermarket", **kw))
    with pytest.raises(ValueError, match="bar_interval_minutes"):
        asyncio.run(backfill_extended_session_bars(_KisBars([]), None, ["005930"], "2026-09-15", session_tag="nxt_premarket", bar_interval_minutes=0, **kw))


def test_extended_backfill_krx_zero_rows_are_no_trades(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    delivered = {}
    kis = _KisBars([])
    asyncio.run(
        backfill_extended_session_bars(
            kis, None, ["005930"], "2026-09-15", session_tag="krx_aftermarket",
            profile=_capture_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="r-krx-quiet",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    _, entry = delivered["005930"]
    assert entry.status.value == "NO_TRADES"
    assert entry.reason == "krx_after_no_trades"
    assert entry.raw_refs
    assert kis.historical_calls == [("005930", "20260915")]


def test_extended_backfill_nx_traded_window_completes(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            _KisBars([_kis_bar_row("080100", close="1000", vol="10", cum="10000")]), None, ["005930"], "2026-03-17",
            session_tag="nxt_premarket",
            profile=_capture_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="r-nx-pre",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert entry.venue == "NXT"
    assert entry.session == "nxt_premarket"
    assert frame["value_krw"].tolist() == [10000]


def test_nx_rows_from_other_business_date_are_not_applicable(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_nxt_aftermarket_bars

    # KIS는 요청일에 NXT 체결이 없으면 직전 거래일 행을 돌려준다 -> 영업일 게이트 후 비어도 종료 상태여야 한다
    stale = {**_kis_bar_row("175700"), "stck_bsop_date": "20260903"}
    delivered = {}
    asyncio.run(
        collect_nxt_aftermarket_bars(
            _KisBars([stale]), None, ["064400"], "2026-09-04", 1, kiwoom_client=None,
            profile=_capture_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="r-nx-stale-date",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["064400"]
    assert entry.status.value == "NOT_APPLICABLE"
    assert entry.reason == "nxt_empty"
    assert entry.raw_refs
    assert frame.empty


def _retry_profile(tmp_path, *, retries=2):
    from src.config.collection import CollectionSettings

    return CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10079": "KRX", "kiwoom:ka10079-nx": "NXT"},
        COLLECTION_TRANSPORT_RETRIES=retries,
        COLLECTION_TRANSPORT_BACKOFF_SECONDS=0.0,
    )


def _ref_attempt_slots(entry):
    import re

    slots = set()
    for ref in entry.raw_refs:
        match = re.search(r"-a(\d+)\.", str(ref.path))
        if match:
            slots.add(int(match.group(1)))
    return slots


class _RetryKiwoom:
    """Scripted Kiwoom stub: each item is ("ok", batch), ("raise", exc) or ("page_then_raise", (batch, exc))."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, budget=None, on_page=None, **kwargs):
        self.calls.append({"code": code, "budget": budget})
        kind, payload = self._script.pop(0)
        if kind == "raise":
            raise payload
        if kind == "page_then_raise":
            batch, exc = payload
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": batch["rows"]}, {"cont-yn": "Y"}, start, received, 0, 0)
            raise exc
        assert kind == "ok"
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": payload["rows"]}, {"cont-yn": "N"}, start, received, 0, 0)
        return {
            "rt_cd": "0", "output2": payload["rows"], "vendor": "kiwoom",
            "truncated": payload["truncated"], "termination_reason": payload["terminal"],
            "pages_fetched": 1, "continuation": {},
        }


def _ok_batch(rows, *, truncated=False, terminal="crossed_time_floor"):
    return {"rows": rows, "truncated": truncated, "terminal": terminal}


def _run_retry_aftermarket_ticks(tmp_path, kiwoom, run_id, *, retries=2, venue="KRX"):
    import asyncio

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    today, _ = _today()
    delivered = {}
    asyncio.run(
        collect_aftermarket_trade_ticks(
            kiwoom, None, ["005930"], today, venue=venue,
            profile=_retry_profile(tmp_path, retries=retries), capture_store=_capture_store(tmp_path), run_id=run_id,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_tick_transport_transient_error_recovered(tmp_path) -> None:
    import aiohttp

    _, ymd = _today()
    first_rows = [_kw_tick_row(f"{ymd}160000")]
    second_rows = [_kw_tick_row(f"{ymd}170000")]
    kiwoom = _RetryKiwoom([
        ("page_then_raise", (_ok_batch(first_rows), aiohttp.ClientConnectionError("drop"))),
        ("ok", _ok_batch(second_rows)),
    ])
    frame, entry = _run_retry_aftermarket_ticks(tmp_path, kiwoom, "run-retry-recovered")

    assert entry.status.value == "COMPLETE"
    assert not frame.empty
    assert len(kiwoom.calls) == 2
    assert _ref_attempt_slots(entry) == {0, 1}
    assert frame["ts_hms"].tolist() == [170000]


def test_tick_transport_retries_exhausted(tmp_path) -> None:
    import aiohttp

    kiwoom = _RetryKiwoom([("raise", aiohttp.ClientConnectionError("drop"))] * 3)
    frame, entry = _run_retry_aftermarket_ticks(tmp_path, kiwoom, "run-retry-exhausted")

    assert len(kiwoom.calls) == 3
    assert entry.status.value == "FAILED"
    assert entry.reason == "transport:ClientConnectionError"
    assert frame.empty


def test_tick_transport_non_transient_not_retried(tmp_path) -> None:
    kiwoom = _RetryKiwoom([("raise", RuntimeError("kw down"))])
    frame, entry = _run_retry_aftermarket_ticks(tmp_path, kiwoom, "run-retry-nontransient")

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"
    assert entry.reason == "transport:RuntimeError"
    assert frame.empty


def test_tick_transport_retry_disabled(tmp_path) -> None:
    import aiohttp

    kiwoom = _RetryKiwoom([("raise", aiohttp.ClientConnectionError("drop"))])
    frame, entry = _run_retry_aftermarket_ticks(tmp_path, kiwoom, "run-retry-disabled", retries=0)

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"
    assert frame.empty


def test_tick_transport_backoff_schedule(monkeypatch) -> None:
    import asyncio

    import aiohttp

    from src.backfill.intraday.collector import _call_with_transport_retry
    from src.config.collection import CollectionSettings

    sleeps: list[float] = []

    async def _recorder(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _recorder)
    slots: list[int] = []

    async def _invoke(slot):
        slots.append(slot)
        if len(slots) < 3:
            raise aiohttp.ClientConnectionError("drop")
        return {"ok": True}

    profile = CollectionSettings(COLLECTION_TRANSPORT_RETRIES=2, COLLECTION_TRANSPORT_BACKOFF_SECONDS=3.0)
    payload, next_slot = asyncio.run(
        _call_with_transport_retry(_invoke, first_attempt=5, profile=profile, code="005930")
    )

    assert payload == {"ok": True}
    assert slots == [5, 6, 7]
    assert next_slot == 8
    assert sleeps == [3.0, 6.0]


def test_tick_transport_repair_retried_with_fresh_slot(tmp_path) -> None:
    import aiohttp

    _, ymd = _today()
    first_rows = [_kw_tick_row(f"{ymd}160000")]
    repair_rows = [_kw_tick_row(f"{ymd}170000")]
    kiwoom = _RetryKiwoom([
        ("ok", _ok_batch(first_rows, truncated=True, terminal="page_budget")),
        ("page_then_raise", (_ok_batch(repair_rows), aiohttp.ClientConnectionError("drop"))),
        ("ok", _ok_batch(repair_rows)),
    ])
    frame, entry = _run_retry_aftermarket_ticks(tmp_path, kiwoom, "run-retry-repair")

    assert entry.status.value == "COMPLETE"
    assert len(kiwoom.calls) == 3
    assert _ref_attempt_slots(entry) == {0, 1, 2}
    assert frame["ts_hms"].tolist() == [170000]


def test_tick_transport_vendor_failure_not_retried(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    class _VendorFailKiwoom:
        def __init__(self):
            self.calls = 0

        async def get_tick_chart(self, session, code, snapshot_date, **kwargs):
            self.calls += 1
            return {"rt_cd": "1", "msg1": "busy", "output2": []}

    today, _ = _today()
    kiwoom = _VendorFailKiwoom()
    delivered = {}
    asyncio.run(
        collect_aftermarket_trade_ticks(
            kiwoom, None, ["005930"], today, venue="KRX",
            profile=_retry_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="run-retry-vendorfail",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    _, entry = delivered["005930"]

    assert kiwoom.calls == 1
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure"


def test_tick_transport_exhaustion_falls_through_to_ls(tmp_path) -> None:
    import asyncio

    import aiohttp

    from src.backfill.intraday.collector import collect_intraday_trade_ticks
    from src.config.collection import CollectionSettings

    today, ymd = _today()
    kiwoom = _KiwoomTicks([aiohttp.ClientConnectionError("drop")] * 3)
    ls = _LsTicks([_ls_tick_row("093000", day=ymd)])
    profile = CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"ls:t8411": "KRX"},
        COLLECTION_TRANSPORT_RETRIES=2,
        COLLECTION_TRANSPORT_BACKOFF_SECONDS=0.0,
    )
    delivered = {}
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930"], today, ls_client=ls, kiwoom_client=kiwoom,
            profile=profile, capture_store=_capture_store(tmp_path), run_id="run-retry-ls-fallback",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]

    assert len(kiwoom.calls) == 3
    assert entry.status.value == "COMPLETE"
    assert entry.venue == "KRX"
    assert not frame.empty


def test_tick_transport_settings_validation() -> None:
    import pytest

    from src.config.collection import CollectionSettings

    with pytest.raises(ValueError, match="TRANSPORT_RETRIES"):
        CollectionSettings(COLLECTION_TRANSPORT_RETRIES=-1)
    with pytest.raises(ValueError, match="TRANSPORT_BACKOFF"):
        CollectionSettings(COLLECTION_TRANSPORT_BACKOFF_SECONDS=-1.0)
    with pytest.raises(ValueError, match="TRANSPORT_BACKOFF"):
        CollectionSettings(COLLECTION_TRANSPORT_BACKOFF_SECONDS=float("inf"))
    with pytest.raises(ValueError, match="TRANSPORT_BACKOFF"):
        CollectionSettings(COLLECTION_TRANSPORT_BACKOFF_SECONDS=float("nan"))


class _TapeCursor:
    def __init__(self, served: int) -> None:
        self.served = served


class _TapeKiwoom:
    """Newest-first tick vendor with a vendor-reported remaining count and resumable cursors."""

    def __init__(self, total: int, *, page_rows: int, start_hms: int, drop_on_resume: int = 0) -> None:
        self.total = total
        self.page_rows = page_rows
        self.start_hms = start_hms
        self.drop_on_resume = drop_on_resume
        self.calls: list[dict] = []
        self.pages_served = 0

    def _row(self, index: int, ymd: str) -> dict:
        seconds = self.start_hms + index
        hms = f"{seconds // 10000:02d}{(seconds // 100) % 100:02d}{seconds % 100:02d}"
        return {"cntr_tm": f"{ymd}{hms}", "cur_prc": "+70000", "trde_qty": "1"}

    async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, budget=None, on_page=None, resume=None, **kwargs):
        self.calls.append({"budget": budget, "resume": resume, "max_pages": max_pages})
        ymd = str(snapshot_date).replace("-", "")
        limit = int(budget.max_pages) if budget is not None else int(max_pages)
        served = resume.served if resume is not None else 0
        first_served = served
        rows: list[dict] = []
        for page_index in range(limit):
            if served >= self.total:
                break
            take = min(self.page_rows, self.total - served)
            page = [self._row(self.total - 1 - served - k, ymd) for k in range(take)]
            served += take
            self.pages_served += 1
            rows.extend(page)
            if on_page is not None:
                start, received = _aware_page_clocks()
                on_page({"stk_tic_chart_qry": page}, {"cont-yn": "Y" if served < self.total else "N"}, start, received, page_index, 0)
        finished = served >= self.total
        if resume is not None and self.drop_on_resume:
            rows = rows[self.drop_on_resume:]
        return {
            "rt_cd": "0", "output2": rows, "vendor": "kiwoom", "truncated": not finished,
            "termination_reason": "exhausted" if finished else "page_budget", "pages_fetched": 1,
            "continuation": {}, "cursor": None if finished else _TapeCursor(served),
            "vendor_total_ticks": self.total, "rows_received": served, "complete_by_total": finished,
        }


def _tape_profile(tmp_path, **updates):
    return _aftermarket_profile(tmp_path).model_copy(
        update={"COLLECTION_CHART_MAX_PAGES": 2, "COLLECTION_TICK_REPAIR_MAX_PAGES": 4,
                "COLLECTION_TICK_ROWS_PER_PAGE": 10, "COLLECTION_TICK_RESUME_MARGIN_PAGES": 1, **updates}
    )


def _run_tape_aftermarket(tmp_path, kiwoom, run_id, profile):
    import asyncio

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    today, _ = _today()
    delivered = {}
    asyncio.run(
        collect_aftermarket_trade_ticks(
            kiwoom, None, ["005930"], today, venue="KRX", profile=profile, capture_store=_capture_store(tmp_path),
            run_id=run_id, on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_tick_resume_is_sized_from_vendor_remaining_and_completes_heavy_symbol(tmp_path) -> None:
    kiwoom = _TapeKiwoom(95, page_rows=10, start_hms=160000)
    profile = _tape_profile(tmp_path, COLLECTION_TICK_REPAIR_MAX_PAGES=20)
    frame, entry = _run_tape_aftermarket(tmp_path, kiwoom, "run-tape-heavy", profile)
    assert entry.status.value == "COMPLETE"
    assert len(frame) == 95
    assert entry.reason.endswith(":vendor_total=95")
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["resume"].served == 20
    assert kiwoom.calls[1]["budget"].max_pages == 9  # ceil(75 / 10) + margin 1
    assert kiwoom.pages_served == 10  # the first pass is not re-downloaded
    assert _ref_attempt_slots(entry) >= {0, 1}


def test_tick_resume_guard_exhaustion_is_partial_never_complete(tmp_path) -> None:
    kiwoom = _TapeKiwoom(95, page_rows=10, start_hms=160000)
    frame, entry = _run_tape_aftermarket(tmp_path, kiwoom, "run-tape-guard", _tape_profile(tmp_path))
    assert entry.status.value == "PARTIAL"
    assert entry.reason == "page_budget:remaining=35"
    assert frame.empty
    assert len(entry.raw_refs) > 0


def test_tick_resume_total_mismatch_is_partial(tmp_path) -> None:
    kiwoom = _TapeKiwoom(95, page_rows=10, start_hms=160000, drop_on_resume=3)
    profile = _tape_profile(tmp_path, COLLECTION_TICK_REPAIR_MAX_PAGES=20)
    frame, entry = _run_tape_aftermarket(tmp_path, kiwoom, "run-tape-mismatch", profile)
    assert entry.status.value == "PARTIAL"
    assert entry.reason.startswith("total_mismatch:vendor_total=95:delivered=92")
    assert frame.empty


def test_tick_restart_without_cursor_replaces_first_pass_rows(tmp_path) -> None:
    _, ymd = _today()
    first = [_kw_tick_row(f"{ymd}170000")]
    kiwoom = _AftermarketKiwoom([
        {"rows": first, "truncated": True, "terminal": "page_budget"},
        {"rows": [*first, _kw_tick_row(f"{ymd}170100")], "truncated": False, "terminal": "exhausted"},
    ])
    frame, entry = _run_aftermarket_ticks(kiwoom, "run-restart")
    assert entry.status.value == "COMPLETE"
    assert frame["ts_hms"].tolist() == [170000, 170100]
    assert kiwoom.calls[1]["budget"] is not None


def test_regular_tick_heavy_symbol_resumes_kiwoom_without_consulting_kis(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    today, _ = _today()

    class _KisMustNotRun:
        def __init__(self) -> None:
            self.calls = 0

        async def get_intraday_trade_ticks(self, *args, **kwargs):
            self.calls += 1
            return {"rt_cd": "0", "output2": []}

    kis = _KisMustNotRun()
    kiwoom = _TapeKiwoom(95, page_rows=10, start_hms=90000)
    profile = _tape_profile(tmp_path, COLLECTION_TICK_REPAIR_MAX_PAGES=20, COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10079": "KRX"})
    delivered = {}
    asyncio.run(
        collect_intraday_trade_ticks(
            kis, None, ["005930"], today, kiwoom_client=kiwoom, profile=profile,
            capture_store=_capture_store(tmp_path), run_id="run-regular-heavy",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert len(frame) == 95
    assert kis.calls == 0
    assert kiwoom.calls[1]["resume"] is not None


def test_regular_tick_guard_exhaustion_falls_to_kis_and_stays_uncertified(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    today, _ = _today()

    class _KisShortOfFloor:
        async def get_intraday_trade_ticks(self, *args, **kwargs):
            return {"rt_cd": "0", "output2": [_kis_tick_row("130010")], "floor_reached": False}

    kiwoom = _TapeKiwoom(95, page_rows=10, start_hms=90000)
    profile = _tape_profile(tmp_path, COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10079": "KRX"})
    delivered = {}
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisShortOfFloor(), None, ["005930"], today, kiwoom_client=kiwoom, profile=profile,
            capture_store=_capture_store(tmp_path), run_id="run-regular-guard",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "PARTIAL"
    assert entry.reason == "kis_floor_not_reached"
    assert frame.empty


def test_resume_budget_uses_runaway_guard_when_remaining_unknown_and_bounds_known_remaining() -> None:
    from src.backfill.intraday.collector import _resume_budget
    from src.config.collection import CollectionSettings

    profile = CollectionSettings(
        _env_file=None, COLLECTION_TICK_REPAIR_MAX_PAGES=50, COLLECTION_TICK_ROWS_PER_PAGE=10, COLLECTION_TICK_RESUME_MARGIN_PAGES=2,
    )
    assert _resume_budget(None, profile).max_pages == 50
    assert _resume_budget(95, profile).max_pages == 12
    assert _resume_budget(0, profile).max_pages == 2
    assert _resume_budget(10_000, profile).max_pages == 50


def test_transport_retry_rejects_negative_retry_budget() -> None:
    import asyncio

    import pytest

    from src.backfill.intraday.collector import _call_with_transport_retry
    from src.config.collection import CollectionSettings

    profile = CollectionSettings(
        COLLECTION_TRANSPORT_RETRIES=0, COLLECTION_TRANSPORT_BACKOFF_SECONDS=0.0
    )
    profile.COLLECTION_TRANSPORT_RETRIES = -1

    async def _invoke(slot: int) -> str:
        raise AssertionError("invoke must never be awaited")

    with pytest.raises(ValueError, match="COLLECTION_TRANSPORT_RETRIES"):
        asyncio.run(_call_with_transport_retry(_invoke, first_attempt=0, profile=profile, code="005930"))


def test_transport_retry_consumes_one_slot_per_try() -> None:
    import asyncio

    from src.backfill.intraday.collector import _call_with_transport_retry
    from src.config.collection import CollectionSettings

    slots: list[int] = []

    async def _invoke(slot: int) -> str:
        slots.append(slot)
        if len(slots) < 3:
            raise ConnectionError("transient")
        return "ok"

    profile = CollectionSettings(COLLECTION_TRANSPORT_RETRIES=2, COLLECTION_TRANSPORT_BACKOFF_SECONDS=0.0)
    payload, next_slot = asyncio.run(
        _call_with_transport_retry(_invoke, first_attempt=7, profile=profile, code="005930")
    )
    assert payload == "ok"
    assert slots == [7, 8, 9]
    assert next_slot == 10


def test_extended_backfill_regular_session_retains_auction_bar(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    delivered = {}
    rows = [
        _kis_bar_row("090000", close="1000", vol="10", cum="10000"),
        _kis_bar_row("151900", close="1010", vol="11", cum="21000"),
        _kis_bar_row("153000", close="1005", vol="5", cum="26000"),
    ]
    asyncio.run(
        backfill_extended_session_bars(
            _KisBars(rows), None, ["005930"], "2026-09-15", session_tag="regular",
            profile=_capture_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="r-reg-auction",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert entry.session == "regular"
    assert entry.venue == "KRX"
    assert sorted(frame["ts_hms"].tolist()) == [90000, 151900, 153000]
    assert entry.raw_refs


def test_extended_backfill_regular_empty_is_failed_not_no_trades(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            _KisBars([]), None, ["005930"], "2026-09-15", session_tag="regular",
            profile=_capture_profile(tmp_path), capture_store=_capture_store(tmp_path), run_id="r-reg-empty",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "FAILED"
    assert entry.reason == "regular_empty_without_proof"
    assert entry.raw_refs
    assert frame.empty


def test_kiwoom_raw_helper_rejects_regular_session(tmp_path) -> None:
    import asyncio

    import pytest

    from src.backfill.intraday.collector import backfill_kiwoom_raw_bars

    with pytest.raises(ValueError, match="No Kiwoom raw source"):
        asyncio.run(backfill_kiwoom_raw_bars(
            _KisBars([]), None, "005930", "2026-09-15",
            session_tag="regular", profile=_capture_profile(tmp_path),
            capture_store=_capture_store(tmp_path), run_id="r-reg-raw",
        ))


def _dbsec_bar_row(hour, close=70000, vol=100, day="20260904"):
    return {"Date": day, "Hour": hour, "Oprc": close, "Hprc": close, "Lprc": close, "Prpr": close, "CntgVol": vol}


class _DbsecBars:
    def __init__(self, rows, terminal="exhausted", rt="0", pages=2):
        self._rows = rows
        self._terminal = terminal
        self._rt = rt
        self._pages = pages
        self.calls = []

    async def get_minute_chart(self, session, code, target_date, budget=None, on_page=None):
        self.calls.append({"code": code, "target_date": target_date})
        if on_page is not None:
            start, received = _aware_page_clocks()
            for idx in range(self._pages):
                on_page({"CHARTMIN": self._rows}, {"cont_yn": "N"}, start, received, idx, 0)
        done = self._terminal in ("exhausted", "crossed_target_date")
        return {
            "rt_cd": self._rt, "output2": self._rows if self._rt == "0" else [], "vendor": "dbsec",
            "truncated": not done, "termination_reason": self._terminal,
            "pages_fetched": self._pages, "continuation": {},
        }


def _dbsec_routes(tmp_path):
    return _capture_profile(tmp_path, {"ls:t8412": "KRX", "dbsec:kr-chart/min": "KRX"})


def _regular_bars(tmp_path, *, db, kis, ls=None, run_id):
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            kis, None, ["005930"], "2026-09-04", 1, ls_client=ls, dbsec_client=db,
            profile=profile, capture_store=store, run_id=run_id,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_regular_bars_db_first(tmp_path) -> None:
    ls = _LsBars([_ls_bar_row("090100")], terminal="page_budget")
    db = _DbsecBars([_dbsec_bar_row("090000"), _dbsec_bar_row("153000")])
    kis = _KisBars([_kis_bar_row("090100")])
    frame, entry = _regular_bars(tmp_path, db=db, kis=kis, ls=ls, run_id="r-db-first")
    assert entry.status.value == "COMPLETE"
    assert frame["vendor"].tolist() == ["dbsec", "dbsec"]
    assert entry.venue == "KRX"
    assert not kis.historical_calls and not kis.intraday_calls
    assert not ls.calls
    assert len(entry.raw_refs) >= 2


def test_regular_bars_fall_to_kis_when_dbsec_incomplete(tmp_path) -> None:
    ls = _LsBars([_ls_bar_row("090100")], terminal="page_budget")
    db = _DbsecBars([_dbsec_bar_row("090000")], terminal="page_budget")
    kis = _KisBars([_kis_bar_row("090100")])
    frame, entry = _regular_bars(tmp_path, db=db, kis=kis, ls=ls, run_id="r-db-fall")
    assert entry.status.value == "COMPLETE"
    assert frame["vendor"].tolist() == ["kis"]
    assert kis.historical_calls or kis.intraday_calls
    assert not ls.calls
    assert len(entry.raw_refs) >= 3


def test_regular_bars_ls_last_resort(tmp_path) -> None:
    ls = _LsBars([_ls_bar_row("090100")])
    db = _DbsecBars([_dbsec_bar_row("090000")], terminal="page_budget")
    kis = _KisBars([], rt="1")
    frame, entry = _regular_bars(tmp_path, db=db, kis=kis, ls=ls, run_id="r-ls-last")
    assert entry.status.value == "COMPLETE"
    assert frame["vendor"].tolist() == ["ls"]
    assert ls.calls
    assert len(entry.raw_refs) >= 3


def test_regular_bars_all_incomplete_stays_partial(tmp_path) -> None:
    ls = _LsBars([_ls_bar_row("090100")], terminal="page_budget")
    db = _DbsecBars([_dbsec_bar_row("090000")], terminal="page_budget")
    kis = _KisBars([], rt="1")
    frame, entry = _regular_bars(tmp_path, db=db, kis=kis, ls=ls, run_id="r-all-partial")
    assert entry.status.value == "PARTIAL"
    assert entry.reason.startswith("unrepaired:")
    assert frame.empty
    assert len(entry.raw_refs) >= 3


def test_regular_bars_dbsec_without_auction_bar_not_certified(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _dbsec_bar_attempt, collect_intraday_bars
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    db = _DbsecBars([_dbsec_bar_row("090000"), _dbsec_bar_row("151900")])
    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=db, session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=__import__("datetime").date(2026, 9, 4), ymd="20260904",
            floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-noauction", profile=profile,
        )
    )
    assert entry.status.value == "PARTIAL"
    assert entry.reason == "incomplete:missing_close_auction_bar"
    assert frame.empty

    ls = _LsBars([_ls_bar_row("090100")], terminal="page_budget")
    kis = _KisBars([], rt="1")
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            kis, None, ["005930"], "2026-09-04", 1, ls_client=ls, dbsec_client=_DbsecBars(
                [_dbsec_bar_row("090000"), _dbsec_bar_row("151900")]),
            profile=profile, capture_store=store, run_id="r-db-noauction-col",
            on_symbol=lambda symbol, f, e: delivered.update({symbol: (f, e)}),
        )
    )
    assert kis.historical_calls or kis.intraday_calls
    assert delivered["005930"][1].status.value == "PARTIAL"


def test_regular_bars_dbsec_out_of_window_rows_staged(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _dbsec_bar_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    rows = [
        _dbsec_bar_row("090000"), _dbsec_bar_row("153000"),
        _dbsec_bar_row("154000"), _dbsec_bar_row("163000"),
    ]
    db = _DbsecBars(rows)
    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=db, session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=__import__("datetime").date(2026, 9, 4), ymd="20260904",
            floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-oow", profile=profile,
        )
    )
    assert entry.status.value == "COMPLETE"
    assert frame["ts_hms"].tolist() == [90000, 153000]
    assert len(entry.raw_refs) >= 3


def test_regular_bars_unchanged_without_dbsec_client(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})
    ls = _LsBars([_ls_bar_row("090100")], terminal="page_budget")
    kis = _KisBars([_kis_bar_row("090100")])
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            kis, None, ["005930"], "2026-09-04", 1, ls_client=ls,
            profile=profile, capture_store=store, run_id="r-no-db",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert frame["vendor"].tolist() == ["kis"]
    assert kis.historical_calls or kis.intraday_calls


def test_krx_aftermarket_uses_dbsec_after_kis_failure(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"dbsec:kr-chart/min": "KRX"})
    kis = _KisBars([], rt="1")
    db = _DbsecBars([_dbsec_bar_row("160000", day="20260915"), _dbsec_bar_row("195900", day="20260915")])
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005930"], "2026-09-15", 1, dbsec_client=db,
            profile=profile, capture_store=store, run_id="r-krx-db",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert frame["vendor"].tolist() == ["dbsec", "dbsec"]
    assert entry.session == "krx_aftermarket"
    assert entry.venue == "KRX"
    assert len(entry.raw_refs) >= 2


def test_krx_aftermarket_pre_start_date_ignores_dbsec(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"dbsec:kr-chart/min": "KRX"})

    class _BoomDb:
        async def get_minute_chart(self, *args, **kwargs):
            raise AssertionError("dbsec must not be called before start date")

    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            _KisBars([]), None, ["005930"], "2026-09-11", 1, dbsec_client=_BoomDb(),
            profile=profile, capture_store=store, run_id="r-krx-pre",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    assert delivered["005930"][1].status.value == "UNKNOWN"


def test_dbsec_bar_attempt_transport_and_vendor_failures(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _dbsec_bar_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    day = __import__("datetime").date(2026, 9, 4)

    class _BoomDb:
        async def get_minute_chart(self, *args, **kwargs):
            raise RuntimeError("DB down")

    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=_BoomDb(), session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=day, ymd="20260904", floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-boom", profile=profile,
        )
    )
    assert entry.status.value == "FAILED"
    assert entry.reason.startswith("transport:")
    assert frame.empty

    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=_DbsecBars([], rt="1"), session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=day, ymd="20260904", floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-vfail", profile=profile,
        )
    )
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure"


def test_dbsec_bar_attempt_normalize_and_empty_frames(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _dbsec_bar_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    day = __import__("datetime").date(2026, 9, 4)

    bad = _DbsecBars([{"Date": "20260904", "Hour": "090000"}])
    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=bad, session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=day, ymd="20260904", floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-norm", profile=profile,
        )
    )
    assert entry.status.value == "FAILED"
    assert entry.reason.startswith("normalize:")

    other_date = _DbsecBars([_dbsec_bar_row("090000", day="20260903")])
    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=other_date, session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=day, ymd="20260904", floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-empty", profile=profile,
        )
    )
    assert entry.status.value == "UNKNOWN"
    assert entry.reason == "empty_without_proof"
    assert frame.empty


def test_krx_aftermarket_keeps_kis_entry_when_dbsec_incomplete(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"dbsec:kr-chart/min": "KRX"})
    kis = _KisBars([], rt="1")
    db = _DbsecBars([_dbsec_bar_row("160000", day="20260915")], terminal="page_budget")
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005930"], "2026-09-15", 1, dbsec_client=db,
            profile=profile, capture_store=store, run_id="r-krx-dbincomp",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure"
    assert len(entry.raw_refs) >= 2


def test_dbsec_unknown_venue_never_certified(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _dbsec_bar_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {})
    db = _DbsecBars([_dbsec_bar_row("090000"), _dbsec_bar_row("153000")])
    frame, entry = asyncio.run(
        _dbsec_bar_attempt(
            dbsec_client=db, session=None, code="005930", snapshot_date="2026-09-04",
            trading_day=__import__("datetime").date(2026, 9, 4), ymd="20260904",
            floor="090000", ceil="153000", session_tag="regular",
            dataset=CaptureDataset.MINUTE_BARS, store=store, run_id="r-db-unknown", profile=profile,
        )
    )
    assert entry.status.value != "COMPLETE"
    assert frame.empty


def test_krx_aftermarket_all_zero_is_not_applicable(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    rows = [_kis_bar_row(str(h), close="0", vol="0", cum="0") for h in (160000, 160100, 200000)]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005110"], "2026-10-15", 1, dbsec_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-krx-zero",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005110"]
    assert entry.status.value == "NOT_APPLICABLE"
    assert entry.reason == "krx_no_price"
    assert entry.venue == "KRX"
    assert entry.rows == 0
    assert len(entry.raw_refs) > 0
    assert frame.empty


def test_nxt_reason_regression(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_nxt_aftermarket_bars, collect_nxt_premarket_bars

    store = _capture_store(tmp_path)
    after_rows = [_kis_bar_row("160000", close="0", vol="0", cum="0"), _kis_bar_row("160100", close="0", vol="0", cum="0")]
    pre_rows = [_kis_bar_row("080000", close="0", vol="0", cum="0"), _kis_bar_row("080100", close="0", vol="0", cum="0")]
    delivered = {}
    asyncio.run(
        collect_nxt_aftermarket_bars(
            _KisBars(after_rows), None, ["255220"], "2026-09-04", 1, kiwoom_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-nx-after-zero",
            on_symbol=lambda s, f, e: delivered.update({f"{s}_after": (f, e)}),
        )
    )
    asyncio.run(
        collect_nxt_premarket_bars(
            _KisBars(pre_rows), None, ["255220"], "2026-09-04", 1, kiwoom_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-nx-pre-zero",
            on_symbol=lambda s, f, e: delivered.update({f"{s}_pre": (f, e)}),
        )
    )
    for tag in ("255220_after", "255220_pre"):
        frame, entry = delivered[tag]
        assert entry.status.value == "NOT_APPLICABLE"
        assert entry.reason == "nxt_not_listed"
        assert entry.venue == "NXT"
        assert entry.raw_refs
        assert frame.empty


def test_krx_aftermarket_halted_forward_fill_stays_complete(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    rows = [_kis_bar_row("160000", close="70000", vol="0", cum="0"), _kis_bar_row("160100", close="70000", vol="0", cum="0")]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005930"], "2026-10-15", 1, dbsec_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-krx-halted",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "COMPLETE"
    assert entry.rows == len(frame) > 0
    assert not frame["has_trade"].any()
    for col in ("open", "high", "low", "close"):
        assert (frame[col] > 0).all()


def test_krx_aftermarket_partial_nonpositive_bar_fails_and_stages(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    rows = [
        _kis_bar_row("160000", close="70000", vol="10", cum="700000"),
        _kis_bar_row("160100", close="0", vol="10", cum="700000"),
    ]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005930"], "2026-10-15", 1, dbsec_client=None,
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-krx-partial",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "FAILED"
    assert entry.reason == "nonpositive_price"
    assert frame.empty
    assert len(entry.raw_refs) == 2


def test_db_fallback_after_priceless_kis_keeps_kis_verdict(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"dbsec:kr-chart/min": "KRX"})
    rows = [_kis_bar_row("160000", close="0", vol="0", cum="0")]
    kis = _KisBars(rows)
    db = _DbsecBars([], rt="1")
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005110"], "2026-10-15", 1, dbsec_client=db,
            profile=profile, capture_store=store, run_id="r-db-fallback-fail",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005110"]
    assert entry.status.value == "NOT_APPLICABLE"
    assert entry.reason == "krx_no_price"
    assert len(entry.raw_refs) >= 2
    assert frame.empty


def test_unknown_venue_precedence_over_all_zero(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_krx_aftermarket_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, routes={"kis:kis-chart": "UNKNOWN"})
    rows = [_kis_bar_row("160000", close="0", vol="0", cum="0")]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        collect_krx_aftermarket_bars(
            kis, None, ["005110"], "2026-10-15", 1, dbsec_client=None,
            profile=profile, capture_store=store, run_id="r-unknown-venue",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005110"]
    assert entry.status.value == "UNKNOWN"
    assert entry.reason == "uncertified_venue"
    assert frame.empty


def test_backfill_krx_aftermarket_priceless_is_terminal(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    store = _capture_store(tmp_path)
    rows = [_kis_bar_row("160000", close="0", vol="0", cum="0")]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            kis, None, ["005110"], "2026-10-15", session_tag="krx_aftermarket",
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-bf-am-zero",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005110"]
    assert entry.status.value == "NOT_APPLICABLE"
    assert entry.reason == "krx_no_price"
    assert frame.empty


def test_backfill_regular_priceless_stays_retryable(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_extended_session_bars

    store = _capture_store(tmp_path)
    rows = [_kis_bar_row("090100", close="0", vol="0", cum="0")]
    kis = _KisBars(rows)
    delivered = {}
    asyncio.run(
        backfill_extended_session_bars(
            kis, None, ["005110"], "2026-10-15", session_tag="regular",
            profile=_capture_profile(tmp_path), capture_store=store, run_id="r-bf-reg-zero",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005110"]
    assert entry.status.value == "FAILED"
    assert entry.reason == "regular_no_price_without_proof"
    assert entry.raw_refs
    assert frame.empty


def test_observer_net_diverts_any_vendor(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX"})

    class _LsMulti:
        async def get_minute_chart(self, session, code, target_date, budget=None, on_page=None):
            if on_page is not None:
                start, received = _aware_page_clocks()
                on_page({"t8412OutBlock1": []}, {"tr_cont": "N"}, start, received, 0, 0)
            if code == "005930":
                rows = [_ls_bar_row("090100", close=70000, vol=10)]
                rows[0]["low"] = 0
            else:
                rows = [_ls_bar_row("090100", close=80000, vol=20)]
            return {
                "rt_cd": "0", "output2": rows, "vendor": "ls",
                "truncated": False, "termination_reason": "exhausted",
                "pages_fetched": 1, "continuation": {},
            }

    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            _KisBars([]), None, ["005930", "000660"], "2026-09-04", 1, ls_client=_LsMulti(),
            profile=profile, capture_store=store, run_id="r-observer-divert",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame_bad, entry_bad = delivered["005930"]
    assert entry_bad.status.value == "FAILED"
    assert entry_bad.reason == "nonpositive_price"
    assert frame_bad.empty
    assert len(entry_bad.raw_refs) >= 2

    frame_good, entry_good = delivered["000660"]
    assert entry_good.status.value == "COMPLETE"
    assert not frame_good.empty
    assert len(frame_good) == 1
    assert entry_good.rows == 1


def test_observer_net_diverts_ticks(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_trade_ticks

    today, ymd = _today()
    store = _capture_store(tmp_path)
    profile = _aftermarket_profile(tmp_path)
    kiwoom = _KiwoomTicks([{"rows": [_kw_tick_row(f"{ymd}093000", prc="0", qty="10")], "truncated": False, "terminal": "crossed_target_date"}])
    delivered = {}
    asyncio.run(
        collect_intraday_trade_ticks(
            _KisBars([]), None, ["005930"], today, kiwoom_client=kiwoom,
            profile=profile, capture_store=store, run_id="run-tick-zero",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "FAILED"
    assert entry.reason == "nonpositive_price"
    assert frame.empty


def test_observer_net_leaves_non_complete_untouched(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import _collect_with_observer, _empty_bar_frame
    from src.data.capture_contracts import ArtifactRef, CaptureDataset, CaptureStatus, CoverageEntry

    store = _capture_store(tmp_path)
    ref = ArtifactRef(path="evidence.json", sha256="abc", bytes=10)
    no_trades_entry = CoverageEntry(
        symbol="005930", dataset=CaptureDataset.MINUTE_BARS, venue="KRX", session="regular",
        scheduled_at=None, status=CaptureStatus.NO_TRADES, rows=0, first_event_time=None,
        last_event_time=None, reason="krx_after_no_trades", raw_refs=(ref,),
    )
    unknown_entry = CoverageEntry(
        symbol="000660", dataset=CaptureDataset.MINUTE_BARS, venue="UNKNOWN", session="regular",
        scheduled_at=None, status=CaptureStatus.UNKNOWN, rows=0, first_event_time=None,
        last_event_time=None, reason="empty_without_proof", raw_refs=(),
    )
    entries = {"005930": no_trades_entry, "000660": unknown_entry}

    async def _acquire(code: str):
        return _empty_bar_frame("2026-09-04"), entries[code]

    delivered = {}
    asyncio.run(
        _collect_with_observer(
            codes=["005930", "000660"], snapshot_date="2026-09-04",
            dataset=CaptureDataset.MINUTE_BARS, session_tag="regular",
            store=store, run_id="r-untouched",
            acquire=_acquire, on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    assert delivered["005930"][1] is no_trades_entry
    assert delivered["000660"][1] is unknown_entry


def test_kiwoom_raw_basis_diverts_zero_price(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import backfill_kiwoom_raw_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"kiwoom:ka10080": "NXT"})

    class _KwRaw:
        async def get_nxt_minute_chart(self, session, code, target_date):
            return {
                "rt_cd": "0", "vendor": "kiwoom", "output2": [
                    {"cntr_tm": "20260915160000", "cur_prc": "0", "open_pric": "0",
                     "high_pric": "0", "low_pric": "0", "trde_qty": "10"},
                ],
            }

    frame, entry = asyncio.run(
        backfill_kiwoom_raw_bars(
            _KwRaw(), None, "005930", "2026-09-15", session_tag="nxt_aftermarket",
            profile=profile, capture_store=store, run_id="r-raw-zero",
        )
    )
    assert entry.status.value == "FAILED"
    assert entry.reason == "nonpositive_price"
    assert frame.empty
    assert len(entry.raw_refs) == 2


def test_live_regular_repair_does_not_certify_priceless_kis(tmp_path) -> None:
    import asyncio

    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"ls:t8412": "KRX", "kis:kis-chart": "KRX"})
    ls = _LsBars([], rt="1")
    kis = _KisBars([_kis_bar_row("090100", close="0", vol="0", cum="0")])
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            kis, None, ["005930"], "2026-09-04", 1, ls_client=ls,
            profile=profile, capture_store=store, run_id="r-repair-priceless",
            on_symbol=lambda s, f, e: delivered.update({s: (f, e)}),
        )
    )
    frame, entry = delivered["005930"]
    assert entry.status.value == "PARTIAL"
    assert entry.reason == "unrepaired:krx_no_price"
    assert frame.empty


def test_price_helpers_edge_cases() -> None:
    import pandas as pd

    from src.backfill.intraday.collector import _has_nonpositive_price, _has_nonpositive_tick_price

    assert not _has_nonpositive_price(pd.DataFrame())
    assert _has_nonpositive_price(pd.DataFrame([{"open": 100}]))
    assert not _has_nonpositive_tick_price(pd.DataFrame())
    assert _has_nonpositive_tick_price(pd.DataFrame([{"volume": 10}]))




def _vendor_profile(tmp_path, **overrides):
    from src.config.collection import CollectionSettings

    values = {
        "COLLECTION_ROOT": tmp_path / "capture",
        "COLLECTION_VERIFIED_CHART_ROUTES": {"kiwoom:ka10079": "KRX", "kiwoom:ka10079-nx": "NXT"},
        "COLLECTION_TRANSPORT_BACKOFF_SECONDS": 0.0,
    }
    values.update(overrides)
    return CollectionSettings(_env_file=None, **values)


class _VendorRetryKiwoom:
    """Scripted Kiwoom stub: ("ok", rows), ("fail", failure spec) or ("raw", payload) per call."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, budget=None, on_page=None, resume=None, **kwargs):
        self.calls.append({"budget": budget, "resume": resume})
        kind, payload = self._script.pop(0)
        if kind == "raw":
            return payload
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": payload["rows"]}, {"cont-yn": "N"}, start, received, 0, 0)
        if kind == "fail":
            return {
                "rt_cd": "1", "msg1": payload["msg"], "output2": payload["rows"], "vendor": "kiwoom",
                "truncated": True, "termination_reason": "vendor_failure", "pages_fetched": 1,
                "continuation": {}, "cursor": payload["cursor"], "vendor_total_ticks": payload.get("total"),
                "rows_received": payload["received"], "complete_by_total": False,
                "vendor_return_code": payload["code"],
            }
        total = payload.get("total")
        return {
            "rt_cd": "0", "output2": payload["rows"], "vendor": "kiwoom", "truncated": False,
            "termination_reason": "exhausted", "pages_fetched": 1, "continuation": {}, "cursor": None,
            "vendor_total_ticks": total, "rows_received": payload.get("received", len(payload["rows"])),
            "complete_by_total": total is not None,
        }


_RC7_MSG = "서비스를 처리하는 중에 오류가 발생했습니다 [1631]"


def _run_vendor_aftermarket_ticks(tmp_path, kiwoom, run_id, profile):
    import asyncio

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    today, _ = _today()
    delivered = {}
    asyncio.run(
        collect_aftermarket_trade_ticks(
            kiwoom, None, ["005930"], today, venue="KRX",
            profile=profile, capture_store=_capture_store(tmp_path), run_id=run_id,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_tick_vendor_mid_walk_transient_resumes_and_completes(tmp_path) -> None:
    from src.api.kiwoom.client import TickCursor

    _, ymd = _today()
    cursor = TickCursor(next_key="K", rows_received=2, total_ticks=4)
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 7, "msg": _RC7_MSG, "rows": [_kw_tick_row(f"{ymd}190000"), _kw_tick_row(f"{ymd}180000")],
                  "cursor": cursor, "total": 4, "received": 2}),
        ("ok", {"rows": [_kw_tick_row(f"{ymd}170000"), _kw_tick_row(f"{ymd}160000")], "total": 4, "received": 4}),
    ])
    frame, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-midwalk", _vendor_profile(tmp_path))

    assert entry.status.value == "COMPLETE"
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["resume"] == cursor
    assert _ref_attempt_slots(entry) == {0, 1}
    assert sorted(frame["ts_hms"].tolist()) == [160000, 170000, 180000, 190000]


def test_tick_vendor_first_page_transient_restarts_with_same_request(tmp_path) -> None:
    _, ymd = _today()
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 7, "msg": _RC7_MSG, "rows": [], "cursor": None, "total": None, "received": 0}),
        ("ok", {"rows": [_kw_tick_row(f"{ymd}170000")]}),
    ])
    frame, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-restart", _vendor_profile(tmp_path))

    assert entry.status.value == "COMPLETE"
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["resume"] is None
    assert frame["ts_hms"].tolist() == [170000]


def test_tick_vendor_retries_exhausted_reports_classified_reason(tmp_path, caplog) -> None:
    import logging

    caplog.set_level(logging.WARNING, logger="src.backfill.intraday.collector")
    failure = {"code": 7, "msg": _RC7_MSG, "rows": [], "cursor": None, "total": None, "received": 0}
    kiwoom = _VendorRetryKiwoom([("fail", failure)] * 4)
    frame, entry = _run_vendor_aftermarket_ticks(
        tmp_path, kiwoom, "run-vendor-exhausted", _vendor_profile(tmp_path, COLLECTION_TICK_VENDOR_RETRIES=3),
    )

    assert len(kiwoom.calls) == 4
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure:transient:rc7-1631"
    assert frame.empty
    retry_logs = [r for r in caplog.records if "status=VENDOR_RETRY" in r.getMessage()]
    assert len(retry_logs) == 3


def test_tick_vendor_non_transient_code_not_retried(tmp_path) -> None:
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 3, "msg": "bad code", "rows": [], "cursor": None, "total": None, "received": 0}),
    ])
    frame, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-rc3", _vendor_profile(tmp_path))

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure:rc3"
    assert frame.empty


def test_tick_vendor_retries_zero_restores_old_behavior(tmp_path) -> None:
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 7, "msg": _RC7_MSG, "rows": [], "cursor": None, "total": None, "received": 0}),
    ])
    _, entry = _run_vendor_aftermarket_ticks(
        tmp_path, kiwoom, "run-vendor-zero", _vendor_profile(tmp_path, COLLECTION_TICK_VENDOR_RETRIES=0),
    )

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"


def test_tick_vendor_stitch_mismatch_is_partial_not_complete(tmp_path) -> None:
    from src.api.kiwoom.client import TickCursor

    _, ymd = _today()
    cursor = TickCursor(next_key="K", rows_received=2, total_ticks=4)
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 7, "msg": _RC7_MSG, "rows": [_kw_tick_row(f"{ymd}190000"), _kw_tick_row(f"{ymd}180000")],
                  "cursor": cursor, "total": 4, "received": 2}),
        ("ok", {"rows": [_kw_tick_row(f"{ymd}170000")], "total": 4, "received": 3}),
    ])
    _, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-mismatch", _vendor_profile(tmp_path))

    assert entry.status.value == "PARTIAL"
    assert entry.reason.startswith("total_mismatch")


def test_tick_vendor_backoff_uses_transport_backoff_doubling(monkeypatch) -> None:
    from src.backfill.intraday.collector import _fetch_with_vendor_retry
    from src.config.collection import CollectionSettings

    sleeps: list[float] = []

    async def _recorder(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _recorder)
    failure = {"rt_cd": "1", "termination_reason": "vendor_failure", "vendor_return_code": 7, "output2": [], "cursor": None}
    responses = [failure, failure, failure, {"rt_cd": "0", "output2": [], "termination_reason": "exhausted"}]

    async def _fetch(slot, budget, cursor):
        return responses.pop(0)

    profile = CollectionSettings(
        _env_file=None, COLLECTION_TICK_VENDOR_RETRIES=3, COLLECTION_TRANSPORT_BACKOFF_SECONDS=3.0,
    )
    payload, next_slot = asyncio.run(
        _fetch_with_vendor_retry(_fetch, first_attempt=0, budget=None, cursor=None, profile=profile, code="005930")
    )

    assert payload["rt_cd"] == "0"
    assert next_slot == 4
    assert sleeps == [3.0, 6.0, 12.0]


def test_tick_vendor_legacy_failure_without_return_code_unchanged(tmp_path) -> None:
    kiwoom = _VendorRetryKiwoom([("raw", {"rt_cd": "1", "msg1": "busy", "output2": []})])
    frame, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-legacy", _vendor_profile(tmp_path))

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure"


def test_tick_vendor_aftermarket_first_page_failure_recovers(tmp_path) -> None:
    _, ymd = _today()
    kiwoom = _VendorRetryKiwoom([
        ("fail", {"code": 7, "msg": _RC7_MSG, "rows": [], "cursor": None, "total": None, "received": 0}),
        ("ok", {"rows": [_kw_tick_row(f"{ymd}180000")]}),
    ])
    frame, entry = _run_vendor_aftermarket_ticks(tmp_path, kiwoom, "run-vendor-default", _vendor_profile(tmp_path))

    assert entry.status.value == "COMPLETE"
    assert frame["ts_hms"].tolist() == [180000]


class _PayloadKiwoom:
    """Scripted Kiwoom stub returning raw get_tick_chart payloads; each payload's output2 is observed as one page."""

    def __init__(self, payloads):
        self._payloads = list(payloads)
        self.calls = []

    async def get_tick_chart(self, session, code, snapshot_date, max_pages=None, budget=None, on_page=None, **kwargs):
        self.calls.append({"budget": budget, "resume": kwargs.get("resume")})
        payload = dict(self._payloads.pop(0))
        if on_page is not None:
            start, received = _aware_page_clocks()
            on_page({"stk_tic_chart_qry": payload.get("output2") or []}, {"cont-yn": "N"}, start, received, 0, 0)
        return payload


def _kiwoom_tick_failure(rows, *, transport=None, vendor_code=None, cursor=None, total=None):
    from src.api.kiwoom.client import TickCursor

    return {
        "rt_cd": "1", "msg1": "transport", "output2": rows, "vendor": "kiwoom", "truncated": True,
        "termination_reason": "vendor_failure", "pages_fetched": 2 if rows else 0, "continuation": {},
        "cursor": cursor if cursor is not None else None,
        "vendor_total_ticks": total, "rows_received": len(rows), "complete_by_total": False,
        "vendor_return_code": vendor_code, "transport_error": transport,
    } if cursor is None or isinstance(cursor, TickCursor) else {}


def _kiwoom_tick_success(rows, *, total=None):
    return {
        "rt_cd": "0", "output2": rows, "vendor": "kiwoom", "truncated": False,
        "termination_reason": "exhausted", "pages_fetched": 1, "continuation": {},
        "cursor": None, "vendor_total_ticks": total, "rows_received": len(rows), "complete_by_total": total is not None,
    }


def _vendor_retry_tick_profile(tmp_path, *, vendor_retries):
    from src.config.collection import CollectionSettings

    return CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10079": "KRX", "kiwoom:ka10079-nx": "NXT"},
        COLLECTION_TRANSPORT_RETRIES=2,
        COLLECTION_TRANSPORT_BACKOFF_SECONDS=0.0,
        COLLECTION_TICK_VENDOR_RETRIES=vendor_retries,
    )


def _run_vendor_retry_ticks(tmp_path, kiwoom, run_id, *, vendor_retries=3):
    import asyncio

    from src.backfill.intraday.collector import collect_aftermarket_trade_ticks

    today, _ = _today()
    delivered = {}
    asyncio.run(
        collect_aftermarket_trade_ticks(
            kiwoom, None, ["005930"], today, venue="KRX",
            profile=_vendor_retry_tick_profile(tmp_path, vendor_retries=vendor_retries),
            capture_store=_capture_store(tmp_path), run_id=run_id,
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_tick_transport_failure_mid_walk_resumes_and_completes(tmp_path) -> None:
    from src.api.kiwoom.client import TickCursor

    _, ymd = _today()
    first = [_kw_tick_row(f"{ymd}160000"), _kw_tick_row(f"{ymd}170000")]
    rest = [_kw_tick_row(f"{ymd}175000"), _kw_tick_row(f"{ymd}180000")]
    kiwoom = _PayloadKiwoom([
        _kiwoom_tick_failure(first, transport="ClientConnectionError", cursor=TickCursor("k2", 2, 4), total=4),
        _kiwoom_tick_success(rest, total=4),
    ])
    frame, entry = _run_vendor_retry_ticks(tmp_path, kiwoom, "run-transport-resume")

    assert entry.status.value == "COMPLETE"
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["resume"] == TickCursor("k2", 2, 4)
    assert _ref_attempt_slots(entry) == {0, 1}
    assert sorted(frame["ts_hms"].tolist()) == [160000, 170000, 175000, 180000]


def test_tick_transport_failure_first_page_restarts_with_same_request(tmp_path) -> None:
    _, ymd = _today()
    kiwoom = _PayloadKiwoom([
        _kiwoom_tick_failure([], transport="ClientError"),
        _kiwoom_tick_success([_kw_tick_row(f"{ymd}160000")]),
    ])
    frame, entry = _run_vendor_retry_ticks(tmp_path, kiwoom, "run-transport-restart")

    assert entry.status.value == "COMPLETE"
    assert len(kiwoom.calls) == 2
    assert kiwoom.calls[1]["resume"] is None
    assert kiwoom.calls[1]["budget"] == kiwoom.calls[0]["budget"]
    assert frame["ts_hms"].tolist() == [160000]


def test_tick_transport_retries_exhausted_reports_transient_reason(tmp_path, caplog) -> None:
    import logging

    kiwoom = _PayloadKiwoom([_kiwoom_tick_failure([], transport="ClientConnectionError")] * 4)
    with caplog.at_level(logging.WARNING):
        frame, entry = _run_vendor_retry_ticks(tmp_path, kiwoom, "run-transport-exhausted", vendor_retries=3)

    assert len(kiwoom.calls) == 4
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure:transient:transport-ClientConnectionError"
    assert frame.empty
    retry_logs = [r.getMessage() for r in caplog.records if "status=VENDOR_RETRY" in r.getMessage()]
    assert len(retry_logs) == 3
    assert all("transport=ClientConnectionError" in line for line in retry_logs)


def test_tick_transport_failure_with_retries_zero_is_single_call(tmp_path) -> None:
    kiwoom = _PayloadKiwoom([_kiwoom_tick_failure([], transport="ClientConnectionError")])
    _, entry = _run_vendor_retry_ticks(tmp_path, kiwoom, "run-transport-zero", vendor_retries=0)

    assert len(kiwoom.calls) == 1
    assert entry.status.value == "FAILED"
    assert entry.reason == "vendor_failure:transient:transport-ClientConnectionError"


def test_tick_empty_transport_error_is_not_recoverable(tmp_path) -> None:
    for transport in ("", None):
        kiwoom = _PayloadKiwoom([_kiwoom_tick_failure([], transport=transport)])
        _, entry = _run_vendor_retry_ticks(tmp_path, kiwoom, f"run-transport-empty-{transport!r}")

        assert len(kiwoom.calls) == 1
        assert entry.status.value == "FAILED"
        assert entry.reason == "vendor_failure"


def test_classify_kiwoom_rc6_transient_with_default_codes() -> None:
    from src.backfill.intraday import collector as collector_mod
    from src.config.collection import CollectionSettings

    payload = {
        "transport_error": None,
        "vendor_return_code": 6,
        "msg1": "내부 호출시 오류가 발생하였습니다[3003](-995:fail to getConnection ax_fid)",
    }
    defaults = CollectionSettings(_env_file=None).COLLECTION_KIWOOM_TRANSIENT_RETURN_CODES
    assert collector_mod._classify_kiwoom_vendor_failure(payload, defaults) == "vendor_failure:transient:rc6-3003"
    assert collector_mod._classify_kiwoom_vendor_failure(payload, (7,)) == "vendor_failure:rc6-3003"


def test_tick_rc6_is_retried_with_default_settings(tmp_path) -> None:
    transient = _PayloadKiwoom([_kiwoom_tick_failure([], vendor_code=6)] * 4)
    _, entry = _run_vendor_retry_ticks(tmp_path, transient, "run-body-rc6", vendor_retries=3)
    assert len(transient.calls) == 4
    assert entry.reason == "vendor_failure:transient:rc6"


def test_tick_body_codes_keep_existing_retry_and_reason(tmp_path) -> None:
    transient = _PayloadKiwoom([_kiwoom_tick_failure([], vendor_code=7)] * 4)
    _, entry = _run_vendor_retry_ticks(tmp_path, transient, "run-body-transient", vendor_retries=3)
    assert len(transient.calls) == 4
    assert entry.reason == "vendor_failure:transient:rc7"

    rejected = _PayloadKiwoom([_kiwoom_tick_failure([], vendor_code=3)])
    _, entry = _run_vendor_retry_ticks(tmp_path, rejected, "run-body-rejected", vendor_retries=3)
    assert len(rejected.calls) == 1
    assert entry.reason == "vendor_failure:rc3"


class _CodedBars:
    def __init__(self, payload):
        self._payload = payload

    async def get_minute_chart(self, *args, **kwargs):
        return self._payload

    async def get_tick_chart(self, *args, **kwargs):
        return self._payload


def _coded_payload(code, *, vendor="ls"):
    return {
        "rt_cd": "1", "msg1": "bad", "output2": [], "vendor": vendor, "truncated": True,
        "termination_reason": "vendor_failure", "pages_fetched": 1, "continuation": {},
        **({"vendor_error_code": code} if code is not None else {}),
    }


def _coded_bar_reason(tmp_path, vendor, code):
    import datetime as _dt

    from src.backfill.intraday.collector import _dbsec_bar_attempt, _ls_bar_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    day = _dt.date(2026, 9, 4)
    kwargs = {
        "code": "005930", "snapshot_date": "2026-09-04", "trading_day": day, "ymd": "20260904",
        "floor": "090000", "ceil": "153000", "session_tag": "regular", "dataset": CaptureDataset.MINUTE_BARS,
        "store": store, "run_id": f"r-{vendor}-{code}", "profile": profile, "session": None,
    }
    if vendor == "ls":
        _, entry = asyncio.run(_ls_bar_attempt(ls_client=_CodedBars(_coded_payload(code)), **kwargs))
    else:
        _, entry = asyncio.run(
            _dbsec_bar_attempt(dbsec_client=_CodedBars(_coded_payload(code, vendor="dbsec")), **kwargs)
        )
    return entry.reason


def test_ls_bar_failure_reason_carries_code(tmp_path) -> None:
    from src.backfill.intraday.extended_session_backfill import is_deterministic_failure, is_transient_failure

    assert _coded_bar_reason(tmp_path, "ls", "99999") == "vendor_failure:99999"
    throttled = _coded_bar_reason(tmp_path, "ls", "IGW00201")
    assert throttled == "vendor_failure:transient:IGW00201"
    assert is_transient_failure(throttled)
    assert _coded_bar_reason(tmp_path, "ls", "IGW00123") == "vendor_failure:transient:IGW00123"
    neutral = _coded_bar_reason(tmp_path, "ls", "99999")
    assert not is_transient_failure(neutral)
    assert not is_deterministic_failure(neutral)


def test_dbsec_bar_failure_reason_carries_code(tmp_path) -> None:
    from src.backfill.intraday.extended_session_backfill import is_transient_failure

    assert _coded_bar_reason(tmp_path, "dbsec", "IGW00201") == "vendor_failure:transient:IGW00201"
    assert is_transient_failure("vendor_failure:transient:IGW00201")
    assert _coded_bar_reason(tmp_path, "dbsec", "E") == "vendor_failure:E"


def test_ls_tick_failure_reason_carries_code(tmp_path) -> None:
    import datetime as _dt

    from src.backfill.intraday.collector import _tick_source_attempt
    from src.data.capture_contracts import CaptureDataset

    store = _capture_store(tmp_path)
    profile = _dbsec_routes(tmp_path)
    _, entry = asyncio.run(
        _tick_source_attempt(
            vendor="ls", endpoint="t8411", payload=_coded_payload("IGW00123"), code="005930",
            snapshot_date="2026-09-04", trading_day=_dt.date(2026, 9, 4), ymd="20260904", floor="090000",
            ceil="153000", market_div_code=None, store=store, run_id="r-ls-tick", profile=profile,
            attempt=0, refs=[],
        )
    )
    assert entry.reason == "vendor_failure:transient:IGW00123"
    assert entry.dataset == CaptureDataset.TRADE_TICKS


def test_kis_tick_fallback_reason_carries_msg_cd(tmp_path) -> None:
    import datetime as _dt

    from src.backfill.intraday.collector import _acquire_ticks_symbol
    from src.backfill.intraday.extended_session_backfill import is_transient_failure

    class _KisTicks:
        def __init__(self, msg_cd):
            self._msg_cd = msg_cd

        async def get_intraday_trade_ticks(self, *args, **kwargs):
            return {"rt_cd": "1", "msg_cd": self._msg_cd, "msg1": "x", "output2": []}

    def _reason(msg_cd):
        _, entry = asyncio.run(
            _acquire_ticks_symbol(
                client=_KisTicks(msg_cd), session=None, code="005930", snapshot_date="2099-01-05",
                trading_day=_dt.date(2099, 1, 5), ymd="20990105", ls_client=None, kiwoom_client=None,
                ls_max_pages=1, profile=_dbsec_routes(tmp_path), store=_capture_store(tmp_path),
                run_id=f"r-kis-{msg_cd}",
            )
        )
        return entry.reason

    auth = _reason("EGW00123")
    assert auth == "vendor_failure:transient:EGW00123"
    assert is_transient_failure(auth)
    assert _reason("EGW00999") == "vendor_failure:EGW00999"


def test_unknown_or_missing_code_is_neutral_not_rejected() -> None:
    from src.backfill.intraday.collector import _classify_coded_vendor_failure

    inputs = [
        ({}, frozenset()),
        ({"vendor_error_code": ""}, frozenset()),
        ({"vendor_error_code": "@@@"}, frozenset()),
        (None, frozenset()),
        ("IGW00201", frozenset({"IGW00201"})),
        ({"vendor_error_code": "99999"}, frozenset()),
    ]
    reasons = [_classify_coded_vendor_failure(payload, codes) for payload, codes in inputs]
    assert reasons[:5] == ["vendor_failure"] * 5
    assert reasons[5] == "vendor_failure:99999"
    assert not any(reason.startswith("vendor_failure:rejected:") for reason in reasons)


def test_tag_is_sanitized_and_bounded() -> None:
    import re

    from src.backfill.intraday.collector import _classify_coded_vendor_failure

    reason = _classify_coded_vendor_failure({"vendor_error_code": "A/B C" * 20}, frozenset())
    assert re.fullmatch(r"[A-Za-z0-9_:-]+", reason)
    tag = reason.split("vendor_failure:", 1)[1]
    assert 0 < len(tag) <= 32


def _collect_kis_regular_frame(tmp_path, rows):
    from src.backfill.intraday.collector import collect_intraday_bars

    store = _capture_store(tmp_path)
    profile = _capture_profile(tmp_path, {"kis:kis-chart": "KRX"})
    delivered = {}
    asyncio.run(
        collect_intraday_bars(
            _KisBars(rows), None, ["005930"], "2026-09-04", 1,
            profile=profile, capture_store=store, run_id="run-kis-call",
            on_symbol=lambda symbol, frame, entry: delivered.update({symbol: (frame, entry)}),
        )
    )
    return delivered["005930"]


def test_kis_regular_drops_zero_volume_closing_call_rows(tmp_path) -> None:
    rows = [
        _kis_bar_row("151900", vol="5"),
        _kis_bar_row("152000", vol="0"),
        _kis_bar_row("152500", vol="0"),
        _kis_bar_row("152900", vol="0"),
        _kis_bar_row("153000", vol="0"),
    ]

    frame, entry = _collect_kis_regular_frame(tmp_path, rows)

    assert frame["ts_hms"].tolist() == [151900, 153000]
    assert entry.status.value == "COMPLETE"
    assert entry.rows == 2


def test_kis_regular_keeps_traded_closing_call_rows(tmp_path) -> None:
    rows = [
        _kis_bar_row("151900", vol="5"),
        _kis_bar_row("152000", vol="7"),
        _kis_bar_row("152100", vol="0"),
        _kis_bar_row("153000", vol="0"),
    ]

    frame, _ = _collect_kis_regular_frame(tmp_path, rows)

    assert frame["ts_hms"].tolist() == [151900, 152000, 153000]


def test_kis_regular_keeps_pre_call_zero_volume_rows(tmp_path) -> None:
    rows = [
        _kis_bar_row("151800", vol="0"),
        _kis_bar_row("151900", vol="3"),
        _kis_bar_row("153000", vol="0"),
    ]

    frame, _ = _collect_kis_regular_frame(tmp_path, rows)

    assert frame["ts_hms"].tolist() == [151800, 151900, 153000]


def test_drop_kis_closing_call_carry_rows_empty_frame() -> None:
    from src.backfill.intraday.collector import _drop_kis_closing_call_carry_rows
    from src.data.intraday_schema import normalize_bar_frame

    empty = normalize_bar_frame(pd.DataFrame(), "kis", "2026-09-04", "005930")

    result = _drop_kis_closing_call_carry_rows(empty, "005930")

    assert result.empty
    assert list(result.columns) == list(empty.columns)


def test_fragment_info_is_summary_only(monkeypatch, caplog) -> None:
    import logging
    from datetime import date

    from src.backfill.intraday import collector as col
    from src.data.capture_contracts import CaptureDataset
    from src.utils.log_tally import LogTally

    class _Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    tally = LogTally(
        col.logger,
        "[DATA] stage=intraday_fragment status=SUMMARY",
        key_fields=("dataset", "reason"),
        value_fields=("rows",),
        window_s=col._FRAGMENT_SUMMARY_WINDOW_S,
        clock=_Clock(),
    )
    monkeypatch.setattr(col, "_FRAGMENT_TALLY", tally)

    class _Store:
        def publish_frame(self, frame, *, context):
            return object()

    store = _Store()
    with caplog.at_level(logging.DEBUG, logger=col.logger.name):
        for symbol, rows in (("005930", 3), ("000660", 1)):
            col._stage_fragment(
                store, run_id="run-1", trading_day=date(2026, 1, 2), dataset=CaptureDataset.TRADE_TICKS,
                symbol=symbol, session="regular", frame=pd.DataFrame({"a": list(range(rows))}),
                reason="out_of_window",
            )
        tally.flush()
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert not [m for m in infos if "stage=intraday_fragment symbol=" in m]
    summaries = [m for m in infos if "status=SUMMARY" in m]
    assert len(summaries) == 1
    assert "n=2 rows_sum=4 rows_max=3" in summaries[0]
    assert "top=005930:3,000660:1" in summaries[0]
