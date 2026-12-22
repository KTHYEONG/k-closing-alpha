"""Nightly price_history ingest tests: KRX bulk rows, KIS/Kiwoom flows, index, corporate actions."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import research_store

CAL = pd.bdate_range("2015-11-02", "2026-09-11")


def _krx_raw(rows: list[dict], market: str = "KOSPI", bas_dd: str = "20260910") -> pd.DataFrame:
    frames = []
    for r in rows:
        diff = r["close"] - r["prev_close"]
        base = r["prev_close"]
        fluc = round(diff / base * 100, 2) if base else 0.0
        frames.append({
            "ISU_CD": r["symbol"], "MKT_NM": market, "BAS_DD": bas_dd, "FLUC_RT": str(fluc),
            "TDD_OPNPRC": str(r.get("open", r["close"])),
            "TDD_HGPRC": str(r.get("high", r["close"])), "TDD_LWPRC": str(r.get("low", r["close"])),
            "TDD_CLSPRC": str(r["close"]), "CMPPREVDD_PRC": str(diff),
            "ACC_TRDVOL": str(r.get("volume", 1000)), "ACC_TRDVAL": str(r.get("value", 5_000_000_000)),
            "MKTCAP": str(r.get("mcap", 100_000_000_000)),
        })
    return pd.DataFrame(frames)


class FakeKis:
    def __init__(self, calendar=CAL, fail_investor=(), fail_program=(), index_rt="0"):
        self.calendar = list(calendar)
        self.fail_investor = set(fail_investor)
        self.fail_program = set(fail_program)
        self.index_rt = index_rt
        self.index_calls = 0

    async def ensure_token(self, session):
        return "token"

    def _close(self, code, d):
        base = 2000.0 if code == "0001" else 800.0
        return base * (1.0 + 0.0005 * self.calendar.index(d))

    async def get_market_index_history(self, session, code, start, end):
        self.index_calls += 1
        if self.index_rt != "0":
            return {"rt_cd": self.index_rt, "msg1": "boom"}
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        days = [d for d in self.calendar if s <= d <= e][-50:]
        return {"rt_cd": "0", "output2": [{"stck_bsop_date": d.strftime("%Y%m%d"), "bstp_nmix_prpr": f"{self._close(code, d):.2f}"} for d in reversed(days)]}

    async def get_investor_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
        anchor = pd.Timestamp(cursor_ymd)
        days = [d for d in self.calendar if d <= anchor][-30:]
        if code in self.fail_investor:
            return {"rt_cd": "2", "msg1": "TIME LIMIT 00:00 ~ 15:40"}
        return {"rt_cd": "0", "output1": {}, "output2": [{"stck_bsop_date": d.strftime("%Y%m%d"), "orgn_ntby_tr_pbmn": "100", "frgn_ntby_tr_pbmn": "-50"} for d in reversed(days)]}

    async def get_program_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
        anchor = pd.Timestamp(cursor_ymd)
        days = [d for d in self.calendar if d <= anchor][-30:]
        if code in self.fail_program:
            return {"rt_cd": "1", "msg1": "program fail"}
        return {"rt_cd": "0", "output": [{"stck_bsop_date": d.strftime("%Y%m%d"), "whol_smtn_ntby_tr_pbmn": "7"} for d in reversed(days)]}


class FakeKiwoom:
    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = []

    async def get_investor_institution_daily(self, session, code, base_ymd):
        self.calls.append(("ka10059", code))
        if code in self.fail:
            return {"return_code": 1, "return_msg": "kiwoom fail"}
        anchor = pd.Timestamp(base_ymd)
        days = [d for d in CAL if d <= anchor][-100:]
        return {"return_code": 0, "stk_invsr_orgn": [{"dt": d.strftime("%Y%m%d"), "orgn": "+30", "frgnr_invsr": "-20", "natfor": "--1"} for d in reversed(days)]}


class FakeToss:
    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls: list[str] = []

    async def get_program_trades(self, session, symbol, count=100, until=None):
        self.calls.append(symbol)
        if symbol in self.fail:
            return {"error": {"code": "invalid-request", "message": "toss fail"}}
        return {"result": {"records": [
            {"date": "2026-09-10",
             "arbitrage": {"netBuyVolume": "5", "netBuyAmount": "5000000"},
             "nonArbitrage": {"netBuyVolume": "6", "netBuyAmount": "6000000"}},
        ]}}


class _Session:
    get = None


def _panel_rows(symbol: str, days: list[pd.Timestamp], closes: list[float], volume: float = 1000.0) -> list[dict]:
    rows, prev = [], closes[0]
    for d, c in zip(days, closes, strict=True):
        rows.append({"date": d, "symbol": symbol, "open": c, "high": c, "low": c, "close": c, "prev_close": prev,
                     "market_cap_100m": 1000.0, "trade_value_100m": 50.0, "daily_change_pct": 0.0, "market": "KOSPI",
                     "volume": volume, "foreign_netbuy": 1.0, "inst_netbuy": 1.0, "program_netbuy": 1.0,
                     "kospi_pct": 0.0, "kosdaq_pct": 0.0, "v_kospi": 0.0, "v_kosdaq": 0.0, "chg_ratio": 0.0})
        prev = c
    return rows


def _write_panel(path, rows: list[dict]) -> None:
    from src.data.panel_integrity import heal_price_history_panel
    from src.data.parquet_codec import write_price_history_parquet

    write_price_history_parquet(heal_price_history_panel(pd.DataFrame(rows)), path)


def test_normalize_krx_daily_maps_columns_and_base_price() -> None:
    from src.daily.price_ingest import KRX_ROW_COLUMNS, normalize_krx_daily

    # Given: KRX strings with thousands separators; base price = close - change
    raw = _krx_raw([{"symbol": "005930", "close": 70000, "prev_close": 68000, "open": 68800, "high": 70500, "low": 68500, "volume": 1_000_000, "value": 70_000_000_000, "mcap": 4_200_000_000_000}], "KOSPI")
    raw["TDD_CLSPRC"] = "70,000"

    # When
    out = normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))

    # Then
    assert list(out.columns) == list(KRX_ROW_COLUMNS)
    row = out.iloc[0]
    assert row["symbol"] == "005930" and row["market"] == "KOSPI"
    assert row["close"] == 70000 and row["prev_close"] == 68000 and row["open"] == 68800
    assert row["trade_value_100m"] == pytest.approx(700.0)
    assert row["market_cap_100m"] == pytest.approx(42000.0)
    assert row["date"] == pd.Timestamp("2026-09-10")


def test_normalize_krx_daily_empty_missing_and_duplicate() -> None:
    from src.daily.price_ingest import KRX_ROW_COLUMNS, normalize_krx_daily

    empty = normalize_krx_daily(pd.DataFrame(), pd.Timestamp("2026-09-10"))
    assert empty.empty and list(empty.columns) == list(KRX_ROW_COLUMNS)
    raw = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 100}])
    with pytest.raises(ValueError, match="MKTCAP"):
        normalize_krx_daily(raw.drop(columns=["MKTCAP"]), pd.Timestamp("2026-09-10"))
    with pytest.raises(ValueError, match="repeats"):
        normalize_krx_daily(pd.concat([raw, raw]), pd.Timestamp("2026-09-10"))


def test_fetch_krx_daily_unpublished_partial_and_full(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    kospi = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 99}], "KOSPI")
    kosdaq = _krx_raw([{"symbol": "900001", "close": 50, "prev_close": 50}], "KOSDAQ")

    def _fetch(kosdaq_frame):
        return lambda ep, ymd, cfg, *, on_page=None: kospi if ep == mod.KRX_ENDPOINT_STK_DAILY else kosdaq_frame

    # Given/When/Then: both markets empty -> unpublished (empty), one empty -> partial (raise), both -> concat
    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", lambda ep, ymd, cfg, *, on_page=None: pd.DataFrame())
    assert mod.fetch_krx_daily(pd.Timestamp("2026-09-10"), cfg=None).empty
    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", _fetch(pd.DataFrame()))
    with pytest.raises(RuntimeError, match="partial"):
        mod.fetch_krx_daily(pd.Timestamp("2026-09-10"), cfg=None)
    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", _fetch(kosdaq))
    out = mod.fetch_krx_daily(pd.Timestamp("2026-09-10"), cfg=None)
    assert sorted(out["symbol"]) == ["000001", "900001"]
    assert set(out["market"]) == {"KOSPI", "KOSDAQ"}


def test_fetch_index_closes_pages_backwards_until_start() -> None:
    from src.daily.price_ingest import fetch_index_closes

    # Given: a 120-day calendar served 50 latest rows per call
    cal = list(pd.bdate_range("2026-03-02", periods=120))
    kis = FakeKis(calendar=cal)

    # When
    out = asyncio.run(fetch_index_closes(kis, _Session(), "0001", cal[0], cal[-1]))

    # Then: every date collected once, ascending, in 3 pages
    assert list(out["date"]) == cal
    assert kis.index_calls == 3
    assert out["close"].iloc[1] == pytest.approx(kis._close("0001", cal[1]))


def test_fetch_index_closes_raises_on_vendor_error() -> None:
    from src.daily.price_ingest import fetch_index_closes

    kis = FakeKis(calendar=list(pd.bdate_range("2026-03-02", periods=10)), index_rt="1")
    with pytest.raises(RuntimeError, match="rt_cd=1"):
        asyncio.run(fetch_index_closes(kis, _Session(), "0001", pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-13")))


def test_fetch_index_closes_raises_when_paging_stalls() -> None:
    from src.daily.price_ingest import fetch_index_closes

    class StuckKis(FakeKis):
        async def get_market_index_history(self, session, code, start, end):
            days = self.calendar[-50:]
            return {"rt_cd": "0", "output2": [{"stck_bsop_date": d.strftime("%Y%m%d"), "bstp_nmix_prpr": "1"} for d in days]}

    kis = StuckKis(calendar=list(pd.bdate_range("2026-01-01", periods=80)))
    with pytest.raises(RuntimeError, match="stalled"):
        asyncio.run(fetch_index_closes(kis, _Session(), "0001", pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-31")))


def test_fetch_index_closes_returns_empty_when_range_has_no_rows() -> None:
    from src.daily.price_ingest import fetch_index_closes

    kis = FakeKis(calendar=list(pd.bdate_range("2026-03-02", periods=5)))
    out = asyncio.run(fetch_index_closes(kis, _Session(), "0001", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")))
    assert out.empty and list(out.columns) == ["date", "close"]


def test_compute_index_columns_returns_and_volatility() -> None:
    from src.daily.price_ingest import compute_index_columns, compute_vkospi_proxy

    days = pd.bdate_range("2026-01-02", periods=30)
    kospi = pd.DataFrame({"date": days, "close": 100.0 * np.cumprod(1 + 0.01 * np.sin(np.arange(30)))})
    kosdaq = pd.DataFrame({"date": days, "close": 50.0 + np.arange(30)})

    out = compute_index_columns(kospi, kosdaq).set_index("date")

    # Then: close-to-close returns per index, 20-day HV proxy, NaN warm-up
    assert out.loc[days[1], "kosdaq_pct"] == pytest.approx(51.0 / 50.0 - 1.0)
    assert out.loc[days[5], "kospi_pct"] == pytest.approx(kospi.close[5] / kospi.close[4] - 1.0)
    expect = compute_vkospi_proxy(kospi, output_col="v").set_index("date")["v"]
    assert np.isnan(out.loc[days[10], "v_kospi"])
    assert out.loc[days[25], "v_kospi"] == pytest.approx(expect.loc[days[25]])


def test_compute_vkospi_proxy_handles_empty_and_kosdaq_output() -> None:
    from src.daily.price_ingest import compute_vkospi_proxy

    assert list(compute_vkospi_proxy(pd.DataFrame(), output_col="v_kosdaq").columns) == ["date", "v_kosdaq"]
    dates = pd.date_range("2020-01-01", periods=25, freq="B")
    out = compute_vkospi_proxy(pd.DataFrame({"date": dates, "close": np.arange(100, 125)}), output_col="v_kosdaq")
    assert out.columns.tolist() == ["date", "v_kosdaq"]
    assert out["v_kosdaq"].notna().sum() == 5
    assert compute_vkospi_proxy(pd.DataFrame({"date": dates}), output_col="v_kospi").empty
    assert compute_vkospi_proxy(pd.DataFrame({"date": [None], "close": [None]}), output_col="v_kospi").empty


def test_attach_index_columns_overwrites_and_fails_on_missing_date() -> None:
    from src.daily.price_ingest import attach_index_columns

    table = pd.DataFrame({"date": pd.to_datetime(["2026-09-09", "2026-09-10"]), "kospi_pct": [0.01, -0.02], "kosdaq_pct": [0.03, 0.0], "v_kospi": [20.0, 21.0], "v_kosdaq": [30.0, 31.0]})
    panel = pd.DataFrame({"date": pd.to_datetime(["2026-09-10", "2026-09-09"]), "symbol": ["A", "B"], "kospi_pct": [9.0, 9.0], "kosdaq_pct": [9.0, 9.0], "v_kospi": [9.0, 9.0], "v_kosdaq": [9.0, 9.0]})

    out = attach_index_columns(panel, table)

    assert out["kospi_pct"].tolist() == [-0.02, 0.01]
    assert out["v_kosdaq"].tolist() == [31.0, 30.0]
    assert panel["kospi_pct"].tolist() == [9.0, 9.0]
    with pytest.raises(ValueError, match="missing 1 panel dates"):
        attach_index_columns(pd.concat([panel, panel.assign(date=pd.Timestamp("2026-09-11"))]), table)


def test_plan_new_dates_bounds_and_gap_limit() -> None:
    from src.daily.price_ingest import FLOW_WINDOW_TRADING_DAYS, plan_new_dates

    cal = list(pd.bdate_range("2026-08-03", "2026-09-11"))
    out = plan_new_dates(pd.Timestamp("2026-09-08"), cal, pd.Timestamp("2026-09-10 21:30"))
    assert out == [pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")]
    assert plan_new_dates(pd.Timestamp("2026-09-11"), cal, pd.Timestamp("2026-09-11")) == []
    long_cal = list(pd.bdate_range("2026-01-02", periods=FLOW_WINDOW_TRADING_DAYS + 5))
    with pytest.raises(ValueError, match="flow window"):
        plan_new_dates(pd.Timestamp("2025-12-31"), long_cal, long_cal[-1])


def test_select_tail_rows_never_overwrites_existing() -> None:
    from src.daily.price_ingest import select_tail_rows

    rows = pd.DataFrame({"date": pd.to_datetime(["2026-09-08", "2026-09-09", "2026-09-09", "2026-09-10"]), "symbol": ["A", "A", "B", "C"]})
    last = {"A": pd.Timestamp("2026-09-08"), "B": pd.Timestamp("2026-09-09")}

    out = select_tail_rows(rows, last)

    assert list(zip(out["symbol"], out["date"].dt.strftime("%m-%d"), strict=True)) == [("A", "09-09"), ("C", "09-10")]


def test_parsers_normalize_vendor_rows_and_raise_on_errors() -> None:
    from src.daily.price_ingest import VendorResponseError, parse_kis_investor_rows, parse_kis_program_rows, parse_kiwoom_investor_rows

    inv = parse_kis_investor_rows({"rt_cd": "0", "output2": [{"stck_bsop_date": "20260910", "orgn_ntby_tr_pbmn": "-568864", "frgn_ntby_tr_pbmn": "+911744"}]})
    assert inv.iloc[0]["inst_netbuy"] == -568864 and inv.iloc[0]["foreign_netbuy"] == 911744
    prg = parse_kis_program_rows({"rt_cd": "0", "output": [{"stck_bsop_date": "20260910", "whol_smtn_ntby_tr_pbmn": "1,234"}]})
    assert prg.iloc[0]["program_netbuy"] == 1234
    kw = parse_kiwoom_investor_rows({"return_code": 0, "rows": [{"dt": "20260910", "orgn": "+1152626", "frgnr_invsr": "-1546879", "natfor": "--4705"}]})
    # Then: KIS foreign = Kiwoom frgnr_invsr + natfor
    assert kw.iloc[0]["inst_netbuy"] == 1152626 and kw.iloc[0]["foreign_netbuy"] == -1551584
    with pytest.raises(VendorResponseError, match="TIME LIMIT"):
        parse_kis_investor_rows({"rt_cd": "2", "msg1": "TIME LIMIT 00:00 ~ 15:40"})
    with pytest.raises(VendorResponseError, match="program"):
        parse_kis_program_rows({"rt_cd": "1", "msg1": "program fail"})
    with pytest.raises(VendorResponseError, match="return_code=1"):
        parse_kiwoom_investor_rows({"return_code": 1, "return_msg": "x"})


def test_fetch_symbol_flows_uses_kis_then_kiwoom_then_none() -> None:
    from src.daily.price_ingest import FLOW_COLUMNS, fetch_symbol_flows

    kis = FakeKis(fail_investor={"000002", "000003"}, fail_program={"000003"})
    kiwoom = FakeKiwoom(fail={"000003"})

    ok, src_ok, prg_ok = asyncio.run(fetch_symbol_flows(kis, kiwoom, _Session(), "000001", "20260910"))
    fb, src_fb, prg_fb = asyncio.run(fetch_symbol_flows(kis, kiwoom, _Session(), "000002", "20260910"))
    none, src_none, prg_none = asyncio.run(fetch_symbol_flows(kis, kiwoom, _Session(), "000003", "20260910"))

    assert (src_ok, src_fb, src_none) == ("kis", "kiwoom", "none")
    # Then: 000003 has no toss client injected, so its failed program flow has no fallback -> "none"
    assert (prg_ok, prg_fb, prg_none) == ("kis", "kis", "none")
    last_ok = ok[ok["date"] == pd.Timestamp("2026-09-10")].iloc[0]
    assert (last_ok["inst_netbuy"], last_ok["foreign_netbuy"], last_ok["program_netbuy"]) == (100, -50, 7)
    last_fb = fb[fb["date"] == pd.Timestamp("2026-09-10")].iloc[0]
    assert (last_fb["inst_netbuy"], last_fb["foreign_netbuy"], last_fb["program_netbuy"]) == (30, -21, 7)
    assert none.empty or none[list(FLOW_COLUMNS)].isna().all().all()
    assert kiwoom.calls == [("ka10059", "000002"), ("ka10059", "000003")]


def test_fetch_symbol_flows_without_kiwoom_client_marks_none() -> None:
    from src.daily.price_ingest import fetch_symbol_flows

    flows, source, program_source = asyncio.run(
        fetch_symbol_flows(FakeKis(fail_investor={"000009"}), None, _Session(), "000009", "20260910")
    )

    assert source == "none"
    assert program_source == "kis"
    assert flows["inst_netbuy"].isna().all()


def test_fetch_all_flows_counts_sources() -> None:
    from src.daily.price_ingest import fetch_all_flows

    flows, sources = asyncio.run(
        fetch_all_flows(FakeKis(fail_investor={"000002"}), FakeKiwoom(), _Session(), ["000001", "000002"], "20260910")
    )

    assert sources == {"investor": {"kis": 1, "kiwoom": 1}, "program": {"kis": 2}}
    assert set(flows["symbol"]) == {"000001", "000002"}


def test_fetch_all_flows_empty_symbol_list() -> None:
    from src.daily.price_ingest import FLOW_COLUMNS, fetch_all_flows

    flows, sources = asyncio.run(fetch_all_flows(FakeKis(), None, _Session(), [], "20260910"))

    assert flows.empty and list(flows.columns) == ["date", "symbol", *FLOW_COLUMNS]
    assert sources == {"investor": {}, "program": {}}


def test_merge_and_adjust_scales_history_for_events_and_ignores_gaps() -> None:
    from src.daily.price_ingest import merge_and_adjust

    d = [pd.Timestamp(x) for x in ("2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10")]
    panel = pd.DataFrame(
        _panel_rows("A", d[:3], [10000.0, 10000.0, 10000.0], volume=1000.0)
        + _panel_rows("B", d[:1], [3000.0])
        + _panel_rows("D", d[:2], [800.0, 800.0], volume=500.0)
    )
    new = pd.DataFrame([
        {"date": d[3], "symbol": "A", "open": 2100.0, "high": 2100.0, "low": 2100.0, "close": 2100.0, "prev_close": 2000.0, "volume": 5000.0},
        {"date": d[3], "symbol": "B", "open": 900.0, "high": 900.0, "low": 900.0, "close": 900.0, "prev_close": 1000.0, "volume": 10.0},
        {"date": d[2], "symbol": "D", "open": 400.0, "high": 400.0, "low": 400.0, "close": 400.0, "prev_close": 400.0, "volume": 50.0},
        {"date": d[3], "symbol": "D", "open": 800.0, "high": 800.0, "low": 800.0, "close": 800.0, "prev_close": 800.0, "volume": 50.0},
        {"date": d[3], "symbol": "E", "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "prev_close": 5.0, "volume": 1.0},
    ])

    merged, events, changed = merge_and_adjust(panel, new, d)

    m = merged.set_index(["symbol", "date"])
    # Then: A split 5:1 on 09-10 -> 이전 행 x0.2, 거래량은 원값 유지; the event row itself untouched
    assert m.loc[("A", d[0]), "close"] == pytest.approx(2000.0)
    assert m.loc[("A", d[2]), "volume"] == pytest.approx(1000.0)
    assert m.loc[("A", d[3]), "close"] == pytest.approx(2100.0)
    # Then: B's prior row is 09-07 (not the previous trading day) -> a gap, never an event
    assert m.loc[("B", d[0]), "close"] == pytest.approx(3000.0)
    # Then: D has two events (x0.5 on 09-09, x2 on 09-10): oldest rows scaled by both, 09-09 row by the later one
    assert m.loc[("D", d[0]), "close"] == pytest.approx(800.0 * 0.5 * 2.0)
    assert m.loc[("D", d[2]), "close"] == pytest.approx(800.0)
    assert m.loc[("D", d[0]), "volume"] == pytest.approx(500.0)
    assert ("E", d[3]) in m.index
    # Then: changed mask는 전체 패널이 아니라 신규행 + 소급조정으로 값이 실제로
    # 바뀐 과거행만 담는다 -- evidence 발행을 패널 전체 크기에서 분리하는 근거.
    new_keys = set(zip(new["symbol"], new["date"], strict=True))
    is_new = pd.Series(
        [(s, dt) in new_keys for s, dt in zip(merged["symbol"], merged["date"], strict=True)], index=merged.index
    )
    assert bool((changed >= is_new).all())  # 신규행은 전부 changed에 포함
    stored = panel.set_index(["symbol", "date"])["close"]
    for idx, row in merged.loc[~changed].iterrows():
        key = (row["symbol"], row["date"])
        assert key in stored.index and not is_new[idx]
        assert row["close"] == pytest.approx(stored.loc[key])  # changed=False 행은 원본 그대로
    # D의 09-07/09-08은 두 이벤트(0.5, 2.0)가 상쇄돼 값이 안 바뀌므로 changed에서 빠진다
    assert not bool(changed[(merged["symbol"] == "D") & (merged["date"] == d[0])].iloc[0])
    assert not bool(changed[(merged["symbol"] == "D") & (merged["date"] == d[1])].iloc[0])
    assert bool(changed[(merged["symbol"] == "D") & (merged["date"] == d[2])].iloc[0])  # 09-09는 실값이 바뀜(400->800)
    assert not bool(changed[(merged["symbol"] == "B") & (merged["date"] == d[0])].iloc[0])  # gap: 이벤트 아님
    got = sorted(zip(events["symbol"], events["date"].dt.strftime("%m-%d"), events["factor"].round(6), strict=True))
    assert got == [("A", "09-10", 0.2), ("D", "09-09", 0.5), ("D", "09-10", 2.0)]


def _orchestrate_fakes(monkeypatch, published: set[str]):
    import src.daily.price_ingest as mod

    days = {x: pd.Timestamp(x) for x in ("2026-09-03", "2026-09-04", "2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10", "2026-09-11")}
    krx = {
        "2026-09-08": [{"symbol": "000001", "close": 10000, "prev_close": 10000}, {"symbol": "000002", "close": 20000, "prev_close": 20000}, {"symbol": "000003", "close": 500, "prev_close": 500}],
        "2026-09-09": [{"symbol": "000001", "close": 10000, "prev_close": 10000}, {"symbol": "000002", "close": 21000, "prev_close": 20000}, {"symbol": "000003", "close": 510, "prev_close": 500}],
        "2026-09-10": [{"symbol": "000001", "close": 10500, "prev_close": 10000}, {"symbol": "000002", "close": 4300, "prev_close": 4200}, {"symbol": "000003", "close": 520, "prev_close": 510}],
    }
    calls: list[str] = []

    def _fetch(d, cfg, *, on_page=None):
        key = pd.Timestamp(d).strftime("%Y-%m-%d")
        calls.append(key)
        if key not in published:
            return pd.DataFrame(columns=list(mod.KRX_ROW_COLUMNS))
        return mod.normalize_krx_daily(_krx_raw(krx[key], bas_dd=pd.Timestamp(key).strftime("%Y%m%d")), pd.Timestamp(key))

    monkeypatch.setattr(mod, "fetch_krx_daily", _fetch)
    return mod, days, calls


def test_run_price_ingest_fills_new_date_stale_tail_and_new_listing(monkeypatch, tmp_path) -> None:
    # Given: panel ends 09-09; 000002 is stale since 09-07; 000003 is a new listing; KRX published 09-10 only as new
    path = tmp_path / "ph.parquet"
    mod, days, calls = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3)
                 + _panel_rows("000002", [days["2026-09-03"], days["2026-09-04"], days["2026-09-07"]], [20000.0] * 3, volume=100.0))

    # When
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    # Then: 09-11 unpublished stops the new-date loop; stale tail 09-08..09-09 is back-filled
    assert calls[:2] == ["2026-09-10", "2026-09-11"]
    assert report.ingested_dates == ["2026-09-08", "2026-09-09", "2026-09-10"]
    assert report.wrote is True and report.n_corporate_events == 1
    assert report.investor_sources == {"kis": 3}
    # Then: no symbol fails program on the default FakeKis fixture -> every program source is "kis"
    assert report.program_sources == {"kis": 3}
    out = pd.read_parquet(path)
    out["symbol"] = out["symbol"].astype(str)
    m = out.set_index(["symbol", "date"])
    # Then: 000001 keeps its stored rows, gains 09-10 only
    assert int((out["symbol"] == "000001").sum()) == 4
    # Then: 000002 split on 09-10 (base 4200 vs prior close 21000) -> history x0.2, volume x5
    assert m.loc[("000002", days["2026-09-03"]), "close"] == 4000
    assert m.loc[("000002", days["2026-09-03"]), "volume"] == 100
    assert m.loc[("000002", days["2026-09-09"]), "close"] == 4200
    assert int((out["symbol"] == "000003").sum()) == 3
    # Then: prev_close equals the prior close on every consecutive row; index columns from composites
    o = out.sort_values(["symbol", "date"])
    prior = o.groupby("symbol")["close"].shift(1)
    assert ((o["prev_close"].astype(float) - prior.astype(float)).abs().dropna() <= 0.5).all()
    kis = FakeKis()
    expect = kis._close("0001", days["2026-09-10"]) / kis._close("0001", days["2026-09-09"]) - 1.0
    assert m.loc[("000001", days["2026-09-10"]), "kospi_pct"] == pytest.approx(expect)
    assert m.loc[("000001", days["2026-09-10"]), "inst_netbuy"] == 100


def test_run_price_ingest_noop_when_unpublished_and_index_unchanged(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, calls = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"], days["2026-09-10"]], [10000.0] * 3))
    first = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))
    assert first.wrote is True and first.ingested_dates == []
    before = path.stat().st_mtime_ns

    # When: nothing new published and index columns already corrected
    second = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    # Then
    assert second.wrote is False and second.n_new_rows == 0
    assert path.stat().st_mtime_ns == before


def test_run_price_ingest_raises_when_past_trading_day_missing(monkeypatch, tmp_path) -> None:
    # Given: 000002 is stale since 09-07 but KRX has no rows for the past day 09-08
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10", "2026-09-09"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3)
                 + _panel_rows("000002", [days["2026-09-04"], days["2026-09-07"]], [20000.0] * 2))

    with pytest.raises(RuntimeError, match="no rows for past trading day 2026-09-08"):
        asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))


def test_run_price_ingest_builds_default_clients(monkeypatch, tmp_path) -> None:
    import src.api.kis.client as kis_mod
    import src.api.kiwoom.client as kiwoom_mod
    import src.api.toss.client as toss_mod

    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, set())
    _write_panel(path, _panel_rows("000001", [days["2026-09-09"], days["2026-09-10"]], [10000.0] * 2))
    built: list[str] = []
    monkeypatch.setattr(kis_mod, "KisApiClient", lambda *a, **k: built.append("kis") or FakeKis())
    monkeypatch.setattr(kiwoom_mod, "KiwoomApiClient", lambda *a, **k: built.append("kiwoom") or FakeKiwoom())
    monkeypatch.setattr(toss_mod, "TossApiClient", lambda *a, **k: built.append("toss") or FakeToss())

    # When: no clients and no KRX config injected (production call shape)
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path))

    # Then
    assert built == ["kis", "kiwoom", "toss"]
    assert report.ingested_dates == []


def test_run_price_ingest_missing_panel_raises(tmp_path) -> None:
    from src.daily.price_ingest import run_price_ingest

    with pytest.raises(FileNotFoundError, match="price_history not found"):
        asyncio.run(run_price_ingest(today=pd.Timestamp("2026-09-11"), path=tmp_path / "none.parquet", krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))


def test_main_runs_ingest_with_defaults(monkeypatch) -> None:
    import src.daily.price_ingest as mod
    import src.strategy.growth_shadow as growth_shadow
    import src.strategy.t1_attribution as t1_attribution

    seen = []

    async def _fake(**kwargs):
        seen.append(kwargs)
        return mod.IngestReport(ingested_dates=[], n_new_rows=0, n_corporate_events=0)

    monkeypatch.setattr(mod, "run_price_ingest", _fake)
    monkeypatch.setattr(mod, "record_run_outcome", lambda *a, **k: {})
    monkeypatch.setattr(growth_shadow, "run_growth_shadow", lambda: 0)
    monkeypatch.setattr(t1_attribution, "run_t1_attribution", lambda: 0)
    mod.main()
    assert [sorted(k) for k in seen] == [["on_outcome", "today"]]


def test_kca_price_ingest_service_runs_module() -> None:
    from tests.unit.deploy._rendered_units import rendered_unit_text

    content = rendered_unit_text("deploy/systemd/kca-price-ingest.service")
    assert "Type=oneshot" in content
    assert "docker run --rm" in content
    assert "src.daily.price_ingest" in content


def test_kca_price_ingest_timer_slots_avoid_decision_and_flow_windows() -> None:
    import re

    with open("deploy/systemd/kca-price-ingest.timer", encoding="utf-8") as f:
        content = f.read()
    slots = [(int(h), int(m)) for h, m in re.findall(r"OnCalendar=Mon\.\.Fri (\d{2}):(\d{2}):\d{2} Asia/Seoul", content)]
    # Then: morning ingest (08:30 D-1), late-KRX retries (09:30, 10:15), pre-collect safety net (11:30);
    # none in 15:00-15:45 or 08:55-09:10 (paper-exit)
    assert len(slots) == 4
    assert all(h < 12 for h, _ in slots)
    for h, m in slots:
        t = h * 60 + m
        assert not (15 * 60 <= t <= 15 * 60 + 45)
        assert not (8 * 60 + 55 <= t <= 9 * 60 + 10)
        assert t < 15 * 60 or t >= 20 * 60 + 30
    assert "Persistent=true" in content and "Unit=kca-price-ingest.service" in content


def test_parse_toss_program_rows_normalizes_and_raises() -> None:
    import pandas as pd
    import pytest

    from src.daily.price_ingest import VendorResponseError, parse_toss_program_rows

    ok = parse_toss_program_rows({"result": {"records": [
        {"date": "2026-09-10", "arbitrage": {"netBuyVolume": "3", "netBuyAmount": "617000000"}, "nonArbitrage": {"netBuyVolume": "4", "netBuyAmount": "617000000"}},
    ]}})
    assert ok.iloc[0]["program_netbuy"] == 1234.0
    assert ok.iloc[0]["date"] == pd.Timestamp("2026-09-10")

    empty = parse_toss_program_rows({"result": {"records": []}})
    assert list(empty.columns) == ["date", "program_netbuy"] and empty.empty

    with pytest.raises(VendorResponseError, match="Toss program-trades"):
        parse_toss_program_rows({"error": {"code": "invalid-request", "message": "bad symbol"}})

    with pytest.raises(VendorResponseError, match="amount field"):
        parse_toss_program_rows({"result": {"records": [
            {"date": "2026-09-10", "arbitrage": {"netBuyVolume": "3"}, "nonArbitrage": {"netBuyVolume": "4"}},
        ]}})


def test_fetch_symbol_flows_program_falls_back_to_toss_when_kis_fails() -> None:
    from src.daily.price_ingest import fetch_symbol_flows

    kis = FakeKis(fail_program={"000004"})
    toss = FakeToss()

    flows, inv_src, prg_src = asyncio.run(
        fetch_symbol_flows(kis, None, _Session(), "000004", "20260910", toss)
    )

    assert inv_src == "kis"
    assert prg_src == "toss"
    last = flows[flows["date"] == pd.Timestamp("2026-09-10")].iloc[0]
    assert last["program_netbuy"] == 11
    assert toss.calls == ["000004"]


def test_fetch_all_flows_uses_toss_program_fallback() -> None:
    from src.daily.price_ingest import fetch_all_flows

    kis = FakeKis(fail_program={"000004"})
    toss = FakeToss()

    flows, sources = asyncio.run(fetch_all_flows(kis, None, _Session(), ["000001", "000004"], "20260910", toss))

    assert sources["program"] == {"kis": 1, "toss": 1}
    assert toss.calls == ["000004"]


def test_assemble_new_rows_and_compute_flow_coverage() -> None:
    from src.daily.price_ingest import assemble_new_rows, compute_flow_coverage, normalize_krx_daily

    krx = normalize_krx_daily(_krx_raw([
        {"symbol": "A", "close": 110, "prev_close": 100, "volume": 10},
        {"symbol": "B", "close": 50, "prev_close": 50, "volume": 0},
        {"symbol": "C", "close": 20, "prev_close": 20, "volume": 5},
    ]), pd.Timestamp("2026-09-10"))
    flows = pd.DataFrame({
        "date": ["2026-09-10", "2026-09-10"], "symbol": ["A", "C"],
        "inst_netbuy": [1.0, np.nan], "foreign_netbuy": [2.0, 3.0], "program_netbuy": [0.0, np.nan],
    })

    rows = assemble_new_rows(krx, flows)

    assert rows.set_index("symbol").loc["A", "chg_ratio"] == pytest.approx(0.1)
    assert rows["daily_change_pct"].equals(rows["chg_ratio"])
    assert np.isnan(rows.set_index("symbol").loc["B", "inst_netbuy"])
    # Then: halted B (volume 0) is excluded; C lacks inst -> 1/2 traded rows covered
    assert compute_flow_coverage(rows, ("inst_netbuy", "foreign_netbuy")) == {"2026-09-10": 0.5}
    # Then: C also lacks program -> program coverage is computed independently
    assert compute_flow_coverage(rows, ("program_netbuy",)) == {"2026-09-10": 0.5}
    # Then: no traded rows -> empty mapping
    assert compute_flow_coverage(rows[rows["symbol"] == "B"], ("inst_netbuy",)) == {}


def test_plan_flow_repairs_selects_traded_gaps_inside_window() -> None:
    from src.daily.price_ingest import plan_flow_repairs

    d_old, d1, d2 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")
    rows = (
        _panel_rows("A", [d1, d2], [100.0, 100.0])
        + _panel_rows("B", [d_old, d2], [100.0, 100.0])
        + _panel_rows("C", [d2], [100.0], volume=0.0)
        + _panel_rows("D", [d1, d2], [100.0, 100.0])
    )
    panel = pd.DataFrame(rows)
    panel.loc[(panel["symbol"] == "A") & (panel["date"] == d2), "inst_netbuy"] = np.nan
    panel.loc[(panel["symbol"] == "B") & (panel["date"] == d_old), "program_netbuy"] = np.nan
    panel.loc[panel["symbol"] == "C", "foreign_netbuy"] = np.nan

    # When
    planned = plan_flow_repairs(panel, pd.Timestamp("2026-08-01"))

    # Then: A(창 안 결측) 만; B(창 밖), C(거래 없음), D(완전) 제외
    assert planned == ["A"]


def test_apply_flow_repairs_fills_only_null_cells() -> None:
    from src.daily.price_ingest import FLOW_COLUMNS, apply_flow_repairs

    d1, d2 = pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")
    panel = pd.DataFrame(_panel_rows("A", [d1, d2], [100.0, 100.0]))
    panel.loc[panel["date"] == d2, "inst_netbuy"] = np.nan
    flows = pd.DataFrame({
        "date": ["2026-09-09", "2026-09-10", "2026-09-10"],
        "symbol": ["A", "A", "Z"],
        "inst_netbuy": [3.0, 7.0, 1.0],
        "foreign_netbuy": [9.0, 9.0, 1.0],
        "program_netbuy": [np.nan, 4.0, 1.0],
    })

    # When
    repaired, n_filled = apply_flow_repairs(panel, flows)

    # Then
    m = repaired.set_index("date")
    assert n_filled == 1
    assert m.loc[d2, "inst_netbuy"] == 7.0
    assert m.loc[d1, "inst_netbuy"] == 1.0
    assert m.loc[d2, "foreign_netbuy"] == 1.0
    assert m.loc[d2, "program_netbuy"] == 1.0
    assert np.isnan(panel.loc[panel["date"] == d2, "inst_netbuy"]).all()
    assert len(repaired) == len(panel)
    empty = pd.DataFrame(columns=["date", "symbol", *FLOW_COLUMNS])
    same, n_none = apply_flow_repairs(panel, empty)
    assert n_none == 0 and same["inst_netbuy"].isna().sum() == 1


def test_run_price_ingest_writes_prices_and_degrades_on_low_flow_coverage(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    outcomes: list[tuple] = []

    # When: KIS and Kiwoom both fail investor flow for every symbol
    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(fail_investor={"000001", "000002", "000003"}), kiwoom=FakeKiwoom(fail={"000001", "000002", "000003"}),
        toss=FakeToss(), on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))

    # Then: 가격 행은 기록, 수급은 NaN 으로 정직하게 남김
    assert report.wrote is True
    assert report.ingested_dates == ["2026-09-10"]
    assert report.flow_shortfall == {"2026-09-10": 0.0}
    assert report.program_flow_shortfall == {}
    out = pd.read_parquet(path)
    out["symbol"] = out["symbol"].astype(str)
    new = out[out["date"] == days["2026-09-10"]].set_index("symbol")
    assert sorted(new.index) == ["000001", "000002", "000003"]
    assert float(new.loc["000001", "close"]) == 10500.0
    assert new["inst_netbuy"].isna().all()
    assert len(outcomes) == 1
    outcome, kw = outcomes[0]
    assert outcome == "DEGRADED"
    assert kw["run_date"] == "2026-09-11"
    assert kw["reason"] == "flow_coverage_below_min"
    assert kw["metrics"]["flow_shortfall"] == {"2026-09-10": 0.0}
    assert kw["metrics"]["n_new_rows"] == 3


def test_run_price_ingest_writes_prices_and_degrades_on_low_program_flow_coverage(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    outcomes: list[str] = []

    # When
    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(fail_program={"000001", "000002", "000003"}), kiwoom=FakeKiwoom(),
        toss=FakeToss(fail={"000001", "000002", "000003"}),
        on_outcome=lambda outcome, **kw: outcomes.append(outcome),
    ))

    # Then
    assert report.wrote is True
    assert report.flow_shortfall == {}
    assert report.program_flow_shortfall == {"2026-09-10": 0.0}
    out = pd.read_parquet(path)
    assert out.loc[out["date"] == days["2026-09-10"], "program_netbuy"].isna().all()
    assert out.loc[out["date"] == days["2026-09-10"], "inst_netbuy"].notna().all()
    assert outcomes == ["DEGRADED"]


def test_run_price_ingest_repairs_flow_gaps_without_new_dates(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, calls = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    rows = _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"], days["2026-09-10"]], [10000.0] * 3)
    rows[-1]["inst_netbuy"] = float("nan")
    _write_panel(path, rows)
    kiwoom = FakeKiwoom()
    outcomes: list[tuple] = []

    # When: 09-11 미게시(신규 날짜 없음), 09-10 기관 수급만 결측
    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=kiwoom, toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))

    # Then
    assert calls == ["2026-09-11"]
    assert report.ingested_dates == []
    assert report.n_flow_repaired == 1
    assert report.wrote is True
    assert report.flow_shortfall == {}
    out = pd.read_parquet(path).set_index("date")
    assert float(out.loc[days["2026-09-10"], "inst_netbuy"]) == 100.0
    assert float(out.loc[days["2026-09-09"], "inst_netbuy"]) == 1.0
    assert kiwoom.calls == []
    assert outcomes[0][0] == "OK"
    assert outcomes[0][1]["metrics"]["n_flow_repaired"] == 1


def test_price_ingest_main_wires_outcome_recorder(monkeypatch) -> None:
    from unittest.mock import Mock

    import src.daily.price_ingest as mod
    import src.strategy.growth_shadow as growth_shadow
    import src.strategy.t1_attribution as t1_attribution

    seen: list[dict] = []

    async def _fake(**kwargs):
        seen.append(kwargs)
        return mod.IngestReport(ingested_dates=[], n_new_rows=0, n_corporate_events=0)

    recorder = Mock(return_value={})
    monkeypatch.setattr(mod, "run_price_ingest", _fake)
    monkeypatch.setattr(mod, "record_run_outcome", recorder)
    monkeypatch.setattr(growth_shadow, "run_growth_shadow", lambda: 0)
    monkeypatch.setattr(t1_attribution, "run_t1_attribution", lambda: 0)

    # When
    mod.main()
    seen[0]["on_outcome"]("DEGRADED", run_date="2026-09-11", reason="flow_coverage_below_min", metrics={"n_new_rows": 3})

    # Then
    recorder.assert_called_once_with(
        "price_ingest", "DEGRADED", run_date="2026-09-11", reason="flow_coverage_below_min", metrics={"n_new_rows": 3}
    )


def test_merge_and_adjust_keeps_raw_volume_and_close_raw() -> None:
    import pandas as pd
    import pytest

    from src.daily.price_ingest import assemble_new_rows, merge_and_adjust, normalize_krx_daily

    d = [pd.Timestamp(x) for x in ("2026-09-08", "2026-09-09", "2026-09-10")]
    panel = pd.DataFrame(_panel_rows("A", d[:2], [10000.0, 10000.0], volume=1000.0)).assign(close_raw=10000.0)
    krx = normalize_krx_daily(_krx_raw([{"symbol": "A", "close": 2100, "prev_close": 2000, "volume": 5000}]), d[2])
    new = assemble_new_rows(krx, pd.DataFrame(columns=["date", "symbol", "inst_netbuy", "foreign_netbuy", "program_netbuy"]))

    # When
    merged, events, _changed = merge_and_adjust(panel, new, d)

    # Then
    m = merged.set_index("date")
    assert len(events) == 1 and events["factor"].iloc[0] == pytest.approx(0.2)
    assert m.loc[d[0], "close"] == pytest.approx(2000.0)
    assert m.loc[d[0], "volume"] == pytest.approx(1000.0)
    assert m.loc[d[0], "close_raw"] == pytest.approx(10000.0)
    assert m.loc[d[2], "close_raw"] == pytest.approx(2100.0)
    assert m.loc[d[2], "volume"] == pytest.approx(5000.0)


def test_price_ingest_main_runs_growth_shadow_then_t1_attribution_after_ingest(monkeypatch):
    import src.daily.price_ingest as price_ingest
    import src.strategy.growth_shadow as growth_shadow
    import src.strategy.t1_attribution as t1_attribution

    calls = []

    class _EmptyReport:
        ingested_dates: list[str] = []
        stale_panel: bool = False

    async def fake_ingest(**_kwargs):
        calls.append("ingest")
        return _EmptyReport()

    def fake_shadow():
        calls.append("shadow")
        return 0

    def fake_attribution():
        calls.append("attribution")
        return 0

    monkeypatch.setattr(price_ingest, "run_price_ingest", fake_ingest)
    monkeypatch.setattr(growth_shadow, "run_growth_shadow", fake_shadow)
    monkeypatch.setattr(t1_attribution, "run_t1_attribution", fake_attribution)

    # When
    price_ingest.main()

    # Then
    assert calls == ["ingest", "shadow", "attribution"]


def test_fetch_krx_daily_preserves_both_market_payloads(monkeypatch) -> None:
    """Both market originals are referenced."""
    import src.daily.price_ingest as mod

    kospi = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 99}], "KOSPI")
    kosdaq = _krx_raw([{"symbol": "900001", "close": 50, "prev_close": 50}], "KOSDAQ")
    seen: list[tuple] = []

    def _strict(ep, ymd, cfg, *, on_page=None):
        from datetime import datetime

        from src.data.capture_contracts import SEOUL

        payload = {"OutBlock_1": [{"ISU_CD": "x"}], "extra": ep}
        if on_page is not None:
            on_page(payload, {"endpoint": ep, "basDd": ymd}, datetime.now(SEOUL), datetime.now(SEOUL), 0, 0)
        return kospi if ep == mod.KRX_ENDPOINT_STK_DAILY else kosdaq

    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", _strict)
    out = mod.fetch_krx_daily(pd.Timestamp("2026-09-10"), cfg=object(), on_page=lambda *a: seen.append(a))

    assert sorted(out["symbol"]) == ["000001", "900001"]
    assert {m["endpoint"] for _, m, *_ in seen} == {mod.KRX_ENDPOINT_STK_DAILY, mod.KRX_ENDPOINT_KSQ_DAILY}
    assert all("extra" in (p or {}) for p, *_ in seen)


def test_fetch_krx_daily_partial_market_still_fails(monkeypatch) -> None:
    """Existing strict gate remains."""
    import src.daily.price_ingest as mod

    kospi = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 99}], "KOSPI")
    seen: list[str] = []

    def _strict(ep, ymd, cfg, *, on_page=None):
        from datetime import datetime

        from src.data.capture_contracts import SEOUL

        if on_page is not None:
            on_page({"OutBlock_1": []}, {"endpoint": ep}, datetime.now(SEOUL), datetime.now(SEOUL), 0, 0)
            seen.append(ep)
        return kospi if ep == mod.KRX_ENDPOINT_STK_DAILY else pd.DataFrame()

    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", _strict)
    with pytest.raises(RuntimeError, match="partial"):
        mod.fetch_krx_daily(pd.Timestamp("2026-09-10"), cfg=object(), on_page=lambda *a, **k: None)
    assert sorted(seen) == sorted([mod.KRX_ENDPOINT_STK_DAILY, mod.KRX_ENDPOINT_KSQ_DAILY])


def test_price_capture_root_respects_override(monkeypatch, tmp_path) -> None:
    """Capture root follows the configured override."""
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod.settings, "COLLECTION_ROOT", tmp_path / "cap")
    assert mod._capture_root() == tmp_path / "cap"
    monkeypatch.setattr(mod.settings, "COLLECTION_ROOT", None)
    assert mod._capture_root() == mod.settings.HISTORY_DIR / "capture"


def test_run_price_ingest_preserves_unadjusted_rows_before_adjustment(monkeypatch, tmp_path) -> None:
    """Original prices remain immutable."""
    import src.daily.price_ingest as mod

    path = tmp_path / "ph.parquet"
    mod_, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3)
                 + _panel_rows("000002", [days["2026-09-03"], days["2026-09-04"], days["2026-09-07"]], [20000.0] * 3, volume=100.0))
    monkeypatch.setattr(mod_, "_capture_root", lambda: tmp_path / "capture")

    report = asyncio.run(mod_.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
    ))

    assert report.n_corporate_events >= 1
    frames = list((tmp_path / "capture").rglob("PRICE-unadjusted.parquet"))
    assert len(frames) == 1
    raw = pd.read_parquet(frames[0])
    kept = raw[(raw["symbol"] == "000002") & (pd.to_datetime(raw["date"]) == days["2026-09-09"])]
    assert float(kept["close"].iloc[0]) == pytest.approx(21000.0)
    out = pd.read_parquet(path)
    adj = out[(out["symbol"].astype(str) == "000002") & (pd.to_datetime(out["date"]) == days["2026-09-09"])]
    assert float(adj["close"].iloc[0]) == pytest.approx(4200.0)
    assert list((tmp_path / "capture").rglob("PRICE-adjusted.parquet")) != []


def test_run_price_ingest_adjusted_evidence_excludes_untouched_history(monkeypatch, tmp_path) -> None:
    """실측: 2026-09-21 전체 패널(240MB+)을 그대로 발행해 64MB 아티팩트 상한을 초과,
    kca-price-ingest가 크래시했다. 무관한 과거 종목의 미변경 행은 evidence에서 빠져야 한다."""
    import src.daily.price_ingest as mod

    path = tmp_path / "ph.parquet"
    mod_, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    rows = _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3)
    for i in range(50):
        rows += _panel_rows(f"UNTOUCHED{i:02d}", [days["2026-09-07"]], [1000.0])
    _write_panel(path, rows)
    monkeypatch.setattr(mod_, "_capture_root", lambda: tmp_path / "capture")

    asyncio.run(mod_.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
    ))

    frames = list((tmp_path / "capture").rglob("PRICE-adjusted.parquet"))
    assert len(frames) == 1
    published = pd.read_parquet(frames[0])
    full_panel = pd.read_parquet(path)
    assert len(published) < len(full_panel)  # 전체 패널을 통째로 발행하지 않는다
    assert not (published["symbol"].astype(str).str.startswith("UNTOUCHED")).any()


def test_run_price_ingest_adjustment_failure_keeps_raw_evidence(monkeypatch, tmp_path) -> None:
    """Raw observations remain available."""
    import src.daily.price_ingest as mod

    path = tmp_path / "ph.parquet"
    mod_, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod_, "_capture_root", lambda: tmp_path / "capture")

    def _boom(panel, new_rows, trading_days):
        raise RuntimeError("adjust boom")

    monkeypatch.setattr(mod_, "merge_and_adjust", _boom)
    with pytest.raises(RuntimeError, match="adjust boom"):
        asyncio.run(mod_.run_price_ingest(
            today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        ))
    assert list((tmp_path / "capture").rglob("PRICE-unadjusted.parquet")) != []


def test_run_price_ingest_receipt_constrains_historical_use(tmp_path) -> None:
    """Availability is today's receipt."""
    import hashlib
    from datetime import date, datetime

    import src.daily.price_ingest as mod
    from src.data.capture_contracts import SEOUL, ArtifactRef
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "cap")
    observer = mod._price_page_observer(store, date(2020, 1, 2), "run-receipt")
    received = datetime(2026, 9, 17, 9, 0, 1, tzinfo=SEOUL)
    observer({"OutBlock_1": []}, {"endpoint": "stk", "basDd": "20200102"}, datetime(2026, 9, 17, 9, 0, tzinfo=SEOUL), received, 0, 0)
    observer(None, {"endpoint": "ksq", "basDd": "20200102"}, datetime(2026, 9, 17, 9, 0, tzinfo=SEOUL), received, 0, 1)
    files = sorted((tmp_path / "cap").rglob("*.json.zst"))
    assert len(files) == 2
    data = files[0].read_bytes()
    ref = ArtifactRef(path=str(files[0].relative_to(tmp_path / "cap")), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    envelope = store.read_artifact(ref)
    assert envelope["context"]["trading_date"] == "2020-01-02"
    assert envelope["received_at"].startswith("2026-09-17")
    assert envelope["source_published_at"] is None


def test_price_page_observer_sanitizes_raw_krx_endpoint_path(tmp_path) -> None:
    """실측 회귀: KRX_ENDPOINT_STK_DAILY 같은 실제 엔드포인트는 '/svc/apis/...' 형태라
    CaptureContext.endpoint의 path-safe 제약(슬래시 금지)을 위반해 ValidationError로
    price_ingest 전체가 크래시했다(2026-09-18 실측: kca-price-ingest 실패)."""
    import hashlib
    from datetime import date, datetime

    from src.backfill.altdata.krx_api import KRX_ENDPOINT_STK_DAILY
    from src.data.capture_contracts import SEOUL, ArtifactRef
    from src.data.capture_store import CaptureStore
    import src.daily.price_ingest as mod

    store = CaptureStore(tmp_path / "cap")
    observer = mod._price_page_observer(store, date(2026, 9, 18), "run-sanitize")

    observer(
        {"OutBlock_1": []}, {"endpoint": KRX_ENDPOINT_STK_DAILY, "basDd": "20260918"},
        datetime(2026, 9, 18, 20, 30, tzinfo=SEOUL), datetime(2026, 9, 18, 20, 30, 1, tzinfo=SEOUL), 0, 0,
    )

    files = sorted((tmp_path / "cap").rglob("*.json.zst"))
    assert len(files) == 1
    data = files[0].read_bytes()
    ref = ArtifactRef(path=str(files[0].relative_to(tmp_path / "cap")), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    envelope = store.read_artifact(ref)
    assert "/" not in envelope["context"]["endpoint"]
    assert envelope["context"]["endpoint"] == "svc-apis-sto-stk_bydd_trd"


def test_run_price_ingest_membership_is_observed_only(monkeypatch, tmp_path) -> None:
    """No inferred historical listing state."""
    import src.daily.price_ingest as mod

    path = tmp_path / "ph.parquet"
    mod_, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod_, "_capture_root", lambda: tmp_path / "capture")

    asyncio.run(mod_.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
    ))

    out = pd.read_parquet(path)
    out["symbol"] = out["symbol"].astype(str)
    new_dates = set(pd.to_datetime(out[out["symbol"] == "000003"]["date"]).dt.strftime("%Y-%m-%d"))
    assert new_dates and new_dates <= {"2026-09-08", "2026-09-09", "2026-09-10"}


def test_price_page_observer_capture_failure_propagates(tmp_path) -> None:
    """Durable observation failure surfaces."""
    from datetime import datetime

    import src.daily.price_ingest as mod
    from src.data.capture_contracts import SEOUL, RawCaptureError
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "cap")

    def _boom(response):
        raise OSError("disk full")

    store.append_response = _boom  # type: ignore[method-assign]
    observer = mod._price_page_observer(store, pd.Timestamp("2026-09-10").date(), "run-boom")
    with pytest.raises(RawCaptureError):
        observer({"a": 1}, {"endpoint": "stk"}, datetime.now(SEOUL), datetime.now(SEOUL), 0, 0)


def _day_rows(day: str, symbols: list[str], closes: dict[str, float] | None = None, volume: float = 1000.0) -> pd.DataFrame:
    vals = [float(closes[s]) if closes and s in closes else 100.0 for s in symbols]
    return pd.DataFrame({
        "date": pd.Timestamp(day), "symbol": symbols,
        "open": vals, "high": vals, "low": vals, "close": vals, "prev_close": vals,
        "volume": float(volume), "trade_value_100m": 50.0, "market_cap_100m": 1000.0, "market": "KOSPI",
    })


def test_validate_krx_daily_block_rejects_date_mismatch() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "005930", "close": 70000, "prev_close": 68000}], "KOSPI", bas_dd="20260909")

    with pytest.raises(KrxIntegrityError, match="BAS_DD") as exc:
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))
    assert "KOSPI" in str(exc.value) and "005930" in str(exc.value)


def test_normalize_krx_daily_rejects_missing_integrity_columns() -> None:
    from src.daily.price_ingest import normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 100}]).drop(columns=["FLUC_RT"])

    with pytest.raises(ValueError, match="FLUC_RT"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_rejects_zero_base() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 100}])
    raw.loc[:, "CMPPREVDD_PRC"] = raw["TDD_CLSPRC"]

    with pytest.raises(KrxIntegrityError, match="base"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_rejects_negative_base() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 90}])
    raw.loc[:, "CMPPREVDD_PRC"] = "150"

    with pytest.raises(KrxIntegrityError, match="base"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_rejects_non_positive_close() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 5000, "prev_close": 5000, "volume": 0}])
    raw.loc[:, "TDD_OPNPRC"] = "0"
    raw.loc[:, "TDD_HGPRC"] = "0"
    raw.loc[:, "TDD_LWPRC"] = "0"
    raw.loc[:, "TDD_CLSPRC"] = "0"

    with pytest.raises(KrxIntegrityError, match="close"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_rejects_fluc_rate_disagreement() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 4700, "prev_close": 3700}])
    raw.loc[:, "FLUC_RT"] = "370.0"

    with pytest.raises(KrxIntegrityError, match="cross-check"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))
    raw.loc[:, "FLUC_RT"] = "N/A"
    with pytest.raises(KrxIntegrityError, match="cross-check"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_tolerates_fluc_rate_rounding() -> None:
    from src.daily.price_ingest import normalize_krx_daily

    out = normalize_krx_daily(_krx_raw([{"symbol": "000001", "close": 4150, "prev_close": 4110}]), pd.Timestamp("2026-09-10"))

    assert out.iloc[0]["prev_close"] == 4110


def test_validate_krx_daily_block_rejects_traded_ohlc_inconsistency() -> None:
    from src.daily.price_ingest import KrxIntegrityError, normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 100, "prev_close": 100}])
    raw.loc[:, "TDD_HGPRC"] = "90"

    with pytest.raises(KrxIntegrityError, match="ohlc"):
        normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))


def test_validate_krx_daily_block_accepts_untraded_zero_ohlc_row() -> None:
    from src.daily.price_ingest import normalize_krx_daily

    raw = _krx_raw([{"symbol": "000001", "close": 5000, "prev_close": 5000, "volume": 0}])
    raw.loc[:, "TDD_OPNPRC"] = "0"
    raw.loc[:, "TDD_HGPRC"] = "0"
    raw.loc[:, "TDD_LWPRC"] = "0"

    out = normalize_krx_daily(raw, pd.Timestamp("2026-09-10"))

    assert out.iloc[0]["prev_close"] == 5000


def test_merge_and_adjust_applies_legit_reverse_split() -> None:
    from src.daily.price_ingest import merge_and_adjust, normalize_krx_daily

    d = [pd.Timestamp(x) for x in ("2026-09-08", "2026-09-09", "2026-09-10")]
    panel = pd.DataFrame(_panel_rows("A", d[:2], [2000.0, 2000.0]))
    new = normalize_krx_daily(_krx_raw([{"symbol": "A", "close": 10500, "prev_close": 10000, "volume": 5000}]), d[2])

    merged, events, _changed = merge_and_adjust(panel, new, d)

    assert len(events) == 1 and events["factor"].iloc[0] == pytest.approx(5.0)
    m = merged.set_index("date")
    assert m.loc[d[0], "close"] == pytest.approx(10000.0)
    assert m.loc[d[0], "close_raw"] == pytest.approx(2000.0)
    assert m.loc[d[0], "volume"] == pytest.approx(1000.0)
    assert m.loc[d[2], "close_raw"] == pytest.approx(10500.0)


def test_check_day_continuity_rejects_truncated_day() -> None:
    from src.daily.price_ingest import KrxIntegrityError, check_day_continuity

    syms = [f"S{i:03d}" for i in range(100)]
    prior = _day_rows("2026-09-09", syms)
    new = _day_rows("2026-09-10", syms[:90])

    with pytest.raises(KrxIntegrityError, match="row_ratio"):
        check_day_continuity(new, prior)


def test_check_day_continuity_rejects_stale_copy_day() -> None:
    from src.daily.price_ingest import KrxIntegrityError, check_day_continuity

    syms = [f"S{i:03d}" for i in range(100)]
    prior = _day_rows("2026-09-09", syms)
    new = _day_rows("2026-09-10", syms)

    with pytest.raises(KrxIntegrityError, match="stale_share"):
        check_day_continuity(new, prior)


def test_check_day_continuity_passes_normal_day() -> None:
    from src.daily.price_ingest import check_day_continuity

    syms = [f"S{i:04d}" for i in range(1000)]
    prior = _day_rows("2026-09-09", syms, {s: 100.0 + i for i, s in enumerate(syms)})
    bumped = {s: 101.0 + i for i, s in enumerate(syms[:998])}
    bumped[syms[0]] = 100.0
    new = _day_rows("2026-09-10", syms[:998], bumped)

    check_day_continuity(new, prior)


def test_run_price_ingest_integrity_failure_leaves_panel_untouched(monkeypatch, tmp_path) -> None:
    import hashlib

    import src.daily.price_ingest as mod

    path = tmp_path / "ph.parquet"
    days = {x: pd.Timestamp(x) for x in ("2026-09-08", "2026-09-09", "2026-09-10")}
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    def _strict(ep, ymd, cfg, *, on_page=None):
        if ep == mod.KRX_ENDPOINT_STK_DAILY:
            return _krx_raw([{"symbol": "000001", "close": 10500, "prev_close": 10000}], "KOSPI", bas_dd=ymd)
        frame = _krx_raw([{"symbol": "900001", "close": 50, "prev_close": 50}], "KOSDAQ", bas_dd=ymd)
        frame.loc[:, "BAS_DD"] = "20260909"
        return frame

    monkeypatch.setattr(mod, "fetch_krx_openapi_day_strict", _strict)
    outcomes: list = []

    with pytest.raises(mod.KrxIntegrityError):
        asyncio.run(mod.run_price_ingest(
            today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes.append(outcome),
        ))

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert "OK" not in outcomes


def test_check_day_continuity_skips_when_prior_empty() -> None:
    from src.daily.price_ingest import check_day_continuity

    new = _day_rows("2026-09-10", ["A", "B"])

    check_day_continuity(new, pd.DataFrame())


def test_check_day_continuity_skips_stale_check_without_common_traded_symbols() -> None:
    from src.daily.price_ingest import check_day_continuity

    prior = _day_rows("2026-09-09", [f"P{i:03d}" for i in range(100)])
    new = _day_rows("2026-09-10", [f"N{i:03d}" for i in range(100)])

    check_day_continuity(new, prior)


def test_parse_toss_program_fallback_never_mixes_units() -> None:
    import pytest

    from src.daily.price_ingest import VendorResponseError, parse_toss_program_rows

    with pytest.raises(VendorResponseError, match="amount field"):
        parse_toss_program_rows({"result": {"records": [
            {"date": "2026-09-10", "arbitrage": {"netBuyVolume": "1"}, "nonArbitrage": {"netBuyVolume": "2"}},
        ]}})


def test_parse_toss_program_fallback_scaled_to_krw_millions() -> None:
    from src.daily.price_ingest import parse_toss_program_rows

    out = parse_toss_program_rows({"result": {"records": [
        {"date": "2026-09-10", "arbitrage": {"netBuyAmount": "617000000"}, "nonArbitrage": {"netBuyAmount": "617000000"}},
    ]}})
    assert out.iloc[0]["program_netbuy"] == 1234.0


def test_parse_toss_program_skips_dateless_and_rejects_bad_legs() -> None:
    import pytest

    from src.daily.price_ingest import VendorResponseError, _toss_leg_amount, parse_toss_program_rows

    assert _toss_leg_amount(None) is None
    assert _toss_leg_amount({"netBuyAmount": "not-a-number"}) is None
    assert _toss_leg_amount({"netBuyAmount": "1,234,000"}) == 1234000.0
    out = parse_toss_program_rows({"result": {"records": [{"arbitrage": {"netBuyAmount": "1"}}]}})
    assert out.empty
    with pytest.raises(VendorResponseError, match="amount field"):
        parse_toss_program_rows({"result": {"records": [
            {"date": "2026-09-10", "arbitrage": None, "nonArbitrage": {"netBuyAmount": "1"}},
        ]}})
    with pytest.raises(VendorResponseError, match="amount field"):
        parse_toss_program_rows({"result": {"records": [
            {"date": "2026-09-10", "arbitrage": {"netBuyAmount": "bad"}, "nonArbitrage": {"netBuyAmount": "1"}},
        ]}})


def _closed_session_fn():
    from src.data.session_calendar import SessionDay, SessionKind

    def _resolve(trading_day):
        return SessionDay(trading_date=trading_day, kind=SessionKind.CLOSED, clock=None, provenance="test")

    return _resolve


def _synthetic_composite(periods=60, seed=7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-02", periods=periods)
    closes = 2500.0 * np.cumprod(1 + 0.004 * rng.standard_normal(periods))
    return days, [round(float(c), 2) for c in closes]


def test_compute_live_vkospi_matches_training_definition() -> None:
    from src.daily.price_ingest import compute_index_columns, compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[44]
    kospi = pd.DataFrame({"date": days, "close": closes})
    kosdaq = pd.DataFrame({"date": days, "close": [800.0 + i for i in range(len(days))]})
    train_val = compute_index_columns(kospi, kosdaq).set_index("date").loc[decision, "v_kospi"]
    past = pd.DataFrame({"date": days[:44], "close": closes[:44]})
    live_val = compute_live_vkospi(past, closes[44], decision, session_day_fn=_closed_session_fn())
    assert live_val == pytest.approx(train_val, rel=1e-12)


def test_compute_live_vkospi_ignores_future_closes() -> None:
    from src.daily.price_ingest import compute_index_columns, compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[44]
    rng = np.random.default_rng(99)
    shocked = list(closes)
    for i in range(45, len(shocked)):
        shocked[i] = round(shocked[i] * float(1 + 0.05 * rng.standard_normal()), 2)
    kospi = pd.DataFrame({"date": days, "close": shocked})
    kosdaq = pd.DataFrame({"date": days, "close": [800.0 + i for i in range(len(days))]})
    train_val = compute_index_columns(kospi, kosdaq).set_index("date").loc[decision, "v_kospi"]
    past = pd.DataFrame({"date": days[:44], "close": closes[:44]})
    live_val = compute_live_vkospi(past, closes[44], decision, session_day_fn=_closed_session_fn())
    assert train_val == pytest.approx(live_val, rel=1e-12)


def test_compute_live_vkospi_uses_population_std_over_window() -> None:
    from src.daily.price_ingest import compute_live_vkospi

    rets = np.array([0.012, -0.008, 0.005, -0.015, 0.02, -0.003, 0.009, -0.011, 0.004, 0.007,
                     -0.006, 0.013, -0.009, 0.002, -0.004, 0.011, -0.014, 0.006, 0.008, -0.002])
    closes = [100.0]
    for r in rets:
        closes.append(closes[-1] * float(np.exp(r)))
    days = pd.bdate_range("2026-03-02", periods=21)
    past = pd.DataFrame({"date": days[:20], "close": closes[:20]})
    got = compute_live_vkospi(past, closes[20], days[20], session_day_fn=_closed_session_fn())
    assert got == pytest.approx(float(np.std(rets, ddof=0) * np.sqrt(252.0) * 100.0), rel=1e-9)
    assert abs(got - float(np.std(rets, ddof=1) * np.sqrt(252.0) * 100.0)) > 1e-6


def test_compute_live_vkospi_rejects_non_past_rows() -> None:
    import pytest

    from src.daily.price_ingest import compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[44]
    bad = pd.DataFrame({"date": [*list(days[:44]), decision], "close": closes[:45]})
    with pytest.raises(ValueError, match="on/after decision_date"):
        compute_live_vkospi(bad, closes[44], decision, session_day_fn=_closed_session_fn())
    future = pd.DataFrame({"date": [*list(days[:44]), decision + pd.Timedelta(days=1)], "close": closes[:45]})
    with pytest.raises(ValueError, match="on/after decision_date"):
        compute_live_vkospi(future, closes[44], decision, session_day_fn=_closed_session_fn())


def test_compute_live_vkospi_window_boundary() -> None:
    import pytest

    from src.daily.price_ingest import VKOSPI_WINDOW, compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[VKOSPI_WINDOW]
    short = pd.DataFrame({"date": days[1:VKOSPI_WINDOW], "close": closes[1:VKOSPI_WINDOW]})
    assert len(short) == VKOSPI_WINDOW - 1
    with pytest.raises(ValueError, match="fewer than"):
        compute_live_vkospi(short, closes[VKOSPI_WINDOW], decision, session_day_fn=_closed_session_fn())
    exact = pd.DataFrame({"date": days[:VKOSPI_WINDOW], "close": closes[:VKOSPI_WINDOW]})
    got = compute_live_vkospi(exact, closes[VKOSPI_WINDOW], decision, session_day_fn=_closed_session_fn())
    assert np.isfinite(got) and got > 0


def test_compute_live_vkospi_rejects_invalid_live_level() -> None:
    import pytest

    from src.daily.price_ingest import compute_live_vkospi

    days, closes = _synthetic_composite()
    past = pd.DataFrame({"date": days[:44], "close": closes[:44]})
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="live_level"):
            compute_live_vkospi(past, bad, days[44], session_day_fn=_closed_session_fn())


def test_compute_live_vkospi_rejects_invalid_past_closes() -> None:
    import pytest

    from src.daily.price_ingest import compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[44]
    nan_close = pd.DataFrame({"date": days[:44], "close": [float("nan"), *closes[1:44]]})
    with pytest.raises(ValueError, match="non-finite close"):
        compute_live_vkospi(nan_close, closes[44], decision, session_day_fn=_closed_session_fn())
    zero_close = pd.DataFrame({"date": days[:44], "close": [0.0, *closes[1:44]]})
    with pytest.raises(ValueError, match="non-positive close"):
        compute_live_vkospi(zero_close, closes[44], decision, session_day_fn=_closed_session_fn())
    dup = pd.DataFrame({"date": [*list(days[:43]), days[42]], "close": closes[:44]})
    with pytest.raises(ValueError, match="duplicated dates"):
        compute_live_vkospi(dup, closes[44], decision, session_day_fn=_closed_session_fn())


def test_compute_live_vkospi_rejects_stale_history() -> None:
    import pytest

    from src.data.session_calendar import SessionDay, SessionKind
    from src.daily.price_ingest import compute_live_vkospi

    days = pd.bdate_range(end="2026-09-07", periods=25)
    closes = [round(float(c), 2) for c in 2600.0 * np.cumprod(1 + 0.003 * np.sin(np.arange(25)))]
    past = pd.DataFrame({"date": days, "close": closes})
    decision = pd.Timestamp("2026-09-09")
    live = closes[-1] * 1.001

    def _kinded(kind):
        def _resolve(trading_day):
            if trading_day.isoformat() == "2026-09-08":
                return SessionDay(trading_date=trading_day, kind=kind, clock=None, provenance="test")
            return SessionDay(trading_date=trading_day, kind=SessionKind.CLOSED, clock=None, provenance="test")

        return _resolve

    for stale in (SessionKind.STANDARD, SessionKind.SHIFTED, SessionKind.UNKNOWN):
        with pytest.raises(ValueError, match="stale history"):
            compute_live_vkospi(past, live, decision, session_day_fn=_kinded(stale))
    got = compute_live_vkospi(past, live, decision, session_day_fn=_kinded(SessionKind.CLOSED))
    assert np.isfinite(got) and got > 0


def test_fetch_live_vkospi_requests_past_composite_closes() -> None:
    from src.daily.price_ingest import compute_live_vkospi, fetch_live_vkospi

    decision = pd.Timestamp("2026-09-04")
    fake = FakeKis()
    calls: list[tuple] = []
    real = fake.get_market_index_history

    async def _spy(session, code, start, end):
        calls.append((code, start, end))
        return await real(session, code, start, end)

    fake.get_market_index_history = _spy
    level = round(fake._close("0001", decision) * 1.002, 2)
    got = asyncio.run(fetch_live_vkospi(fake, _Session(), decision, level))
    assert len(calls) == 1
    assert calls[0][0] == "0001"
    assert calls[0][2] == "20260903"
    start, end = pd.Timestamp(calls[0][1]), pd.Timestamp(calls[0][2])
    expected_past = pd.DataFrame({
        "date": [d for d in fake.calendar if start <= d <= end],
        "close": [fake._close("0001", d) for d in fake.calendar if start <= d <= end],
    })
    assert got == pytest.approx(compute_live_vkospi(expected_past, level, decision), rel=1e-12)


def test_fetch_live_vkospi_without_level_makes_no_vendor_call() -> None:
    import pytest

    from src.daily.price_ingest import fetch_live_vkospi

    fake = FakeKis()
    with pytest.raises(ValueError, match="live_level"):
        asyncio.run(fetch_live_vkospi(fake, _Session(), pd.Timestamp("2026-09-04"), None))
    assert fake.index_calls == 0


def test_fetch_live_vkospi_propagates_vendor_failure() -> None:
    import pytest

    from src.daily.price_ingest import fetch_live_vkospi

    fake = FakeKis(index_rt="1")
    with pytest.raises(RuntimeError, match="rt_cd"):
        asyncio.run(fetch_live_vkospi(fake, _Session(), pd.Timestamp("2026-09-04"), 2600.0))


def test_compute_live_vkospi_rejects_malformed_inputs() -> None:
    import pytest

    from src.daily.price_ingest import compute_live_vkospi

    days, closes = _synthetic_composite()
    decision = days[44]
    past = pd.DataFrame({"date": days[:44], "close": closes[:44]})
    for bad_level in ("not-a-number", None, object()):
        with pytest.raises(ValueError, match="live_level"):
            compute_live_vkospi(past, bad_level, decision, session_day_fn=_closed_session_fn())
    with pytest.raises(ValueError, match="past_closes"):
        compute_live_vkospi(None, closes[44], decision, session_day_fn=_closed_session_fn())
    with pytest.raises(ValueError, match="past_closes"):
        compute_live_vkospi([1.0, 2.0], closes[44], decision, session_day_fn=_closed_session_fn())
    with pytest.raises(ValueError, match="missing date/close"):
        compute_live_vkospi(pd.DataFrame({"date": days[:44]}), closes[44], decision, session_day_fn=_closed_session_fn())
    with pytest.raises(ValueError, match="fewer than"):
        compute_live_vkospi(
            pd.DataFrame(columns=["date", "close"]), closes[44], decision, session_day_fn=_closed_session_fn()
        )
    dateless = pd.DataFrame({"date": [*list(days[:43]), None], "close": closes[:44]})
    with pytest.raises(ValueError, match="unparsable date"):
        compute_live_vkospi(dateless, closes[44], decision, session_day_fn=_closed_session_fn())


def test_compute_live_vkospi_rejects_degenerate_flat_history() -> None:
    import pytest

    from src.daily.price_ingest import compute_live_vkospi

    days = pd.bdate_range("2026-04-01", periods=25)
    flat = pd.DataFrame({"date": days[:24], "close": [2500.0] * 24})
    with pytest.raises(ValueError, match="non-finite or non-positive"):
        compute_live_vkospi(flat, 2500.0, days[24], session_day_fn=_closed_session_fn())


def _hold_price_sidecar(path):
    import contextlib
    import fcntl

    from src.utils.file_lock import sidecar_lock_path

    @contextlib.contextmanager
    def _guard():
        lock_path = sidecar_lock_path(path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder = open(lock_path, "w")  # noqa: PTH123, SIM115 - lock held across the block
        try:
            fcntl.flock(holder, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(holder, fcntl.LOCK_UN)
            holder.close()

    return _guard()


def test_run_price_ingest_refuses_when_price_history_locked(monkeypatch, tmp_path) -> None:
    import pytest

    mod, days, calls = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3))
    before = path.read_bytes()

    from src.data.io_utils import StoreLockTimeoutError

    with (
        _hold_price_sidecar(path),
        pytest.raises(StoreLockTimeoutError),
    ):
        asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    assert calls == []
    assert path.read_bytes() == before


def test_run_price_ingest_holds_lock_through_write(monkeypatch, tmp_path) -> None:
    import errno
    import fcntl
    import os
    from pathlib import Path

    import src.daily.price_ingest as mod
    from src.utils.file_lock import sidecar_lock_path

    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"], days["2026-09-08"], days["2026-09-09"]], [10000.0] * 3)
                 + _panel_rows("000002", [days["2026-09-03"], days["2026-09-04"], days["2026-09-07"]], [20000.0] * 3, volume=100.0))
    real_write = mod.write_price_history_parquet
    state: dict = {}

    def _probing_write(df, target, *args, **kwargs):
        lock_path = sidecar_lock_path(Path(target))
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    raise
                state["contended"] = True
            else:
                state["contended"] = False
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return real_write(df, target, *args, **kwargs)

    monkeypatch.setattr(mod, "write_price_history_parquet", _probing_write)

    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    assert report.wrote is True
    assert state.get("contended") is True
    assert not sidecar_lock_path(path).exists()
    probe = os.open(sidecar_lock_path(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe, fcntl.LOCK_UN)
    finally:
        os.close(probe)
        sidecar_lock_path(path).unlink(missing_ok=True)


def test_fetch_symbol_flows_page_arguments_pinned() -> None:
    from src.daily.price_ingest import fetch_symbol_flows

    class _RecordingKis(FakeKis):
        def __init__(self):
            super().__init__(fail_investor={"000002"})
            self.investor_calls: list[tuple] = []
            self.program_calls: list[tuple] = []

        async def get_investor_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            self.investor_calls.append((code, cursor_ymd, market_div_code))
            return await super().get_investor_trade_daily_page(session, code, cursor_ymd, market_div_code=market_div_code)

        async def get_program_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            self.program_calls.append((code, cursor_ymd, market_div_code))
            return await super().get_program_trade_daily_page(session, code, cursor_ymd, market_div_code=market_div_code)

    class _RecordingKiwoom(FakeKiwoom):
        def __init__(self):
            super().__init__()
            self.seen: list[tuple] = []

        async def get_investor_institution_daily(self, session, code, base_ymd):
            self.seen.append((code, base_ymd))
            return await super().get_investor_institution_daily(session, code, base_ymd)

    kis, kiwoom = _RecordingKis(), _RecordingKiwoom()
    asyncio.run(fetch_symbol_flows(kis, kiwoom, _Session(), "000002", "20260910"))
    assert kis.investor_calls == [("000002", "20260910", "J")]
    assert kis.program_calls == [("000002", "20260910", "J")]
    assert kiwoom.seen == [("000002", "20260910")]


def test_fetch_symbol_flows_rt_cd_9_triggers_fallback() -> None:
    from src.daily.price_ingest import fetch_symbol_flows

    class _Rt9Kis:
        async def get_investor_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            return {"rt_cd": "9", "msg1": "네트워크 연결 실패: x"}

        async def get_program_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            return {"rt_cd": "9", "msg1": "네트워크 연결 실패: x"}

    flows, inv_src, prg_src = asyncio.run(
        fetch_symbol_flows(_Rt9Kis(), FakeKiwoom(), _Session(), "000001", "20260910", FakeToss())
    )
    assert (inv_src, prg_src) == ("kiwoom", "toss")
    assert not flows.empty


def test_fetch_symbol_flows_kis_pair_fetched_concurrently() -> None:
    import asyncio as _asyncio

    from src.daily.price_ingest import fetch_symbol_flows

    release = _asyncio.Event()

    class _GatedKis(FakeKis):
        async def get_investor_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            await _asyncio.wait_for(release.wait(), timeout=1.0)
            return await super().get_investor_trade_daily_page(session, code, cursor_ymd, market_div_code=market_div_code)

        async def get_program_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            release.set()
            return await super().get_program_trade_daily_page(session, code, cursor_ymd, market_div_code=market_div_code)

    flows, inv_src, prg_src = _asyncio.run(
        _asyncio.wait_for(fetch_symbol_flows(_GatedKis(), FakeKiwoom(), _Session(), "000001", "20260910"), timeout=1.0)
    )
    assert (inv_src, prg_src) == ("kis", "kis")
    assert not flows.empty


def test_fetch_symbol_flows_kis_exception_propagates() -> None:
    from src.daily.price_ingest import fetch_symbol_flows

    class _BoomKis(FakeKis):
        async def get_program_trade_daily_page(self, session, code, cursor_ymd, *, market_div_code="J"):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(fetch_symbol_flows(_BoomKis(), FakeKiwoom(), _Session(), "000001", "20260910"))


def _patch_main_side_jobs(monkeypatch, mod, ingested):
    import src.strategy.growth_shadow as growth_shadow
    import src.strategy.t1_attribution as t1_attribution

    async def _fake(**kwargs):
        return mod.IngestReport(ingested_dates=list(ingested), n_new_rows=0, n_corporate_events=0)

    monkeypatch.setattr(mod, "run_price_ingest", _fake)
    monkeypatch.setattr(mod, "record_run_outcome", lambda *a, **k: {})
    monkeypatch.setattr(growth_shadow, "run_growth_shadow", lambda: 0)
    monkeypatch.setattr(t1_attribution, "run_t1_attribution", lambda: 0)


def test_main_heals_classification_gaps_after_fresh_dates(monkeypatch, tmp_path) -> None:
    import src.daily.price_ingest as mod
    import src.daily.security_classification as sc

    ph_path = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-08", "2026-09-09", "2026-09-10"])}).to_parquet(ph_path)
    monkeypatch.setattr(mod.settings, "PRICE_HISTORY_PARQUET_PATH", ph_path)
    _patch_main_side_jobs(monkeypatch, mod, ["2026-09-10"])
    monkeypatch.setattr(sc, "classification_gap_dates", lambda calendar: [pd.Timestamp("2026-09-09"), pd.Timestamp("2026-09-10")])
    calls: list[list[pd.Timestamp]] = []
    monkeypatch.setattr(sc, "run_security_classification_ingest", lambda dates: calls.append(list(dates)) or {})

    mod.main()

    assert calls == [[pd.Timestamp("2026-09-10")], [pd.Timestamp("2026-09-09")]]


def test_main_gap_repair_failure_is_deferred_not_raised(monkeypatch, tmp_path, caplog) -> None:
    import logging

    import src.daily.price_ingest as mod
    import src.daily.security_classification as sc

    ph_path = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-08", "2026-09-09"])}).to_parquet(ph_path)
    monkeypatch.setattr(mod.settings, "PRICE_HISTORY_PARQUET_PATH", ph_path)
    _patch_main_side_jobs(monkeypatch, mod, [])
    monkeypatch.setattr(sc, "classification_gap_dates", lambda calendar: [pd.Timestamp("2026-09-09")])

    def _boom(dates):
        raise RuntimeError("KRX classification missing for price-confirmed date")

    monkeypatch.setattr(sc, "run_security_classification_ingest", _boom)

    with caplog.at_level(logging.WARNING, logger=mod.logger.name):
        mod.main()

    assert any("status=DEFERRED" in r.getMessage() for r in caplog.records)


def _closed_session_day(trading_date, **_kw):
    from src.data.session_calendar import SessionDay, SessionKind

    return SessionDay(trading_date=trading_date, kind=SessionKind.CLOSED, clock=None, provenance="test")


def _standard_session_day(trading_date, **_kw):
    from datetime import datetime

    from src.data.session_calendar import SessionDay, SessionKind
    from src.data.capture_contracts import SessionClock
    from zoneinfo import ZoneInfo

    day = trading_date if hasattr(trading_date, "year") else datetime.fromisoformat(str(trading_date)).date()
    return SessionDay(trading_date=day, kind=SessionKind.STANDARD, clock=SessionClock.standard(day), provenance="test")


def test_run_price_ingest_holiday_zero_rows_is_skipped(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"], days["2026-09-10"]], [10000.0] * 3))
    monkeypatch.setattr(mod, "resolve_session_day", _closed_session_day)
    outcomes: list[tuple] = []

    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))

    assert report.n_new_rows == 0
    assert report.flow_shortfall == {} and report.program_flow_shortfall == {}
    assert len(outcomes) == 1 and outcomes[0][0] == "SKIPPED"
    assert outcomes[0][1]["reason"] == "non_trading_day"
    assert outcomes[0][1]["metrics"]["n_new_rows"] == 0


def test_run_price_ingest_trading_zero_rows_stays_ok(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"], days["2026-09-10"]], [10000.0] * 3))
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    outcomes: list[tuple] = []

    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))

    assert report.n_new_rows == 0
    assert len(outcomes) == 1 and outcomes[0][0] == "OK"


def test_run_price_ingest_holiday_with_rows_stays_ok(monkeypatch, tmp_path) -> None:
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-08", "2026-09-09", "2026-09-10"})
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _closed_session_day)
    outcomes: list[tuple] = []

    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))

    assert report.n_new_rows > 0
    assert len(outcomes) == 1 and outcomes[0][0] == "OK"


def _closed_unknown_session_day(closed: set[str], unknown: set[str]):
    from src.data.session_calendar import SessionDay, SessionKind

    def _resolve(trading_date, **_kw):
        key = pd.Timestamp(trading_date).strftime("%Y-%m-%d")
        if key in unknown:
            return SessionDay(trading_date=pd.Timestamp(trading_date).date(), kind=SessionKind.UNKNOWN, clock=None, provenance="test")
        if key in closed:
            return SessionDay(trading_date=pd.Timestamp(trading_date).date(), kind=SessionKind.CLOSED, clock=None, provenance="test")
        return _standard_session_day(trading_date)

    return _resolve


def test_expected_panel_date_monday_returns_friday(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    assert mod.expected_panel_date(pd.Timestamp("2026-09-14 08:30:00")) == pd.Timestamp("2026-09-11")


def test_expected_panel_date_ignores_time_of_day(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    assert mod.expected_panel_date(pd.Timestamp("2026-09-14 00:00")) == pd.Timestamp("2026-09-11")
    assert mod.expected_panel_date(pd.Timestamp("2026-09-14 08:30")) == pd.Timestamp("2026-09-11")
    assert mod.expected_panel_date(pd.Timestamp("2026-09-14 11:30")) == pd.Timestamp("2026-09-11")


def test_expected_panel_date_skips_holidays(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _closed_unknown_session_day({"2026-09-15"}, set()))
    assert mod.expected_panel_date(pd.Timestamp("2026-09-16 11:30")) == pd.Timestamp("2026-09-14")


def test_expected_panel_date_closed_run_day_is_none(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _closed_unknown_session_day({"2026-09-15"}, set()))
    assert mod.expected_panel_date(pd.Timestamp("2026-09-15 11:30")) is None


def test_expected_panel_date_weekend_is_none() -> None:
    import src.daily.price_ingest as mod

    assert mod.expected_panel_date(pd.Timestamp("2026-09-12 11:30")) is None


def test_expected_panel_date_unknown_in_walkback_is_none(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _closed_unknown_session_day(set(), {"2026-09-10"}))
    assert mod.expected_panel_date(pd.Timestamp("2026-09-11 11:30")) is None


def test_expected_panel_date_never_returns_run_day(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    result = mod.expected_panel_date(pd.Timestamp("2026-09-14 23:59:59"))
    assert result is not None and result < pd.Timestamp("2026-09-14")


def test_expected_panel_date_accepts_aware_kst(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    naive = mod.expected_panel_date(pd.Timestamp("2026-09-14 08:30"))
    aware = mod.expected_panel_date(pd.Timestamp("2026-09-14 08:30", tz="Asia/Seoul"))
    assert aware == naive == pd.Timestamp("2026-09-11")


def _stale_panel_setup(monkeypatch, tmp_path, *, published):
    path = tmp_path / "ph.parquet"
    mod, days, _ = _orchestrate_fakes(monkeypatch, published)
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    return mod, days, path


def test_morning_stale_panel_is_ok_with_pending_retry_info(monkeypatch, tmp_path, caplog) -> None:
    import logging

    mod, _, path = _stale_panel_setup(monkeypatch, tmp_path, published=set())
    outcomes: list[tuple] = []
    with caplog.at_level(logging.INFO, logger=mod.logger.name):
        report = asyncio.run(mod.run_price_ingest(
            today=pd.Timestamp("2026-09-11 08:30"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
        ))
    assert len(outcomes) == 1 and outcomes[0][0] == "OK" and outcomes[0][1]["reason"] == ""
    assert any("stale_panel_pending_retry" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert not any("stale_panel" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert report.stale_panel is True
    assert outcomes[0][1]["metrics"]["stale_panel"] is True


def test_late_stale_panel_is_degraded(monkeypatch, tmp_path, caplog) -> None:
    import logging

    mod, _, path = _stale_panel_setup(monkeypatch, tmp_path, published=set())
    outcomes: list[tuple] = []
    with caplog.at_level(logging.INFO, logger=mod.logger.name):
        report = asyncio.run(mod.run_price_ingest(
            today=pd.Timestamp("2026-09-11 11:30"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
        ))
    assert len(outcomes) == 1 and outcomes[0][0] == "DEGRADED" and outcomes[0][1]["reason"] == "stale_panel"
    assert outcomes[0][1]["metrics"]["panel_max_date"] == "2026-09-09"
    assert outcomes[0][1]["metrics"]["expected_panel_date"] == "2026-09-10"
    assert any("reason=stale_panel" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert report.panel_max_date == "2026-09-09" and report.stale_panel is True


def test_alert_boundary_is_inclusive(monkeypatch, tmp_path) -> None:
    from src.config.market_session import PRICE_INGEST_STALE_ALERT_FROM_HHMMSS

    assert PRICE_INGEST_STALE_ALERT_FROM_HHMMSS == "110000"
    mod, _, path = _stale_panel_setup(monkeypatch, tmp_path, published=set())
    outcomes: list[tuple] = []
    asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11 11:00:00"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))
    assert outcomes[0][0] == "DEGRADED" and outcomes[0][1]["reason"] == "stale_panel"
    mod2, _, path2 = _stale_panel_setup(monkeypatch, tmp_path, published=set())
    before: list[tuple] = []
    asyncio.run(mod2.run_price_ingest(
        today=pd.Timestamp("2026-09-11 10:59:59"), path=path2, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: before.append((outcome, kw)),
    ))
    assert before[0][0] == "OK"


def test_late_fresh_panel_is_ok(monkeypatch, tmp_path, caplog) -> None:
    import logging

    mod, days, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    outcomes: list[tuple] = []
    with caplog.at_level(logging.INFO, logger=mod.logger.name):
        report = asyncio.run(mod.run_price_ingest(
            today=pd.Timestamp("2026-09-11 11:30"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
        ))
    assert outcomes[0][0] == "OK"
    assert report.panel_max_date == "2026-09-10" and report.stale_panel is False
    assert not any("stale_panel" in r.getMessage() for r in caplog.records)


def _shortfall_stale_setup(monkeypatch, tmp_path):
    mod, days, _ = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    rows = _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2)
    rows[-1]["inst_netbuy"] = float("nan")
    rows[-1]["foreign_netbuy"] = float("nan")
    _write_panel(path, rows)
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    return mod, days, path


def test_late_stale_outranks_flow_shortfall(monkeypatch, tmp_path) -> None:
    mod, _, path = _shortfall_stale_setup(monkeypatch, tmp_path)
    outcomes: list[tuple] = []
    asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11 11:30"), path=path, krx_cfg=object(),
        kis=FakeKis(fail_investor={"000001"}), kiwoom=FakeKiwoom(fail={"000001"}), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))
    assert outcomes[0][0] == "DEGRADED" and outcomes[0][1]["reason"] == "stale_panel"
    assert outcomes[0][1]["metrics"]["flow_shortfall"]


def test_morning_stale_keeps_flow_shortfall_reason(monkeypatch, tmp_path) -> None:
    mod, _, path = _shortfall_stale_setup(monkeypatch, tmp_path)
    outcomes: list[tuple] = []
    asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11 08:30"), path=path, krx_cfg=object(),
        kis=FakeKis(fail_investor={"000001"}), kiwoom=FakeKiwoom(fail={"000001"}), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))
    assert outcomes[0][0] == "DEGRADED" and outcomes[0][1]["reason"] == "flow_coverage_below_min"


def test_holiday_run_never_alerts_stale(monkeypatch, tmp_path, caplog) -> None:
    import logging

    mod, days, _ = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _closed_session_day)
    with caplog.at_level(logging.INFO, logger=mod.logger.name):
        outcomes: list[tuple] = []
        asyncio.run(mod.run_price_ingest(
            today=pd.Timestamp("2026-09-11 11:30"), path=path, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
        ))
    assert outcomes[0][1]["reason"] != "stale_panel"
    assert not any("stale_panel" in r.getMessage() for r in caplog.records)
    assert outcomes[0][0] == "SKIPPED" and outcomes[0][1]["reason"] == "non_trading_day"
    caplog.clear()
    mod2, days2, _ = _orchestrate_fakes(monkeypatch, {"2026-09-10"})
    path2 = tmp_path / "ph2.parquet"
    _write_panel(path2, _panel_rows("000001", [days2["2026-09-08"], days2["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod2, "resolve_session_day", _closed_session_day)
    with caplog.at_level(logging.INFO, logger=mod2.logger.name):
        outcomes2: list[tuple] = []
        asyncio.run(mod2.run_price_ingest(
            today=pd.Timestamp("2026-09-11 11:30"), path=path2, krx_cfg=object(),
            kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
            on_outcome=lambda outcome, **kw: outcomes2.append((outcome, kw)),
        ))
    assert outcomes2[0][0] == "OK"
    assert not any("stale_panel" in r.getMessage() for r in caplog.records)


def test_midnight_today_never_alerts(monkeypatch, tmp_path) -> None:
    mod, days, _ = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    outcomes: list[tuple] = []
    asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))
    assert outcomes[0][0] == "OK"


def test_run_price_ingest_accepts_aware_today(monkeypatch, tmp_path) -> None:
    mod, days, _ = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-08"], days["2026-09-09"]], [10000.0] * 2))
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    outcomes: list[tuple] = []
    report = asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp("2026-09-11 11:30", tz="Asia/Seoul"), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))
    assert outcomes[0][0] == "DEGRADED" and outcomes[0][1]["reason"] == "stale_panel"
    assert report.stale_panel is True


@pytest.fixture(autouse=True)
def _isolated_research_root(monkeypatch, tmp_path):
    monkeypatch.setattr(research_store, "settings", SimpleNamespace(HISTORY_DIR=tmp_path / "history"))




def _broker_day(iso: str, rows: list[tuple[str, float, float, float]]) -> None:
    """Write one broker day: rows of (symbol, close, prev_close, volume); OHL equal to close (traded)."""
    from src.daily.broker_panel import BROKER_PANEL_DATASET, BROKER_VOLUME_DATASET

    day = pd.Timestamp(iso)
    panel = pd.DataFrame([{
        "date": day, "symbol": sym, "market": "KOSPI", "open": c, "high": c, "low": c, "close": c,
        "prev_close": p, "market_cap_100m": 1000.0, "panel_status": "CONFIRMED", "base_agree": True,
    } for sym, c, p, _v in rows])
    volume = pd.DataFrame([{"date": day, "symbol": sym, "volume": v, "trade_value_100m": 50.0} for sym, _c, _p, v in rows])
    research_store.write_research_partition(panel, BROKER_PANEL_DATASET, iso, overwrite=False)
    research_store.write_research_partition(volume, BROKER_VOLUME_DATASET, iso, overwrite=False)


def _validation(iso: str, verdict: str) -> None:
    from src.config.broker_source import BROKER_KRX_VALIDATION_DATASET

    frame = pd.DataFrame([{"date": pd.Timestamp(iso), "verdict": verdict, "reasons": ""}])
    research_store.write_research_partition(frame, BROKER_KRX_VALIDATION_DATASET, iso, overwrite=False)


@pytest.fixture
def _broker_from_september(monkeypatch):
    from datetime import date

    import src.daily.broker_rows as broker_rows

    monkeypatch.setattr(broker_rows, "BROKER_PRICE_SOURCE_FIRST_DATE", date(2026, 9, 1))


@pytest.mark.usefixtures("_broker_from_september")
def test_broker_date_uses_broker_rows_no_krx(monkeypatch, tmp_path) -> None:
    # Given: the latest validation passed; the panel ends 09-07; broker captures exist for 09-08..09-10
    import src.daily.price_ingest as mod

    _validation("2026-09-07", "PASS")
    for iso, close in (("2026-09-08", 10100.0), ("2026-09-09", 10200.0), ("2026-09-10", 10300.0)):
        _broker_day(iso, [("000001", close, close - 100.0, 1200.0)])
    _mod, days, calls = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"]], [10000.0], volume=1000.0))

    # When
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    # Then: KRX is never called and the broker rows are appended
    assert calls == []
    assert report.ingested_dates == ["2026-09-08", "2026-09-09", "2026-09-10"]
    assert report.sources == {"2026-09-08": "broker", "2026-09-09": "broker", "2026-09-10": "broker"}
    out = pd.read_parquet(path)
    assert out.loc[out["date"] == pd.Timestamp("2026-09-10"), "close"].tolist() == [10300.0]


@pytest.mark.usefixtures("_broker_from_september")
def test_broker_rows_absent_is_unpublished(monkeypatch, tmp_path) -> None:
    # Given: broker active by validation, but no broker partitions for the new dates
    import src.daily.price_ingest as mod

    _validation("2026-09-07", "PASS")
    mod, days, calls = _orchestrate_fakes(monkeypatch, {"2026-09-08"})
    monkeypatch.setattr(mod, "resolve_session_day", _standard_session_day)
    # Given: KIS recovery is attempted for the missing past day but also has no bars
    recovered: list[pd.Timestamp] = []

    async def _no_bars(**kwargs):
        recovered.append(kwargs["trade_date"])
        return pd.DataFrame(columns=list(mod.KRX_ROW_COLUMNS))

    monkeypatch.setattr(mod, "recover_daily_rows", _no_bars)
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"]], [10000.0], volume=1000.0))
    outcomes: list[tuple[str, dict]] = []

    # When: before the stale-alert time, then after it
    early = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11 10:00"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom(), on_outcome=lambda o, **kw: outcomes.append((o, kw))))
    late = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11 12:00"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom(), on_outcome=lambda o, **kw: outcomes.append((o, kw))))

    # Then: no KRX call, recovery attempted for the missing day, nothing appended, stale semantics unchanged
    assert calls == []
    assert recovered and recovered[0] == pd.Timestamp("2026-09-08")
    assert early.ingested_dates == [] and late.ingested_dates == []
    assert late.stale_panel is True
    assert outcomes[-1][0] == "DEGRADED" and outcomes[-1][1]["reason"] == "stale_panel"


@pytest.mark.usefixtures("_broker_from_september")
def test_inactive_validation_uses_krx(monkeypatch, tmp_path) -> None:
    # Given: the latest validation failed, so the broker source is inactive
    import src.daily.price_ingest as mod

    _validation("2026-09-07", "FAIL")
    _broker_day("2026-09-08", [("000001", 10100.0, 10000.0, 1200.0)])
    published = {"2026-09-08"}
    _mod, days, calls = _orchestrate_fakes(monkeypatch, published)
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"]], [9000.0], volume=1000.0))

    # When
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    # Then: KRX is fetched as before and the source is recorded as krx
    assert calls == ["2026-09-08", "2026-09-09"]
    assert report.sources == {"2026-09-08": "krx"}


@pytest.mark.usefixtures("_broker_from_september")
def test_broker_base_back_adjusts_like_krx(monkeypatch, tmp_path) -> None:
    # Given: stored close 1000 on 09-07; the broker base for 09-08 is 500 (a 2-for-1 event, both vendors agree)
    import src.daily.price_ingest as mod

    _validation("2026-09-07", "PASS")
    _broker_day("2026-09-08", [("000001", 500.0, 500.0, 1200.0)])
    _mod, days, _calls = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-04"], days["2026-09-07"]], [1000.0, 1000.0], volume=1000.0))

    # When
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-08"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))

    # Then: the stored history is back-adjusted by 0.5 and one corporate event is recorded
    out = pd.read_parquet(path)
    out["date"] = pd.to_datetime(out["date"])
    assert out.loc[out["date"] == pd.Timestamp("2026-09-07"), "close"].tolist() == [500.0]
    assert report.n_corporate_events == 1


@pytest.mark.usefixtures("_broker_from_september")
def test_broker_row_ratio_guard_applies(monkeypatch, tmp_path) -> None:
    # Given: the prior day has two symbols but the broker day has only one eligible row (ratio 0.5)
    import src.daily.price_ingest as mod
    from src.daily.price_ingest import KrxIntegrityError

    _validation("2026-09-07", "PASS")
    _broker_day("2026-09-08", [("000001", 10100.0, 10000.0, 1200.0)])
    _mod, days, _calls = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"]], [10000.0], volume=1000.0)
                 + _panel_rows("000002", [days["2026-09-07"]], [20000.0], volume=1000.0))

    # When / Then: the same continuity guard that protects KRX rejects the broker day
    with pytest.raises(KrxIntegrityError, match="row_ratio"):
        asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-08"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom()))


def _krx_timeout_setup(monkeypatch, tmp_path, exc: Exception):
    mod, days, path = _stale_panel_setup(monkeypatch, tmp_path, published=set())

    def _fail(d, cfg, *, on_page=None):
        raise exc

    monkeypatch.setattr(mod, "fetch_krx_daily", _fail)
    return mod, path


def _ingest_at(mod, path, when: str, outcomes: list[tuple]):
    return asyncio.run(mod.run_price_ingest(
        today=pd.Timestamp(when), path=path, krx_cfg=object(),
        kis=FakeKis(), kiwoom=FakeKiwoom(), toss=FakeToss(),
        on_outcome=lambda outcome, **kw: outcomes.append((outcome, kw)),
    ))


def test_krx_upstream_failure_before_deadline_is_deferred_as_unpublished(monkeypatch, tmp_path) -> None:
    mod, path = _krx_timeout_setup(monkeypatch, tmp_path, RuntimeError("krx http_status=unknown (all retries failed)"))
    outcomes: list[tuple] = []

    report = _ingest_at(mod, path, "2026-09-11 10:15", outcomes)

    assert report.stale_panel is True and report.ingested_dates == []
    assert outcomes[0][0] == "OK"


def test_krx_upstream_failure_at_deadline_still_raises(monkeypatch, tmp_path) -> None:
    mod, path = _krx_timeout_setup(monkeypatch, tmp_path, RuntimeError("krx http_status=unknown (all retries failed)"))

    with pytest.raises(RuntimeError, match="all retries failed"):
        _ingest_at(mod, path, "2026-09-11 11:00:00", [])


def test_krx_integrity_error_is_never_deferred(monkeypatch, tmp_path) -> None:
    import src.daily.price_ingest as mod

    mod, path = _krx_timeout_setup(monkeypatch, tmp_path, mod.KrxIntegrityError("bad block"))

    with pytest.raises(mod.KrxIntegrityError):
        _ingest_at(mod, path, "2026-09-11 08:30", [])


@pytest.mark.parametrize(("clock", "stale", "expect_exit"), [
    ("08:30:00", True, 75),
    ("10:59:59", True, 75),
    ("11:30:00", True, None),
    ("08:30:00", False, None),
])
def test_main_exits_deferred_only_when_stale_before_deadline(monkeypatch, tmp_path, clock, stale, expect_exit) -> None:
    import src.daily.price_ingest as mod

    _patch_main_side_jobs(monkeypatch, mod, [])

    async def _fake(**kwargs):
        return mod.IngestReport(ingested_dates=[], n_new_rows=0, n_corporate_events=0, stale_panel=stale)

    monkeypatch.setattr(mod, "run_price_ingest", _fake)
    monkeypatch.setattr(mod.settings, "PRICE_HISTORY_PARQUET_PATH", tmp_path / "absent.parquet")

    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp(f"2026-09-11 {clock}"))
    if expect_exit is None:
        mod.main()
    else:
        with pytest.raises(SystemExit) as info:
            mod.main()
        assert info.value.code == expect_exit


def test_main_failure_records_stale_at_the_failure_clock_and_reraises(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    async def _boom(**kwargs):
        raise RuntimeError("krx http_status=unknown (all retries failed)")

    seen: list[pd.Timestamp] = []
    monkeypatch.setattr(mod, "run_price_ingest", _boom)
    monkeypatch.setattr(mod, "_kst_now", lambda: pd.Timestamp("2026-09-11 11:30"))
    monkeypatch.setattr(mod, "record_stale_after_failure", lambda run_at, **kw: seen.append(run_at) or True)

    with pytest.raises(RuntimeError, match="all retries failed"):
        mod.main()
    assert seen == [pd.Timestamp("2026-09-11 11:30")]


def test_merge_and_adjust_marks_only_new_date_symbol_pairs() -> None:
    from src.daily.price_ingest import merge_and_adjust

    d = [pd.Timestamp(x) for x in ("2026-09-07", "2026-09-08", "2026-09-09", "2026-09-10")]
    panel = pd.DataFrame(
        _panel_rows("A", d[:3], [10000.0, 10000.0, 10000.0])
        + _panel_rows("B", d, [3000.0, 3000.0, 3000.0, 3000.0])
    )
    new = pd.DataFrame([
        {"date": d[3], "symbol": "A", "open": 2100.0, "high": 2100.0, "low": 2100.0, "close": 2100.0, "prev_close": 2000.0, "volume": 5000.0},
    ])
    new["date"] = new["date"].astype("datetime64[s]")

    merged, _events, changed = merge_and_adjust(panel, new, d)

    flags = pd.Series(changed.to_numpy(), index=pd.MultiIndex.from_arrays([merged["symbol"], merged["date"]]))
    assert flags.loc[("A", d[3])]
    assert not flags.loc["B"].any()
    assert flags.loc[("A", d[0])]


def _recovery_rows(day: str) -> pd.DataFrame:
    import src.daily.price_ingest as mod

    return pd.DataFrame(
        [{"date": pd.Timestamp(day), "symbol": "005930", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
          "prev_close": 1.0, "volume": 1.0, "trade_value_100m": 1.0, "market_cap_100m": 1.0, "market": "KOSPI"}],
        columns=list(mod.KRX_ROW_COLUMNS),
    )


def _recovery_fakes(monkeypatch, mod, *, broker_active: bool, broker_rows: pd.DataFrame | None = None):
    calls: dict[str, list] = {"recover": [], "krx": []}

    async def _recover(**kwargs):
        calls["recover"].append(kwargs["trade_date"])
        return _recovery_rows(kwargs["trade_date"].strftime("%Y-%m-%d"))

    def _krx(trade_date, cfg, *, on_page=None):
        calls["krx"].append(pd.Timestamp(trade_date).strftime("%Y-%m-%d"))
        return _recovery_rows(pd.Timestamp(trade_date).strftime("%Y-%m-%d"))

    monkeypatch.setattr(mod, "recover_daily_rows", _recover)
    monkeypatch.setattr(mod, "fetch_krx_daily", _krx)
    monkeypatch.setattr(mod, "broker_source_active", lambda d, r: broker_active)
    empty = pd.DataFrame(columns=list(mod.KRX_ROW_COLUMNS))
    monkeypatch.setattr(mod, "load_broker_rows", lambda d: (empty if broker_rows is None else broker_rows, {"absent": 1}))
    return calls


def _run_rows_or_recovery(mod, trade: str, run: str, prior: pd.DataFrame):
    return asyncio.run(
        mod._rows_or_recovery(
            pd.Timestamp(trade), pd.Timestamp(run), object(), lambda *a: None,
            kis=object(), session=object(), get_ls=lambda: object(), prior=prior,
        )
    )


def test_after_cutoff_old_tail_never_calls_krx(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    # Given: run day after the validation period and a stale tail before the broker start date
    calls = _recovery_fakes(monkeypatch, mod, broker_active=False)
    # When
    rows, source = _run_rows_or_recovery(mod, "2026-12-10", "2027-01-04", _recovery_rows("2026-12-09"))
    # Then: recovered from KIS, KRX untouched
    assert source == "kis_recovery"
    assert calls["krx"] == []
    assert calls["recover"] == [pd.Timestamp("2026-12-10")]
    assert len(rows) == 1


def test_missed_broker_day_recovers_past_day(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    calls = _recovery_fakes(monkeypatch, mod, broker_active=True)
    rows, source = _run_rows_or_recovery(mod, "2026-12-22", "2026-12-23", _recovery_rows("2026-12-21"))
    assert source == "kis_recovery"
    assert calls["krx"] == []
    assert calls["recover"] == [pd.Timestamp("2026-12-22")]


def test_partial_broker_capture_recovers(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    # Given: broker rows cover 1 of 2 prior symbols (below the 0.97 floor)
    prior = pd.concat([_recovery_rows("2026-12-21"), _recovery_rows("2026-12-21").assign(symbol="000660")])
    partial = _recovery_rows("2026-12-22")
    calls = _recovery_fakes(monkeypatch, mod, broker_active=True, broker_rows=partial)
    rows, source = _run_rows_or_recovery(mod, "2026-12-22", "2026-12-23", prior)
    assert source == "kis_recovery"
    assert calls["recover"] == [pd.Timestamp("2026-12-22")]


def test_today_missing_broker_keeps_empty_result(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    calls = _recovery_fakes(monkeypatch, mod, broker_active=True)
    rows, source = _run_rows_or_recovery(mod, "2026-12-23", "2026-12-23", _recovery_rows("2026-12-22"))
    assert source == "broker"
    assert rows.empty
    assert calls["recover"] == []


def test_december_validation_fallback_uses_krx(monkeypatch) -> None:
    import src.daily.price_ingest as mod

    # Given: run day inside the validation period and a fallback verdict (broker not active)
    calls = _recovery_fakes(monkeypatch, mod, broker_active=False)
    rows, source = _run_rows_or_recovery(mod, "2026-12-23", "2026-12-23", _recovery_rows("2026-12-22"))
    assert source == "krx"
    assert calls["krx"] == ["2026-12-23"]
    assert calls["recover"] == []


@pytest.mark.usefixtures("_broker_from_september")
def test_missed_day_recovers_and_later_days_continue(monkeypatch, tmp_path) -> None:
    # Given: validation passed; 09-08 has no broker capture, 09-09 and 09-10 do
    import src.daily.price_ingest as mod

    _validation("2026-09-07", "PASS")
    for iso, close in (("2026-09-09", 10200.0), ("2026-09-10", 10300.0)):
        _broker_day(iso, [("000001", close, close - 100.0, 1200.0)])
    _mod, days, calls = _orchestrate_fakes(monkeypatch, set())
    path = tmp_path / "ph.parquet"
    _write_panel(path, _panel_rows("000001", [days["2026-09-07"]], [10000.0], volume=1000.0))
    recovered: list[pd.Timestamp] = []

    async def _kis_day(**kwargs):
        recovered.append(kwargs["trade_date"])
        return pd.DataFrame([{
            "date": kwargs["trade_date"], "symbol": "000001", "open": 10100.0, "high": 10100.0, "low": 10100.0,
            "close": 10100.0, "prev_close": 10000.0, "volume": 1200.0, "trade_value_100m": 50.0,
            "market_cap_100m": 1000.0, "market": "KOSPI",
        }], columns=list(mod.KRX_ROW_COLUMNS))

    monkeypatch.setattr(mod, "recover_daily_rows", _kis_day)

    # When
    report = asyncio.run(mod.run_price_ingest(today=pd.Timestamp("2026-09-11"), path=path, krx_cfg=object(), kis=FakeKis(), kiwoom=FakeKiwoom(), ls=object()))

    # Then: the missed day is recovered from KIS, later days stay on the broker, KRX is never called
    assert calls == []
    assert recovered == [pd.Timestamp("2026-09-08")]
    assert report.ingested_dates == ["2026-09-08", "2026-09-09", "2026-09-10"]
    assert report.sources == {"2026-09-08": "kis_recovery", "2026-09-09": "broker", "2026-09-10": "broker"}
