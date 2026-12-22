"""KIS-sourced price recovery invariants: unit parsing, universe, coverage floor and request shape."""
from __future__ import annotations

import asyncio
from typing import Any

import aiohttp
import numpy as np
import pandas as pd
import pytest

from src.api.kis.client import KisApiClient
from src.daily.price_ingest import merge_and_adjust
from src.daily.price_recovery import parse_kis_daily_bar, recover_daily_rows
from src.data.price_rows import KRX_ROW_COLUMNS

DAY = pd.Timestamp("2026-12-22")
YMD = "20261222"


def _bar(**overrides: Any) -> dict[str, Any]:
    item = {
        "stck_bsop_date": YMD,
        "stck_clpr": "10000",
        "stck_oprc": "9500",
        "stck_hgpr": "10100",
        "stck_lwpr": "9400",
        "acml_vol": "1000",
        "acml_tr_pbmn": "10000000000",
        "prdy_vrss": "200",
        "prdy_vrss_sign": "2",
    }
    item.update(overrides)
    return item


def _body(item: dict[str, Any] | None = None, shares: str = "1000000") -> dict[str, Any]:
    return {"rt_cd": "0", "output1": {"lstn_stcn": shares}, "output2": [_bar() if item is None else item]}


def _parse(body: dict[str, Any], market: str = "KOSPI") -> dict[str, Any] | None:
    return parse_kis_daily_bar(body, symbol="005930", market=market, trade_date=DAY)


def test_parses_units_and_base() -> None:
    row = _parse(_body())
    assert row is not None
    assert list(row) == list(KRX_ROW_COLUMNS)
    assert row["close"] == pytest.approx(10000.0)
    assert row["prev_close"] == pytest.approx(9800.0)
    assert row["volume"] == pytest.approx(1000.0)
    assert row["trade_value_100m"] == pytest.approx(100.0)
    assert row["market_cap_100m"] == pytest.approx(100.0)
    assert row["market"] == "KOSPI"


def test_parse_marks_down_move_from_sign_code() -> None:
    row = _parse(_body(_bar(prdy_vrss="200", prdy_vrss_sign="5")))
    assert row is not None and row["prev_close"] == pytest.approx(10200.0)


def test_rejects_other_session_date() -> None:
    assert _parse({"rt_cd": "0", "output2": [_bar(stck_bsop_date="20261221")]}) is None


def test_rejects_inconsistent_ohlc() -> None:
    assert _parse(_body(_bar(stck_hgpr="9900"))) is None
    assert _parse(_body(_bar(stck_lwpr="0"))) is None


def test_rejects_non_positive_close_and_base() -> None:
    assert _parse(_body(_bar(stck_clpr="0"))) is None
    assert _parse(_body(_bar(prdy_vrss="10000"))) is None  # base 0


def test_zero_volume_row_kept() -> None:
    row = _parse(_body(_bar(acml_vol="0", stck_oprc="10000", stck_hgpr="10000", stck_lwpr="10000", acml_tr_pbmn="0")))
    assert row is not None and row["volume"] == 0.0


def test_zero_volume_ohl_is_zero() -> None:
    row = _parse(_body(_bar(acml_vol="0", stck_oprc="10000", stck_hgpr="10000", stck_lwpr="10000")))
    assert row is not None
    assert (row["open"], row["high"], row["low"]) == (0.0, 0.0, 0.0)
    assert row["close"] == pytest.approx(10000.0)


def test_market_cap_nan_without_shares() -> None:
    row = _parse(_body(shares="0"))
    assert row is not None and np.isnan(row["market_cap_100m"])


def test_reverse_split_without_marker_is_applied() -> None:
    # Given: KIS base 3615 (close 4695 - change 1080) against a stored previous close of 599, no vendor marker
    body = _body(_bar(stck_clpr="4695", prdy_vrss="1080", prdy_vrss_sign="2", stck_oprc="4695", stck_hgpr="4695", stck_lwpr="4695"))
    row = _parse(body)
    assert row is not None and row["prev_close"] == pytest.approx(3615.0)
    # When: merged onto a stored panel whose previous session closes at 599
    prev_day = pd.Timestamp("2026-12-21")
    panel = pd.DataFrame(
        [{"date": prev_day, "symbol": "005930", "open": 599.0, "high": 599.0, "low": 599.0, "close": 599.0,
          "prev_close": 600.0, "volume": 100.0, "trade_value_100m": 1.0, "market_cap_100m": 1.0, "market": "KOSPI"}]
    )
    merged, events, _ = merge_and_adjust(panel, pd.DataFrame([row]), [prev_day, DAY])
    # Then: the earlier row is scaled by 3615 / 599
    assert merged.loc[merged["date"] == prev_day, "close"].iloc[0] == pytest.approx(599.0 * 3615.0 / 599.0)
    assert len(events) == 1


class _FakeLs:
    def __init__(self, master: list[dict[str, Any]]) -> None:
        self.master = master

    async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
        return self.master


class _FakeKis:
    def __init__(self, bars: dict[str, dict[str, Any]]) -> None:
        self.bars = bars
        self.requested: list[str] = []

    async def get_unadjusted_daily_bar(self, session: Any, symbol: str, day: str) -> dict[str, Any]:
        self.requested.append(symbol)
        return self.bars.get(symbol, {"rt_cd": "0", "output2": []})


def _master_row(code: str, gubun: str = "1", etf: str = "0", group: str = "01") -> dict[str, str]:
    return {"shcode": code, "gubun": gubun, "etfgubun": etf, "bu12gubun": group}


def _prior(symbols: list[tuple[str, str]], close: float = 10000.0) -> pd.DataFrame:
    return pd.DataFrame(
        [{"date": pd.Timestamp("2026-12-21"), "symbol": s, "market": m, "close": close} for s, m in symbols]
    )


def _recover(kis: Any, ls: Any, prior: pd.DataFrame) -> pd.DataFrame:
    return asyncio.run(
        recover_daily_rows(kis=kis, ls=ls, session=object(), trade_date=DAY, prior=prior)
    )


def test_universe_filters_etf_and_other_groups() -> None:
    master = [
        _master_row("005930"),
        _master_row("035720", gubun="2"),
        _master_row("069500", etf="1"),
        _master_row("900000", gubun="9"),
        _master_row("111111", group="99"),
    ]
    kis = _FakeKis({"005930": _body(), "035720": _body(), "069500": _body(), "900000": _body(), "111111": _body()})
    out = _recover(kis, _FakeLs(master), prior=_prior([]))
    assert sorted(kis.requested) == ["005930", "035720"]
    assert sorted(out["symbol"]) == ["005930", "035720"]


def test_delisted_symbol_from_prior_is_fetched() -> None:
    # Given: 000999 is no longer in the LS master but is in the previous session's rows
    master = [_master_row("005930")]
    kis = _FakeKis({"005930": _body(), "000999": _body(_bar())})
    out = _recover(kis, _FakeLs(master), prior=_prior([("000999", "KOSDAQ")]))
    assert set(kis.requested) == {"005930", "000999"}
    assert set(out["symbol"]) == {"005930", "000999"}
    assert out.loc[out["symbol"] == "000999", "market"].iloc[0] == "KOSDAQ"


def test_one_market_empty_raises() -> None:
    master = [_master_row("005930")]
    with pytest.raises(RuntimeError, match="no row for a market"):
        _recover(_FakeKis({"005930": _body()}), _FakeLs(master), prior=_prior([]))


def test_low_coverage_raises() -> None:
    master = [_master_row(f"0000{i:02d}", gubun="1" if i % 2 else "2") for i in range(10)]
    prior = _prior([(f"0000{i:02d}", "KOSPI" if i % 2 else "KOSDAQ") for i in range(10)])
    kis = _FakeKis({f"0000{i:02d}": _body() for i in range(5)})
    with pytest.raises(RuntimeError, match="below row floor"):
        _recover(kis, _FakeLs(master), prior=prior)


def test_rejected_and_no_bar_symbols_are_skipped_not_raised() -> None:
    master = [_master_row("005930"), _master_row("000660", gubun="2"), _master_row("035720", gubun="2")]
    kis = _FakeKis({
        "005930": _body(),
        "000660": {"rt_cd": "1", "msg1": "boom"},
        "035720": _body(),
    })
    out = _recover(kis, _FakeLs(master), prior=_prior([]))
    assert sorted(out["symbol"]) == ["005930", "035720"]


class _Resp:
    status = 200

    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    async def json(self) -> dict[str, Any]:
        return self._body


class _Ctx:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    async def __aenter__(self) -> _Resp:
        return _Resp(self._body)

    async def __aexit__(self, *_: object) -> bool:
        return False


def test_request_is_krx_only() -> None:
    # Given: an empty reply; When: one recovery bar request
    client = KisApiClient(app_key="k-recovery", app_secret="s")
    client.token = "T"
    calls: list[dict[str, Any]] = []

    def _get(url: str, **kwargs: Any) -> _Ctx:
        calls.append({"url": url, **kwargs})
        return _Ctx({"rt_cd": "0", "output2": []})

    class _Session:
        get = staticmethod(_get)

    out = asyncio.run(client.get_unadjusted_daily_bar(_Session(), "005930", YMD))  # type: ignore[arg-type]
    # Then: exactly one request, division J, unadjusted, single-day bounds, no fallback
    assert out == {"rt_cd": "0", "output2": []}
    assert len(calls) == 1
    params = calls[0]["params"]
    assert params["fid_cond_mrkt_div_code"] == "J"
    assert params["fid_org_adj_prc"] == "1"
    assert params["fid_period_div_code"] == "D"
    assert params["fid_input_date_1"] == params["fid_input_date_2"] == YMD
    assert client._market_div_cache == {}


def test_unparseable_numbers_and_unsigned_change_are_handled() -> None:
    assert _parse(_body(_bar(stck_clpr="abc"))) is None
    assert _parse(_body(_bar(acml_vol="-1"))) is None
    # Unsigned change with no sign code keeps the vendor value as signed: base = 10000 + 200
    row = _parse(_body(_bar(prdy_vrss="-200", prdy_vrss_sign="")))
    assert row is not None and row["prev_close"] == pytest.approx(10200.0)


def test_output1_list_shape_supplies_shares() -> None:
    body = _body()
    body["output1"] = [{"lstn_stcn": "2000000"}]
    row = _parse(body)
    assert row is not None and row["market_cap_100m"] == pytest.approx(200.0)
    body["output1"] = []
    row = _parse(body)
    assert row is not None and np.isnan(row["market_cap_100m"])


def test_inconsistent_ohlc_symbol_is_rejected_not_raised() -> None:
    master = [_master_row("005930"), _master_row("035720", gubun="2"), _master_row("091990", gubun="2")]
    kis = _FakeKis({"005930": _body(), "035720": _body(_bar(stck_hgpr="9000")), "091990": _body()})
    out = _recover(kis, _FakeLs(master), prior=_prior([]))
    assert sorted(out["symbol"]) == ["005930", "091990"]


def test_transport_failure_raises_runtime_error() -> None:
    import aiohttp

    class _BrokenKis:
        async def get_unadjusted_daily_bar(self, session: Any, symbol: str, day: str) -> dict[str, Any]:
            raise aiohttp.ClientError("connection reset")

    master = [_master_row("005930")]
    with pytest.raises(RuntimeError, match="transport failed"):
        _recover(_BrokenKis(), _FakeLs(master), prior=_prior([]))


def test_client_failure_body_aborts_recovery() -> None:
    # Given: the KIS client reports exhausted retries as rt_cd "9" for one of many symbols
    kis = _FakeKis({"005930": _body(), "035720": {"rt_cd": "9", "msg1": "retry exhausted"}})
    master = [_master_row("005930"), _master_row("035720", gubun="2")]
    with pytest.raises(RuntimeError, match="after retries"):
        _recover(kis, _FakeLs(master), prior=_prior([]))


def test_known_symbol_keeps_previous_session_market() -> None:
    # Given: a symbol that moved to KOSPI after the recovered day
    kis = _FakeKis({"005930": _body(), "035720": _body()})
    master = [_master_row("005930"), _master_row("035720", gubun="1")]
    out = _recover(kis, _FakeLs(master), prior=_prior([("035720", "KOSDAQ")]))
    assert out.set_index("symbol").loc["035720", "market"] == "KOSDAQ"


def test_ls_transport_failure_is_deferrable() -> None:
    class _DownLs:
        async def get_stock_master(self, session: Any) -> list[dict[str, Any]]:
            raise aiohttp.ClientError("down")

    with pytest.raises(RuntimeError, match="LS stock master"):
        _recover(_FakeKis({}), _DownLs(), prior=_prior([]))
