"""Top-K history feature unit tests."""
from __future__ import annotations

def _panel(n_days: int = 90, symbols: tuple[str, ...] = ("000001", "000002"), seed: int = 3):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    rows = []
    for s in symbols:
        close = 10000.0
        for d in dates:
            prev = close
            close = float(round(prev * (1.0 + rng.normal(0.003, 0.03)), 0))
            op = float(round(prev * (1.0 + rng.normal(0.0, 0.01)), 0))
            rows.append({
                "date": d, "symbol": s, "open": op, "close": close, "prev_close": prev,
                "volume": float(rng.integers(10_000, 50_000)),
                "inst_netbuy": float(rng.normal(0.0, 1e7)), "foreign_netbuy": float(rng.normal(0.0, 1e7)),
            })
    return pd.DataFrame(rows)


def test_compute_topk_history_features_uses_only_past_rows() -> None:
    import numpy as np
    import pandas as pd

    from src.ml.topk_history_features import TOPK_HISTORY_FEATURE_COLS, compute_topk_history_features

    # Given: a panel and a copy whose rows after the cutoff are scrambled
    panel = _panel()
    cutoff = pd.Timestamp(sorted(panel["date"].unique())[70])
    future = panel["date"] > cutoff
    scrambled = panel.copy()
    scrambled.loc[future, ["open", "close", "prev_close", "volume", "inst_netbuy", "foreign_netbuy"]] *= 3.7

    # When
    a = compute_topk_history_features(panel)
    b = compute_topk_history_features(scrambled)

    # Then: every feature on or before the cutoff is identical (no look-ahead)
    ka = a[a["date"] <= cutoff].set_index(["date", "symbol"])[list(TOPK_HISTORY_FEATURE_COLS)]
    kb = b[b["date"] <= cutoff].set_index(["date", "symbol"])[list(TOPK_HISTORY_FEATURE_COLS)].loc[ka.index]
    assert np.allclose(ka.to_numpy(), kb.to_numpy(), equal_nan=True)
    assert set(a.columns) == {"date", "symbol", *TOPK_HISTORY_FEATURE_COLS}
    assert len(a) == len(panel)


def test_compute_topk_history_features_matches_hand_computed_windows() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: one symbol, 12 days with known closes/opens
    dates = pd.bdate_range("2025-03-03", periods=12)
    closes = [100.0, 102.0, 101.0, 105.0, 104.0, 108.0, 107.0, 110.0, 109.0, 112.0, 111.0, 115.0]
    prevs = [99.0, *closes[:-1]]
    opens = [p * 1.01 for p in prevs]
    panel = pd.DataFrame({
        "date": dates, "symbol": "000777", "open": opens, "close": closes, "prev_close": prevs,
        "volume": 1000.0, "inst_netbuy": 5000.0, "foreign_netbuy": -2000.0,
    })

    # When
    out = compute_topk_history_features(panel).set_index("date")

    # Then: f_ret5 at day 7 is the log-return sum over days 2..6 (window [t-5, t-1])
    lr = np.log(np.array(closes) / np.array(prevs))
    assert out["f_ret5"].iloc[7] == pytest.approx(lr[2:7].sum())
    # Then: min_periods = max(3, w // 2) -> f_ret5 needs 3 lagged obs, f_ret20 needs 10
    assert np.isnan(out["f_ret5"].iloc[2])
    assert out["f_ret5"].iloc[3] == pytest.approx(lr[0:3].sum())
    assert np.isnan(out["f_ret20"].iloc[9])
    assert out["f_ret20"].iloc[10] == pytest.approx(lr[0:10].sum())
    # Then: f_gap is today's open over prev_close, known at decision time
    assert out["f_gap"].to_numpy() == pytest.approx(np.full(12, 0.01))
    # Then: 5-day flow is net-buy KRW over traded value KRW, excluding today (window [t-5, t-1])
    assert out["f_inst_cum5"].iloc[6] == pytest.approx(5 * 5000.0 / sum(c * 1000.0 for c in closes[1:6]))
    # Then: dist_high60 needs 20 observations, so a 12-day history yields NaN
    assert out["f_dist_high60"].isna().all()


def test_compute_topk_history_features_upnext_needs_three_prior_up_days() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: up days (+5%) on days 1, 3, 5; next-day gaps on days 2, 4, 6 are 1%, 2%, 3%
    dates = pd.bdate_range("2025-04-01", periods=8)
    chg = [0.0, 0.05, 0.0, 0.05, 0.0, 0.05, 0.0, 0.0]
    gaps = [0.0, 0.0, 0.01, 0.0, 0.02, 0.0, 0.03, 0.0]
    rows, prev = [], 1000.0
    for d, c, g in zip(dates, chg, gaps, strict=True):
        close = prev * (1.0 + c)
        rows.append({"date": d, "symbol": "000555", "open": prev * (1.0 + g), "close": close, "prev_close": prev,
                     "volume": 100.0, "inst_netbuy": 0.0, "foreign_netbuy": 0.0})
        prev = close
    out = compute_topk_history_features(pd.DataFrame(rows)).set_index("date")["f_upnext_on60"]

    # Then: until the third observed up->next-gap pair it is NaN; from day 6 (gap of day 6 known) it is the mean
    assert np.isnan(out.iloc[5])
    assert out.iloc[6] == pytest.approx(0.02)
    assert out.iloc[7] == pytest.approx(0.02)


def test_compute_topk_history_features_treats_zero_open_as_missing_gap() -> None:
    import numpy as np
    import pandas as pd

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: a halted day with open 0 (no auction print)
    panel = _panel(n_days=30, symbols=("000009",))
    panel.loc[5, "open"] = 0.0

    # When
    out = compute_topk_history_features(panel)

    # Then: the gap is NaN, never a -100% overnight return
    assert np.isnan(out["f_gap"].iloc[5])
    assert (out["f_gap"].dropna() > -0.5).all()


def test_compute_topk_history_features_rejects_missing_columns_and_duplicates() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import compute_topk_history_features

    panel = _panel(n_days=10, symbols=("000001",))
    with pytest.raises(ValueError, match="prev_close"):
        compute_topk_history_features(panel.drop(columns=["prev_close"]))
    with pytest.raises(ValueError, match="duplicate"):
        compute_topk_history_features(pd.concat([panel, panel.iloc[[0]]]))


def test_compute_topk_history_features_truncated_window_matches_full_history() -> None:
    import numpy as np
    import pandas as pd

    from src.ml.topk_history_features import (
        HISTORY_LOOKBACK_CALENDAR_DAYS,
        TOPK_HISTORY_FEATURE_COLS,
        compute_topk_history_features,
    )

    # Given: 300 business days of history and the serving lookback window
    panel = _panel(n_days=300)
    last = panel["date"].max()
    trunc = panel[panel["date"] >= last - pd.Timedelta(days=HISTORY_LOOKBACK_CALENDAR_DAYS)]

    # When
    full = compute_topk_history_features(panel)
    part = compute_topk_history_features(trunc)

    # Then: decision-day features are identical (serving window is long enough for every rolling window)
    f = full[full["date"] == last].set_index("symbol")[list(TOPK_HISTORY_FEATURE_COLS)].sort_index()
    p = part[part["date"] == last].set_index("symbol")[list(TOPK_HISTORY_FEATURE_COLS)].sort_index()
    assert np.allclose(f.to_numpy(), p.to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True)
    assert f.notna().all().all()


def test_attach_topk_features_preserves_row_order_and_adds_cost_features() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import TOPK_COST_FEATURE_COLS, TOPK_HISTORY_FEATURE_COLS, attach_topk_features

    # Given: candidates listed in reverse symbol order with a non-default index
    panel = _panel(n_days=70)
    last = panel["date"].max()
    today = panel[panel["date"] == last]
    cands = pd.DataFrame({
        "date": [last, last], "symbol": ["000002", "000001"],
        "close": [today.loc[today.symbol == "000002", "close"].iloc[0], today.loc[today.symbol == "000001", "close"].iloc[0]],
        "tick_cost_bp": [5.0, 6.5],
    }, index=[10, 11])

    # When
    out = attach_topk_features(cands, panel)

    # Then: same index and order, cost features derived row-wise, history joined per symbol
    assert out.index.tolist() == [10, 11]
    assert out["symbol"].tolist() == ["000002", "000001"]
    assert out["f_tick_cost"].tolist() == [5.0, 6.5]
    assert out["f_log_close"].to_numpy() == pytest.approx(np.log(cands["close"].to_numpy()))
    for col in (*TOPK_COST_FEATURE_COLS, *TOPK_HISTORY_FEATURE_COLS):
        assert col in out.columns


def test_attach_topk_features_requires_tick_cost_column() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import attach_topk_features

    panel = _panel(n_days=10, symbols=("000001",))
    cands = pd.DataFrame({"date": [panel["date"].max()], "symbol": ["000001"], "close": [10000.0]})
    with pytest.raises(ValueError, match="tick_cost_bp"):
        attach_topk_features(cands, panel)


def test_stitch_live_panel_drops_same_day_history_and_appends_live_rows() -> None:
    import pandas as pd

    from src.ml.topk_history_features import HISTORY_REQUIRED_COLUMNS, stitch_live_panel

    # Given: history that already (wrongly) contains the decision day, plus the live snapshot rows
    panel = _panel(n_days=20, symbols=("000001",))
    decision = panel["date"].max()
    live = pd.DataFrame({"symbol": ["000001", "000003"], "open": [1.0, 2.0], "close": [1.1, 2.2],
                         "prev_close": [1.0, 2.0], "volume": [10.0, 20.0],
                         "inst_netbuy": [0.0, 0.0], "foreign_netbuy": [0.0, 0.0]})

    # When
    out = stitch_live_panel(panel, live, decision)

    # Then: only strictly-past history survives and the live rows carry the decision date
    assert list(out.columns) == list(HISTORY_REQUIRED_COLUMNS)
    today = out[out["date"] == decision]
    assert sorted(today["symbol"].tolist()) == ["000001", "000003"]
    assert today.loc[today["symbol"] == "000001", "close"].iloc[0] == 1.1
    assert (out["date"] <= decision).all()
    assert len(out) == 19 + 2


def test_stitch_live_panel_rejects_empty_or_duplicate_live_rows() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import stitch_live_panel

    panel = _panel(n_days=5, symbols=("000001",))
    cols = {"symbol": [], "open": [], "close": [], "prev_close": [], "volume": [], "inst_netbuy": [], "foreign_netbuy": []}
    with pytest.raises(ValueError, match="empty"):
        stitch_live_panel(panel, pd.DataFrame(cols), pd.Timestamp("2025-02-03"))
    dup = pd.DataFrame({**{k: [1.0, 1.0] for k in cols}, "symbol": ["000001", "000001"]})
    with pytest.raises(ValueError, match="duplicate"):
        stitch_live_panel(panel, dup, pd.Timestamp("2025-02-03"))
    with pytest.raises(ValueError, match="open"):
        stitch_live_panel(panel, dup.drop(columns=["open"]), pd.Timestamp("2025-02-03"))
    valid_live = pd.DataFrame({**{k: [1.0] for k in cols}, "symbol": ["000001"]})
    with pytest.raises(ValueError, match="price_history missing required columns"):
        stitch_live_panel(panel.drop(columns=["volume"]), valid_live, pd.Timestamp("2025-02-03"))


def test_resolve_prev_trading_day_skips_weekends_and_holidays() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import resolve_prev_trading_day

    # Given: decision Monday 2026-10-05; Friday 10-02 is a holiday per the oracle
    asked: list[pd.Timestamp] = []

    def _oracle(d: pd.Timestamp) -> bool:
        asked.append(d)
        return d != pd.Timestamp("2026-10-02")

    # When
    prev = resolve_prev_trading_day(pd.Timestamp("2026-10-05 15:21"), _oracle)

    # Then: Thursday is returned and weekend days never reach the oracle
    assert prev == pd.Timestamp("2026-10-01")
    assert all(d.weekday() < 5 for d in asked)
    with pytest.raises(ValueError, match="no trading day"):
        resolve_prev_trading_day(pd.Timestamp("2026-10-05"), lambda _d: False)


def test_assert_history_fresh_raises_on_stale_or_empty_history() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import assert_history_fresh

    hist = pd.DataFrame({"date": pd.to_datetime(["2026-09-08", "2026-09-09"])})
    assert assert_history_fresh(hist, pd.Timestamp("2026-09-09")) is None
    with pytest.raises(ValueError, match="stale"):
        assert_history_fresh(hist, pd.Timestamp("2026-09-10"))
    with pytest.raises(ValueError, match="empty"):
        assert_history_fresh(hist.iloc[0:0], pd.Timestamp("2026-09-10"))


def test_load_serving_price_history_reads_pit_window_and_fails_closed(tmp_path) -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import HISTORY_REQUIRED_COLUMNS, load_serving_price_history

    # Given: a parquet whose last row is the decision day itself (must be excluded) and D-1 present
    panel = _panel(n_days=260, symbols=("000001",))
    panel["extra_col"] = 1.0
    path = tmp_path / "ph.parquet"
    panel.to_parquet(path)
    decision = panel["date"].max()
    prev = sorted(panel["date"].unique())[-2]

    # When
    out = load_serving_price_history(decision, path=path, is_trading_day=lambda _d: True)

    # Then: only required columns, strictly before the decision day, within the lookback window
    assert list(out.columns) == list(HISTORY_REQUIRED_COLUMNS)
    assert pd.to_datetime(out["date"]).max() == pd.Timestamp(prev)
    assert pd.to_datetime(out["date"]).min() >= decision - pd.Timedelta(days=200)

    # Then: history ending two trading days back is stale
    stale = panel[panel["date"] < prev]
    stale.to_parquet(path)
    with pytest.raises(ValueError, match="stale"):
        load_serving_price_history(decision, path=path, is_trading_day=lambda _d: True)
    with pytest.raises(FileNotFoundError):
        load_serving_price_history(decision, path=tmp_path / "missing.parquet", is_trading_day=lambda _d: True)
    # Re-save fresh panel to test default is_trading_day (line 286) with a mid-year date.
    # 기본 오라클(is_kis_trading_day_sync)은 실 네트워크/자격증명이 필요하므로, '배선이
    # trading_calendar.is_kis_trading_day_sync 를 가져다 쓰는지'만 결정적으로 검증한다.
    import unittest.mock

    mid_decision = pd.Timestamp("2025-06-16")  # Monday
    panel.to_parquet(path)
    with unittest.mock.patch("src.data.trading_calendar.is_kis_trading_day_sync", return_value=True) as mock_oracle:
        out_default = load_serving_price_history(mid_decision, path=path)
    assert not out_default.empty
    assert mock_oracle.called



def test_topk_cost_and_value_features_use_close_raw_when_present() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import attach_topk_features, compute_topk_history_features

    days = pd.bdate_range("2026-08-03", periods=8)
    panel = pd.DataFrame({
        "date": days, "symbol": ["A"] * 8, "open": 100.0, "close": 100.0, "prev_close": 100.0, "volume": 10.0,
        "inst_netbuy": 50.0, "foreign_netbuy": 0.0,
    })
    with_raw = panel.assign(close_raw=[5000.0] * 7 + [np.nan])

    # When
    base = compute_topk_history_features(panel)
    raw = compute_topk_history_features(with_raw)

    # Then: 분모 close x volume 이 원가격(50배)이면 f_inst_cum5 는 1/50. 창이 [t-5,t-1]이므로
    # 마지막 행(라이브, close_raw 결측)의 자기 자신 값은 분자·분모 어디에도 쓰이지 않는다.
    assert base["f_inst_cum5"].iloc[-2] == pytest.approx(50.0 * 5 / (100.0 * 10.0 * 5))
    assert raw["f_inst_cum5"].iloc[-2] == pytest.approx(50.0 * 5 / (5000.0 * 10.0 * 5))
    assert raw["f_inst_cum5"].iloc[-1] == pytest.approx(50.0 * 5 / (5000.0 * 10.0 * 5))
    assert np.allclose(base["f_ret5"].to_numpy(), raw["f_ret5"].to_numpy(), equal_nan=True)

    cands = pd.DataFrame({"date": [days[-1]], "symbol": ["A"], "close": [100.0], "close_raw": [5000.0], "tick_cost_bp": [1.0]})
    out = attach_topk_features(cands, with_raw)
    assert out["f_log_close"].iloc[0] == pytest.approx(np.log(5000.0))
    plain = attach_topk_features(cands.drop(columns=["close_raw"]), panel)
    assert plain["f_log_close"].iloc[0] == pytest.approx(np.log(100.0))


def test_attach_lagged_flow_features_uses_prior_trading_day_value() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import attach_lagged_flow_features

    # Given: one symbol's continuous confirmed history
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]),
        "symbol": ["005930"] * 3,
        "close": [70000.0, 71000.0, 72000.0],
        "close_raw": [700000.0, 710000.0, 720000.0],
        "volume": [1000.0, 2000.0, 3000.0],
        "inst_netbuy": [100.0, -200.0, 300.0],
    })

    # When: candidate date exists in panel (training shape) -> uses close_raw of the PRIOR row
    cands = pd.DataFrame({"date": [pd.Timestamp("2026-01-06")], "symbol": ["005930"]})
    out = attach_lagged_flow_features(cands, panel)

    # Then
    assert out["inst_density"].iloc[0] == pytest.approx(-200.0 / (710000.0 * 2000.0))

    # And: candidate date absent from panel (live serving shape) resolves to the panel's last row
    live_cands = pd.DataFrame({"date": [pd.Timestamp("2026-01-07")], "symbol": ["005930"]})
    live_out = attach_lagged_flow_features(live_cands, panel)
    assert live_out["inst_density"].iloc[0] == pytest.approx(300.0 / (720000.0 * 3000.0))

    # And: a symbol with no prior panel row is NaN, never zero-filled
    unseen = pd.DataFrame({"date": [pd.Timestamp("2026-01-06")], "symbol": ["999999"]})
    unseen_out = attach_lagged_flow_features(unseen, panel)
    assert np.isnan(unseen_out["inst_density"].iloc[0])
    assert np.isnan(unseen_out["inst_rank"].iloc[0])


def test_attach_lagged_flow_features_ranks_cross_sectionally_and_falls_back_without_close_raw() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import attach_lagged_flow_features

    # Given: no close_raw anywhere -> falls back to close. Symbol A's OWN date-T row (999.0)
    # must never be used even though it exists in the panel.
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-06"]),
        "symbol": ["A", "B", "A"],
        "close": [100.0, 100.0, 105.0],
        "volume": [10.0, 10.0, 10.0],
        "inst_netbuy": [50.0, 150.0, 999.0],
    })
    cands = pd.DataFrame({"date": [pd.Timestamp("2026-01-06"), pd.Timestamp("2026-01-06")], "symbol": ["A", "B"]})

    # When
    out = attach_lagged_flow_features(cands, panel)

    # Then: both resolve to 2026-01-05's value
    got = out.set_index("symbol")["inst_density"].to_dict()
    assert got["A"] == pytest.approx(50.0 / (100.0 * 10.0))
    assert got["B"] == pytest.approx(150.0 / (100.0 * 10.0))
    # And: cross-sectional rank among today's two candidates uses the prior day's raw netbuy
    rank = out.set_index("symbol")["inst_rank"].to_dict()
    assert rank["A"] == pytest.approx(0.5)
    assert rank["B"] == pytest.approx(1.0)


def test_attach_lagged_flow_features_fails_closed_on_missing_or_duplicate_columns() -> None:
    import pandas as pd
    import pytest

    from src.ml.topk_history_features import attach_lagged_flow_features

    panel = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
        "symbol": ["A", "A"],
        "close": [100.0, 100.0],
        "volume": [10.0, 10.0],
        "inst_netbuy": [50.0, 60.0],
    })
    cands = pd.DataFrame({"date": [pd.Timestamp("2026-01-06")], "symbol": ["A"]})

    # Then: cands missing a required column
    with pytest.raises(ValueError, match="symbol"):
        attach_lagged_flow_features(cands.drop(columns=["symbol"]), panel.drop_duplicates(["date", "symbol"]))

    # Then: panel missing a required column
    with pytest.raises(ValueError, match="inst_netbuy"):
        attach_lagged_flow_features(cands, panel.drop(columns=["inst_netbuy"]))

    # Then: duplicate (date, symbol) rows in panel are rejected
    with pytest.raises(ValueError, match="duplicate"):
        attach_lagged_flow_features(cands, panel)


def test_compute_topk_history_features_flow_features_exclude_todays_own_value() -> None:
    import numpy as np

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: a panel and a copy whose flow/volume on one specific date is scrambled
    panel = _panel()
    target_date = sorted(panel["date"].unique())[10]
    mutated = panel.copy()
    is_target = mutated["date"] == target_date
    mutated.loc[is_target, ["inst_netbuy", "foreign_netbuy", "volume"]] *= 50.0

    # When
    a = compute_topk_history_features(panel)
    b = compute_topk_history_features(mutated)

    # Then: that date's own f_inst_cum5/f_foreign_cum5 are unaffected by its own mutated inputs
    row_a = a[a["date"] == target_date].set_index("symbol")[["f_inst_cum5", "f_foreign_cum5"]]
    row_b = b[b["date"] == target_date].set_index("symbol")[["f_inst_cum5", "f_foreign_cum5"]]
    assert np.allclose(row_a.to_numpy(), row_b.to_numpy(), equal_nan=True)


def test_compute_topk_history_features_keys_select_rows_without_changing_values() -> None:
    import pandas as pd

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: a panel and a few (date, symbol) keys, one of them absent from the panel
    panel = _panel()
    dates = sorted(panel["date"].unique())
    keys = pd.DataFrame({
        "date": [dates[65], dates[80], dates[80], pd.Timestamp("2030-01-02")],
        "symbol": ["000002", "000001", "000002", "000001"],
    })

    # When
    full = compute_topk_history_features(panel).set_index(["date", "symbol"])
    sub = compute_topk_history_features(panel, keys=keys).set_index(["date", "symbol"])

    # Then: exactly the present keys are returned, with values identical to the unrestricted output
    assert len(sub) == 3
    pd.testing.assert_frame_equal(sub, full.loc[sub.index], check_exact=True)


def test_compute_topk_history_features_ignores_input_row_order() -> None:
    import pandas as pd

    from src.ml.topk_history_features import compute_topk_history_features

    # Given: the same panel already (symbol, date)-ordered and shuffled
    panel = _panel().sort_values(["symbol", "date"]).reset_index(drop=True)
    shuffled = panel.sample(frac=1.0, random_state=0)

    # When / Then: the sorted fast path and the sorting path agree exactly
    pd.testing.assert_frame_equal(
        compute_topk_history_features(panel), compute_topk_history_features(shuffled), check_exact=True
    )
    assert compute_topk_history_features(panel.iloc[:1]).shape[0] == 1


def test_topk_history_features_fast_path_exact(monkeypatch) -> None:
    import pandas as pd

    from src.ml import history_features as hf
    from src.ml.topk_history_features import compute_topk_history_features

    panel = _panel(n_days=60, symbols=("000001", "000002", "000003"))
    original = hf.rolling_by_contiguous_group
    outcomes: list[bool] = []

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        outcomes.append(out is not None)
        return out

    monkeypatch.setattr(hf, "rolling_by_contiguous_group", spy)
    fast = compute_topk_history_features(panel)
    assert outcomes and all(outcomes)

    monkeypatch.setattr(hf, "rolling_by_contiguous_group", lambda *args, **kwargs: None)
    fallback = compute_topk_history_features(panel)

    pd.testing.assert_frame_equal(fast, fallback, check_exact=True)


def test_topk_history_features_missing_symbol_falls_back_and_matches_old(monkeypatch) -> None:
    import numpy as np
    import pandas as pd

    from src.ml import history_features as hf
    from src.ml.topk_history_features import compute_topk_history_features

    panel = _panel(n_days=60, symbols=("000001", "000002", "000003"))
    panel = panel.drop(index=[5, 6, 40]).reset_index(drop=True)
    panel.loc[10:14, "inst_netbuy"] = np.nan
    panel.loc[panel["symbol"] == "000002", "close"] = np.nan
    panel["symbol"] = panel["symbol"].astype(object)
    panel.loc[panel.index[-1], "symbol"] = np.nan

    result = compute_topk_history_features(panel)
    monkeypatch.setattr(hf, "rolling_by_contiguous_group", lambda *args, **kwargs: None)
    fallback = compute_topk_history_features(panel)

    pd.testing.assert_frame_equal(result, fallback, check_exact=True)
