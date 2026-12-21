"""Unit tests for causal overnight regime gating, inverse-vol sizing, and hybrid routing."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.strategy.regime_sizing import (
    DEFAULT_REGIME_SIZING_SPEC,
    ExecutionRoute,
    RegimeSizingSpec,
    RegimeStatus,
    apply_regime_sizing_and_routing,
    classify_execution_route,
    compute_inverse_vol_weights,
    compute_overnight_pool_regime,
    compute_trailing_rv20_map,
)


def _synthetic_overnight_history(
    daily_gross_returns: list[float],
    *,
    end_date: str = "2026-09-10",
    symbol: str = "000001",
    base_close: float = 10000.0,
) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(daily_gross_returns) + 1)
    rows: list[dict[str, object]] = []
    for idx, dt in enumerate(dates):
        open_px = round(base_close * (1.0 + daily_gross_returns[idx - 1]), 6) if idx > 0 else base_close
        rows.append({"date": dt, "symbol": symbol, "open": open_px, "close": base_close})
    return pd.DataFrame(rows)


def test_regime_sizing_spec_validates_bounds() -> None:
    assert DEFAULT_REGIME_SIZING_SPEC.window_days == 20
    with pytest.raises(ValueError, match="window_days"):
        RegimeSizingSpec(window_days=0)
    with pytest.raises(ValueError, match="min_obs_days"):
        RegimeSizingSpec(window_days=10, min_obs_days=11)
    with pytest.raises(ValueError, match="rv_window_days"):
        RegimeSizingSpec(rv_window_days=0)
    with pytest.raises(ValueError, match="rv_min_obs_days"):
        RegimeSizingSpec(rv_window_days=10, rv_min_obs_days=11)
    with pytest.raises(ValueError, match="finite"):
        RegimeSizingSpec(min_overnight_gross_bp=float("nan"))
    with pytest.raises(ValueError, match="inv_vol_floor"):
        RegimeSizingSpec(inv_vol_floor=0.0)
    with pytest.raises(ValueError, match="inv_vol_fallback"):
        RegimeSizingSpec(inv_vol_floor=0.05, inv_vol_fallback=0.02)
    with pytest.raises(ValueError, match="cash_buffer_ratio"):
        RegimeSizingSpec(cash_buffer_ratio=1.0)


def test_overnight_regime_open_and_closed_boundaries() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    open_hist = _synthetic_overnight_history([0.0025] * 20, end_date="2026-09-10")
    open_verdict = compute_overnight_pool_regime(open_hist, decision_date)
    assert open_verdict.status is RegimeStatus.OPEN
    assert open_verdict.exposure == pytest.approx(1.0)
    assert open_verdict.mean_gross_bp == pytest.approx(25.0)
    assert open_verdict.n_obs == 20

    closed_hist = _synthetic_overnight_history([0.0015] * 20, end_date="2026-09-10")
    closed_verdict = compute_overnight_pool_regime(closed_hist, decision_date)
    assert closed_verdict.status is RegimeStatus.CLOSED
    assert closed_verdict.exposure == pytest.approx(0.0)
    assert closed_verdict.mean_gross_bp == pytest.approx(15.0)
    assert closed_verdict.n_obs == 20

    boundary_hist = _synthetic_overnight_history([0.0020] * 20, end_date="2026-09-10")
    boundary_verdict = compute_overnight_pool_regime(boundary_hist, decision_date)
    assert boundary_verdict.status is RegimeStatus.CLOSED
    assert boundary_verdict.exposure == pytest.approx(0.0)
    assert boundary_verdict.mean_gross_bp == pytest.approx(20.0)


def test_overnight_regime_warmup_and_no_data() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    no_data = compute_overnight_pool_regime(None, decision_date)
    assert no_data.status is RegimeStatus.NO_DATA_OPEN
    assert no_data.exposure == pytest.approx(1.0)
    assert math.isnan(no_data.mean_gross_bp)
    assert no_data.n_obs == 0

    empty_df = compute_overnight_pool_regime(pd.DataFrame(), decision_date)
    assert empty_df.status is RegimeStatus.NO_DATA_OPEN

    missing_cols = compute_overnight_pool_regime(pd.DataFrame({"date": [decision_date], "symbol": ["000001"]}), decision_date)
    assert missing_cols.status is RegimeStatus.NO_DATA_OPEN

    warmup_hist = _synthetic_overnight_history([-0.0050] * 5, end_date="2026-09-10")
    warmup = compute_overnight_pool_regime(warmup_hist, decision_date)
    assert warmup.status is RegimeStatus.WARMUP_OPEN
    assert warmup.exposure == pytest.approx(1.0)
    assert warmup.n_obs == 5
    assert warmup.mean_gross_bp == pytest.approx(-50.0)

    single_day = pd.DataFrame({"date": [decision_date], "symbol": ["000001"], "open": [10000.0], "close": [10000.0]})
    no_transitions = compute_overnight_pool_regime(single_day, decision_date)
    assert no_transitions.status is RegimeStatus.WARMUP_OPEN
    assert no_transitions.exposure == pytest.approx(1.0)
    assert no_transitions.n_obs == 0


def test_overnight_regime_perturbation_invariance() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    dates = pd.bdate_range(end="2026-09-15", periods=28)
    rng = np.random.default_rng(7)
    base_rows = []
    for i, dt in enumerate(dates):
        base_rows.append({
            "date": dt,
            "symbol": "000001",
            "open": 10000.0 * (1.0 + 0.0030) if i > 0 else 10000.0,
            "close": 10000.0,
        })
    base_df = pd.DataFrame(base_rows)
    baseline = compute_overnight_pool_regime(base_df, decision_date)

    corrupted = base_df.copy()
    future_mask = corrupted["date"] > decision_date
    corrupted.loc[future_mask, "open"] = rng.uniform(100.0, 999999.0, size=int(future_mask.sum()))
    corrupted.loc[future_mask, "close"] = rng.uniform(100.0, 999999.0, size=int(future_mask.sum()))
    dec_mask = corrupted["date"] == decision_date
    corrupted.loc[dec_mask, "close"] = -123456.0

    perturbed = compute_overnight_pool_regime(corrupted, decision_date)
    assert perturbed == baseline


def test_overnight_regime_liquid_screen_and_tz_normalization() -> None:
    decision_date = pd.Timestamp("2026-09-10", tz="Asia/Seoul")
    dates = pd.bdate_range(end="2026-09-10", periods=15, tz="Asia/Seoul")
    rows: list[dict[str, object]] = []
    for idx, dt in enumerate(dates):
        # Liquid name: +30bp overnight, satisfies KCA screen (tick=10 KRW -> ~5.03bp <= 12bp)
        rows.append({
            "date": dt,
            "symbol": "000001",
            "open": round(19900.0 * (1.0 + 0.0030), 6) if idx > 0 else 19900.0,
            "close": 19900.0,
            "prev_close": 19000.0,
            "trade_value_100m": 300.0,
            "market_cap_100m": 2000.0,
            "market": "KOSPI",
        })
        # Illiquid / high-tick name: -50bp overnight, must be excluded by KCA screen
        rows.append({
            "date": dt,
            "symbol": "000002",
            "open": 1000.0 * (1.0 - 0.0050) if idx > 0 else 1000.0,
            "close": 1000.0,
            "prev_close": 950.0,
            "trade_value_100m": 20.0,
            "market_cap_100m": 200.0,
            "market": "KOSDAQ",
        })
    df = pd.DataFrame(rows)
    verdict = compute_overnight_pool_regime(df, decision_date)
    assert verdict.status is RegimeStatus.OPEN
    assert verdict.mean_gross_bp == pytest.approx(30.0)
    assert verdict.n_obs == 14

    # Precomputed screen columns path (chg_ratio, tv_clean, mc_clean, tick_cost_bp)
    pre_df = df.assign(chg_ratio=0.05, tv_clean=df["trade_value_100m"], mc_clean=df["market_cap_100m"], tick_cost_bp=5.0)
    pre_verdict = compute_overnight_pool_regime(pre_df, decision_date)
    assert pre_verdict.status is RegimeStatus.OPEN


def test_inverse_vol_weights_conservation_and_fallbacks() -> None:
    empty = compute_inverse_vol_weights([])
    assert empty.dtype == np.float64
    assert empty.size == 0

    weights = compute_inverse_vol_weights([0.02, 0.04, 0.0, -0.01, float("nan"), 0.001])
    assert weights.dtype == np.float64
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-12)
    assert np.all(weights > 0.0)
    # 0.02 < 0.04 -> strictly higher weight
    assert weights[0] > weights[1]
    # zero, negative, and NaN all map to fallback (0.03)
    assert weights[2] == pytest.approx(weights[3])
    assert weights[3] == pytest.approx(weights[4])
    # 0.001 is floored at inv_vol_floor (0.01) -> highest weight (3x fallback weight)
    assert weights[5] == pytest.approx(3.0 * weights[2])


def test_classify_execution_route_boundaries() -> None:
    assert classify_execution_route(8.8, 0.0) is ExecutionRoute.CONTINUOUS_1519
    assert classify_execution_route(8.9, 0.0) is ExecutionRoute.AUCTION_1530
    assert classify_execution_route(10.5, -0.007) is ExecutionRoute.CONTINUOUS_1519
    assert classify_execution_route(float("nan"), None) is ExecutionRoute.AUCTION_1530
    assert classify_execution_route(float("nan"), float("nan")) is ExecutionRoute.AUCTION_1530


def test_trailing_rv20_map_causality_and_guards() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    assert compute_trailing_rv20_map(None, decision_date, ["000001"]) == {}
    assert compute_trailing_rv20_map(pd.DataFrame({"date": [decision_date], "symbol": ["000001"]}), decision_date, ["000001"]) == {}

    dates = pd.bdate_range(end="2026-09-11", periods=25)
    rows: list[dict[str, object]] = []
    for i, dt in enumerate(dates):
        # 000001: alternating +/- 1% prior to decision_date, corrupted on/after decision_date
        c1 = 10000.0 * (1.01 if i % 2 == 0 else 0.99)
        if dt >= decision_date:
            c1 = 50000.0 if dt == decision_date else 100.0
        rows.append({"date": dt, "symbol": "000001", "close": c1})
    # 000002: single observation -> insufficient
    rows.append({"date": dates[0], "symbol": "000002", "close": 10000.0})
    # 000003: corporate action spike (> KRX_DAILY_LIMIT_RATIO) leaves < min obs
    rows.extend(
        {"date": dates[i], "symbol": "000003", "close": 10000.0 * (2.0 if i % 2 == 0 else 1.0)}
        for i in range(12)
    )

    hist = pd.DataFrame(rows)
    rv_map = compute_trailing_rv20_map(hist, decision_date, ["000001", "000002", "000003"])
    assert "000001" in rv_map
    assert rv_map["000001"] > 0.0
    assert "000002" not in rv_map
    assert "000003" not in rv_map

    # All future dates -> empty map
    future_only = hist[hist["date"] >= decision_date]
    assert compute_trailing_rv20_map(future_only, decision_date, ["000001"]) == {}


def test_apply_regime_sizing_and_routing_closed_zeroes_allocation() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    dates = pd.bdate_range(end="2026-09-10", periods=21)
    rows: list[dict[str, object]] = []
    for i, dt in enumerate(dates):
        for sym, amp in (("000001", 0.005), ("000002", 0.015), ("000003", 0.025)):
            open_px = 10000.0 * (1.0 + 0.0010) if i > 0 else 10000.0
            close_px = 10000.0 * (1.0 + (amp if i % 2 == 0 else -amp))
            rows.append({"date": dt, "symbol": sym, "open": open_px, "close": close_px})
    closed_hist = pd.DataFrame(rows)
    picks = pd.DataFrame({
        "symbol": ["000001", "000002", "000003"],
        "pred": [0.03, 0.02, 0.01],
        "tick_cost_bp": [5.0, 10.0, 11.0],
        "x_r30": [0.0, 0.0, -0.008],
    })
    out = apply_regime_sizing_and_routing(picks, price_history=closed_hist, decision_date=decision_date)
    assert np.all(out["allocation"].to_numpy(dtype=np.float64) == 0.0)
    assert np.all(out["regime_exposure"].to_numpy(dtype=np.float64) == 0.0)
    assert (out["regime_status"] == RegimeStatus.CLOSED.value).all()
    assert out["execution_route"].tolist() == [
        ExecutionRoute.CONTINUOUS_1519.value,
        ExecutionRoute.AUCTION_1530.value,
        ExecutionRoute.CONTINUOUS_1519.value,
    ]


def test_apply_regime_sizing_and_routing_empty_and_minimal_fallback() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    empty_out = apply_regime_sizing_and_routing(
        pd.DataFrame({"symbol": pd.Series(dtype="object")}),
        price_history=None,
        decision_date=decision_date,
    )
    assert empty_out.empty
    assert {"allocation", "regime_exposure", "regime_on_gross_bp", "regime_status", "execution_route"} <= set(
        empty_out.columns
    )

    minimal_picks = pd.DataFrame({"symbol": ["000001", "000002", "000003"], "pred": [0.02, 0.02, 0.02]})
    minimal_out = apply_regime_sizing_and_routing(minimal_picks, price_history=None, decision_date=decision_date)
    assert np.allclose(minimal_out["allocation"].to_numpy(dtype=np.float64), 1.0 / 3.0)
    assert (minimal_out["regime_status"] == RegimeStatus.NO_DATA_OPEN.value).all()
    assert (minimal_out["execution_route"] == ExecutionRoute.AUCTION_1530.value).all()

    f_rv_picks = pd.DataFrame({
        "symbol": ["000001", "000002"],
        "f_rv20": [0.01, 0.02],
        "f_tick_cost": [8.0, 9.5],
    })
    f_rv_out = apply_regime_sizing_and_routing(f_rv_picks, price_history=None, decision_date=decision_date)
    assert f_rv_out["allocation"].tolist() == pytest.approx([2.0 / 3.0, 1.0 / 3.0])
    assert f_rv_out["execution_route"].tolist() == [
        ExecutionRoute.CONTINUOUS_1519.value,
        ExecutionRoute.AUCTION_1530.value,
    ]


def test_score_tilt_weights_monotonic_and_conserving() -> None:
    spec = RegimeSizingSpec(score_tilt_strength=0.6)
    weights = compute_inverse_vol_weights(
        [0.02, 0.02, 0.02],
        pred_values=[0.001, 0.005, 0.015],
        spec=spec,
    )
    assert weights.dtype == np.float64
    assert np.all(np.isfinite(weights))
    assert weights[2] > weights[1] > weights[0] > 0.0
    assert float(np.sum(weights)) == pytest.approx(1.0)


def test_score_tilt_zero_or_constant_or_missing_falls_back_to_pure_invvol() -> None:
    rv = [0.02, 0.04]
    expected = [2.0 / 3.0, 1.0 / 3.0]

    assert compute_inverse_vol_weights(rv, pred_values=None).tolist() == pytest.approx(expected)
    assert compute_inverse_vol_weights(
        rv,
        pred_values=[0.01, 0.05],
        spec=RegimeSizingSpec(score_tilt_strength=0.0),
    ).tolist() == pytest.approx(expected)
    assert compute_inverse_vol_weights(rv, pred_values=[0.01, 0.01]).tolist() == pytest.approx(expected)
    assert compute_inverse_vol_weights(rv, pred_values=[0.01, float("nan")]).tolist() == pytest.approx(expected)


def test_score_tilt_clips_extreme_outlier_and_validates_spec() -> None:
    weights = compute_inverse_vol_weights(
        [0.02, 0.02, 0.02],
        pred_values=[0.0, 0.0, 100.0],
        pool_pred_std=0.01,
    )
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert float(np.sum(weights)) == pytest.approx(1.0)
    assert weights[0] == pytest.approx(weights[1])
    assert weights[2] / weights[0] == pytest.approx(math.exp(0.6 * 4.0))

    with pytest.raises(ValueError, match="score_tilt_strength"):
        RegimeSizingSpec(score_tilt_strength=-0.1)
    with pytest.raises(ValueError, match="score_tilt_z_clip"):
        RegimeSizingSpec(score_tilt_z_clip=0.0)
    with pytest.raises(ValueError, match="finite"):
        RegimeSizingSpec(score_tilt_strength=float("nan"))
    with pytest.raises(ValueError, match="pred_values"):
        compute_inverse_vol_weights([0.02, 0.02], pred_values=[0.01])
    with pytest.raises(ValueError, match="pred_values"):
        compute_inverse_vol_weights([], pred_values=[0.01])


def test_apply_regime_sizing_and_routing_applies_score_tilt_when_pred_present() -> None:
    decision_date = pd.Timestamp("2026-09-10")
    open_hist = _synthetic_overnight_history([0.0030] * 20, end_date="2026-09-10")
    picks = pd.DataFrame({
        "symbol": ["000001", "000002", "000003"],
        "f_rv20": [0.02, 0.02, 0.02],
        "pred": [0.001, 0.005, 0.015],
        "tick_cost_bp": [5.0, 5.0, 5.0],
    })
    out = apply_regime_sizing_and_routing(picks, price_history=open_hist, decision_date=decision_date)
    assert (out["regime_status"] == RegimeStatus.OPEN.value).all()
    alloc = out["allocation"].to_numpy(dtype=np.float64)
    assert alloc[2] > alloc[1] > alloc[0] > 0.0
    assert float(np.sum(alloc)) == pytest.approx(1.0)
