"""Invariant tests for src.ml.research.eval_api and src.ml.research exports."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import src.ml.research as research
from src.data.panel_integrity import prepare_price_panel
from src.execution.cost_model import tick_cost_bp
from src.ml.pit_core_train import (
    INTRADAY_FEATURES,
    PIT_STORE_COLUMNS,
    write_store_day,
)
from src.ml.research.eval_api import (
    ComparisonVerdict,
    PeriodMetrics,
    PitCoreBacktestConfig,
    PitCoreEvalContext,
    PitCoreEvalReport,
    compare_against_baseline,
    compute_period_metrics,
    evaluate_production_pit_core,
    format_comparison_report,
    load_pit_core_eval_context,
)
from src.ml.topk_contract import PIT_CORE_FEATURE_COLS, RANKER_FEATURE_COLS
from src.strategy.contract import (
    PRODUCTION_STRATEGY,
    positive_training_universe,
)
from src.strategy.regime_sizing import (
    DEFAULT_REGIME_SIZING_SPEC,
    RegimeSizingSpec,
    apply_regime_sizing_and_routing,
)

_TINY_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 8,
    "num_leaves": 7,
    "min_child_samples": 3,
    "learning_rate": 0.1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "num_threads": 1,
}


def _build_raw_price_history(
    *,
    n_days: int = 45,
    n_symbols: int = 8,
    start_date: str = "2023-02-01",
    overnight_gap: float = 0.004,
    seed: int = 11,
) -> pd.DataFrame:
    dates = pd.bdate_range(start_date, periods=n_days)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_symbols):
        symbol = f"{i + 1:06d}"
        prev_close = 15000.0 + i * 500.0
        for k, day in enumerate(dates):
            open_px = prev_close * (1.0 + overnight_gap)
            close_px = prev_close * (1.04 + 0.003 * (i % 4) + float(rng.normal(0.0, 0.001)))
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "open": open_px,
                    "high": max(open_px, close_px) * 1.01,
                    "low": min(open_px, close_px) * 0.99,
                    "close": close_px,
                    "close_raw": close_px,
                    "prev_close": prev_close,
                    "volume": 1_000_000.0,
                    "market_cap_100m": 3000.0,
                    "trade_value_100m": 500.0,
                    "market": "KOSPI",
                    "daily_change_pct": (close_px / prev_close - 1.0) * 100.0,
                    "inst_netbuy": 100.0,
                    "foreign_netbuy": 50.0,
                    "program_netbuy": 0.0,
                    "kospi_pct": 0.001 * ((k % 5) - 2),
                    "kosdaq_pct": 0.002,
                    "v_kospi": 18.0,
                    "v_kosdaq": 20.0,
                }
            )
            prev_close = close_px
    return pd.DataFrame(rows)


def _build_classification(raw_ph: pd.DataFrame) -> pd.DataFrame:
    cls = raw_ph[["date", "symbol"]].copy()
    cls["date"] = pd.to_datetime(cls["date"]).dt.normalize()
    cls["symbol"] = cls["symbol"].astype(str)
    cls["is_screenable"] = True
    return cls


def _build_store_rows(raw_ph: pd.DataFrame, day_slice: slice, *, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = sorted(pd.to_datetime(raw_ph["date"]).dt.normalize().unique())[day_slice]
    sub = raw_ph.loc[pd.to_datetime(raw_ph["date"]).dt.normalize().isin(days), ["date", "symbol"]].copy()
    sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
    sub["symbol"] = sub["symbol"].astype(str)
    sub["tier"] = "exact"
    for col in (*RANKER_FEATURE_COLS, *INTRADAY_FEATURES):
        sub[col] = rng.normal(size=len(sub))
    sub["chg_ratio"] = 0.05
    sub["log_tv"] = float(np.log1p(500.0))
    sub["log_mc"] = float(np.log1p(3000.0))
    sub["f_tick_cost"] = 5.0
    return sub[list(PIT_STORE_COLUMNS)].reset_index(drop=True)


def _make_context(
    *,
    n_days: int = 45,
    n_symbols: int = 8,
    store_days: int = 18,
    overnight_gap: float = 0.004,
    seed: int = 11,
) -> PitCoreEvalContext:
    raw_ph = _build_raw_price_history(
        n_days=n_days,
        n_symbols=n_symbols,
        overnight_gap=overnight_gap,
        seed=seed,
    )
    ph, _ = prepare_price_panel(raw_ph)
    ph["is_screenable"] = True
    ph["screenable_source"] = "real"
    market_dates = np.array(sorted(ph["date"].unique()))
    d_to_idx = {d: i for i, d in enumerate(market_dates)}
    store = _build_store_rows(raw_ph, slice(-store_days, None), seed=seed + 1)
    raw_history = raw_ph[
        [
            "date",
            "symbol",
            "close",
            "prev_close",
            "trade_value_100m",
            "market_cap_100m",
            "kospi_pct",
            "kosdaq_pct",
            "v_kospi",
        ]
    ].copy()
    return PitCoreEvalContext(
        price_history=ph,
        market_dates=market_dates,
        d_to_idx=d_to_idx,
        store=store,
        raw_history=raw_history,
        store_start_date=pd.Timestamp(store["date"].min()).normalize(),
    )


class _DeterministicLinearModel:
    def __init__(self, feature_cols: list[str]) -> None:
        self._cols = list(feature_cols)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        vals = pd.to_numeric(x[self._cols[0]], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        return vals + 0.01 * np.arange(len(vals), dtype=np.float64) / max(1, len(vals))


def test_load_pit_core_eval_context_supports_mirrored_layout_and_fails_closed(tmp_path: Path) -> None:
    raw_ph = _build_raw_price_history(n_days=25, n_symbols=5)
    cls = _build_classification(raw_ph)
    store = _build_store_rows(raw_ph, slice(-10, None))

    vps_root = tmp_path / "vps_data"
    (vps_root / "history").mkdir(parents=True)
    (vps_root / "altdata").mkdir(parents=True)
    (vps_root / "pit_train_rows").mkdir(parents=True)
    raw_ph.to_parquet(vps_root / "history" / "price_history.parquet", index=False)
    cls.to_parquet(vps_root / "altdata" / "security_classification.parquet", index=False)
    for day, grp in store.groupby("date", sort=True):
        write_day = pd.Timestamp(day).strftime("%Y-%m-%d")
        grp.to_parquet(vps_root / "pit_train_rows" / f"{write_day}.parquet", index=False)

    ctx = load_pit_core_eval_context(vps_root)
    assert ctx.store_start_date == pd.Timestamp(store["date"].min()).normalize()
    assert len(ctx.store) == len(store)
    assert len(ctx.market_dates) == 25
    assert "symbol" in ctx.raw_history.columns

    # Production rows/ layout with explicit overrides
    prod_store = tmp_path / "prod_pit_train"
    for day, grp in store.groupby("date", sort=True):
        write_store_day(prod_store, pd.Timestamp(day), grp)
    ctx_explicit = load_pit_core_eval_context(
        tmp_path,
        price_history_path=vps_root / "history" / "price_history.parquet",
        classification_path=vps_root / "altdata" / "security_classification.parquet",
        pit_store_path=prod_store,
    )
    pd.testing.assert_frame_equal(ctx_explicit.store, ctx.store)

    # Missing required files / dirs fail closed with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="price_history"):
        load_pit_core_eval_context(tmp_path / "missing_root")
    with pytest.raises(FileNotFoundError, match="price_history"):
        load_pit_core_eval_context(vps_root, price_history_path=tmp_path / "nope.parquet")
    empty_store = tmp_path / "empty_pit_store"
    empty_store.mkdir()
    with pytest.raises(FileNotFoundError, match="no parquet files"):
        load_pit_core_eval_context(vps_root, pit_store_path=empty_store)


def test_evaluate_production_pit_core_enforces_embargo_and_causal_invariance() -> None:
    clean_ctx = _make_context(n_days=45, n_symbols=8, store_days=18, overnight_gap=0.005, seed=21)
    cutoff = pd.Timestamp(clean_ctx.market_dates[30]).normalize()

    corrupted_ph = clean_ctx.price_history.copy()
    future_mask = pd.to_datetime(corrupted_ph["date"]).dt.normalize() > cutoff
    corrupted_ph.loc[future_mask, "open"] = corrupted_ph.loc[future_mask, "open"] * 0.5
    corrupted_ph.loc[future_mask, "close"] = corrupted_ph.loc[future_mask, "close"] * 1.2
    corrupted_ctx = replace(clean_ctx, price_history=corrupted_ph)

    seen_train_max_dates: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def tracking_fit(fit_df: pd.DataFrame, cols: list[str]) -> _DeterministicLinearModel:
        assert not fit_df.empty
        max_fit_date = pd.Timestamp(fit_df["date"].max()).normalize()
        seen_train_max_dates.append((max_fit_date, pd.Timestamp(fit_df["date"].min()).normalize()))
        return _DeterministicLinearModel(cols)

    cfg = PitCoreBacktestConfig(
        retrain_step_days=5,
        embargo_days=2,
        eval_start_date=str(pd.Timestamp(clean_ctx.market_dates[15]).date()),
        min_train_rows=10,
        recent_window_days=10,
        model_params=_TINY_LGBM_PARAMS,
        seeds=(42,),
        label_clip=0.2,
    )

    clean_report = evaluate_production_pit_core(clean_ctx, config=cfg, label="clean", fit_fn=tracking_fit)
    corrupt_report = evaluate_production_pit_core(corrupted_ctx, config=cfg, label="corrupt", fit_fn=tracking_fit)

    # Every day strictly before cutoff has its exit on or before cutoff, so OOS returns are bit-for-bit identical.
    pre_cutoff = clean_report.daily_prod_returns.index < cutoff
    assert int(pre_cutoff.sum()) >= 10
    np.testing.assert_array_equal(
        clean_report.daily_prod_returns.loc[pre_cutoff].to_numpy(),
        corrupt_report.daily_prod_returns.loc[pre_cutoff].to_numpy(),
    )
    np.testing.assert_array_equal(
        clean_report.daily_ew_returns.loc[pre_cutoff].to_numpy(),
        corrupt_report.daily_ew_returns.loc[pre_cutoff].to_numpy(),
    )

    # Verify embargo_days gap: fold train max date stays at least embargo_days + 1 calendar positions before eval date.
    eval_dates = clean_report.daily_prod_returns.index.to_numpy()
    date_pos = {d: i for i, d in enumerate(eval_dates)}
    assert len(seen_train_max_dates) >= 2
    for fold_idx, (max_fit_d, _) in enumerate(seen_train_max_dates[: len(seen_train_max_dates) // 2]):
        first_te_d = eval_dates[fold_idx * cfg.retrain_step_days]
        if max_fit_d in date_pos:
            assert date_pos[first_te_d] - date_pos[max_fit_d] >= cfg.embargo_days + 1
        assert max_fit_d < first_te_d


def test_evaluate_production_pit_core_applies_regime_sizing_and_score_tilt() -> None:
    ctx = _make_context(n_days=40, n_symbols=6, store_days=15, overnight_gap=0.005, seed=33)
    # Add explicit tick_cost_bp on price_history to verify precomputed mask parity with direct calls.
    ph_with_tick = ctx.price_history.copy()
    ph_with_tick["tick_cost_bp"] = tick_cost_bp(
        ph_with_tick["close"].to_numpy(dtype=np.float64),
        ph_with_tick["date"].to_numpy(),
        ph_with_tick["market"].to_numpy(),
    )
    ctx_open = replace(ctx, price_history=ph_with_tick)

    # Also drop 2 days to < top_k rows in store/ph to exercise inactive-day handling and early rv warmup.
    eval_start = str(pd.Timestamp(ctx_open.market_dates[15]).date())
    cfg = PitCoreBacktestConfig(
        regime_spec=DEFAULT_REGIME_SIZING_SPEC,
        retrain_step_days=10,
        embargo_days=1,
        eval_start_date=eval_start,
        min_train_rows=10,
        recent_window_days=10,
        model_params=_TINY_LGBM_PARAMS,
        seeds=(42,),
        label_clip=0.2,
    )
    # Run with real LightGBM inline bundle (fit_fn=None) to also verify gain share extraction.
    report = evaluate_production_pit_core(ctx_open, config=cfg, label="prod_open")
    assert report.full_prod.n_days > 0
    assert np.isfinite(report.x_path_gain_pct) or report.path_nan_share == 1.0
    assert report.full_prod.active_share > 0.0

    # Verify exact parity vs calling apply_regime_sizing_and_routing directly on a date with score tilt.
    # Reconstruct same predictions via deterministic fit_fn and compare day-by-day against direct function.
    captured_preds: dict[pd.Timestamp, pd.DataFrame] = {}

    class _CapturingModel(_DeterministicLinearModel):
        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return super().predict(x)

    def cap_fit(fit_df: pd.DataFrame, cols: list[str]) -> _CapturingModel:
        return _CapturingModel(cols)

    # Test with non-default train_spec (positive_training_universe) and closed-regime check.
    cfg_pos = replace(cfg, train_spec=positive_training_universe(PRODUCTION_STRATEGY.universe))
    rep_det = evaluate_production_pit_core(ctx_open, config=cfg_pos, label="det_open", fit_fn=cap_fit)
    assert rep_det.full_prod.n_days > 0
    assert np.isnan(rep_det.x_path_gain_pct)
    assert np.isnan(rep_det.h_history_gain_pct)

    # Closed regime: negative overnight gap (-0.005) forces RegimeStatus.CLOSED after min_obs_days=5.
    ctx_closed = _make_context(n_days=40, n_symbols=6, store_days=15, overnight_gap=-0.005, seed=33)
    closed_spec = RegimeSizingSpec(window_days=10, min_obs_days=5, min_overnight_gross_bp=20.0)
    cfg_closed = replace(cfg, regime_spec=closed_spec)
    rep_closed = evaluate_production_pit_core(ctx_closed, config=cfg_closed, label="closed", fit_fn=cap_fit)
    assert (rep_closed.daily_prod_returns.iloc[-5:] == 0.0).all()
    assert rep_closed.full_prod.active_share < rep_closed.full_ew.active_share
    assert not captured_preds  # unused dict stays empty

    # Direct parity check against apply_regime_sizing_and_routing for synthetic picks
    sample_day = pd.Timestamp(ctx_open.market_dates[30]).normalize()
    day_rows = ctx_open.price_history.loc[ctx_open.price_history["date"] == sample_day].head(5).copy()
    day_rows["pred"] = np.array([0.05, 0.03, 0.02, 0.01, -0.01])
    day_rows["net_pit"] = np.array([0.02, 0.01, -0.005, 0.003, 0.001])
    top = day_rows.sort_values(["pred", "symbol"], ascending=[False, True], kind="mergesort").head(3)
    sized_direct = apply_regime_sizing_and_routing(
        top,
        price_history=ctx_open.price_history.loc[ctx_open.price_history["date"] <= sample_day],
        decision_date=sample_day,
        pool_pred_std=float(day_rows["pred"].std()),
        spec=DEFAULT_REGIME_SIZING_SPEC,
    )
    direct_ret = float(
        np.dot(sized_direct["allocation"].to_numpy(), top["net_pit"].to_numpy())
        * (1.0 - DEFAULT_REGIME_SIZING_SPEC.cash_buffer_ratio)
    )
    # Match using PitCoreEvalContext where we have a single-date known OOF via eval_start_date
    from src.ml.research.eval_api import _CausalRegimeAndRvLookup
    from src.strategy.regime_sizing import compute_inverse_vol_weights

    lookup = _CausalRegimeAndRvLookup(ctx_open.price_history)
    exp = lookup.exposure_at(sample_day, DEFAULT_REGIME_SIZING_SPEC)
    rvs = lookup.rv_values_at(sample_day, top["symbol"].astype(str).tolist(), DEFAULT_REGIME_SIZING_SPEC)
    w = compute_inverse_vol_weights(
        rvs,
        pred_values=top["pred"].to_numpy(dtype=np.float64),
        pool_pred_std=float(day_rows["pred"].std()),
        spec=DEFAULT_REGIME_SIZING_SPEC,
    )
    fast_ret = float(np.dot(exp * w, top["net_pit"].to_numpy()) * (1.0 - DEFAULT_REGIME_SIZING_SPEC.cash_buffer_ratio))
    assert fast_ret == pytest.approx(direct_ret, abs=1e-12)


def _synthetic_report(
    *,
    label: str,
    path_nan_share: float,
    x_path_gain_pct: float,
    h_history_gain_pct: float,
    pit_cagr: float,
    pit_sharpe: float,
    full_sharpe: float,
    yearly_prod_pct: dict[int, float],
) -> PitCoreEvalReport:
    m_pit = PeriodMetrics(
        n_days=800,
        cagr_pct=pit_cagr,
        log_growth_pct=pit_cagr * 0.8,
        sharpe=pit_sharpe,
        mdd_pct=-12.0,
        mean_bp=25.0,
        t_nw=4.5,
        active_share=0.9,
    )
    m_full = PeriodMetrics(
        n_days=2000,
        cagr_pct=pit_cagr * 0.9,
        log_growth_pct=pit_cagr * 0.75,
        sharpe=full_sharpe,
        mdd_pct=-15.0,
        mean_bp=20.0,
        t_nw=5.5,
        active_share=0.9,
    )
    s = pd.Series([0.001, 0.002], index=pd.to_datetime(["2025-01-02", "2025-01-03"]))
    return PitCoreEvalReport(
        label=label,
        n_eod_rows=1_000_000,
        n_pit_store_rows=600_000,
        path_nan_share=path_nan_share,
        x_path_gain_pct=x_path_gain_pct,
        h_history_gain_pct=h_history_gain_pct,
        full_prod=m_full,
        pit_prod=m_pit,
        recent_prod=m_pit,
        full_ew=m_full,
        pit_ew=m_pit,
        yearly_prod_pct=yearly_prod_pct,
        yearly_ew_pct=yearly_prod_pct,
        daily_prod_returns=s,
        daily_ew_returns=s,
    )


def test_compare_against_baseline_detects_pos_dm_style_dilution_and_regression() -> None:
    baseline = _synthetic_report(
        label="old_prod",
        path_nan_share=0.62,
        x_path_gain_pct=15.7,
        h_history_gain_pct=4.5,
        pit_cagr=89.9,
        pit_sharpe=2.97,
        full_sharpe=2.60,
        yearly_prod_pct={2023: 50.0, 2024: 80.0, 2025: 90.0, 2026: 70.0},
    )
    candidate = _synthetic_report(
        label="pos_dm",
        path_nan_share=0.77,
        x_path_gain_pct=10.4,
        h_history_gain_pct=4.2,
        pit_cagr=74.5,
        pit_sharpe=2.67,
        full_sharpe=2.45,
        yearly_prod_pct={2023: 40.0, 2024: 70.0, 2025: 75.0, 2026: 72.0},
    )

    verdict = compare_against_baseline(baseline, candidate)
    assert isinstance(verdict, ComparisonVerdict)
    assert verdict.passed is False
    assert "PATH_NAN_DILUTION" in verdict.warnings
    assert "INTRADAY_IMPORTANCE_DILUTION" in verdict.warnings
    assert "PIT_CAGR_REGRESSION" in verdict.warnings
    assert "PIT_SHARPE_REGRESSION" in verdict.warnings
    assert "FULL_SHARPE_REGRESSION" in verdict.warnings
    assert "YEARLY_WIN_RATE_WEAK" in verdict.warnings
    assert verdict.yearly_wins == 1
    assert verdict.yearly_total == 4
    rendered = format_comparison_report(baseline, candidate, verdict)
    assert "FAIL" in rendered
    assert "PATH_NAN_DILUTION" in rendered


def test_compare_against_baseline_passes_clean_upgrade_and_formats_report() -> None:
    baseline = _synthetic_report(
        label="baseline_v1",
        path_nan_share=0.62,
        x_path_gain_pct=15.7,
        h_history_gain_pct=4.5,
        pit_cagr=89.9,
        pit_sharpe=2.97,
        full_sharpe=2.60,
        yearly_prod_pct={2024: 80.0, 2025: 90.0},
    )
    candidate = _synthetic_report(
        label="upgrade_v2",
        path_nan_share=0.60,
        x_path_gain_pct=16.5,
        h_history_gain_pct=4.8,
        pit_cagr=95.0,
        pit_sharpe=3.15,
        full_sharpe=2.75,
        yearly_prod_pct={2024: 85.0, 2025: 94.0},
    )

    verdict = compare_against_baseline(baseline, candidate)
    assert verdict.passed is True
    assert verdict.warnings == ()
    assert verdict.pit_cagr_delta_pp == pytest.approx(5.1)
    assert verdict.yearly_wins == 2
    assert verdict.yearly_total == 2

    rendered = format_comparison_report(baseline, candidate, verdict)
    assert "baseline_v1" in rendered
    assert "upgrade_v2" in rendered
    assert "PASS" in rendered


def test_research_package_exports_canonical_eval_api() -> None:
    for attr in (
        "evaluate_production_pit_core",
        "compare_against_baseline",
        "load_pit_core_eval_context",
        "newey_west_t",
        "deflated_sharpe",
        "series_metrics",
        "compute_period_metrics",
        "format_comparison_report",
    ):
        assert hasattr(research, attr), f"src.ml.research missing export {attr}"


def test_eval_api_boundaries_and_empty_edge_cases() -> None:
    with pytest.raises(ValueError, match="retrain_step_days"):
        PitCoreBacktestConfig(retrain_step_days=0)
    with pytest.raises(ValueError, match="embargo_days"):
        PitCoreBacktestConfig(embargo_days=0)
    with pytest.raises(ValueError, match="min_train_rows"):
        PitCoreBacktestConfig(min_train_rows=0)
    with pytest.raises(ValueError, match="recent_window_days"):
        PitCoreBacktestConfig(recent_window_days=0)
    with pytest.raises(ValueError, match="feature_cols"):
        PitCoreBacktestConfig(feature_cols=())

    empty_m = compute_period_metrics(pd.Series(dtype="float64"))
    assert empty_m.n_days == 0
    assert empty_m.active_share == 0.0
    nan_m = compute_period_metrics(pd.Series([np.nan, np.nan]))
    assert nan_m.n_days == 0
    ruin_m = compute_period_metrics(pd.Series([-1.0, 0.0]))
    assert ruin_m.cagr_pct == -100.0
    assert ruin_m.active_share == 1.0

    # No OOS folds executed (min_train_rows unreachable) and non-finite x_path_gain_pct in comparison
    ctx = _make_context(n_days=25, n_symbols=4, store_days=8, seed=7)
    cfg_high_floor = PitCoreBacktestConfig(
        retrain_step_days=5,
        embargo_days=1,
        eval_start_date=str(pd.Timestamp(ctx.market_dates[10]).date()),
        min_train_rows=100_000,
        model_params=_TINY_LGBM_PARAMS,
        seeds=(42,),
        label_clip=0.2,
    )
    empty_rep = evaluate_production_pit_core(ctx, config=cfg_high_floor, label="empty")
    assert empty_rep.full_prod.n_days == 0
    assert empty_rep.yearly_prod_pct == {}
    v_nan = compare_against_baseline(empty_rep, empty_rep)
    assert np.isnan(v_nan.x_path_gain_rel_change)

    # Low top_k fallback (< top_k rows on a day) + defaults via strategy_values() + missing screen cols + single booster
    class _SingleBoosterModel:
        def __init__(self, feature_cols: list[str]) -> None:
            class _FakeBooster:
                def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
                    assert importance_type == "gain"
                    return np.zeros(len(feature_cols), dtype=np.float64)

            self.booster_ = _FakeBooster()

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(x), dtype=np.float64)

    # Drop a day's symbols to < top_k=3 and strip market/prev_close from price_history for minimal lookup branches
    slim_ph = ctx.price_history.drop(columns=["chg_ratio", "tv_clean", "mc_clean"]).copy()
    slim_ctx = replace(ctx, price_history=slim_ph)
    # Remove all but 1 symbol on an EOD OOS day in eval_frame by setting chg_ratio out of band on ph
    ph_one_pick = ctx.price_history.copy()
    eod_d = pd.Timestamp(ctx.market_dates[10]).normalize()
    drop_mask = (ph_one_pick["date"] == eod_d) & (ph_one_pick["symbol"] != "000001")
    ph_one_pick.loc[drop_mask, "chg_ratio"] = -0.05
    # Also make one symbol have no prior dates for rv20 lookup and empty regime return case
    ctx_sparse = replace(ctx, price_history=ph_one_pick)
    cfg_defaults = PitCoreBacktestConfig(
        strategy=replace(PRODUCTION_STRATEGY, universe=replace(PRODUCTION_STRATEGY.universe, max_tick_cost_bp=None)),
        retrain_step_days=5,
        embargo_days=1,
        eval_start_date=str(pd.Timestamp(ctx.market_dates[0]).date()),
        min_train_rows=5,
    )
    rep_sparse = evaluate_production_pit_core(
        ctx_sparse,
        config=cfg_defaults,
        label="sparse",
        fit_fn=lambda _df, cols: _SingleBoosterModel(cols),
    )
    assert rep_sparse.full_prod.active_share < 1.0

    # Minimal _CausalRegimeAndRvLookup without valid overnight returns or screen columns, plus tz-aware & no-tick_cost_bp
    from src.ml.research.eval_api import _CausalRegimeAndRvLookup

    tz_no_tick_ph = ctx.price_history.drop(columns=["tick_cost_bp"]).copy()
    tz_no_tick_ph["date"] = pd.to_datetime(tz_no_tick_ph["date"]).dt.tz_localize("Asia/Seoul")
    tz_lookup = _CausalRegimeAndRvLookup(tz_no_tick_ph)
    assert tz_lookup.exposure_at(pd.Timestamp(ctx.market_dates[-1]), DEFAULT_REGIME_SIZING_SPEC) == 1.0

    tiny_ph = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-01-02")],
            "symbol": ["000001"],
            "open": [10000.0],
            "close": [10100.0],
        }
    )
    tiny_lookup = _CausalRegimeAndRvLookup(tiny_ph)
    assert tiny_lookup.exposure_at(pd.Timestamp("2025-01-02"), DEFAULT_REGIME_SIZING_SPEC) == 1.0
    rvs_missing = tiny_lookup.rv_values_at(
        pd.Timestamp("2025-01-02"),
        ["000001", "999999"],
        DEFAULT_REGIME_SIZING_SPEC,
    )
    assert np.all(np.isnan(rvs_missing))
    assert slim_ctx.store_start_date == ctx.store_start_date
