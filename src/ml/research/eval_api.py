"""Canonical production-parity PIT-CORE walk-forward evaluation and regression gate."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.execution.cost_model import tick_cost_bp as _tick_cost_bp
from src.ml.bundle import build_inline_bundle
from src.ml.pit_core_features import (
    CORE_HISTORY_COLUMNS,
    PIT_CORE_HISTORY_FEATURES,
    PIT_CORE_PATH_FEATURES,
)
from src.ml.pit_core_train import (
    HUBER_DELTA,
    build_core_training_frame,
    read_pit_store,
)
from src.ml.research.pit_walkforward import newey_west_t
from src.ml.research.v3_engine import load_and_prepare_price_history
from src.ml.topk_contract import PIT_CORE_FEATURE_COLS
from src.ml.topk_history_features import HISTORY_LOOKBACK_CALENDAR_DAYS
from src.strategy.contract import (
    KRX_DAILY_LIMIT_RATIO,
    MAX_TICK_COST_BP,
    PRODUCTION_STRATEGY,
    StrategySpec,
    UniverseSpec,
    derive_chg_ratio,
    training_universe,
)
from src.strategy.regime_sizing import (
    DEFAULT_REGIME_SIZING_SPEC,
    RegimeSizingSpec,
    compute_inverse_vol_weights,
)
from src.strategy.store import strategy_values

__all__ = [
    "DEFAULT_BACKTEST_CONFIG",
    "DEFAULT_EMBARGO_DAYS",
    "DEFAULT_EVAL_START_DATE",
    "DEFAULT_MIN_TRAIN_ROWS",
    "DEFAULT_RECENT_WINDOW_DAYS",
    "DEFAULT_RETRAIN_STEP_DAYS",
    "MAX_INTRADAY_GAIN_DROP_RATIO",
    "MAX_PATH_NAN_DILUTION_DELTA",
    "MIN_YEARLY_WIN_SHARE",
    "TRADING_DAYS_PER_YEAR",
    "ComparisonVerdict",
    "PeriodMetrics",
    "PitCoreBacktestConfig",
    "PitCoreEvalContext",
    "PitCoreEvalReport",
    "compare_against_baseline",
    "compute_period_metrics",
    "evaluate_production_pit_core",
    "format_comparison_report",
    "load_pit_core_eval_context",
]

DEFAULT_RETRAIN_STEP_DAYS: int = 63
DEFAULT_EMBARGO_DAYS: int = 1
DEFAULT_EVAL_START_DATE: str = "2018-01-01"
DEFAULT_RECENT_WINDOW_DAYS: int = 504
DEFAULT_MIN_TRAIN_ROWS: int = 2000
MAX_PATH_NAN_DILUTION_DELTA: float = 0.05
MAX_INTRADAY_GAIN_DROP_RATIO: float = 0.20
MIN_YEARLY_WIN_SHARE: float = 0.50
TRADING_DAYS_PER_YEAR: float = 252.0

_MIN_LOG1P_RETURN: float = -0.999999
_BP_PER_UNIT: float = 10000.0
_KCA_POOL_CHG_MIN: float = 0.02
_KCA_POOL_CHG_MAX: float = 0.10
_KCA_POOL_MIN_TV_100M: float = 100.0
_KCA_POOL_MIN_MC_100M: float = 500.0
_KCA_POOL_MAX_TICK_BP: float = MAX_TICK_COST_BP
_FILTER_TOL: float = 1e-6
_CHG_TOL: float = 1e-9


@dataclass(frozen=True)
class PitCoreEvalContext:
    """Self-contained panel, calendar, PIT row store, and history inputs for evaluation."""

    price_history: pd.DataFrame
    market_dates: np.ndarray
    d_to_idx: dict[pd.Timestamp, int]
    store: pd.DataFrame
    raw_history: pd.DataFrame
    store_start_date: pd.Timestamp


@dataclass(frozen=True)
class PitCoreBacktestConfig:
    """Typed walk-forward evaluation configuration matching production PIT-CORE contracts."""

    strategy: StrategySpec = PRODUCTION_STRATEGY
    train_spec: UniverseSpec | None = None
    regime_spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC
    feature_cols: tuple[str, ...] = tuple(PIT_CORE_FEATURE_COLS)
    model_params: Mapping[str, Any] | None = None
    seeds: tuple[int, ...] | None = None
    label_clip: float | None = None
    retrain_step_days: int = DEFAULT_RETRAIN_STEP_DAYS
    embargo_days: int = DEFAULT_EMBARGO_DAYS
    eval_start_date: str = DEFAULT_EVAL_START_DATE
    min_train_rows: int = DEFAULT_MIN_TRAIN_ROWS
    recent_window_days: int = DEFAULT_RECENT_WINDOW_DAYS

    def __post_init__(self) -> None:
        if self.retrain_step_days < 1:
            raise ValueError(f"retrain_step_days must be >= 1, got {self.retrain_step_days}")
        if self.embargo_days < 1:
            raise ValueError(f"embargo_days must be >= 1, got {self.embargo_days}")
        if self.min_train_rows < 1:
            raise ValueError(f"min_train_rows must be >= 1, got {self.min_train_rows}")
        if self.recent_window_days < 1:
            raise ValueError(f"recent_window_days must be >= 1, got {self.recent_window_days}")
        if len(self.feature_cols) < 1:
            raise ValueError("feature_cols must contain at least one feature")


DEFAULT_BACKTEST_CONFIG: PitCoreBacktestConfig = PitCoreBacktestConfig()


@dataclass(frozen=True)
class PeriodMetrics:
    """Summary return and risk metrics for a contiguous evaluation window."""

    n_days: int
    cagr_pct: float
    log_growth_pct: float
    sharpe: float
    mdd_pct: float
    mean_bp: float
    t_nw: float
    active_share: float


@dataclass(frozen=True)
class PitCoreEvalReport:
    """Walk-forward OOS performance and feature-dilution diagnostics for one configuration."""

    label: str
    n_eod_rows: int
    n_pit_store_rows: int
    path_nan_share: float
    x_path_gain_pct: float
    h_history_gain_pct: float
    full_prod: PeriodMetrics
    pit_prod: PeriodMetrics
    recent_prod: PeriodMetrics
    full_ew: PeriodMetrics
    pit_ew: PeriodMetrics
    yearly_prod_pct: dict[int, float]
    yearly_ew_pct: dict[int, float]
    daily_prod_returns: pd.Series
    daily_ew_returns: pd.Series


@dataclass(frozen=True)
class ComparisonVerdict:
    """Fail-closed comparison verdict between a production baseline and candidate report."""

    baseline_label: str
    candidate_label: str
    passed: bool
    warnings: tuple[str, ...]
    pit_cagr_delta_pp: float
    pit_sharpe_delta: float
    full_sharpe_delta: float
    path_nan_share_delta: float
    x_path_gain_rel_change: float
    yearly_wins: int
    yearly_total: int


def _resolve_existing_path(
    explicit: str | Path | None,
    candidates: Sequence[Path],
    *,
    is_dir: bool = False,
    label: str,
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not (path.is_dir() if is_dir else path.is_file()):
            raise FileNotFoundError(f"{label} not found: {path}")
        return path
    for cand in candidates:
        if cand.is_dir() if is_dir else cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"{label} not found; searched: [{searched}]")


def load_pit_core_eval_context(
    data_root: str | Path,
    *,
    price_history_path: str | Path | None = None,
    classification_path: str | Path | None = None,
    pit_store_path: str | Path | None = None,
) -> PitCoreEvalContext:
    """Load price history, classification panel, PIT store, and CORE history from an explicit root."""
    root = Path(data_root)
    ph_path = _resolve_existing_path(
        price_history_path,
        [root / "history" / "price_history.parquet", root / "price_history.parquet"],
        label="price_history",
    )
    cls_path = _resolve_existing_path(
        classification_path,
        [
            root / "history" / "altdata" / "security_classification.parquet",
            root / "altdata" / "security_classification.parquet",
        ],
        label="security_classification",
    )
    store_path = _resolve_existing_path(
        pit_store_path,
        [root / "history" / "pit_train", root / "pit_train", root / "pit_train_rows"],
        is_dir=True,
        label="pit_train",
    )

    if (store_path / "rows").is_dir():
        store = read_pit_store(store_path)
    else:
        files = sorted(store_path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"pit_train store contains no parquet files: {store_path}")
        store = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        store["date"] = pd.to_datetime(store["date"]).dt.normalize()
        store["symbol"] = store["symbol"].astype(str)
        store = store.sort_values(["date", "symbol"]).reset_index(drop=True)

    store_start_date = pd.Timestamp(store["date"].min()).normalize()
    history_start = store_start_date - pd.Timedelta(days=HISTORY_LOOKBACK_CALENDAR_DAYS)
    raw_history = pd.read_parquet(
        ph_path,
        columns=list(CORE_HISTORY_COLUMNS),
        filters=[("date", ">=", history_start)],
    )
    ph, market_dates, d_to_idx = load_and_prepare_price_history(ph_path, classification_path=cls_path)
    return PitCoreEvalContext(
        price_history=ph,
        market_dates=market_dates,
        d_to_idx=d_to_idx,
        store=store,
        raw_history=raw_history,
        store_start_date=store_start_date,
    )


def compute_period_metrics(returns: pd.Series, *, active: pd.Series | None = None) -> PeriodMetrics:
    """Compute annualized CAGR, log growth, Sharpe, MDD, mean bp, Newey-West t, and active share."""
    nan = float("nan")
    if returns.empty:
        return PeriodMetrics(
            n_days=0,
            cagr_pct=nan,
            log_growth_pct=nan,
            sharpe=nan,
            mdd_pct=nan,
            mean_bp=nan,
            t_nw=nan,
            active_share=0.0,
        )
    vals = pd.to_numeric(returns, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.any():
        return PeriodMetrics(
            n_days=0,
            cagr_pct=nan,
            log_growth_pct=nan,
            sharpe=nan,
            mdd_pct=nan,
            mean_bp=nan,
            t_nw=nan,
            active_share=0.0,
        )
    r = vals[finite]
    n_days = int(r.size)
    eq = np.cumprod(1.0 + r)
    cagr_pct = float((eq[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0) * 100.0) if eq[-1] > 0.0 else -100.0
    log_growth_pct = float(np.log1p(np.maximum(r, _MIN_LOG1P_RETURN)).mean() * TRADING_DAYS_PER_YEAR * 100.0)
    std = float(r.std(ddof=1)) if n_days > 1 else nan
    sharpe = float(r.mean() / std * math.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 and std > 0.0 else nan
    peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    mdd_pct = float(((eq / peak) - 1.0).min() * 100.0)
    mean_bp = float(r.mean() * _BP_PER_UNIT)
    t_nw = float(newey_west_t(r))
    if active is None:
        active_share = 1.0
    else:
        act_arr = active.reindex(returns.index).fillna(False).to_numpy(dtype=bool)[finite]
        active_share = float(act_arr.mean())
    return PeriodMetrics(
        n_days=n_days,
        cagr_pct=cagr_pct,
        log_growth_pct=log_growth_pct,
        sharpe=sharpe,
        mdd_pct=mdd_pct,
        mean_bp=mean_bp,
        t_nw=t_nw,
        active_share=active_share,
    )


def _filter_eval_universe(frame: pd.DataFrame, universe: UniverseSpec) -> pd.DataFrame:
    chg = pd.to_numeric(frame["chg_ratio"], errors="coerce").to_numpy(dtype=np.float64)
    tv = np.expm1(pd.to_numeric(frame["log_tv"], errors="coerce").to_numpy(dtype=np.float64))
    mc = np.expm1(pd.to_numeric(frame["log_mc"], errors="coerce").to_numpy(dtype=np.float64))
    net = pd.to_numeric(frame["net_pit"], errors="coerce").to_numpy(dtype=np.float64)
    mask = (
        np.isfinite(chg)
        & (chg >= float(universe.chg_min) - _CHG_TOL)
        & (chg <= float(universe.chg_max) + _CHG_TOL)
        & np.isfinite(tv)
        & (tv >= float(universe.min_trade_value_100m) - _FILTER_TOL)
        & np.isfinite(mc)
        & (mc >= float(universe.min_market_cap_100m) - _FILTER_TOL)
        & np.isfinite(net)
    )
    if universe.max_tick_cost_bp is not None:
        tick = pd.to_numeric(frame["f_tick_cost"], errors="coerce").to_numpy(dtype=np.float64)
        mask = mask & np.isfinite(tick) & (tick <= float(universe.max_tick_cost_bp) + _CHG_TOL)
    return frame.loc[mask].copy().reset_index(drop=True)


def _extract_feature_gain_shares(model: Any, feature_cols: Sequence[str]) -> tuple[float, float]:
    models = getattr(model, "models", None)
    if models is None:
        if hasattr(model, "booster_"):
            models = [model]
        else:
            return float("nan"), float("nan")
    gain = np.zeros(len(feature_cols), dtype=np.float64)
    has_booster = False
    for member in models:
        booster = getattr(member, "booster_", None)
        if booster is not None:
            has_booster = True
            gain += np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    total = float(gain.sum())
    if not has_booster or total <= 0.0:
        return float("nan"), float("nan")
    shares = gain / total * 100.0
    col_idx = {col: idx for idx, col in enumerate(feature_cols)}
    x_pct = float(sum(shares[col_idx[c]] for c in PIT_CORE_PATH_FEATURES if c in col_idx))
    h_pct = float(sum(shares[col_idx[c]] for c in PIT_CORE_HISTORY_FEATURES if c in col_idx))
    return x_pct, h_pct


def _normalize_date_col(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def _kca_pool_screen_mask(work: pd.DataFrame, close_arr: np.ndarray) -> np.ndarray:
    tv_col = (
        "tv_clean"
        if "tv_clean" in work.columns
        else ("trade_value_100m" if "trade_value_100m" in work.columns else None)
    )
    mc_col = (
        "mc_clean"
        if "mc_clean" in work.columns
        else ("market_cap_100m" if "market_cap_100m" in work.columns else None)
    )
    has_chg = "chg_ratio" in work.columns or "prev_close" in work.columns
    has_tick = "tick_cost_bp" in work.columns or "market" in work.columns
    if not (has_chg and tv_col is not None and mc_col is not None and has_tick):
        return np.ones(len(work), dtype=bool)
    chg = (
        pd.to_numeric(work["chg_ratio"], errors="coerce").to_numpy(dtype=np.float64)
        if "chg_ratio" in work.columns
        else derive_chg_ratio(close_arr, pd.to_numeric(work["prev_close"], errors="coerce").to_numpy(dtype=np.float64))
    )
    tv = pd.to_numeric(work[tv_col], errors="coerce").to_numpy(dtype=np.float64)
    mc = pd.to_numeric(work[mc_col], errors="coerce").to_numpy(dtype=np.float64)
    if "tick_cost_bp" in work.columns:
        tcb = pd.to_numeric(work["tick_cost_bp"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        tcb = np.asarray(
            _tick_cost_bp(
                close_arr,
                work["_date"].to_numpy(dtype="datetime64[ns]"),
                work["market"].astype(str).to_numpy(dtype=object),
            ),
            dtype=np.float64,
        )
    return np.asarray(
        np.isfinite(chg)
        & (chg >= _KCA_POOL_CHG_MIN)
        & (chg <= _KCA_POOL_CHG_MAX)
        & np.isfinite(tv)
        & (tv >= _KCA_POOL_MIN_TV_100M)
        & np.isfinite(mc)
        & (mc >= _KCA_POOL_MIN_MC_100M)
        & np.isfinite(tcb)
        & (tcb <= _KCA_POOL_MAX_TICK_BP),
        dtype=bool,
    )


class _CausalRegimeAndRvLookup:
    """One-pass causal precomputation matching compute_overnight_pool_regime and compute_trailing_rv20_map."""

    def __init__(self, price_history: pd.DataFrame) -> None:
        ph_day = _normalize_date_col(price_history["date"])
        valid = ph_day.notna()
        work = price_history.loc[valid].copy()
        work["_date"] = ph_day.loc[valid].to_numpy()
        work["_symbol"] = work["symbol"].astype(str).str.zfill(6)
        work["_open"] = pd.to_numeric(work["open"], errors="coerce").astype("float64")
        work["_close"] = pd.to_numeric(work["close"], errors="coerce").astype("float64")
        work = work.sort_values(["_symbol", "_date"], kind="mergesort")
        work = work.drop_duplicates(subset=["_symbol", "_date"], keep="last").reset_index(drop=True)

        unique_dates = np.sort(work["_date"].unique())
        d_idx = np.searchsorted(unique_dates, work["_date"].to_numpy())
        sym_arr = work["_symbol"].to_numpy()
        next_open = work["_open"].groupby(sym_arr, sort=False).shift(-1).to_numpy(dtype=np.float64)
        next_date = work["_date"].groupby(sym_arr, sort=False).shift(-1)
        next_d_idx = pd.Series(d_idx, index=work.index).groupby(sym_arr, sort=False).shift(-1).to_numpy(dtype=np.float64)

        close_arr = work["_close"].to_numpy(dtype=np.float64)
        screen_ok = _kca_pool_screen_mask(work, close_arr)
        consec = np.isfinite(next_d_idx) & ((next_d_idx - d_idx) == 1.0)
        valid_px = np.isfinite(close_arr) & (close_arr > 0.0) & np.isfinite(next_open) & (next_open > 0.0)
        eligible = consec & valid_px & screen_ok

        gross = np.full(len(work), np.nan, dtype=np.float64)
        gross[eligible] = (next_open[eligible] - close_arr[eligible]) / close_arr[eligible]
        valid_ret = eligible & np.isfinite(gross) & (np.abs(gross) <= KRX_DAILY_LIMIT_RATIO)

        if valid_ret.any():
            daily_means = (
                pd.Series(gross[valid_ret] * _BP_PER_UNIT, dtype="float64")
                .groupby(next_date.to_numpy()[valid_ret], sort=True)
                .mean()
            )
            self._mean_dates = daily_means.index.to_numpy(dtype="datetime64[ns]")
            self._mean_vals = daily_means.to_numpy(dtype=np.float64)
        else:
            self._mean_dates = np.empty(0, dtype="datetime64[ns]")
            self._mean_vals = np.empty(0, dtype=np.float64)

        self._sym_series: dict[str, tuple[np.ndarray, np.ndarray]] = {
            str(sym): (
                grp["_date"].to_numpy(dtype="datetime64[ns]"),
                grp["_close"].to_numpy(dtype=np.float64),
            )
            for sym, grp in work.groupby("_symbol", sort=False)
        }

    def exposure_at(self, decision_date: pd.Timestamp, spec: RegimeSizingSpec) -> float:
        if self._mean_dates.size == 0:
            return 1.0
        dec_np = np.datetime64(pd.Timestamp(decision_date).tz_localize(None).normalize())
        pos = int(np.searchsorted(self._mean_dates, dec_np, side="right"))
        tail = self._mean_vals[max(0, pos - spec.window_days) : pos]
        if tail.size < spec.min_obs_days:
            return 1.0
        return 1.0 if float(np.mean(tail)) > spec.min_overnight_gross_bp else 0.0

    def rv_values_at(self, decision_date: pd.Timestamp, symbols: Sequence[str], spec: RegimeSizingSpec) -> np.ndarray:
        dec_np = np.datetime64(pd.Timestamp(decision_date).tz_localize(None).normalize())
        out = np.full(len(symbols), np.nan, dtype=np.float64)
        for i, sym in enumerate(symbols):
            entry = self._sym_series.get(str(sym).zfill(6))
            if entry is None:
                continue
            dates_arr, closes_arr = entry
            idx = int(np.searchsorted(dates_arr, dec_np, side="left"))
            if idx < 2:
                continue
            lo = max(0, idx - spec.rv_window_days - 1)
            c_slice = closes_arr[lo:idx]
            rets = derive_chg_ratio(c_slice[1:], c_slice[:-1])
            tail_rets = rets[-spec.rv_window_days :]
            finite_rets = tail_rets[np.isfinite(tail_rets)]
            if finite_rets.size >= spec.rv_min_obs_days:
                out[i] = float(np.std(finite_rets, ddof=1))
        return out


def _yearly_compounded_pct(series: pd.Series) -> dict[int, float]:
    idx = pd.DatetimeIndex(series.index)
    return {
        int(year): float(((1.0 + grp).prod() - 1.0) * 100.0)
        for year, grp in series.groupby(idx.year, sort=True)
    }


def evaluate_production_pit_core(
    ctx: PitCoreEvalContext,
    *,
    config: PitCoreBacktestConfig = DEFAULT_BACKTEST_CONFIG,
    label: str = "candidate",
    fit_fn: Callable[[pd.DataFrame, list[str]], Any] | None = None,
) -> PitCoreEvalReport:
    """Run causal walk-forward OOS evaluation using production training, Huber bundle, and regime sizing."""
    if config.model_params is None or config.seeds is None or config.label_clip is None:
        values = strategy_values()
        eff_params = dict(values.ranker_model_params) if config.model_params is None else dict(config.model_params)
        eff_seeds = tuple(values.ranker_seeds) if config.seeds is None else tuple(config.seeds)
        eff_label_clip = float(values.label_clip) if config.label_clip is None else float(config.label_clip)
    else:
        eff_params = dict(config.model_params)
        eff_seeds = tuple(config.seeds)
        eff_label_clip = float(config.label_clip)

    train_frame = build_core_training_frame(
        ctx.price_history,
        ctx.market_dates,
        ctx.d_to_idx,
        store=ctx.store,
        raw_history=ctx.raw_history,
        spec=config.strategy,
        train_spec=config.train_spec,
        label_clip=eff_label_clip,
    )
    default_train_spec = training_universe(config.strategy.universe)
    if config.train_spec is None or config.train_spec == default_train_spec:
        eval_base = train_frame
    else:
        eval_base = build_core_training_frame(
            ctx.price_history,
            ctx.market_dates,
            ctx.d_to_idx,
            store=ctx.store,
            raw_history=ctx.raw_history,
            spec=config.strategy,
            train_spec=default_train_spec,
            label_clip=eff_label_clip,
        )
    eval_frame = _filter_eval_universe(eval_base, config.strategy.universe)

    n_eod_rows = int((train_frame["tier"] == "eod").sum())
    n_pit_store_rows = int((train_frame["tier"] != "eod").sum())

    feature_list = list(config.feature_cols)
    path_cols = [c for c in PIT_CORE_PATH_FEATURES if c in feature_list]
    all_dates = np.array(sorted(eval_frame["date"].unique()))
    start_idx = int(np.searchsorted(all_dates, pd.Timestamp(config.eval_start_date).normalize()))

    valid_mask = train_frame["exit_date"].notna() & np.isfinite(train_frame["train_label"].astype(float))
    train_valid = train_frame.loc[valid_mask]

    oof_parts: list[pd.DataFrame] = []
    path_nan_share = float("nan")
    x_path_gain_pct = float("nan")
    h_history_gain_pct = float("nan")

    for b in range(start_idx, len(all_dates), config.retrain_step_days):
        tr_idx = b - 1 - config.embargo_days
        if tr_idx < 0:
            continue
        tr_max = all_dates[tr_idx]
        fit = train_valid.loc[train_valid["date"] <= tr_max]
        if len(fit) < config.min_train_rows:
            continue
        te_dates = all_dates[b : min(b + config.retrain_step_days, len(all_dates))]
        te = eval_frame.loc[eval_frame["date"].isin(te_dates)].copy()
        if path_cols:
            path_nan_share = float(fit[path_cols].isna().all(axis=1).mean())
        if fit_fn is not None:
            model = fit_fn(fit, feature_list)
        else:
            bundle = build_inline_bundle(
                fit,
                feature_list,
                "train_label",
                "date",
                return_model_params=eff_params,
                huber_delta=HUBER_DELTA,
                seeds=eff_seeds,
            )
            model = bundle["return_model"]
        x_path_gain_pct, h_history_gain_pct = _extract_feature_gain_shares(model, feature_list)
        te_x = te[feature_list].replace([np.inf, -np.inf], np.nan)
        te["pred"] = np.asarray(model.predict(te_x), dtype=np.float64)
        oof_parts.append(te[["date", "symbol", "pred", "net_pit"]])

    if not oof_parts:
        empty_s = pd.Series(dtype="float64")
        empty_m = compute_period_metrics(empty_s, active=pd.Series(dtype=bool))
        return PitCoreEvalReport(
            label=label,
            n_eod_rows=n_eod_rows,
            n_pit_store_rows=n_pit_store_rows,
            path_nan_share=path_nan_share,
            x_path_gain_pct=x_path_gain_pct,
            h_history_gain_pct=h_history_gain_pct,
            full_prod=empty_m,
            pit_prod=empty_m,
            recent_prod=empty_m,
            full_ew=empty_m,
            pit_ew=empty_m,
            yearly_prod_pct={},
            yearly_ew_pct={},
            daily_prod_returns=empty_s,
            daily_ew_returns=empty_s,
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    lookup = _CausalRegimeAndRvLookup(ctx.price_history)
    top_k = int(config.strategy.top_k)
    buf_scale = 1.0 - float(config.regime_spec.cash_buffer_ratio)

    prod_rets: dict[pd.Timestamp, float] = {}
    ew_rets: dict[pd.Timestamp, float] = {}
    prod_acts: dict[pd.Timestamp, bool] = {}
    ew_acts: dict[pd.Timestamp, bool] = {}

    for d_raw, grp in oof.groupby("date", sort=True):
        d = pd.Timestamp(d_raw)
        if len(grp) < top_k:
            prod_rets[d] = 0.0
            ew_rets[d] = 0.0
            prod_acts[d] = False
            ew_acts[d] = False
            continue
        top = grp.sort_values(["pred", "symbol"], ascending=[False, True], kind="mergesort").head(top_k)
        ew_rets[d] = float(top["net_pit"].mean())
        ew_acts[d] = True
        exposure = lookup.exposure_at(d, config.regime_spec)
        if exposure <= 0.0:
            prod_rets[d] = 0.0
            prod_acts[d] = False
            continue
        rv_values = lookup.rv_values_at(d, top["symbol"].astype(str).tolist(), config.regime_spec)
        pred_values = pd.to_numeric(top["pred"], errors="coerce").to_numpy(dtype=np.float64)
        pool_std = float(grp["pred"].std())
        weights = compute_inverse_vol_weights(
            rv_values,
            pred_values=pred_values,
            pool_pred_std=pool_std,
            spec=config.regime_spec,
        )
        alloc = float(exposure) * weights
        prod_rets[d] = float(np.dot(alloc, top["net_pit"].to_numpy(dtype=np.float64))) * buf_scale
        prod_acts[d] = True

    daily_prod = pd.Series(prod_rets, dtype="float64").sort_index()
    daily_ew = pd.Series(ew_rets, dtype="float64").sort_index()
    act_prod = pd.Series(prod_acts, dtype=bool).sort_index()
    act_ew = pd.Series(ew_acts, dtype=bool).sort_index()

    pit_mask = daily_prod.index >= ctx.store_start_date
    recent_prod_s = daily_prod.iloc[-config.recent_window_days :]
    recent_act_s = act_prod.iloc[-config.recent_window_days :]

    return PitCoreEvalReport(
        label=label,
        n_eod_rows=n_eod_rows,
        n_pit_store_rows=n_pit_store_rows,
        path_nan_share=path_nan_share,
        x_path_gain_pct=x_path_gain_pct,
        h_history_gain_pct=h_history_gain_pct,
        full_prod=compute_period_metrics(daily_prod, active=act_prod),
        pit_prod=compute_period_metrics(daily_prod.loc[pit_mask], active=act_prod.loc[pit_mask]),
        recent_prod=compute_period_metrics(recent_prod_s, active=recent_act_s),
        full_ew=compute_period_metrics(daily_ew, active=act_ew),
        pit_ew=compute_period_metrics(daily_ew.loc[pit_mask], active=act_ew.loc[pit_mask]),
        yearly_prod_pct=_yearly_compounded_pct(daily_prod),
        yearly_ew_pct=_yearly_compounded_pct(daily_ew),
        daily_prod_returns=daily_prod,
        daily_ew_returns=daily_ew,
    )


def compare_against_baseline(
    baseline: PitCoreEvalReport,
    candidate: PitCoreEvalReport,
    *,
    max_path_nan_dilution: float = MAX_PATH_NAN_DILUTION_DELTA,
    max_intraday_gain_drop_ratio: float = MAX_INTRADAY_GAIN_DROP_RATIO,
    min_yearly_win_share: float = MIN_YEARLY_WIN_SHARE,
) -> ComparisonVerdict:
    """Compare candidate against baseline and fail closed on regression or intraday-feature dilution."""
    warnings: list[str] = []

    pit_cagr_delta = float(candidate.pit_prod.cagr_pct - baseline.pit_prod.cagr_pct)
    pit_sharpe_delta = float(candidate.pit_prod.sharpe - baseline.pit_prod.sharpe)
    full_sharpe_delta = float(candidate.full_prod.sharpe - baseline.full_prod.sharpe)
    path_nan_delta = float(candidate.path_nan_share - baseline.path_nan_share)

    if candidate.pit_prod.cagr_pct < baseline.pit_prod.cagr_pct:
        warnings.append("PIT_CAGR_REGRESSION")
    if candidate.pit_prod.sharpe < baseline.pit_prod.sharpe:
        warnings.append("PIT_SHARPE_REGRESSION")
    if candidate.full_prod.sharpe < baseline.full_prod.sharpe:
        warnings.append("FULL_SHARPE_REGRESSION")
    if path_nan_delta > max_path_nan_dilution:
        warnings.append("PATH_NAN_DILUTION")

    base_x = baseline.x_path_gain_pct
    cand_x = candidate.x_path_gain_pct
    if np.isfinite(base_x) and base_x > 0.0 and np.isfinite(cand_x):
        x_rel_change = float((cand_x - base_x) / base_x)
        if (base_x - cand_x) / base_x > max_intraday_gain_drop_ratio:
            warnings.append("INTRADAY_IMPORTANCE_DILUTION")
    else:
        x_rel_change = float("nan")

    shared_years = sorted(set(baseline.yearly_prod_pct) & set(candidate.yearly_prod_pct))
    yearly_total = len(shared_years)
    yearly_wins = sum(1 for y in shared_years if candidate.yearly_prod_pct[y] > baseline.yearly_prod_pct[y])
    if yearly_total > 0 and (yearly_wins / yearly_total) < min_yearly_win_share:
        warnings.append("YEARLY_WIN_RATE_WEAK")

    return ComparisonVerdict(
        baseline_label=baseline.label,
        candidate_label=candidate.label,
        passed=len(warnings) == 0,
        warnings=tuple(warnings),
        pit_cagr_delta_pp=pit_cagr_delta,
        pit_sharpe_delta=pit_sharpe_delta,
        full_sharpe_delta=full_sharpe_delta,
        path_nan_share_delta=path_nan_delta,
        x_path_gain_rel_change=x_rel_change,
        yearly_wins=yearly_wins,
        yearly_total=yearly_total,
    )


def format_comparison_report(
    baseline: PitCoreEvalReport,
    candidate: PitCoreEvalReport,
    verdict: ComparisonVerdict,
) -> str:
    """Render a compact multi-line comparison table covering windows, yearly returns, and verdict."""
    status = "PASS" if verdict.passed else "FAIL"
    lines = [
        f"=== PIT-CORE Evaluation Comparison: {baseline.label} vs {candidate.label} [{status}] ===",
        (
            f"Diagnostics: eod=({baseline.n_eod_rows:,} -> {candidate.n_eod_rows:,}) "
            f"pit=({baseline.n_pit_store_rows:,} -> {candidate.n_pit_store_rows:,}) "
            f"path_nan=({baseline.path_nan_share:.4f} -> {candidate.path_nan_share:.4f}, "
            f"delta={verdict.path_nan_share_delta:+.4f}) "
            f"x_gain=({baseline.x_path_gain_pct:.2f}% -> {candidate.x_path_gain_pct:.2f}%, "
            f"rel={verdict.x_path_gain_rel_change:+.1%}) "
            f"h_gain=({baseline.h_history_gain_pct:.2f}% -> {candidate.h_history_gain_pct:.2f}%)"
        ),
        f"{'Window':<18} {'Days':>5} {'CAGR%':>8} {'LogG%':>8} {'Sharpe':>7} {'MDD%':>8} {'MeanBp':>8} {'t_NW':>7}",
    ]
    windows = (
        ("Full Prod", baseline.full_prod, candidate.full_prod),
        ("PIT Prod", baseline.pit_prod, candidate.pit_prod),
        ("Recent Prod", baseline.recent_prod, candidate.recent_prod),
        ("Full EW", baseline.full_ew, candidate.full_ew),
        ("PIT EW", baseline.pit_ew, candidate.pit_ew),
    )
    for w_name, base_m, cand_m in windows:
        for tag, m in ((baseline.label, base_m), (candidate.label, cand_m)):
            lines.append(
                f"{f'{w_name} ({tag})':<18} {m.n_days:>5d} {m.cagr_pct:>8.2f} {m.log_growth_pct:>8.2f} "
                f"{m.sharpe:>7.2f} {m.mdd_pct:>8.2f} {m.mean_bp:>8.2f} {m.t_nw:>7.2f}"
            )
    all_years = sorted(set(baseline.yearly_prod_pct) | set(candidate.yearly_prod_pct))
    if all_years:
        lines.append(f"Yearly Prod (%): wins={verdict.yearly_wins}/{verdict.yearly_total}")
        for year in all_years:
            b_yr = baseline.yearly_prod_pct.get(year, float("nan"))
            c_yr = candidate.yearly_prod_pct.get(year, float("nan"))
            lines.append(f"  {year}: {baseline.label}={b_yr:+.2f}%  {candidate.label}={c_yr:+.2f}%  diff={c_yr - b_yr:+.2f}pp")
    warn_str = ", ".join(verdict.warnings) if verdict.warnings else "none"
    lines.append(f"Verdict: {status} | warnings=[{warn_str}]")
    return "\n".join(lines)
