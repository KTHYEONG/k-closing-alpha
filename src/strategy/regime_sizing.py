"""Causal overnight regime gating, inverse-volatility sizing, and hybrid execution routing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from src.execution.cost_model import tick_cost_bp as _tick_cost_bp
from src.strategy.contract import KRX_DAILY_LIMIT_RATIO, MAX_TICK_COST_BP, derive_chg_ratio

__all__ = [
    "DEFAULT_REGIME_SIZING_SPEC",
    "ExecutionRoute",
    "RegimeSizingSpec",
    "RegimeStatus",
    "RegimeVerdict",
    "apply_regime_sizing_and_routing",
    "classify_execution_route",
    "compute_inverse_vol_weights",
    "compute_overnight_pool_regime",
    "compute_trailing_rv20_map",
]

_REGIME_REQUIRED_COLS: tuple[str, ...] = ("date", "symbol", "open", "close")
_BP_PER_UNIT: float = 10000.0
_SCORE_TILT_STD_EPS: float = 1e-6
_KCA_POOL_CHG_MIN: float = 0.02
_KCA_POOL_CHG_MAX: float = 0.10
_KCA_POOL_MIN_TV_100M: float = 100.0
_KCA_POOL_MIN_MC_100M: float = 500.0
_KCA_POOL_MAX_TICK_BP: float = MAX_TICK_COST_BP


class ExecutionRoute(StrEnum):
    """Order-entry execution venue route selected at 15:20."""

    CONTINUOUS_1519 = "CONTINUOUS_1519"
    AUCTION_1530 = "AUCTION_1530"


class RegimeStatus(StrEnum):
    """Status of the causal overnight-pool regime gate."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    WARMUP_OPEN = "WARMUP_OPEN"
    NO_DATA_OPEN = "NO_DATA_OPEN"


@dataclass(frozen=True)
class RegimeSizingSpec:
    """Typed parameters for overnight regime gating, inverse-vol sizing, and hybrid routing."""

    window_days: int = 20
    min_obs_days: int = 10
    min_overnight_gross_bp: float = 20.0
    inv_vol_floor: float = 0.01
    inv_vol_fallback: float = 0.03
    rv_window_days: int = 20
    rv_min_obs_days: int = 10
    hybrid_tick_cost_cap_bp: float = 8.8
    hybrid_late_dip_threshold: float = -0.0066
    cash_buffer_ratio: float = 0.02
    score_tilt_strength: float = 0.6
    score_tilt_z_clip: float = 2.0

    def __post_init__(self) -> None:
        if self.window_days < 1:
            raise ValueError(f"window_days must be >= 1, got {self.window_days}")
        if not (1 <= self.min_obs_days <= self.window_days):
            raise ValueError(f"min_obs_days must satisfy 1 <= min_obs_days <= window_days, got {self.min_obs_days}")
        if self.rv_window_days < 1:
            raise ValueError(f"rv_window_days must be >= 1, got {self.rv_window_days}")
        if not (1 <= self.rv_min_obs_days <= self.rv_window_days):
            raise ValueError(
                f"rv_min_obs_days must satisfy 1 <= rv_min_obs_days <= rv_window_days, got {self.rv_min_obs_days}"
            )
        for name in (
            "min_overnight_gross_bp",
            "inv_vol_floor",
            "inv_vol_fallback",
            "hybrid_tick_cost_cap_bp",
            "hybrid_late_dip_threshold",
            "cash_buffer_ratio",
            "score_tilt_strength",
            "score_tilt_z_clip",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val!r}")
        if self.inv_vol_floor <= 0.0:
            raise ValueError(f"inv_vol_floor must be > 0, got {self.inv_vol_floor}")
        if self.inv_vol_fallback < self.inv_vol_floor:
            raise ValueError(f"inv_vol_fallback ({self.inv_vol_fallback}) < inv_vol_floor ({self.inv_vol_floor})")
        if not (0.0 <= self.cash_buffer_ratio < 1.0):
            raise ValueError(f"cash_buffer_ratio must be in [0, 1), got {self.cash_buffer_ratio}")
        if self.score_tilt_strength < 0.0:
            raise ValueError(f"score_tilt_strength must be >= 0, got {self.score_tilt_strength}")
        if self.score_tilt_z_clip <= 0.0:
            raise ValueError(f"score_tilt_z_clip must be > 0, got {self.score_tilt_z_clip}")


DEFAULT_REGIME_SIZING_SPEC: RegimeSizingSpec = RegimeSizingSpec()


@dataclass(frozen=True)
class RegimeVerdict:
    """Result of evaluating the causal overnight-pool regime gate."""

    exposure: float
    mean_gross_bp: float
    n_obs: int
    status: RegimeStatus


def _normalize_timestamp(ts: pd.Timestamp) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    if out.tzinfo is not None:
        out = out.tz_localize(None)
    return out.normalize()


def _normalize_date_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    return dt.dt.normalize()


def _kca_liquid_screen_mask(work: pd.DataFrame, close_arr: np.ndarray) -> np.ndarray:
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

    if "chg_ratio" in work.columns:
        chg = pd.to_numeric(work["chg_ratio"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        prev_close = pd.to_numeric(work["prev_close"], errors="coerce").to_numpy(dtype=np.float64)
        chg = derive_chg_ratio(close_arr, prev_close)

    tv = pd.to_numeric(work[tv_col], errors="coerce").to_numpy(dtype=np.float64)
    mc = pd.to_numeric(work[mc_col], errors="coerce").to_numpy(dtype=np.float64)

    if "tick_cost_bp" in work.columns:
        tcb = pd.to_numeric(work["tick_cost_bp"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        dates = work["_date"].to_numpy(dtype="datetime64[ns]")
        markets = work["market"].astype(str).to_numpy(dtype=object)
        tcb = np.asarray(_tick_cost_bp(close_arr, dates, markets), dtype=np.float64)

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


def compute_overnight_pool_regime(
    price_history: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    *,
    spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> RegimeVerdict:
    """Compute strictly causal overnight-pool gross regime realized at or before decision_date open."""
    if price_history is None or price_history.empty:
        return RegimeVerdict(exposure=1.0, mean_gross_bp=float("nan"), n_obs=0, status=RegimeStatus.NO_DATA_OPEN)
    if any(col not in price_history.columns for col in _REGIME_REQUIRED_COLS):
        return RegimeVerdict(exposure=1.0, mean_gross_bp=float("nan"), n_obs=0, status=RegimeStatus.NO_DATA_OPEN)

    dec_date = _normalize_timestamp(decision_date)
    ph_day = _normalize_date_series(price_history["date"])
    causal_mask = ph_day.notna() & (ph_day <= dec_date)
    work = price_history.loc[causal_mask].copy()
    work["_date"] = ph_day.loc[causal_mask].to_numpy()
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
    screen_ok = _kca_liquid_screen_mask(work, close_arr)
    consec = np.isfinite(next_d_idx) & ((next_d_idx - d_idx) == 1.0)
    valid_px = np.isfinite(close_arr) & (close_arr > 0.0) & np.isfinite(next_open) & (next_open > 0.0)
    eligible = consec & valid_px & screen_ok

    gross = np.full(len(work), np.nan, dtype=np.float64)
    gross[eligible] = (next_open[eligible] - close_arr[eligible]) / close_arr[eligible]
    valid_ret = eligible & np.isfinite(gross) & (np.abs(gross) <= KRX_DAILY_LIMIT_RATIO)

    if not valid_ret.any():
        return RegimeVerdict(exposure=1.0, mean_gross_bp=float("nan"), n_obs=0, status=RegimeStatus.WARMUP_OPEN)

    daily_means_bp = (
        pd.Series(gross[valid_ret] * _BP_PER_UNIT, dtype="float64")
        .groupby(next_date.to_numpy()[valid_ret], sort=True)
        .mean()
        .tail(spec.window_days)
    )
    n_obs = len(daily_means_bp)
    mean_bp = float(daily_means_bp.mean())
    if n_obs < spec.min_obs_days:
        return RegimeVerdict(exposure=1.0, mean_gross_bp=mean_bp, n_obs=n_obs, status=RegimeStatus.WARMUP_OPEN)
    if mean_bp > spec.min_overnight_gross_bp:
        return RegimeVerdict(exposure=1.0, mean_gross_bp=mean_bp, n_obs=n_obs, status=RegimeStatus.OPEN)
    return RegimeVerdict(exposure=0.0, mean_gross_bp=mean_bp, n_obs=n_obs, status=RegimeStatus.CLOSED)


def compute_inverse_vol_weights(
    rv_values: Sequence[float] | np.ndarray | pd.Series,
    *,
    pred_values: Sequence[float] | np.ndarray | pd.Series | None = None,
    pool_pred_std: float | None = None,
    spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> np.ndarray:
    """Return normalized inverse-volatility weights summing to 1.0, optionally tilted by clipped conviction z-scores."""
    arr = np.asarray(rv_values, dtype=np.float64).reshape(-1)
    pred_arr: np.ndarray | None = None
    if pred_values is not None:
        pred_arr = np.asarray(pred_values, dtype=np.float64).reshape(-1)
        if pred_arr.size != arr.size:
            raise ValueError(
                f"pred_values length ({pred_arr.size}) must match rv_values length ({arr.size})"
            )
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    valid_pos = np.isfinite(arr) & (arr > 0.0)
    eff_vol = np.where(valid_pos, np.maximum(arr, float(spec.inv_vol_floor)), float(spec.inv_vol_fallback))
    inv = 1.0 / eff_vol
    base = np.asarray(inv / float(inv.sum()), dtype=np.float64)
    if pred_arr is None or spec.score_tilt_strength == 0.0 or arr.size < 2:
        return base
    finite_pred = np.isfinite(pred_arr)
    if int(finite_pred.sum()) < 2:
        return base
    mu = float(np.mean(pred_arr[finite_pred]))
    if (
        pool_pred_std is not None
        and math.isfinite(float(pool_pred_std))
        and float(pool_pred_std) > _SCORE_TILT_STD_EPS
    ):
        sigma = float(pool_pred_std)
    else:
        sigma = float(np.std(pred_arr[finite_pred], ddof=0))
    if not math.isfinite(sigma) or sigma <= _SCORE_TILT_STD_EPS:
        return base
    safe_pred = np.where(finite_pred, pred_arr, mu)
    z = np.where(
        finite_pred,
        np.clip((safe_pred - mu) / sigma, -spec.score_tilt_z_clip, spec.score_tilt_z_clip),
        0.0,
    )
    tilted = inv * np.exp(float(spec.score_tilt_strength) * z)
    return np.asarray(tilted / float(tilted.sum()), dtype=np.float64)


def classify_execution_route(
    tick_cost_bp: float,
    x_r30: float | None = None,
    *,
    spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> ExecutionRoute:
    """Route thin-spread or late-dip picks to CONTINUOUS_1519; otherwise AUCTION_1530."""
    tick_val = float(tick_cost_bp)
    if math.isfinite(tick_val) and tick_val <= float(spec.hybrid_tick_cost_cap_bp):
        return ExecutionRoute.CONTINUOUS_1519
    if x_r30 is not None:
        r30_val = float(x_r30)
        if math.isfinite(r30_val) and r30_val < float(spec.hybrid_late_dip_threshold):
            return ExecutionRoute.CONTINUOUS_1519
    return ExecutionRoute.AUCTION_1530


def compute_trailing_rv20_map(
    price_history: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    symbols: Sequence[str],
    *,
    spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> dict[str, float]:
    """Compute strictly causal (date < decision_date) trailing close-to-close return std per symbol."""
    if not symbols or price_history is None or price_history.empty:
        return {}
    if any(col not in price_history.columns for col in ("date", "symbol", "close")):
        return {}

    dec_date = _normalize_timestamp(decision_date)
    ph_day = _normalize_date_series(price_history["date"])
    sym_targets = {str(s).zfill(6): str(s) for s in symbols}
    ph_sym = price_history["symbol"].astype(str).str.zfill(6)
    mask = ph_day.notna() & (ph_day < dec_date) & ph_sym.isin(sym_targets)
    if not mask.any():
        return {}

    work = pd.DataFrame({
        "symbol": ph_sym.loc[mask].to_numpy(),
        "date": ph_day.loc[mask].to_numpy(),
        "close": pd.to_numeric(price_history.loc[mask, "close"], errors="coerce").to_numpy(dtype=np.float64),
    })
    work = work.sort_values(["symbol", "date"], kind="mergesort")
    work = work.drop_duplicates(subset=["symbol", "date"], keep="last")

    out: dict[str, float] = {}
    for sym_key, grp in work.groupby("symbol", sort=False):
        closes = grp["close"].to_numpy(dtype=np.float64)
        if closes.size < 2:
            continue
        rets = derive_chg_ratio(closes[1:], closes[:-1])
        tail_rets = rets[-spec.rv_window_days :]
        finite_rets = tail_rets[np.isfinite(tail_rets)]
        if finite_rets.size < spec.rv_min_obs_days:
            continue
        rv = float(np.std(finite_rets, ddof=1))
        if math.isfinite(rv):
            out[sym_targets[str(sym_key)]] = rv
    return out


def apply_regime_sizing_and_routing(
    picks: pd.DataFrame,
    *,
    price_history: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    pool_pred_std: float | None = None,
    spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> pd.DataFrame:
    """Apply overnight regime exposure, inverse-volatility weights, and execution routing to picks."""
    out = picks.copy()
    if out.empty:
        if "allocation" not in out.columns:
            out["allocation"] = pd.Series(dtype="float64")
        out["regime_exposure"] = pd.Series(dtype="float64")
        out["regime_on_gross_bp"] = pd.Series(dtype="float64")
        out["regime_status"] = pd.Series(dtype="object")
        out["execution_route"] = pd.Series(dtype="object")
        return out

    verdict = compute_overnight_pool_regime(price_history, decision_date, spec=spec)
    if "f_rv20" in out.columns:
        rv_values = pd.to_numeric(out["f_rv20"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        symbols = out["symbol"].astype(str).tolist()
        rv_map = compute_trailing_rv20_map(price_history, decision_date, symbols, spec=spec)
        rv_values = np.asarray([rv_map.get(sym, float("nan")) for sym in symbols], dtype=np.float64)

    pred_values = (
        pd.to_numeric(out["pred"], errors="coerce").to_numpy(dtype=np.float64)
        if "pred" in out.columns
        else None
    )
    weights = compute_inverse_vol_weights(
        rv_values,
        pred_values=pred_values,
        pool_pred_std=pool_pred_std,
        spec=spec,
    )

    if "tick_cost_bp" in out.columns:
        tick_arr = pd.to_numeric(out["tick_cost_bp"], errors="coerce").to_numpy(dtype=np.float64)
    elif "f_tick_cost" in out.columns:
        tick_arr = pd.to_numeric(out["f_tick_cost"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        tick_arr = np.full(len(out), np.nan, dtype=np.float64)

    if "x_r30" in out.columns:
        r30_arr = pd.to_numeric(out["x_r30"], errors="coerce").to_numpy(dtype=np.float64)
        routes = [
            classify_execution_route(float(t), float(r), spec=spec).value
            for t, r in zip(tick_arr, r30_arr, strict=True)
        ]
    else:
        routes = [classify_execution_route(float(t), None, spec=spec).value for t in tick_arr]

    out["allocation"] = float(verdict.exposure) * weights
    out["regime_exposure"] = float(verdict.exposure)
    out["regime_on_gross_bp"] = float(verdict.mean_gross_bp)
    out["regime_status"] = verdict.status.value
    out["execution_route"] = routes
    return out
