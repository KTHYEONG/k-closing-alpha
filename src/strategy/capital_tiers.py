"""Typed capital-scale tier specs, causal PIT filtering, tier selection, and decision persistence."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import settings
from src.data.io_utils import (
    ExistingStoreUnreadableError,
    atomic_write_parquet,
    read_existing_parquet,
    store_write_lock,
)
from src.ml.topk_contract import score_topk_candidates
from src.strategy.contract import (
    AA_COST,
    MAX_TICK_COST_BP,
    MIN_TOP_K,
    PRODUCTION_STRATEGY,
    StrategySpec,
    UniverseSpec,
)
from src.strategy.regime_sizing import (
    DEFAULT_REGIME_SIZING_SPEC,
    ExecutionRoute,
    RegimeSizingSpec,
    apply_regime_sizing_and_routing,
)

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"^[a-z0-9_]+$")

__all__ = [
    "CAPITAL_TIERS",
    "CAPITAL_TIER_BUNDLES",
    "LARGE300_UNIVERSE",
    "M2_MID200_BUNDLE",
    "M2_MID200_STRATEGY",
    "M3_LARGE300_BUNDLE",
    "M3_LARGE300_STRATEGY",
    "MID200_UNIVERSE",
    "TIER_10M_M2",
    "TIER_100M",
    "TIER_500M",
    "TIER_BUNDLES_SUBDIR",
    "TIER_DECISIONS_SUBDIR",
    "TIER_LIQUIDITY_EPS",
    "TIER_PAPER_SUBDIR",
    "TIER_TOP_K",
    "CapitalTierBundleSpec",
    "CapitalTierSpec",
    "TierExecutionMode",
    "filter_pit_store_for_universe",
    "load_tier_decision",
    "persist_tier_decision",
    "select_tier_picks",
    "tier_bundle_dir",
    "tier_decision_path",
    "tier_paper_dir",
]


class TierExecutionMode(StrEnum):
    """Order-entry execution routing policy for a capital-scale tier."""

    HYBRID = "HYBRID"
    PURE_AUCTION = "PURE_AUCTION"


def _validate_slug(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _SLUG_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a non-empty ASCII slug [a-z0-9_]+, got {value!r}")


@dataclass(frozen=True)
class CapitalTierBundleSpec:
    """Dedicated liquidity-tiered PIT-CORE model bundle contract."""

    bundle_id: str
    strategy: StrategySpec

    def __post_init__(self) -> None:
        _validate_slug(self.bundle_id, "bundle_id")
        if int(self.strategy.top_k) < MIN_TOP_K:
            raise ValueError(f"strategy.top_k {self.strategy.top_k} below MIN_TOP_K {MIN_TOP_K}")


@dataclass(frozen=True)
class CapitalTierSpec:
    """Capital-scale paper/live tier contract binding bundle, sizing caps, and execution mode."""

    tier_id: str
    bundle_id: str
    seed_capital_krw: int
    max_notional_per_order_krw: int
    execution_mode: TierExecutionMode
    strategy: StrategySpec

    def __post_init__(self) -> None:
        _validate_slug(self.tier_id, "tier_id")
        _validate_slug(self.bundle_id, "bundle_id")
        if self.seed_capital_krw <= 0:
            raise ValueError(f"seed_capital_krw must be > 0, got {self.seed_capital_krw}")
        if self.max_notional_per_order_krw < self.seed_capital_krw:
            raise ValueError(
                f"max_notional_per_order_krw ({self.max_notional_per_order_krw}) "
                f"< seed_capital_krw ({self.seed_capital_krw})"
            )
        if int(self.strategy.top_k) < MIN_TOP_K:
            raise ValueError(f"strategy.top_k {self.strategy.top_k} below MIN_TOP_K {MIN_TOP_K}")


TIER_TOP_K: int = 5

MID200_UNIVERSE: UniverseSpec = UniverseSpec(
    chg_min=PRODUCTION_STRATEGY.universe.chg_min,
    chg_max=PRODUCTION_STRATEGY.universe.chg_max,
    min_trade_value_100m=200.0,
    min_market_cap_100m=1000.0,
    exclude_ceiling=True,
    max_tick_cost_bp=MAX_TICK_COST_BP,
    exclude_non_screenable_class=True,
)

LARGE300_UNIVERSE: UniverseSpec = UniverseSpec(
    chg_min=PRODUCTION_STRATEGY.universe.chg_min,
    chg_max=PRODUCTION_STRATEGY.universe.chg_max,
    min_trade_value_100m=300.0,
    min_market_cap_100m=2000.0,
    exclude_ceiling=True,
    max_tick_cost_bp=MAX_TICK_COST_BP,
    exclude_non_screenable_class=True,
)

M2_MID200_STRATEGY: StrategySpec = StrategySpec(
    strategy_id="KCA-TIER-M2-MID200-001",
    top_k=TIER_TOP_K,
    universe=MID200_UNIVERSE,
    cost=AA_COST,
)

M3_LARGE300_STRATEGY: StrategySpec = StrategySpec(
    strategy_id="KCA-TIER-M3-LARGE300-001",
    top_k=TIER_TOP_K,
    universe=LARGE300_UNIVERSE,
    cost=AA_COST,
)

M2_MID200_BUNDLE: CapitalTierBundleSpec = CapitalTierBundleSpec(
    bundle_id="m2_mid200",
    strategy=M2_MID200_STRATEGY,
)

M3_LARGE300_BUNDLE: CapitalTierBundleSpec = CapitalTierBundleSpec(
    bundle_id="m3_large300",
    strategy=M3_LARGE300_STRATEGY,
)

CAPITAL_TIER_BUNDLES: tuple[CapitalTierBundleSpec, ...] = (
    M2_MID200_BUNDLE,
    M3_LARGE300_BUNDLE,
)

TIER_10M_M2: CapitalTierSpec = CapitalTierSpec(
    tier_id="tier_10m_m2",
    bundle_id="m2_mid200",
    seed_capital_krw=10_000_000,
    max_notional_per_order_krw=100_000_000,
    execution_mode=TierExecutionMode.PURE_AUCTION,
    strategy=M2_MID200_STRATEGY,
)

TIER_100M: CapitalTierSpec = CapitalTierSpec(
    tier_id="tier_100m",
    bundle_id="m2_mid200",
    seed_capital_krw=100_000_000,
    max_notional_per_order_krw=1_000_000_000,
    execution_mode=TierExecutionMode.PURE_AUCTION,
    strategy=M2_MID200_STRATEGY,
)

TIER_500M: CapitalTierSpec = CapitalTierSpec(
    tier_id="tier_500m",
    bundle_id="m3_large300",
    seed_capital_krw=500_000_000,
    max_notional_per_order_krw=5_000_000_000,
    execution_mode=TierExecutionMode.PURE_AUCTION,
    strategy=M3_LARGE300_STRATEGY,
)

CAPITAL_TIERS: tuple[CapitalTierSpec, ...] = (
    TIER_10M_M2,
    TIER_100M,
    TIER_500M,
)

TIER_BUNDLES_SUBDIR: str = "tiers"
TIER_DECISIONS_SUBDIR: str = "tier_decisions"
TIER_PAPER_SUBDIR: str = "paper_tiers"
TIER_LIQUIDITY_EPS: float = 1e-6


def tier_bundle_dir(export_dir: str | Path, bundle_id: str) -> Path:
    """Resolve the model bundle artifact directory for a capital-tier bundle."""
    return Path(export_dir) / TIER_BUNDLES_SUBDIR / bundle_id


def tier_decision_path(tier_id: str) -> Path:
    """Resolve the persisted decision parquet path for a capital tier."""
    return Path(settings.PARQUET_DIR) / TIER_DECISIONS_SUBDIR / f"{tier_id}.parquet"


def tier_paper_dir(tier_id: str) -> Path:
    """Resolve the isolated paper-trading state directory for a capital tier."""
    return Path(settings.DATA_DIR) / TIER_PAPER_SUBDIR / tier_id


def filter_pit_store_for_universe(store: pd.DataFrame, universe: UniverseSpec) -> pd.DataFrame:
    """Return a strictly causal subset of ``store`` whose PIT ``log_tv`` and ``log_mc`` meet ``universe`` floors."""
    missing = [col for col in ("log_tv", "log_mc") if col not in store.columns]
    if missing:
        raise ValueError(f"store missing required columns: {missing}")
    tv = np.expm1(pd.to_numeric(store["log_tv"], errors="coerce").to_numpy(dtype=np.float64))
    mc = np.expm1(pd.to_numeric(store["log_mc"], errors="coerce").to_numpy(dtype=np.float64))
    mask = (
        np.isfinite(tv)
        & (tv >= float(universe.min_trade_value_100m) - TIER_LIQUIDITY_EPS)
        & np.isfinite(mc)
        & (mc >= float(universe.min_market_cap_100m) - TIER_LIQUIDITY_EPS)
    )
    return store.loc[mask].copy().reset_index(drop=True)


def _liquidity_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "tv_clean" in df.columns:
        tv = pd.to_numeric(df["tv_clean"], errors="coerce").to_numpy(dtype=np.float64)
    elif "log_tv" in df.columns:
        tv = np.expm1(pd.to_numeric(df["log_tv"], errors="coerce").to_numpy(dtype=np.float64))
    else:
        raise ValueError("features_df missing tv_clean and log_tv columns")
    if "mc_clean" in df.columns:
        mc = pd.to_numeric(df["mc_clean"], errors="coerce").to_numpy(dtype=np.float64)
    elif "log_mc" in df.columns:
        mc = np.expm1(pd.to_numeric(df["log_mc"], errors="coerce").to_numpy(dtype=np.float64))
    else:
        raise ValueError("features_df missing mc_clean and log_mc columns")
    return tv, mc


def select_tier_picks(
    features_df: pd.DataFrame,
    bundle: dict[str, Any],
    tier: CapitalTierSpec,
    *,
    price_history: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    regime_spec: RegimeSizingSpec = DEFAULT_REGIME_SIZING_SPEC,
) -> pd.DataFrame:
    """Score ``features_df`` with ``bundle``, filter to ``tier.strategy.universe``, and size/route up to ``top_k``."""
    scored = score_topk_candidates(features_df, bundle, universe_spec=tier.strategy.universe)
    tv, mc = _liquidity_arrays(scored)
    pred = pd.to_numeric(scored["pred"], errors="coerce").to_numpy(dtype=np.float64)
    mask = (
        np.isfinite(pred)
        & np.isfinite(tv)
        & (tv >= float(tier.strategy.universe.min_trade_value_100m))
        & np.isfinite(mc)
        & (mc >= float(tier.strategy.universe.min_market_cap_100m))
    )
    if "admitted" in scored.columns:
        mask &= scored["admitted"].fillna(False).to_numpy(dtype=bool)
    eligible = scored.loc[mask].copy()
    if eligible.empty:
        empty = eligible.iloc[0:0].copy()
        empty["tier_id"] = pd.Series(dtype="object")
        return empty
    eligible = eligible.sort_values(["pred", "symbol"], ascending=[False, True], kind="mergesort")
    picks = eligible.head(int(tier.strategy.top_k)).reset_index(drop=True)
    picks = apply_regime_sizing_and_routing(
        picks,
        price_history=price_history,
        decision_date=decision_date,
        spec=regime_spec,
    )
    if tier.execution_mode is TierExecutionMode.PURE_AUCTION:
        picks["execution_route"] = ExecutionRoute.AUCTION_1530.value
    picks["tier_id"] = tier.tier_id
    picks["bundle_id"] = tier.bundle_id
    return picks


def persist_tier_decision(
    decision_date: pd.Timestamp,
    tier_id: str,
    sleeve_df: pd.DataFrame,
    *,
    bundle_dir: str,
) -> int:
    """Atomically upsert ``sleeve_df`` for ``decision_date`` into ``tier_decision_path(tier_id)`` under lock."""
    if sleeve_df.empty:
        return 0
    out = sleeve_df.copy()
    out["decision_date"] = pd.Timestamp(decision_date).strftime("%Y-%m-%d")
    out["decided_at"] = pd.Timestamp.now(tz="Asia/Seoul")
    out["bundle_dir"] = str(bundle_dir)
    target = tier_decision_path(tier_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    with store_write_lock(target, purpose=f"tier-decisions-{tier_id}"):
        try:
            existing = read_existing_parquet(target)
        except ExistingStoreUnreadableError:
            logger.error(
                "[PORTFOLIO] stage=tier_persist status=ABORT reason=history_unreadable tier_id=%s path=%s",
                tier_id,
                target,
            )
            raise
        if not existing.empty:
            union_cols = sorted(set(existing.columns.tolist()) | set(out.columns.tolist()))
            merged = pd.concat(
                [existing.reindex(columns=union_cols), out.reindex(columns=union_cols)],
                ignore_index=True,
            )
            merged = merged.drop_duplicates(subset=["decision_date", "symbol"], keep="last")
        else:
            merged = out
        atomic_write_parquet(merged, target)
    return len(sleeve_df)


def load_tier_decision(decision_date: pd.Timestamp, tier_id: str) -> pd.DataFrame:
    """Load persisted decision rows for ``(decision_date, tier_id)``, or empty DataFrame when absent."""
    target = tier_decision_path(tier_id)
    if not target.exists():
        return pd.DataFrame()
    df = pd.read_parquet(target)
    out = df[df["decision_date"].astype(str) == pd.Timestamp(decision_date).strftime("%Y-%m-%d")]
    return out.drop_duplicates(subset=["symbol"], keep="last").reset_index(drop=True)
