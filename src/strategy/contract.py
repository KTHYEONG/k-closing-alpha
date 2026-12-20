from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

# tick_cost_bp 와 statutory_bp_asof 는 UniverseSpec.max_tick_cost_bp 가 소비하는
# 비용 컬럼과 PIT 법정비용의 생산자다. 스크린 계약과 함께 쓰이므로 이 모듈에서 재수출한다.
from src.execution.cost_model import pit_round_trip_cost_bp, statutory_bp_asof, tick_cost_bp
from src.strategy.store import strategy_values

_STORE = strategy_values()

__all__ = [
    "AA_COST",
    "APPROXIMATE_SPEARMAN_THRESHOLD",
    "CAPFREE_UNIVERSE",
    "CEILING_CHG_THRESHOLD",
    "CERTIFIED_STRATEGIES",
    "COST_AWARE_SCREENABLE_UNIVERSE",
    "COST_AWARE_UNIVERSE",
    "DEFAULT_REALIZED_VOL",
    "DEFAULT_UNIVERSE",
    "KCA_TOP3_SHADOW_001",
    "KCA_TOPK_CAPFREE_001",
    "KCA_TOPK_COSTAWARE_001",
    "KCA_TOPK_COSTAWARE_002",
    "KRX_DAILY_LIMIT_RATIO",
    "LABEL_BAD_THRESHOLD",
    "LABEL_GOOD_THRESHOLD",
    "MAX_TICK_COST_BP",
    "MIN_PATH_WIN_RATE",
    "MIN_ROUND_TRIP_TICKS",
    "MIN_TOP_K",
    "PA_COST",
    "POS_TRAINING_CHG_MIN",
    "PRODUCTION_STRATEGY",
    "SCREENABLE_CLASS_COL",
    "CostSpec",
    "ExecutionMode",
    "FeatureContractRow",
    "StrategySpec",
    "UniverseSpec",
    "assert_production_feature_set",
    "classify_feature_contract",
    "derive_chg_ratio",
    "detect_mixed_unit_rows",
    "mark_ceiling",
    "pit_round_trip_cost_bp",
    "positive_training_universe",
    "round_trip_cost_bp",
    "select_universe",
    "statutory_bp_asof",
    "tick_cost_bp",
    "training_universe",
]


class ExecutionMode(StrEnum):
    AA = "AA"
    PA = "PA"


MIN_ROUND_TRIP_TICKS: dict[ExecutionMode, float] = {ExecutionMode.AA: 2.0, ExecutionMode.PA: 1.0}

CEILING_CHG_THRESHOLD: float = 0.29

POS_TRAINING_CHG_MIN: float = 0.0

# 비용인식 스크린의 1틱 비용 상한 (bp): 틱비용이 기대 엣지를 잠식하는 저가 종목을 막는 비용 가드
MAX_TICK_COST_BP: float = 12.0
# 실현변동성 폴백 (불확실성 지표가 아닌 시그마 추정용)
DEFAULT_REALIZED_VOL: float = 0.02
# CPCV 경로승률 게이트 (검증 임계값)
MIN_PATH_WIN_RATE: float = 0.60
# 비용차감 후 '좋음' 라벨 경계
LABEL_GOOD_THRESHOLD: float = 0.01
# 비용차감 후 '나쁨' 라벨 경계
LABEL_BAD_THRESHOLD: float = -0.02

KRX_DAILY_LIMIT_RATIO: float = 0.31
# Maximum |close/prev_close - 1| of a legal KRX session (+-30% limit) plus a 1pp margin for tick rounding and float error; larger moves on unadjusted prices imply a corporate action.

APPROXIMATE_SPEARMAN_THRESHOLD: float = 0.99

SCREENABLE_CLASS_COL: str = "is_screenable"
"""Column carrying the point-in-time security-class verdict consumed by select_universe.

Producers (src.data.screenable_class.attach_screenable_class for training panels and the
decision frame written by src.daily.collect for serving) must use this name so that
UniverseSpec.exclude_non_screenable_class reads one column in every environment.
"""

# 비용인식 랭커가 인증받은 최소 투자 바스켓 크기로 모든 StrategySpec.top_k의 유일한 수치 원천이다.
MIN_TOP_K: int = 3


# 법정비용은 날짜 함수이므로 전략 스펙 상수가 될 수 없다.
@dataclass(frozen=True)
class CostSpec:
    mode: ExecutionMode = ExecutionMode.AA
    round_trip_ticks: float = 2.0

    def __post_init__(self) -> None:
        ticks = float(self.round_trip_ticks)
        if not math.isfinite(ticks):
            raise ValueError(f"round_trip_ticks must be finite, got {self.round_trip_ticks!r}")
        floor = float(MIN_ROUND_TRIP_TICKS[self.mode])
        if ticks < floor:
            raise ValueError(f"round_trip_ticks {ticks} below floor {floor} for mode {self.mode}")


@dataclass(frozen=True)
class UniverseSpec:
    """Universe admission screen.

    New fields must default to the behavior that predates them: bundles certified
    before a field existed omit its key, and screen parity reads the omission as
    the default. A certified screen that needs a new behavior gets a new constant
    and strategy id; field defaults are never flipped.
    """

    chg_min: float = _STORE.universe_chg_min
    chg_max: float = _STORE.universe_chg_max
    min_trade_value_100m: float = _STORE.universe_min_trade_value_100m
    min_market_cap_100m: float = _STORE.universe_min_market_cap_100m
    exclude_ceiling: bool = True
    max_tick_cost_bp: float | None = None
    exclude_non_screenable_class: bool = False


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    top_k: int
    universe: UniverseSpec
    cost: CostSpec

    def fingerprint(self) -> str:
        payload = json.dumps(dataclasses.asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FeatureContractRow:
    feature: str
    historical_source: str
    live_source: str | None
    status: str
    spearman: float | None
    is_cross_sectional_rank: bool
    action: str


AA_COST: CostSpec = CostSpec(mode=ExecutionMode.AA, round_trip_ticks=2.0)

PA_COST: CostSpec = CostSpec(mode=ExecutionMode.PA, round_trip_ticks=1.0)

DEFAULT_UNIVERSE: UniverseSpec = UniverseSpec()

KCA_TOP3_SHADOW_001: StrategySpec = StrategySpec(
    strategy_id="KCA-TOP3-SHADOW-001", top_k=MIN_TOP_K, universe=DEFAULT_UNIVERSE, cost=AA_COST
)

COST_AWARE_UNIVERSE: UniverseSpec = UniverseSpec(
    chg_min=_STORE.universe_chg_min,
    chg_max=_STORE.universe_chg_max,
    min_trade_value_100m=_STORE.universe_min_trade_value_100m,
    min_market_cap_100m=_STORE.universe_min_market_cap_100m,
    exclude_ceiling=True,
    max_tick_cost_bp=MAX_TICK_COST_BP,
)

KCA_TOPK_COSTAWARE_001: StrategySpec = StrategySpec(
    strategy_id="KCA-TOPK-COSTAWARE-001", top_k=MIN_TOP_K, universe=COST_AWARE_UNIVERSE, cost=AA_COST
)

# 절대 틱비용 상한은 가격의 계단함수라 레짐마다 다른 가격창을 의미한다. 비용은 net 라벨로만 반영한다.
CAPFREE_UNIVERSE: UniverseSpec = UniverseSpec(
    chg_min=_STORE.universe_chg_min,
    chg_max=_STORE.universe_chg_max,
    min_trade_value_100m=_STORE.universe_min_trade_value_100m,
    min_market_cap_100m=_STORE.universe_min_market_cap_100m,
    exclude_ceiling=True,
    max_tick_cost_bp=None,
)

KCA_TOPK_CAPFREE_001: StrategySpec = StrategySpec(
    strategy_id="KCA-TOPK-CAPFREE-001", top_k=MIN_TOP_K, universe=CAPFREE_UNIVERSE, cost=AA_COST
)

COST_AWARE_SCREENABLE_UNIVERSE: UniverseSpec = UniverseSpec(
    chg_min=_STORE.universe_chg_min,
    chg_max=_STORE.universe_chg_max,
    min_trade_value_100m=_STORE.universe_min_trade_value_100m,
    min_market_cap_100m=_STORE.universe_min_market_cap_100m,
    exclude_ceiling=True,
    max_tick_cost_bp=MAX_TICK_COST_BP,
    exclude_non_screenable_class=True,
)

KCA_TOPK_COSTAWARE_002: StrategySpec = StrategySpec(
    strategy_id="KCA-TOPK-COSTAWARE-002", top_k=MIN_TOP_K, universe=COST_AWARE_SCREENABLE_UNIVERSE, cost=AA_COST
)

PRODUCTION_STRATEGY: StrategySpec = KCA_TOPK_COSTAWARE_002
"""The certified strategy the live system serves and the retrain certifies.

Single binding for every live default (cohort class filter, admission, rank pool, bundle
screen parity) and every certification default (ranker CPCV, production bundle, retrain
gate). Changing it is a certification event: the retrain gate refuses to promote across a
strategy change and requires manual certification.
"""

CERTIFIED_STRATEGIES: dict[str, StrategySpec] = {
    "KCA-TOPK-COSTAWARE-001": KCA_TOPK_COSTAWARE_001,
    "KCA-TOPK-CAPFREE-001": KCA_TOPK_CAPFREE_001,
    "KCA-TOPK-COSTAWARE-002": KCA_TOPK_COSTAWARE_002,
}
"""Certified strategies by strategy_id (KCA-TOPK-COSTAWARE-001, KCA-TOPK-CAPFREE-001,
KCA-TOPK-COSTAWARE-002) for research CLIs that reproduce a named certification."""


def training_universe(select: UniverseSpec) -> UniverseSpec:
    """Return the wide training screen nested around a selection screen.

    Training reflects execution cost only through the PIT net label, so the training pool
    drops the per-tick cost cap and keeps every other admission field — including the
    security-class filter — identical to the selection screen. This is exactly the pair
    assert_nested_universe_specs certifies, derived instead of hand-maintained so the class
    rule cannot diverge between the train and select pools.

    Args:
        select: Selection screen of a certified strategy.

    Returns:
        A UniverseSpec equal to select with max_tick_cost_bp=None.
    """
    return dataclasses.replace(select, max_tick_cost_bp=None)


def positive_training_universe(select: UniverseSpec) -> UniverseSpec:
    """Return the positive-return expanded training screen nested around a selection screen.

    Keeps liquidity, ceiling, and security-class filters identical to select while widening
    the return band to [POS_TRAINING_CHG_MIN, CEILING_CHG_THRESHOLD) and dropping the tick cap.
    """
    return dataclasses.replace(
        select,
        chg_min=POS_TRAINING_CHG_MIN,
        chg_max=CEILING_CHG_THRESHOLD,
        max_tick_cost_bp=None,
    )


def derive_chg_ratio(close: np.ndarray, prev_close: np.ndarray, *, limit: float = KRX_DAILY_LIMIT_RATIO) -> np.ndarray:
    """Deterministic close/prev_close - 1; bad prev_close and limit violations yield NaN."""
    c = np.asarray(close, dtype=np.float64)
    p = np.asarray(prev_close, dtype=np.float64)
    out = np.full(c.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(c) & np.isfinite(p) & (p > 0.0)
    np.divide(c, p, out=out, where=valid)
    ratio = out - 1.0
    over = valid & np.isfinite(ratio) & (np.abs(ratio) > float(limit))
    ratio[over] = np.nan
    return np.asarray(ratio, dtype=np.float64)


def detect_mixed_unit_rows(
    close: np.ndarray, prev_close: np.ndarray, vendor_change: np.ndarray, *, rtol: float = 1e-4
) -> np.ndarray:
    """Flag rows where vendor_change matches ratio*100 but not ratio (percent-encoded)."""
    v = np.asarray(vendor_change, dtype=np.float64)
    ratio = derive_chg_ratio(np.asarray(close, dtype=np.float64), np.asarray(prev_close, dtype=np.float64))
    computable = np.isfinite(ratio) & np.isfinite(v)
    match_pct = np.isclose(v, ratio * 100.0, rtol=float(rtol), atol=0.0, equal_nan=False)
    match_ratio = np.isclose(v, ratio, rtol=float(rtol), atol=0.0, equal_nan=False)
    return np.asarray(computable & match_pct & (~match_ratio), dtype=bool)


def round_trip_cost_bp(price: np.ndarray | float, trade_date: np.ndarray, market: np.ndarray, cost: CostSpec = AA_COST) -> np.ndarray:
    """Point-in-time round-trip cost in bp for entries at ``price``.

    Tick size is taken from the entry price and market on ``trade_date`` (pre/post
    2023-01-25 reform ladders), then composed with the statutory tax and the
    round-trip brokerage by ``pit_round_trip_cost_bp`` so every certified cost
    path shares one friction definition.

    Args:
        price: Unadjusted entry price(s).
        trade_date: Entry dates.
        market: Market labels (KOSPI/KOSDAQ families) for the tick ladder.
        cost: Execution-mode cost spec supplying ``round_trip_ticks``.

    Returns:
        Float64 bp array; NaN for bad price, unknown ladder, or NaT date.
    """
    arr = np.asarray(price, dtype=np.float64)
    per_tick = tick_cost_bp(arr, trade_date, market)
    return np.asarray(
        pit_round_trip_cost_bp(per_tick, trade_date, round_trip_ticks=float(cost.round_trip_ticks)),
        dtype=np.float64,
    )


def mark_ceiling(df: pd.DataFrame) -> np.ndarray:
    required = ("chg_ratio", "close", "high")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"mark_ceiling missing required columns: {missing}")
    chg = df["chg_ratio"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    return np.asarray((chg >= CEILING_CHG_THRESHOLD) & (close >= high), dtype=bool)


def select_universe(df: pd.DataFrame, spec: UniverseSpec = DEFAULT_UNIVERSE) -> np.ndarray:
    required = ["chg_ratio", "tv_clean", "mc_clean", "close", "volume"]
    if spec.exclude_ceiling:
        required = [*required, "is_ceiling"]
    if spec.max_tick_cost_bp is not None:
        required = [*required, "tick_cost_bp"]
    if spec.exclude_non_screenable_class:
        required = [*required, SCREENABLE_CLASS_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"select_universe missing required columns: {missing}")
    chg = df["chg_ratio"].to_numpy(dtype=np.float64)
    tv = df["tv_clean"].to_numpy(dtype=np.float64)
    mc = df["mc_clean"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    mask = (
        (chg >= float(spec.chg_min))
        & (chg < float(spec.chg_max))
        & (tv >= float(spec.min_trade_value_100m))
        & (mc >= float(spec.min_market_cap_100m))
        & (close > 0.0)
        & (vol > 0.0)
    )
    if spec.exclude_ceiling:
        ceiling = df["is_ceiling"].to_numpy(dtype=bool)
        mask = mask & (~ceiling)
    if spec.max_tick_cost_bp is not None:
        tick_bp = df["tick_cost_bp"].to_numpy(dtype=np.float64)
        mask = mask & (tick_bp <= float(spec.max_tick_cost_bp))
    if spec.exclude_non_screenable_class:
        screenable = df[SCREENABLE_CLASS_COL].to_numpy(dtype=bool)
        mask = mask & screenable
    return np.asarray(mask, dtype=bool)


def _status_to_action(status: str) -> str:
    if status == "MATCH":
        return "KEEP"
    if status == "APPROXIMATE":
        return "JUSTIFY_OR_ALIGN"
    return "REMOVE_OR_REPLACE"


def classify_feature_contract(
    feature: str,
    historical_source: str,
    live_source: str | None,
    *,
    spearman: float | None = None,
    is_cross_sectional_rank: bool = False,
    populations_match: bool | None = None,
    approximate_threshold: float = APPROXIMATE_SPEARMAN_THRESHOLD,
) -> FeatureContractRow:
    if live_source is None:
        return FeatureContractRow(
            feature=feature,
            historical_source=historical_source,
            live_source=None,
            status="UNAVAILABLE_LIVE",
            spearman=None,
            is_cross_sectional_rank=bool(is_cross_sectional_rank),
            action=_status_to_action("UNAVAILABLE_LIVE"),
        )
    if spearman is None:
        raise ValueError(f"spearman measurement required for feature {feature!r}")
    rho = float(spearman)
    if bool(is_cross_sectional_rank) and populations_match is not True:
        status = "MISMATCH"
    elif rho >= 1.0 - 1e-9:
        status = "MATCH"
    elif rho >= float(approximate_threshold):
        status = "APPROXIMATE"
    else:
        status = "MISMATCH"
    return FeatureContractRow(
        feature=feature,
        historical_source=historical_source,
        live_source=live_source,
        status=status,
        spearman=rho,
        is_cross_sectional_rank=bool(is_cross_sectional_rank),
        action=_status_to_action(status),
    )


def assert_production_feature_set(
    rows: Sequence[FeatureContractRow],
    *,
    justified_approximates: frozenset[str] = frozenset(),
) -> None:
    offending = [
        r.feature
        for r in rows
        if r.status in ("MISMATCH", "UNAVAILABLE_LIVE")
        or (r.status == "APPROXIMATE" and r.feature not in justified_approximates)
    ]
    if offending:
        raise ValueError(f"production feature set rejected: {offending}")
    return None
