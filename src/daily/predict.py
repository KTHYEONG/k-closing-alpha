import asyncio
import functools
import logging
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src import settings
from src.config.base import RANK_POOL_PARQUET_NAME, TOPK_DECISIONS_PARQUET_NAME
from src.config.market_session import ORDER_ENTRY_DECISION_WAIT_DEADLINE_HHMMSS
from src.daily.decision_bars import DEFAULT_DECISION_BARS_CONFIG, DecisionBarsConfig
from src.data.capture_store import resolve_capture_root as _capture_root
from src.data.io_utils import (
    ExistingStoreUnreadableError,
    atomic_write_parquet,
    read_existing_parquet,
    store_write_lock,
)
from src.data.session_calendar import SessionDay, SessionKind, resolve_session_day, trading_session_gate
from src.data.trading_calendar import DAY_HOLIDAY, DAY_WEEKEND, classify_day
from src.ml.pit_core_features import PitCoreServingConfig
from src.strategy.capital_tiers import (
    CAPITAL_TIERS,
    CapitalTierSpec,
    persist_tier_decision,
    select_tier_picks,
    tier_bundle_dir,
)
from src.tools.run_outcome import (
    RUN_OUTCOME_DEGRADED,
    RUN_OUTCOME_NO_DECISION,
    RUN_OUTCOME_OK,
    RUN_OUTCOME_SKIPPED,
    record_run_outcome,
)
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

from src.ml.retrain_registry import resolve_code_commit_env
from src.serving.realtime.artifacts import load_model_bundle
from src.utils.display import print_table

MASKED_SERVING_CONFIG = PitCoreServingConfig(min_path_coverage=0.0)


def _kst_now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Seoul"))


def load_daily_snapshot(decision_date: pd.Timestamp, *, available_by: datetime | None = None) -> pd.DataFrame:
    """Read the exact observable decision state instead of a finalized archive view.

    Args:
        decision_date: Requested market date.
        available_by: Explicit aware inference cutoff; None uses the actual call time.

    Returns:
        Verified wide decision input with normalized string security codes and provenance.

    Raises:
        FileNotFoundError: No qualifying new-mode input exists.
        ValueError: Observations, membership, or hashes cannot be certified.
    """
    from src.data.capture_store import CaptureStore

    cutoff = available_by
    if cutoff is None:
        cutoff = datetime.now(ZoneInfo("Asia/Seoul"))
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("available_by must be an aware cutoff")
    frame = CaptureStore(_capture_root()).read_decision(
        decision_date.strftime("%Y-%m-%d"), available_by=cutoff
    )
    if "종목코드" in frame.columns:
        frame["종목코드"] = frame["종목코드"].astype(str).str.zfill(6)
    if "symbol" in frame.columns:
        frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    return frame


def restrict_to_rank_pool(wide: pd.DataFrame, decision_date: pd.Timestamp) -> pd.DataFrame:
    """Restrict the snapshot to the training rank pool.

    Args:
        wide: Daily snapshot frame with Korean columns and ``admitted`` flags.
        decision_date: Decision date for point-in-time screen inputs.

    Returns:
        Rank-pool rows with a reset index.

    Raises:
        ValueError: When the snapshot is empty, an admitted row lies outside
            the training rank pool, or the pool itself is empty.
    """
    from src.daily.universe_screen import rank_pool_mask

    if wide.empty:
        raise ValueError("live_rows is empty; nothing to decide on")
    mask = rank_pool_mask(wide, decision_date=pd.Timestamp(decision_date))
    admitted = wide["admitted"].fillna(False).astype(bool).to_numpy()
    outside = wide.loc[admitted & ~mask, "종목코드"].astype(str).tolist()
    if outside:
        raise ValueError(f"admitted rows outside the training rank pool: {outside}")
    pool = wide.loc[mask].reset_index(drop=True)
    logger.info(
        "[DATA] stage=rank_pool n_snapshot=%d n_pool=%d n_admitted=%d",
        len(wide),
        len(pool),
        int(admitted.sum()),
    )
    if pool.empty:
        raise ValueError("rank pool is empty; nothing to decide on")
    return pool


def bundle_model_version(bundle: dict[str, Any]) -> str:
    """Build a deterministic model version string from bundle metadata.

    Args:
        bundle: Model bundle carrying strategy_id, training_cutoff and trained_at.

    Returns:
        Version string in ``strategy_id@training_cutoff@trained_at`` form.
    """
    return f"{bundle.get('strategy_id', 'UNKNOWN')}@{bundle.get('training_cutoff', 'UNKNOWN')}@{bundle.get('trained_at', 'UNKNOWN')}"


def build_rank_pool_frame(
    scored: pd.DataFrame, picks: pd.DataFrame, name_map: dict[str, str], model_version: str
) -> pd.DataFrame:
    """Build the ranked full-pool prediction frame.

    Args:
        scored: Scored full rank pool with symbol and pred columns.
        picks: Selected picks frame with a symbol column.
        name_map: Symbol to name mapping.
        model_version: Model version string to stamp.

    Returns:
        Ranked frame with selected flags, names, model version and 1-based rank.
    """
    out = scored.copy()
    if "symbol" in picks.columns:
        selected = out["symbol"].isin(picks["symbol"])
    else:
        selected = pd.Series(False, index=out.index)
    out["selected"] = selected.to_numpy(dtype=bool)
    out["name"] = out["symbol"].map(name_map)
    out["model_version"] = model_version
    out = out.sort_values("pred", ascending=False, kind="stable").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out


def persist_rank_pool_predictions(
    decision_date: pd.Timestamp, pool_df: pd.DataFrame, *, code_commit: str
) -> int:
    """Persist the full rank-pool predictions for a decision date.

    The existing-store read, merge and atomic write hold the store write lock, so an overlapping manual
    rerun cannot drop another decision date's pool.

    Args:
        decision_date: Decision date for the pool.
        pool_df: Rank pool frame to persist.
        code_commit: Code commit hash stamped on each row.

    Returns:
        Number of pool rows persisted.

    Raises:
        StoreLockTimeoutError: The store lock was not acquired in time; nothing was written.
    """
    if pool_df is None or len(pool_df) == 0:
        return 0
    out = pool_df.copy()
    out["decision_date"] = pd.Timestamp(decision_date).strftime("%Y-%m-%d")
    out["decided_at"] = pd.Timestamp.now(tz="Asia/Seoul")
    out["code_commit"] = code_commit
    target = settings.PARQUET_DIR / RANK_POOL_PARQUET_NAME
    with store_write_lock(target, purpose="rank-pool"):
        if target.exists():
            existing = pd.read_parquet(target)
            union_cols = sorted(set(existing.columns.tolist()) | set(out.columns.tolist()))
            merged = pd.concat(
                [existing.reindex(columns=union_cols), out.reindex(columns=union_cols)],
                ignore_index=True,
            )
            merged = merged.drop_duplicates(subset=["decision_date", "symbol"], keep="last")
        else:
            merged = out
        atomic_write_parquet(merged, target)
    return len(pool_df)


def resolve_code_commit(run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> str:
    """Resolve the current git short commit hash.

    Args:
        run_fn: Subprocess runner (injectable for tests).

    Returns:
        Short commit hash, or ``UNKNOWN`` when git is unavailable.
    """
    env_commit = resolve_code_commit_env()
    if env_commit != "UNKNOWN":
        return env_commit
    try:
        completed = run_fn(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return str(completed.stdout).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.warning("[SYS] stage=code_commit status=UNKNOWN reason=%s", type(exc).__name__)
        return "UNKNOWN"


def index_input_problem(wide: pd.DataFrame) -> str | None:
    """Describe why the decision snapshot's market-index inputs are unusable.

    Args:
        wide: Decision snapshot (Korean columns) as loaded for inference.

    Returns:
        The failure message, or None when the index inputs are usable.
    """
    if "지수_실패" not in wide.columns:
        return f"index flag absent: 지수_실패 column missing n_rows={len(wide)}"
    if "v_kospi" not in wide.columns:
        return f"index value absent: v_kospi column missing n_rows={len(wide)}"
    bad_flag = 0
    for value in wide["지수_실패"].tolist():
        if isinstance(value, (bool, np.bool_)) and bool(value) is False:
            continue
        bad_flag += 1
    if bad_flag:
        return f"index flag set: 지수_실패 is not False n_bad={bad_flag} n_rows={len(wide)}"
    coerced = pd.to_numeric(wide["v_kospi"], errors="coerce").to_numpy(dtype=np.float64)
    bad_value = int((~np.isfinite(coerced) | (coerced <= 0)).sum())
    if bad_value:
        return f"index value invalid: v_kospi non-finite or <= 0 n_bad={bad_value} n_rows={len(wide)}"
    return None


def validate_index_inputs(wide: pd.DataFrame) -> None:
    """Fail closed when the decision snapshot's market-index inputs are unusable.

    collect.py records every index-fetch failure in 지수_실패 and leaves NaN in
    kospi/kosdaq/v_kospi. A bundle that reads those live values must abstain rather
    than rank on an input regime never seen in training.

    Args:
        wide: Decision snapshot (Korean columns) as loaded for inference.

    Raises:
        ValueError: The message from index_input_problem.
    """
    problem = index_input_problem(wide)
    if problem is not None:
        raise ValueError(problem)


def bundle_requires_live_index(bundle: Mapping[str, Any]) -> bool:
    """Tell whether a bundle scores on live index columns; fails closed when undeclared.

    Args:
        bundle: Loaded model bundle; its ``feature_cols`` declares the scored features.

    Returns:
        True when feature_cols is absent, a string, not iterable, or empty, or intersects
        the live index feature columns.
    """
    from src.ml.pit_core_features import INDEX_FEATURE_COLS

    feature_cols = bundle.get("feature_cols")
    if feature_cols is None or isinstance(feature_cols, (str, bytes)):
        return True
    try:
        names = list(feature_cols)
    except TypeError:
        return True
    if not names:
        return True
    return bool(set(names) & set(INDEX_FEATURE_COLS))


def fetch_pool_decision_bars(
    symbols: list[str], decision_date: pd.Timestamp, reference_volume: Mapping[str, float]
) -> pd.DataFrame:
    """Fetch the 15:20 decision-session bars for the rank pool over one HTTP session."""
    import aiohttp

    from src.daily.decision_bars import build_decision_bars_clients, fetch_decision_bars

    clients = build_decision_bars_clients()

    async def _run() -> pd.DataFrame:
        async with aiohttp.ClientSession() as session:
            return await fetch_decision_bars(
                clients, session, symbols, decision_date, reference_volume=reference_volume
            )

    return asyncio.run(_run())


@dataclass(frozen=True)
class DecisionBarsGateStats:
    """Decision-bar gate counts of one sleeve run; `requested` is the pool asked, not the admitted set."""

    requested: int
    accepted: int
    excluded_admitted: int
    top_k: int
    masked_admitted: int = 0
    masked_picks: int = 0


def degraded_reason(
    stats: DecisionBarsGateStats, n_picks: int, *, config: DecisionBarsConfig = DEFAULT_DECISION_BARS_CONFIG
) -> str | None:
    """Return the joined degradation reasons of a decision, or None when its input is healthy."""
    reasons: list[str] = []
    if stats.requested > 0 and stats.accepted / stats.requested < config.acceptance_alert_min:
        reasons.append(f"decision_bars_acceptance:{stats.accepted}of{stats.requested}")
    if stats.excluded_admitted > 0 and n_picks < stats.top_k:
        reasons.append(f"picks_short:{n_picks}of{stats.top_k}_excluded:{stats.excluded_admitted}")
    if stats.masked_picks > 0:
        reasons.append(f"picks_path_masked:{stats.masked_picks}of{stats.top_k}")
    return ";".join(reasons) or None


def run_topk_ranker_sleeve(
    decision_date: pd.Timestamp,
    *,
    on_failure: Callable[[Exception], None] | None = None,
    on_rank_pool: Callable[[pd.DataFrame], None] | None = None,
    on_gate_stats: Callable[[DecisionBarsGateStats], None] | None = None,
) -> pd.DataFrame:
    """자동 top-3 리랭커 슬리브를 실행한다.

    Args:
        decision_date: 리랭커 피처에 찍는 결정 일자.
        on_failure: 삼켜진 예외를 받는 콜백(호출자가 실행 결과를 분류할 수 있게 한다).
        on_rank_pool: 전체 랭크풀 예측을 받는 콜백(영속은 호출자가 담당한다).
        on_gate_stats: PIT-CORE 분기에서 결정 봉 게이트 집계를 한 번 받는 콜백.

    Returns:
        등가중 top-k 선정 결과. 저장소에 기록된 ``admitted`` 컬럼을 그대로
        사용하며 재계산하지 않는다. 번들이 없거나 wide 단면이 비정상이거나
        price_history 가 없거나 직전 거래일까지 갱신되지 않았거나 지수 입력이
        라이브 지수 피처를 읽는 번들에서 fail-closed 조건(지수_실패/v_kospi)에 걸리면
        경고를 남기고 빈 프레임을 반환한다. 지수 피처를 읽지 않는 번들은 지수 입력
        문제를 경고로만 남기고 진행한다.
    """
    try:
        from src.ml import topk_history_features
        from src.ml.pit_core_features import CORE_HISTORY_COLUMNS, PIT_CORE_PATH_FEATURES
        from src.ml.topk_contract import (
            PIT_CORE_EXTRA_FEATURE_COLS,
            TOPK_RANKER_BUNDLE_DIR,
            path_masking_allowed,
            score_topk_candidates,
            select_topk_equal_weight,
        )
        from src.serving.realtime.features import attach_pit_core_features, build_topk_ranker_features
        from src.strategy.regime_sizing import ExecutionRoute, apply_regime_sizing_and_routing
        from src.strategy.store import require_production_store

        require_production_store()
        inference_started_at = datetime.now(ZoneInfo("Asia/Seoul"))
        wide = restrict_to_rank_pool(load_daily_snapshot(decision_date, available_by=inference_started_at), decision_date)
        bundle = load_model_bundle(import_dir=TOPK_RANKER_BUNDLE_DIR)
        if bundle_requires_live_index(bundle):
            validate_index_inputs(wide)
        elif (index_problem := index_input_problem(wide)) is not None:
            logger.warning("[DATA] stage=index_inputs status=IGNORED reason=%s", index_problem)
        # 번들이 선언한 피처가 이력 피처를 요구할 때만 price_history 를 읽는다
        price_history = None
        if set(bundle.get("feature_cols", [])) & (set(topk_history_features.TOPK_HISTORY_FEATURE_COLS) | set(topk_history_features.TOPK_FLOW_FEATURE_COLS)):
            price_history = topk_history_features.load_serving_price_history(decision_date)
        features_df = build_topk_ranker_features(wide, decision_date, price_history=price_history)
        pit_core_branch = bool(set(bundle.get("feature_cols", [])) & set(PIT_CORE_EXTRA_FEATURE_COLS))
        if pit_core_branch:
            core_history = topk_history_features.load_serving_price_history(decision_date, columns=CORE_HISTORY_COLUMNS)
            codes = wide["종목코드"].astype(str)
            volumes = pd.to_numeric(wide["거래량"], errors="coerce").astype(float)
            reference_volume = dict(zip(codes, volumes, strict=True))
            bars = fetch_pool_decision_bars(codes.tolist(), decision_date, reference_volume)
            # an empty rerun (e.g. past the fetch deadline) must not replace the day's audit evidence
            if not bars.empty:
                try:
                    from src.daily.decision_bars import persist_decision_bars

                    persist_decision_bars(decision_date, bars)
                except OSError as exc:
                    logger.warning("[DATA] stage=decision_bars status=PERSIST_FAILED reason=%s", type(exc).__name__)
            accepted_bars = bars[bars["accepted"]]
            # A rerun after the order-entry wait deadline must keep failing closed instead of minting a new masked decision.
            masking = path_masking_allowed(bundle) and _kst_now().strftime("%H%M%S") <= ORDER_ENTRY_DECISION_WAIT_DEADLINE_HHMMSS
            if masking:
                features_df = attach_pit_core_features(
                    features_df, bars=accepted_bars, history=core_history, config=MASKED_SERVING_CONFIG
                )
            else:
                features_df = attach_pit_core_features(features_df, bars=accepted_bars, history=core_history)
        features_df["admitted"] = wide["admitted"].to_numpy()
        gate_counts: tuple[int, int, int, int] | None = None
        if pit_core_branch:
            admitted_before = features_df["admitted"].fillna(False).astype(bool).to_numpy()
            verified_vendor = dict(zip(accepted_bars["symbol"], accepted_bars["vendor"]))
            features_df["decision_bar_vendor"] = features_df["symbol"].map(verified_vendor).fillna("")
            features_df["decision_bar_accepted"] = features_df["symbol"].isin(verified_vendor)
            path_finite = np.isfinite(features_df[list(PIT_CORE_PATH_FEATURES)].to_numpy(dtype=float)).all(axis=1)
            if masking:
                unverified = ~(features_df["decision_bar_accepted"].to_numpy(dtype=bool) & path_finite)
                masked = admitted_before & unverified
                features_df.loc[masked, list(PIT_CORE_PATH_FEATURES)] = np.nan
                features_df["admitted"] = admitted_before
                features_df["path_masked"] = masked
                gate_counts = (len(codes), int(accepted_bars["symbol"].nunique()), 0, int(masked.sum()))
                logger.info(
                    "[DATA] stage=decision_bars_masking masked=%d requested=%d", int(masked.sum()), len(codes)
                )
            else:
                features_df["admitted"] = features_df["admitted"] & features_df["decision_bar_accepted"] & path_finite
                admitted_after = features_df["admitted"].astype(bool).to_numpy()
                features_df["path_masked"] = False
                gate_counts = (
                    len(codes),
                    int(accepted_bars["symbol"].nunique()),
                    int((admitted_before & ~admitted_after).sum()),
                    0,
                )
        if "top_k" not in bundle:
            raise ValueError("bundle is missing the certified top_k")
        picks = select_topk_equal_weight(features_df, bundle, top_k=int(bundle["top_k"]))
        picks = apply_regime_sizing_and_routing(picks, price_history=price_history, decision_date=decision_date)
        if not picks.empty:
            logger.info(
                "[PORTFOLIO] stage=regime_sizing date=%s status=%s exposure=%.2f mean_gross_bp=%.2f n_routes_1519=%d",
                pd.Timestamp(decision_date).date(),
                picks["regime_status"].iloc[0],
                float(picks["regime_exposure"].iloc[0]),
                float(picks["regime_on_gross_bp"].iloc[0]),
                int((picks["execution_route"] == ExecutionRoute.CONTINUOUS_1519.value).sum()),
            )
        if on_gate_stats is not None and gate_counts is not None:
            requested, accepted, excluded_admitted, masked_admitted = gate_counts
            on_gate_stats(
                DecisionBarsGateStats(
                    requested=requested,
                    accepted=accepted,
                    excluded_admitted=excluded_admitted,
                    top_k=int(bundle["top_k"]),
                    masked_admitted=masked_admitted,
                    masked_picks=int(picks["path_masked"].sum()),
                )
            )
        name_map = dict(
            wide[["종목코드", "종목명"]].itertuples(index=False, name=None)
        )
        picks["name"] = picks["symbol"].map(name_map)
        model_version = bundle_model_version(bundle)
        picks["model_version"] = model_version
        capture_run_id = str(wide["capture_run_id"].iloc[0]) if "capture_run_id" in wide.columns else None
        cohort_id = str(wide["cohort_id"].iloc[0]) if "cohort_id" in wide.columns else None
        input_available_at = (
            pd.to_datetime(wide["feature_available_timestamp"]).max()
            if "feature_available_timestamp" in wide.columns
            else None
        )
        if capture_run_id is not None:
            picks["capture_run_id"] = capture_run_id
        if cohort_id is not None:
            picks["cohort_id"] = cohort_id
        picks["inference_started_at"] = inference_started_at
        if input_available_at is not None:
            picks["input_available_at"] = input_available_at
        if on_rank_pool is not None:
            pool = build_rank_pool_frame(score_topk_candidates(features_df, bundle), picks, name_map, model_version)
            if capture_run_id is not None:
                pool["capture_run_id"] = capture_run_id
            if cohort_id is not None:
                pool["cohort_id"] = cohort_id
            pool["inference_started_at"] = inference_started_at
            if input_available_at is not None:
                pool["input_available_at"] = input_available_at
            on_rank_pool(pool)
        try:
            _run_tier_predictions(
                decision_date,
                features_df,
                wide=wide,
                price_history=price_history,
                inference_started_at=inference_started_at,
            )
        except Exception as exc:
            logger.warning("[ALGO] stage=tier_predict status=ERROR reason=%s: %s", type(exc).__name__, exc)
        return picks
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "[ALGO] stage=topk_sleeve status=NO_DECISION date=%s reason=%s: %s",
            pd.Timestamp(decision_date).date(),
            type(exc).__name__,
            exc,
        )
        if on_failure is not None:
            on_failure(exc)
        return pd.DataFrame()


def _run_tier_predictions(
    decision_date: pd.Timestamp,
    features_df: pd.DataFrame,
    *,
    wide: pd.DataFrame,
    price_history: pd.DataFrame | None,
    inference_started_at: datetime,
    export_dir: str | Path | None = None,
    tiers: Sequence[CapitalTierSpec] = CAPITAL_TIERS,
) -> dict[str, int]:
    from src.ml.topk_contract import TOPK_RANKER_BUNDLE_DIR

    eff_export_dir = Path(TOPK_RANKER_BUNDLE_DIR).parent if export_dir is None else Path(export_dir)
    loaded_bundles: dict[str, dict[str, Any] | None] = {}
    bundle_dirs: dict[str, Path] = {}
    for tier in tiers:
        if tier.bundle_id in loaded_bundles:
            continue
        b_dir = tier_bundle_dir(eff_export_dir, tier.bundle_id)
        bundle_dirs[tier.bundle_id] = b_dir
        try:
            loaded_bundles[tier.bundle_id] = load_model_bundle(import_dir=str(b_dir))
        except FileNotFoundError:
            logger.warning("[ALGO] stage=tier_predict bundle_id=%s status=BUNDLE_MISSING", tier.bundle_id)
            loaded_bundles[tier.bundle_id] = None
        except Exception as exc:
            logger.warning(
                "[ALGO] stage=tier_predict bundle_id=%s status=BUNDLE_LOAD_ERROR reason=%s: %s",
                tier.bundle_id,
                type(exc).__name__,
                exc,
            )
            loaded_bundles[tier.bundle_id] = None

    name_map = (
        dict(wide[["종목코드", "종목명"]].itertuples(index=False, name=None))
        if {"종목코드", "종목명"}.issubset(wide.columns)
        else {}
    )
    capture_run_id = (
        str(wide["capture_run_id"].iloc[0])
        if "capture_run_id" in wide.columns and not wide.empty
        else None
    )
    cohort_id = (
        str(wide["cohort_id"].iloc[0])
        if "cohort_id" in wide.columns and not wide.empty
        else None
    )
    input_available_at = (
        pd.to_datetime(wide["feature_available_timestamp"]).max()
        if "feature_available_timestamp" in wide.columns
        else None
    )

    results: dict[str, int] = {}
    for tier in tiers:
        tier_bundle = loaded_bundles.get(tier.bundle_id)
        if tier_bundle is None:
            continue
        try:
            tier_picks = select_tier_picks(
                features_df,
                tier_bundle,
                tier,
                price_history=price_history,
                decision_date=decision_date,
            )
            if not tier_picks.empty:
                tier_picks["name"] = tier_picks["symbol"].map(name_map)
                tier_picks["model_version"] = bundle_model_version(tier_bundle)
                if capture_run_id is not None:
                    tier_picks["capture_run_id"] = capture_run_id
                if cohort_id is not None:
                    tier_picks["cohort_id"] = cohort_id
                tier_picks["inference_started_at"] = inference_started_at
                if input_available_at is not None:
                    tier_picks["input_available_at"] = input_available_at
            n_persisted = persist_tier_decision(
                decision_date,
                tier.tier_id,
                tier_picks,
                bundle_dir=str(bundle_dirs[tier.bundle_id]),
            )
            results[tier.tier_id] = n_persisted
            logger.info(
                "[ALGO] stage=tier_predict tier_id=%s date=%s n_picks=%d",
                tier.tier_id,
                pd.Timestamp(decision_date).date(),
                len(tier_picks),
            )
        except Exception as exc:
            logger.warning(
                "[ALGO] stage=tier_predict tier_id=%s status=ERROR reason=%s: %s",
                tier.tier_id,
                type(exc).__name__,
                exc,
            )
    return results


def persist_topk_decision(decision_date: pd.Timestamp, sleeve_df: pd.DataFrame) -> int:
    """Persist the automated top-k decision sleeve to the audit parquet store.

    Read, merge and atomic write run under the store write lock; a lock timeout fails the run closed (the
    decision is not persisted and the unit fails) rather than risking a lost update of the audit trail.

    Args:
        decision_date: Decision date.
        sleeve_df: Selected top-k rows.

    Returns:
        Number of decision rows persisted (0 for an empty sleeve, without locking).

    Raises:
        ExistingStoreUnreadableError: The existing store is unreadable (unchanged contract).
        StoreLockTimeoutError: The store lock was not acquired in time; nothing was written.
    """
    if sleeve_df.empty:
        return 0
    from src.ml.topk_contract import TOPK_RANKER_BUNDLE_DIR

    out = sleeve_df.copy()
    out["decision_date"] = decision_date.strftime("%Y-%m-%d")
    out["decided_at"] = pd.Timestamp.now(tz="Asia/Seoul")
    out["bundle_dir"] = str(TOPK_RANKER_BUNDLE_DIR)
    target = settings.PARQUET_DIR / TOPK_DECISIONS_PARQUET_NAME
    with store_write_lock(target, purpose="topk-decisions"):
        try:
            existing = read_existing_parquet(target)
        except ExistingStoreUnreadableError:
            logger.error(
                "[PORTFOLIO] stage=topk_persist status=ABORT reason=history_unreadable path=%s",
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


def load_topk_decision(decision_date: pd.Timestamp) -> pd.DataFrame:
    """Load the persisted top-k decision for a decision date.

    Args:
        decision_date: Decision date to look up.

    Returns:
        Requested-date rows deduplicated by symbol keeping the last write,
        or an empty frame when the store is absent.
    """
    target = settings.PARQUET_DIR / TOPK_DECISIONS_PARQUET_NAME
    if not target.exists():
        return pd.DataFrame()
    df = pd.read_parquet(target)
    out = df[df["decision_date"].astype(str) == pd.Timestamp(decision_date).strftime("%Y-%m-%d")]
    return out.drop_duplicates(subset=["symbol"], keep="last").reset_index(drop=True)


def _record_sleeve_outcome(
    record_fn: Callable[..., Any],
    date_str: str,
    n_picks: int,
    gate_stats: list[DecisionBarsGateStats],
    *,
    healthy_reason: str,
) -> None:
    gate = gate_stats[-1] if gate_stats else None
    if gate is None or (degraded := degraded_reason(gate, n_picks)) is None:
        record_fn(RUN_OUTCOME_OK, run_date=date_str, reason=healthy_reason, metrics={"n_picks": n_picks})
        return
    reason = f"{healthy_reason};{degraded}" if healthy_reason else degraded
    record_fn(
        RUN_OUTCOME_DEGRADED,
        run_date=date_str,
        reason=reason,
        metrics={
            "n_picks": n_picks,
            "accepted": gate.accepted,
            "requested": gate.requested,
            "excluded_admitted": gate.excluded_admitted,
            "masked_admitted": gate.masked_admitted,
            "masked_picks": gate.masked_picks,
        },
    )


def run_automated_topk_decision(
    decision_date: pd.Timestamp,
    *,
    record_fn: Callable[..., Any] | None = None,
    trading_day_fn: Callable[[str], bool] | None = None,
    session_day_fn: Callable[[date], SessionDay] | None = None,
) -> None:
    """Print the single automated-mode top-3 decision table, if any.

    The session gate runs before any model or snapshot access: only a STANDARD
    session matches the 15:20 decision / 15:30 close geometry the model was
    certified on, so SHIFTED and UNKNOWN dates are NO_DECISION without
    inference, and a calendar closure that the KIS oracle contradicts is
    reported instead of silently skipped.

    Args:
        decision_date: Decision date for the reranker sleeve.
        record_fn: Run outcome recorder (bound to record_run_outcome).
        trading_day_fn: Trading-day oracle consulted on failure and on calendar closures.
        session_day_fn: Session resolver; None uses resolve_session_day.
    """
    date_str = pd.Timestamp(decision_date).strftime("%Y-%m-%d")
    resolve = session_day_fn if session_day_fn is not None else resolve_session_day
    day = resolve(decision_date.date())
    gate = trading_session_gate(day)
    if gate is not None:
        if day.kind is SessionKind.CLOSED:
            trading_day = classify_day(date_str, trading_day_fn)
            if trading_day in (DAY_WEEKEND, DAY_HOLIDAY):
                outcome, reason = RUN_OUTCOME_SKIPPED, "non_trading_day"
            else:
                outcome, reason = RUN_OUTCOME_NO_DECISION, "calendar_disagreement"
            metrics: dict[str, Any] = {"n_picks": 0, "day": trading_day, "session": day.kind.value}
        else:
            outcome, reason = RUN_OUTCOME_NO_DECISION, gate
            metrics = {"n_picks": 0, "session": day.kind.value}
        logger.warning("오늘 자동 유니버스 기준 진입 후보 없음(미참여)")
        if record_fn is not None:
            record_fn(outcome, run_date=date_str, reason=reason, metrics=metrics)
        return
    failures: list[Exception] = []
    pools: list[pd.DataFrame] = []
    gate_stats: list[DecisionBarsGateStats] = []
    sleeve_df = run_topk_ranker_sleeve(
        decision_date, on_failure=failures.append, on_rank_pool=pools.append, on_gate_stats=gate_stats.append
    )
    if failures:
        trading_day = classify_day(date_str, trading_day_fn)
        if trading_day in (DAY_WEEKEND, DAY_HOLIDAY):
            outcome, reason = RUN_OUTCOME_SKIPPED, "non_trading_day"
        else:
            outcome, reason = RUN_OUTCOME_NO_DECISION, f"{type(failures[0]).__name__}: {failures[0]}"
        logger.warning("오늘 자동 유니버스 기준 진입 후보 없음(미참여)")
        if record_fn is not None:
            record_fn(outcome, run_date=date_str, reason=reason, metrics={"n_picks": 0, "day": trading_day})
        return
    if sleeve_df.empty:
        logger.warning("오늘 자동 유니버스 기준 진입 후보 없음(미참여)")
        if record_fn is not None:
            _record_sleeve_outcome(record_fn, date_str, 0, gate_stats, healthy_reason="admitted_below_top_k")
        if pools:
            persist_rank_pool_predictions(decision_date, pools[-1], code_commit=resolve_code_commit())
        return
    persist_topk_decision(decision_date, sleeve_df)
    # 분석용 풀 예측 저장 실패가 매매 결정 영속을 막지 않도록 결정 저장 이후에 기록한다
    if pools:
        persist_rank_pool_predictions(decision_date, pools[-1], code_commit=resolve_code_commit())
    if record_fn is not None:
        _record_sleeve_outcome(record_fn, date_str, len(sleeve_df), gate_stats, healthy_reason="")
    rows = [
        {
            "Code": str(row.get("symbol", "")),
            "Name": row.get("name", ""),
            "Pred": round(float(row.get("pred", 0.0)), 4),
            "Alloc%": round(float(row.get("allocation", 0.0)) * 100.0, 2),
        }
        for _, row in sleeve_df.iterrows()
    ]
    print_table(rows, "Top-3 Cost-Aware Decision (Equal-Weight)")


def main() -> None:
    decision_date = pd.Timestamp.today().normalize()
    run_automated_topk_decision(decision_date, record_fn=functools.partial(record_run_outcome, "predict"))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
