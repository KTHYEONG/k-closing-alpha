"""CLI entrypoint for cost-aware top-k ranker research and production bundle training."""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import resource
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import settings
from src.data.io_utils import atomic_write_parquet
from src.data.panel_integrity import load_price_panel
from src.ml.costaware_topk import report_to_frame, run_cost_aware_topk_backtest
from src.ml.pit_report import (
    PIT_CERTIFICATION_BUNDLE_KEY,
    load_pit_haircut_report,
    pit_certification_metadata,
)
from src.ml.retrain_gate import (
    PitGateConfig,
    PitGateMode,
    PromotionVerdict,
    build_gate_eval_frame,
    evaluate_retrain_promotion,
    load_current_bundle,
    load_recon_pit_selection,
)
from src.ml.retrain_registry import (
    RETRAIN_OUTCOME_PROMOTED,
    RETRAIN_OUTCOME_PROMOTED_UNGATED,
    RETRAIN_OUTCOME_REJECTED,
    RETRAIN_REGISTRY_FILENAME,
    append_retrain_record,
    backup_live_bundle,
    build_retrain_record,
    resolve_code_commit_env,
)
from src.ml.topk_contract import save_production_bundle
from src.ml.topk_ranker_research import (
    run_topk_ranker_backtest,
    topk_ranker_report_to_frame,
    train_production_bundle,
)
from src.strategy.store import StrategyStoreError, require_production_store
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the retrain CLI parser (unit-testable contract)."""
    parser = argparse.ArgumentParser(description="Cost-aware top-k ranker research and bundle training")
    parser.add_argument("--export-dir", default="artifacts/models")
    parser.add_argument("--feature-set", default="close_morning61", choices=["close_morning61", "close_morning_history", "close_morning_sector"])
    parser.add_argument("--oos-reserve-start", default=None)
    parser.add_argument("--universe-research", action="store_true", help="reconstruct full-market panels for a ScreenConfig family, train the ranker on each, print/save the model-free-vs-ranked-vs-CPCV comparison")
    parser.add_argument("--cost-aware-backtest", action="store_true", help="run the model-free COST_AWARE top-k regime-gated backtest against full price_history")
    parser.add_argument("--skip-promotion-gate", action="store_true", help="publish the retrained bundle without the weekly promotion gate (use only after manually certifying a feature-contract, strategy or screen change)")
    parser.add_argument("--override-reason", default=None, help="mandatory rationale and verification reference when --skip-promotion-gate is set")
    parser.add_argument("--train-ranker-bundle", action="store_true", help="train and persist the certified top-3 cost-aware production bundle (build_inline_bundle on the certification-regime population via train_production_bundle)")
    parser.add_argument("--train-core-bundle", action="store_true", help="trains the PIT-CORE bundle from the 15:20 row store")
    parser.add_argument("--train-tier-bundles", action="store_true", help="train and publish capital-scale tier PIT-CORE bundles (M2_Mid200, M3_Large300)")
    parser.add_argument("--ranker-topk-research", action="store_true", help="train the ranker on the wide screen pool, select top-k from the cost-capped pool, and score it against the model-free cost-sort control on the post-reform regime")
    parser.add_argument("--ranker-train-start", default=None, help="widen the ranker training window to this YYYY-MM-DD start; augments training only and never moves the certification boundary (default: the certification regime start)")
    parser.add_argument("--exit-grid-revalidation", action="store_true", help="re-validate the take-profit+MOC next-day exit-timing lever grid (src/ml/exit_policy.py) under the certified ranker's own CPCV(8,2) OOF pipeline and real PIT cost, without touching run_topk_ranker_backtest itself")
    parser.add_argument("--pit-certification", action="store_true", help="re-score the certified CPCV fold models on the decision-time (15:20) panel and write the pit_haircut report next to the live bundle")
    parser.add_argument("--pit-panel-dir", default=str(settings.HISTORY_DIR), help="directory holding decision-time panel files (pit1520_panel.parquet, pit1520_panel_days.parquet)")
    parser.add_argument("--recon-certification", action="store_true", help="run the exact arm, the reconstructed arm and the bound reconstruction certificate (operator-run, not scheduled)")
    parser.add_argument("--recon-panel-dir", default=None, help="directory holding the reconstructed decision-time panel files")
    parser.add_argument("--decomposition-config", default=None, help="fitted decomposition config (default settings.HISTORY_DIR/nxt_decomposition_config.json)")
    parser.add_argument("--calibration-table", default=None, help="calibration table (default settings.HISTORY_DIR/nxt_calibration_table.parquet)")
    parser.add_argument("--pit-augment", action="store_true", help="also run the report-only auction-noise augmentation experiment (15:20 panel only)")
    parser.add_argument("--pit-gate-mode", choices=("off", "advisory", "enforce"), default="advisory", help="PIT criterion mode for --train-ranker-bundle (advisory never blocks)")
    return parser


def _require_override_reason(skip_promotion_gate: bool, override_reason: str | None) -> str | None:
    if not skip_promotion_gate:
        return None
    if override_reason is None or not override_reason.strip():
        raise ValueError("--skip-promotion-gate requires a non-empty --override-reason")
    return override_reason.strip()


def _publish_bundle(
    bundle: dict[str, Any],
    *,
    live_dir: str,
    verdict: PromotionVerdict | None,
    attempted_at: pd.Timestamp,
    override_reason: str | None = None,
) -> None:
    """Save a candidate as rejected or live and append its registry record; verdict None means ungated."""
    registry_path = Path(live_dir) / RETRAIN_REGISTRY_FILENAME
    if verdict is not None and not verdict.promote:
        rejected_path = save_production_bundle(bundle, export_dir=os.path.join(live_dir, "rejected"))
        append_retrain_record(
            registry_path,
            build_retrain_record(
                outcome=RETRAIN_OUTCOME_REJECTED,
                bundle=bundle,
                bundle_path=rejected_path,
                agreement=verdict.agreement,
                reasons=verdict.reasons,
                attempted_at=attempted_at,
                code_commit=resolve_code_commit_env(),
                override_reason=None,
                backup_path=None,
            ),
        )
        raise RuntimeError(
            f"retrain promotion gate rejected the candidate (live bundle kept): {list(verdict.reasons)}; "
            f"candidate saved at {rejected_path}"
        )
    outcome = RETRAIN_OUTCOME_PROMOTED_UNGATED if verdict is None else RETRAIN_OUTCOME_PROMOTED
    agreement = None if verdict is None else verdict.agreement
    backup_path = backup_live_bundle(live_dir, attempted_at=attempted_at)
    path = save_production_bundle(bundle, export_dir=live_dir)
    append_retrain_record(
        registry_path,
        build_retrain_record(
            outcome=outcome,
            bundle=bundle,
            bundle_path=path,
            agreement=agreement,
            reasons=(),
            attempted_at=attempted_at,
            code_commit=resolve_code_commit_env(),
            override_reason=override_reason,
            backup_path=backup_path,
        ),
    )
    logger.info(
        "[EVAL] stage=train_ranker_bundle path=%s top_k=%s train_start=%s trained_at=%s outcome=%s backup_path=%s",
        path,
        bundle.get("top_k"),
        bundle.get("train_start"),
        bundle.get("trained_at"),
        outcome,
        backup_path,
    )


def _peak_rss_mb() -> int:
    """Return the process peak resident set size in MiB (ru_maxrss is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


@contextlib.contextmanager
def _timed_step(step: str) -> Iterator[None]:
    """Log one [SYS] line per retrain stage with its wall time and process peak RSS, FAIL on exception."""
    started = time.perf_counter()
    status = "FAIL"
    try:
        yield
        status = "OK"
    finally:
        logger.info(
            "[SYS] stage=retrain_step step=%s status=%s seconds=%.1f peak_rss_mb=%d",
            step, status, time.perf_counter() - started, _peak_rss_mb(),
        )


def _load_pit_core_inputs() -> tuple[pd.DataFrame, np.ndarray, dict[pd.Timestamp, int], pd.DataFrame, pd.DataFrame]:
    from src.ml.pit_core_features import CORE_HISTORY_COLUMNS
    from src.ml.pit_core_train import extend_pit_store, pit_store_dir, read_pit_store
    from src.ml.research.v3_engine import load_and_prepare_price_history
    from src.ml.topk_history_features import HISTORY_LOOKBACK_CALENDAR_DAYS
    from src.utils.memory import release_free_memory

    with _timed_step("load_price_history"):
        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        ph, market_dates, d_to_idx = load_and_prepare_price_history(settings.PRICE_HISTORY_PARQUET_PATH)
    with _timed_step("extend_pit_store"):
        last_day = pd.Timestamp(ph["date"].max()).normalize()
        through = pd.Timestamp(market_dates[max(d_to_idx[last_day] - 1, 0)])
        extend_pit_store(pit_store_dir(), through=through)
    with _timed_step("read_pit_store"):
        store = read_pit_store(pit_store_dir())
    with _timed_step("read_raw_history"):
        # Only store rows receive h_* features, so earlier history is dead weight in the 6 GB container.
        history_start = pd.Timestamp(store["date"].min()) - pd.Timedelta(days=HISTORY_LOOKBACK_CALENDAR_DAYS)
        raw_history = pd.read_parquet(
            settings.PRICE_HISTORY_PARQUET_PATH, columns=list(CORE_HISTORY_COLUMNS), filters=[("date", ">=", history_start)]
        )
        release_free_memory()  # the filtered read leaves its full Arrow buffers in the pool
    return ph, market_dates, d_to_idx, store, raw_history


def _train_and_publish_tier_bundles(
    ph: pd.DataFrame,
    market_dates: np.ndarray,
    d_to_idx: dict[pd.Timestamp, int],
    *,
    store: pd.DataFrame,
    raw_history: pd.DataFrame,
    export_dir: str,
    attempted_at: pd.Timestamp,
    fail_open: bool,
) -> list[str]:
    """Train and publish dedicated capital-scale tier bundles from the PIT row store."""
    from src.ml.pit_core_train import build_core_training_frame, train_core_bundle
    from src.ml.topk_contract import assert_bundle_screen_parity
    from src.strategy.capital_tiers import (
        CAPITAL_TIER_BUNDLES,
        filter_pit_store_for_universe,
        tier_bundle_dir,
    )
    from src.strategy.store import strategy_values
    from src.utils.memory import release_free_memory

    values = strategy_values()
    published: list[str] = []
    for bundle_spec in CAPITAL_TIER_BUNDLES:
        try:
            tier_store = filter_pit_store_for_universe(store, bundle_spec.strategy.universe)
            tier_frame = build_core_training_frame(
                ph,
                market_dates,
                d_to_idx,
                store=tier_store,
                raw_history=raw_history,
                spec=bundle_spec.strategy,
                label_clip=values.label_clip,
            )
            tier_bundle = train_core_bundle(
                tier_frame,
                spec=bundle_spec.strategy,
                model_params=values.ranker_model_params,
                seeds=values.ranker_seeds,
            )
            tier_bundle["trained_at"] = pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds")
            tier_bundle[PIT_CERTIFICATION_BUNDLE_KEY] = pit_certification_metadata(
                None, gate_mode="off", gate_status="UNGATED", gate_reasons=(),
            )
            assert_bundle_screen_parity(tier_bundle, spec=bundle_spec.strategy.universe)
            _publish_bundle(
                tier_bundle,
                live_dir=str(tier_bundle_dir(export_dir, bundle_spec.bundle_id)),
                verdict=None,
                attempted_at=attempted_at,
                override_reason="tier_bundle_ungated",
            )
            published.append(bundle_spec.bundle_id)
        except Exception as exc:
            if not fail_open:
                raise
            logger.warning(
                "[EVAL] stage=train_tier_bundle bundle_id=%s status=FAILED reason=%s",
                bundle_spec.bundle_id,
                exc,
            )
        finally:
            release_free_memory()
    return published


def main(argv: list[str] | None = None) -> None:
    """Parse retrain arguments and dispatch to the ranker research pipeline."""
    configure_cli_logging()
    try:
        require_production_store()
    except StrategyStoreError as exc:
        logger.error("[SYS] stage=%s status=FAIL reason=%s", "retrain", exc)
        raise SystemExit(1) from exc
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.universe_research:
        from src.ml.universe_research import DEFAULT_RESEARCH_SCREENS, run_universe_screen_grid

        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        price_history_df, panel_prov = load_price_panel(settings.PRICE_HISTORY_PARQUET_PATH)
        logger.info("[DATA] stage=panel_integrity %s", panel_prov.to_log_kv())
        universe_grid = run_universe_screen_grid(
            price_history_df,
            DEFAULT_RESEARCH_SCREENS,
            feature_set=args.feature_set,
            start_date=str(pd.to_datetime(price_history_df["date"]).min().date()),
            end_date=str(pd.to_datetime(price_history_df["date"]).max().date()),
            oos_reserve_start=args.oos_reserve_start,
            model_params=None,
        )
        atomic_write_parquet(universe_grid, Path(args.export_dir) / "universe_grid.parquet")
        logger.info(universe_grid.to_string())
        return

    if args.cost_aware_backtest:
        from src.ml.research.v3_engine import load_and_prepare_price_history

        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        ph, market_dates, d_to_idx = load_and_prepare_price_history(settings.PRICE_HISTORY_PARQUET_PATH)
        report = run_cost_aware_topk_backtest(ph, market_dates, d_to_idx)
        atomic_write_parquet(report_to_frame(report), Path(args.export_dir) / "costaware_topk_report.parquet")
        logger.info("[EVAL] stage=costaware_topk verdict=%s reasons=%s", report.verdict, report.verdict_reasons)
        return

    if args.train_ranker_bundle:
        override_reason = _require_override_reason(args.skip_promotion_gate, args.override_reason)
        from src.ml.research.v3_engine import load_and_prepare_price_history

        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        ph, market_dates, d_to_idx = load_and_prepare_price_history(settings.PRICE_HISTORY_PARQUET_PATH)
        bundle = train_production_bundle(ph, market_dates, d_to_idx)
        # 동일 cutoff 재학습끼리도 결정행에서 구분되도록 학습 시각을 번들에 박는다
        bundle["trained_at"] = pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds")
        attempted_at = pd.Timestamp.now(tz="Asia/Seoul")
        live_dir = os.path.join(args.export_dir, "topk_ranker")
        verdict: PromotionVerdict | None = None
        if not args.skip_promotion_gate:
            from src.data.pit1520_panel import default_decomposition_config_path

            pit_mode = PitGateMode(args.pit_gate_mode)
            pit_gate = PitGateConfig(mode=pit_mode)
            pit_report = None
            if pit_mode != PitGateMode.OFF:
                try:
                    pit_report = load_pit_haircut_report(Path(live_dir))
                except ValueError as exc:
                    # Unreadable report evaluates as MISSING: blocks under ENFORCE, advisory-only otherwise.
                    logger.warning("[EVAL] stage=pit_gate status=REPORT_UNREADABLE reason=%s", type(exc).__name__)
            pit_recon_report, pit_recon_adopted, pit_recon_detail = load_recon_pit_selection(
                Path(live_dir),
                arm1_report=pit_report,
                decomposition_config_path=default_decomposition_config_path(),
                now=attempted_at,
                max_age_days=pit_gate.max_report_age_days,
            )
            verdict = evaluate_retrain_promotion(
                bundle, load_current_bundle(live_dir), build_gate_eval_frame(ph, market_dates, d_to_idx),
                pit_report=pit_report, pit_gate=pit_gate,
                pit_recon_report=pit_recon_report, pit_recon_adopted=pit_recon_adopted,
                pit_recon_detail=pit_recon_detail,
            )
            verdict_selected_report = pit_recon_report if verdict.pit_arm == "arm2" else pit_report
            bundle[PIT_CERTIFICATION_BUNDLE_KEY] = pit_certification_metadata(
                verdict_selected_report, gate_mode=args.pit_gate_mode, gate_status=verdict.pit_status,
                gate_reasons=verdict.pit_reasons, arm=verdict.pit_arm,
            )
            logger.info(
                "[EVAL] stage=retrain_promotion_gate promote=%s agreement=%s reasons=%s pit_status=%s pit_reasons=%s",
                verdict.promote, verdict.agreement, list(verdict.reasons), verdict.pit_status, list(verdict.pit_reasons),
            )
        else:
            bundle[PIT_CERTIFICATION_BUNDLE_KEY] = pit_certification_metadata(
                None, gate_mode=args.pit_gate_mode, gate_status="UNGATED", gate_reasons=(),
            )
        _publish_bundle(bundle, live_dir=live_dir, verdict=verdict, attempted_at=attempted_at, override_reason=override_reason)
        return

    if args.train_core_bundle:
        override_reason = _require_override_reason(args.skip_promotion_gate, args.override_reason)
        from src.ml.pit_core_train import build_core_gate_eval_frame, build_core_training_frame, train_core_bundle
        from src.strategy.store import strategy_values

        ph, market_dates, d_to_idx, store, raw_history = _load_pit_core_inputs()
        with _timed_step("build_core_training_frame"):
            values = strategy_values()
            frame = build_core_training_frame(
                ph, market_dates, d_to_idx, store=store, raw_history=raw_history, label_clip=values.label_clip,
            )
        with _timed_step("train_core_bundle"):
            bundle = train_core_bundle(frame, model_params=values.ranker_model_params, seeds=values.ranker_seeds)
            bundle["trained_at"] = pd.Timestamp.now(tz="Asia/Seoul").isoformat(timespec="seconds")
        attempted_at = pd.Timestamp.now(tz="Asia/Seoul")
        live_dir = os.path.join(args.export_dir, "topk_ranker")
        verdict = None
        with _timed_step("promotion_gate"):
            if not args.skip_promotion_gate:
                verdict = evaluate_retrain_promotion(
                    bundle, load_current_bundle(live_dir), build_core_gate_eval_frame(frame),
                    pit_gate=PitGateConfig(mode=PitGateMode.OFF),
                )
                bundle[PIT_CERTIFICATION_BUNDLE_KEY] = pit_certification_metadata(
                    None, gate_mode="off", gate_status=verdict.pit_status, gate_reasons=verdict.pit_reasons,
                )
                logger.info(
                    "[EVAL] stage=retrain_promotion_gate promote=%s agreement=%s reasons=%s",
                    verdict.promote, verdict.agreement, list(verdict.reasons),
                )
            else:
                bundle[PIT_CERTIFICATION_BUNDLE_KEY] = pit_certification_metadata(
                    None, gate_mode="off", gate_status="UNGATED", gate_reasons=(),
                )
        with _timed_step("publish_bundle"):
            _publish_bundle(bundle, live_dir=live_dir, verdict=verdict, attempted_at=attempted_at, override_reason=override_reason)
        with _timed_step("train_tier_bundles"):
            _train_and_publish_tier_bundles(
                ph,
                market_dates,
                d_to_idx,
                store=store,
                raw_history=raw_history,
                export_dir=args.export_dir,
                attempted_at=attempted_at,
                fail_open=True,
            )
        return

    if args.train_tier_bundles:
        ph, market_dates, d_to_idx, store, raw_history = _load_pit_core_inputs()
        attempted_at = pd.Timestamp.now(tz="Asia/Seoul")
        with _timed_step("train_tier_bundles"):
            _train_and_publish_tier_bundles(
                ph,
                market_dates,
                d_to_idx,
                store=store,
                raw_history=raw_history,
                export_dir=args.export_dir,
                attempted_at=attempted_at,
                fail_open=False,
            )
        return

    if args.ranker_topk_research:
        from src.ml.research.v3_engine import load_and_prepare_price_history

        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        ph, market_dates, d_to_idx = load_and_prepare_price_history(settings.PRICE_HISTORY_PARQUET_PATH)
        train_start = pd.Timestamp(args.ranker_train_start) if args.ranker_train_start else None
        ranker_report = run_topk_ranker_backtest(ph, market_dates, d_to_idx, train_start=train_start)
        atomic_write_parquet(topk_ranker_report_to_frame(ranker_report), Path(args.export_dir) / "topk_ranker_report.parquet")
        logger.info("[EVAL] stage=topk_ranker verdict=%s reasons=%s", ranker_report.verdict, ranker_report.verdict_reasons)
        return

    if args.exit_grid_revalidation:
        if not os.path.exists(settings.PRICE_HISTORY_PARQUET_PATH):
            raise ValueError(f"price_history not found: {settings.PRICE_HISTORY_PARQUET_PATH}")
        from src.ml.research.exit_grid_revalidation import run_exit_grid_revalidation

        summary = run_exit_grid_revalidation(export_dir=args.export_dir)
        promoted = summary["best"] is not None
        logger.info(
            "[EVAL] stage=exit_grid_revalidation promoted=%s n_days=%s cost_ratio=%s best=%s",
            promoted, summary["n_days"], summary["cost_ratio"], summary["best"],
        )
        return

    if args.pit_certification:
        from src.ml.research.pit_certification import main_pit_certification

        main_pit_certification(
            export_dir=args.export_dir,
            panel_dir=Path(args.pit_panel_dir),
            augment=args.pit_augment,
            train_start=pd.Timestamp(args.ranker_train_start) if args.ranker_train_start else None,
        )
        return

    if args.recon_certification:
        from src.backfill.intraday.nxt_calibration_run import default_calibration_table_path
        from src.data.pit1520_panel import default_decomposition_config_path
        from src.ml.research.pit_certification import main_recon_certification_run

        if args.recon_panel_dir is None:
            raise ValueError("--recon-certification requires --recon-panel-dir")
        main_recon_certification_run(
            export_dir=args.export_dir,
            exact_panel_dir=Path(args.pit_panel_dir),
            recon_panel_dir=Path(args.recon_panel_dir),
            decomposition_config_path=Path(args.decomposition_config) if args.decomposition_config else default_decomposition_config_path(),
            calibration_table_path=Path(args.calibration_table) if args.calibration_table else default_calibration_table_path(),
            train_start=pd.Timestamp(args.ranker_train_start) if args.ranker_train_start else None,
        )
        return

    raise ValueError("no action flag given; choose one of --universe-research/--cost-aware-backtest/--train-ranker-bundle/--train-core-bundle/--train-tier-bundles/--ranker-topk-research/--exit-grid-revalidation/--pit-certification/--recon-certification")


if __name__ == "__main__":
    main()
