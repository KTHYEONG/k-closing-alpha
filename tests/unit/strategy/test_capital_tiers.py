"""Invariant tests for capital-scale tier specs, causal PIT filtering, tier scoring, and persistence."""

from __future__ import annotations

import dataclasses
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data.io_utils import ExistingStoreUnreadableError
from src.ml.topk_contract import RANKER_FEATURE_COLS
from src.strategy.capital_tiers import (
    CAPITAL_TIER_BUNDLES,
    CAPITAL_TIERS,
    LARGE300_UNIVERSE,
    M2_MID200_BUNDLE,
    M3_LARGE300_BUNDLE,
    MID200_UNIVERSE,
    TIER_10M_M2,
    TIER_100M,
    TIER_500M,
    CapitalTierBundleSpec,
    CapitalTierSpec,
    TierExecutionMode,
    filter_pit_store_for_universe,
    load_tier_decision,
    persist_tier_decision,
    select_tier_picks,
    tier_bundle_dir,
    tier_decision_path,
    tier_paper_dir,
)
from src.strategy.contract import AA_COST, PRODUCTION_STRATEGY, StrategySpec, UniverseSpec
from src.strategy.regime_sizing import ExecutionRoute
from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle


def _tier_bundle(universe: UniverseSpec, *, feature_cols: list[str] | None = None) -> dict:
    cols = list(RANKER_FEATURE_COLS) if feature_cols is None else list(feature_cols)
    bundle = build_fixed_serving_bundle(cols, n_rows=40, seed=13)
    bundle["select_universe"] = dataclasses.asdict(universe)
    bundle["strategy_id"] = "KCA-TIER-TEST"
    bundle["training_cutoff"] = "2026-09-01"
    bundle["trained_at"] = "2026-09-02T00:00:00+09:00"
    bundle["top_k"] = 5
    return bundle


def _overnight_history(daily_gross: list[float], *, end_date: str = "2026-09-10") -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(daily_gross) + 1)
    base_close = 10_000.0
    rows: list[dict[str, object]] = []
    for idx, dt in enumerate(dates):
        open_px = base_close * (1.0 + daily_gross[idx - 1]) if idx > 0 else base_close
        rows.append({"date": dt, "symbol": "000001", "open": open_px, "close": base_close})
    return pd.DataFrame(rows)


def _synthetic_features_df(n_rows: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        row: dict[str, object] = {col: float(rng.normal()) for col in RANKER_FEATURE_COLS}
        tv = 150.0 if i == 0 else 250.0 + 25.0 * i
        mc = 800.0 if i == 1 else 1500.0 + 100.0 * i
        row["symbol"] = f"{i + 1:06d}"
        row["tv_clean"] = tv
        row["mc_clean"] = mc
        row["log_tv"] = float(np.log1p(tv))
        row["log_mc"] = float(np.log1p(mc))
        row["tick_cost_bp"] = 4.0
        row["admitted"] = i != 2
        rows.append(row)
    return pd.DataFrame(rows)


def test_tier_specs_valid_and_distinct() -> None:
    bundle_ids = {b.bundle_id for b in CAPITAL_TIER_BUNDLES}
    tier_ids = [t.tier_id for t in CAPITAL_TIERS]
    assert len(tier_ids) == len(set(tier_ids))
    assert all(t.bundle_id in bundle_ids for t in CAPITAL_TIERS)
    assert TIER_10M_M2.bundle_id == M2_MID200_BUNDLE.bundle_id
    assert TIER_100M.bundle_id == M2_MID200_BUNDLE.bundle_id
    assert TIER_500M.bundle_id == M3_LARGE300_BUNDLE.bundle_id
    assert all(t.execution_mode is TierExecutionMode.PURE_AUCTION for t in CAPITAL_TIERS)
    assert MID200_UNIVERSE.min_trade_value_100m == 200.0
    assert MID200_UNIVERSE.min_market_cap_100m == 1000.0
    assert LARGE300_UNIVERSE.min_trade_value_100m == 300.0
    assert LARGE300_UNIVERSE.min_market_cap_100m == 2000.0

    bad_strat = StrategySpec(strategy_id="BAD", top_k=2, universe=MID200_UNIVERSE, cost=AA_COST)
    with pytest.raises(ValueError, match="bundle_id"):
        CapitalTierBundleSpec(bundle_id="Bad-Slug", strategy=TIER_100M.strategy)
    with pytest.raises(ValueError, match="MIN_TOP_K"):
        CapitalTierBundleSpec(bundle_id="ok_slug", strategy=bad_strat)
    with pytest.raises(ValueError, match="seed_capital_krw"):
        CapitalTierSpec(
            tier_id="t1", bundle_id="m2_mid200", seed_capital_krw=0,
            max_notional_per_order_krw=100, execution_mode=TierExecutionMode.PURE_AUCTION,
            strategy=TIER_100M.strategy,
        )
    with pytest.raises(ValueError, match="max_notional_per_order_krw"):
        CapitalTierSpec(
            tier_id="t1", bundle_id="m2_mid200", seed_capital_krw=1000,
            max_notional_per_order_krw=500, execution_mode=TierExecutionMode.PURE_AUCTION,
            strategy=TIER_100M.strategy,
        )
    with pytest.raises(ValueError, match="MIN_TOP_K"):
        CapitalTierSpec(
            tier_id="t1", bundle_id="m2_mid200", seed_capital_krw=1000,
            max_notional_per_order_krw=2000, execution_mode=TierExecutionMode.PURE_AUCTION,
            strategy=bad_strat,
        )


def test_tier_path_resolvers_respect_settings(tmp_path, monkeypatch) -> None:
    import src.strategy.capital_tiers as mod

    monkeypatch.setattr(mod.settings, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(mod.settings, "DATA_DIR", tmp_path / "data")
    assert tier_bundle_dir(tmp_path / "models", "m2_mid200") == tmp_path / "models" / "tiers" / "m2_mid200"
    assert tier_decision_path("tier_100m") == tmp_path / "parquet" / "tier_decisions" / "tier_100m.parquet"
    assert tier_paper_dir("tier_500m") == tmp_path / "data" / "paper_tiers" / "tier_500m"


def test_filter_pit_store_for_universe_strictly_causal() -> None:
    store = pd.DataFrame(
        {
            "symbol": ["A", "B", "C", "D", "E"],
            "log_tv": [np.log1p(50.0), np.log1p(200.0), np.log1p(350.0), np.nan, np.log1p(400.0)],
            "log_mc": [np.log1p(500.0), np.log1p(1000.0), np.log1p(2500.0), np.log1p(3000.0), np.nan],
        }
    )
    before = store.copy(deep=True)
    mid = filter_pit_store_for_universe(store, MID200_UNIVERSE)
    large = filter_pit_store_for_universe(store, LARGE300_UNIVERSE)

    pd.testing.assert_frame_equal(store, before)
    assert list(mid["symbol"]) == ["B", "C"]
    assert list(large["symbol"]) == ["C"]

    with pytest.raises(ValueError, match="missing required columns"):
        filter_pit_store_for_universe(store.drop(columns=["log_tv"]), MID200_UNIVERSE)


def test_select_tier_picks_filters_liquidity_and_forces_pure_auction() -> None:
    features_df = _synthetic_features_df()
    before = features_df.copy(deep=True)
    bundle = _tier_bundle(MID200_UNIVERSE)
    history = _overnight_history([0.0030] * 15)
    decision_date = pd.Timestamp("2026-09-10")

    picks = select_tier_picks(
        features_df,
        bundle,
        TIER_100M,
        price_history=history,
        decision_date=decision_date,
    )

    pd.testing.assert_frame_equal(features_df, before)
    assert len(picks) == 5
    assert set(picks["symbol"]).isdisjoint({"000001", "000002", "000003"})
    assert picks["allocation"].sum() == pytest.approx(1.0)
    assert (picks["execution_route"] == ExecutionRoute.AUCTION_1530.value).all()
    assert (picks["tier_id"] == TIER_100M.tier_id).all()
    assert (picks["bundle_id"] == TIER_100M.bundle_id).all()

    # Fallback to log_tv/log_mc when tv_clean/mc_clean are absent, plus empty eligible pool
    fallback_df = features_df.drop(columns=["tv_clean", "mc_clean"])
    picks_fb = select_tier_picks(
        fallback_df, bundle, TIER_100M, price_history=history, decision_date=decision_date,
    )
    assert list(picks_fb["symbol"]) == list(picks["symbol"])

    empty_df = fallback_df.iloc[:1].copy()
    empty_picks = select_tier_picks(
        empty_df, bundle, TIER_100M, price_history=history, decision_date=decision_date,
    )
    assert empty_picks.empty
    assert "tier_id" in empty_picks.columns

    non_liq_col = next(c for c in RANKER_FEATURE_COLS if c not in ("log_tv", "log_mc"))
    no_liq_bundle = _tier_bundle(MID200_UNIVERSE, feature_cols=[non_liq_col])
    with pytest.raises(ValueError, match="tv_clean and log_tv"):
        select_tier_picks(
            fallback_df.drop(columns=["log_tv"]),
            no_liq_bundle,
            TIER_100M,
            price_history=history,
            decision_date=decision_date,
        )
    with pytest.raises(ValueError, match="mc_clean and log_mc"):
        select_tier_picks(
            fallback_df.drop(columns=["log_mc"]),
            no_liq_bundle,
            TIER_100M,
            price_history=history,
            decision_date=decision_date,
        )


def test_select_tier_picks_rejects_mismatched_bundle_screen() -> None:
    features_df = _synthetic_features_df()
    wrong_bundle = _tier_bundle(PRODUCTION_STRATEGY.universe)
    with pytest.raises(ValueError, match="select_universe differs"):
        select_tier_picks(
            features_df,
            wrong_bundle,
            TIER_100M,
            price_history=None,
            decision_date=pd.Timestamp("2026-09-10"),
        )


def test_select_tier_picks_regime_closed_zero_allocation() -> None:
    features_df = _synthetic_features_df()
    bundle = _tier_bundle(MID200_UNIVERSE)
    closed_history = _overnight_history([-0.0020] * 15)

    picks = select_tier_picks(
        features_df,
        bundle,
        TIER_100M,
        price_history=closed_history,
        decision_date=pd.Timestamp("2026-09-10"),
    )

    assert not picks.empty
    assert (picks["allocation"] == 0.0).all()
    assert (picks["regime_status"] == "CLOSED").all()


def test_persist_and_load_tier_decision_roundtrip(tmp_path, monkeypatch) -> None:
    import src.strategy.capital_tiers as mod

    monkeypatch.setattr(mod.settings, "PARQUET_DIR", tmp_path)
    day = pd.Timestamp("2026-09-10")

    assert load_tier_decision(day, "tier_100m").empty
    assert persist_tier_decision(day, "tier_100m", pd.DataFrame(), bundle_dir=str(tmp_path / "b")) == 0
    assert not tier_decision_path("tier_100m").exists()

    df1 = pd.DataFrame({"symbol": ["000004", "000005"], "pred": [0.01, 0.02], "allocation": [0.5, 0.5]})
    df2 = pd.DataFrame({"symbol": ["000004", "000006"], "pred": [0.09, 0.03], "allocation": [0.4, 0.6]})
    df_500 = pd.DataFrame({"symbol": ["000007"], "pred": [0.05], "allocation": [1.0]})

    assert persist_tier_decision(day, "tier_100m", df1, bundle_dir=str(tmp_path / "m2")) == 2
    assert persist_tier_decision(day, "tier_100m", df2, bundle_dir=str(tmp_path / "m2")) == 2
    assert persist_tier_decision(day, "tier_500m", df_500, bundle_dir=str(tmp_path / "m3")) == 1

    loaded_100 = load_tier_decision(day, "tier_100m")
    loaded_500 = load_tier_decision(day, "tier_500m")
    assert set(loaded_100["symbol"]) == {"000004", "000005", "000006"}
    updated_004 = loaded_100.loc[loaded_100["symbol"] == "000004", "pred"].iloc[0]
    assert updated_004 == pytest.approx(0.09)
    assert list(loaded_500["symbol"]) == ["000007"]
    assert (tmp_path / "tier_decisions" / "tier_100m.parquet").exists()
    assert (tmp_path / "tier_decisions" / "tier_500m.parquet").exists()

    # ExistingStoreUnreadableError fails closed
    corrupt = tier_decision_path("tier_corrupt")
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"not a parquet")
    with pytest.raises(ExistingStoreUnreadableError):
        persist_tier_decision(day, "tier_corrupt", df_500, bundle_dir=str(tmp_path / "m3"))


def test_run_tier_predictions_missing_bundle_fails_open_for_main(tmp_path, monkeypatch) -> None:
    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    def _missing_loader(import_dir=None):
        raise FileNotFoundError(import_dir)

    monkeypatch.setattr(predict_mod, "load_model_bundle", _missing_loader)
    wide = pd.DataFrame({"종목코드": ["000004"], "종목명": ["DDD"]})
    out = predict_mod._run_tier_predictions(
        pd.Timestamp("2026-09-10"),
        _synthetic_features_df(),
        wide=wide,
        price_history=None,
        inference_started_at=datetime.now(ZoneInfo("Asia/Seoul")),
        export_dir=tmp_path,
    )
    assert out == {}


def test_run_tier_predictions_scores_and_isolates_tier_errors(tmp_path, monkeypatch) -> None:
    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    m2_bundle = _tier_bundle(MID200_UNIVERSE)
    wrong_m3_bundle = _tier_bundle(PRODUCTION_STRATEGY.universe)

    def _loader(import_dir=None):
        path_str = str(import_dir)
        if path_str.endswith("m2_mid200"):
            return m2_bundle
        if path_str.endswith("m3_large300"):
            return wrong_m3_bundle
        raise RuntimeError("unexpected load failure")

    monkeypatch.setattr(predict_mod, "load_model_bundle", _loader)
    features_df = _synthetic_features_df()
    wide = pd.DataFrame(
        {
            "종목코드": features_df["symbol"],
            "종목명": [f"N{i}" for i in range(len(features_df))],
            "capture_run_id": ["run-1"] * len(features_df),
            "cohort_id": ["cohort-1"] * len(features_df),
            "feature_available_timestamp": [pd.Timestamp("2026-09-10 15:20:00+09:00")] * len(features_df),
        }
    )
    bad_tier = CapitalTierSpec(
        tier_id="tier_bad_load",
        bundle_id="bad_bundle",
        seed_capital_krw=10_000_000,
        max_notional_per_order_krw=50_000_000,
        execution_mode=TierExecutionMode.PURE_AUCTION,
        strategy=TIER_100M.strategy,
    )
    res = predict_mod._run_tier_predictions(
        pd.Timestamp("2026-09-10"),
        features_df,
        wide=wide,
        price_history=_overnight_history([0.003] * 15),
        inference_started_at=datetime.now(ZoneInfo("Asia/Seoul")),
        export_dir=tmp_path,
        tiers=(TIER_100M, TIER_500M, bad_tier),
    )

    assert res == {"tier_100m": 5}
    loaded = load_tier_decision(pd.Timestamp("2026-09-10"), "tier_100m")
    assert len(loaded) == 5
    assert (loaded["capture_run_id"] == "run-1").all()
    assert (loaded["cohort_id"] == "cohort-1").all()
    assert "input_available_at" in loaded.columns


def test_run_topk_ranker_sleeve_isolates_unexpected_tier_error(monkeypatch) -> None:
    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS

    wide = pd.DataFrame(
        {
            "종목코드": ["000001", "000002", "000003"],
            "종목명": ["AAA", "BBB", "CCC"],
            "종가": [18000.0, 18100.0, 17900.0],
            "전일종가": [17142.86, 17238.10, 17047.62],
            "고가": [18100.0, 18200.0, 18000.0],
            "저가": [17800.0, 17900.0, 17700.0],
            "시가": [17900.0, 18000.0, 17800.0],
            "거래량": [1_000_000, 900_000, 1_100_000],
            "거래대금": [500.0, 450.0, 550.0],
            "시가총액": [3000.0, 2800.0, 3200.0],
            "기관_순매수": [10.0, -5.0, 20.0],
            "외국인_순매수": [5.0, 12.0, -3.0],
            "시장구분": ["KOSPI", "KOSPI", "KOSPI"],
            "kospi": [0.52] * 3,
            "kosdaq": [-0.31] * 3,
            "v_kospi": [15.2] * 3,
            "지수_실패": [False] * 3,
            "is_screenable": True,
            "admitted": [True, True, True],
        }
    )
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)

    def _boom(*args, **kwargs):
        raise RuntimeError("tier predict exploded")

    monkeypatch.setattr(predict_mod, "_run_tier_predictions", _boom)
    picks = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"))
    assert len(picks) == 3
    assert sorted(picks["symbol"].tolist()) == ["000001", "000002", "000003"]


def test_retrain_arg_parser_accepts_train_tier_bundles() -> None:
    from src.ml.retrain import build_arg_parser

    args = build_arg_parser().parse_args(["--train-tier-bundles"])
    assert args.train_tier_bundles is True


def test_retrain_train_tier_bundles_branch_and_fail_open(tmp_path, monkeypatch) -> None:
    import src.ml.pit_core_train as core
    import src.ml.retrain as retrain_mod
    from src.ml.research import v3_engine

    ph_path = tmp_path / "price_history.parquet"
    dates = pd.bdate_range("2023-01-02", periods=10)
    pd.DataFrame({"date": dates}).to_parquet(ph_path)
    monkeypatch.setattr(retrain_mod.settings, "PRICE_HISTORY_PARQUET_PATH", ph_path)
    monkeypatch.setattr(retrain_mod, "require_production_store", lambda: None)
    monkeypatch.setattr(retrain_mod, "configure_cli_logging", lambda: None)
    monkeypatch.setattr(
        v3_engine,
        "load_and_prepare_price_history",
        lambda *args, **kwargs: (
            pd.DataFrame({"date": dates}),
            np.array(dates),
            {pd.Timestamp(d): i for i, d in enumerate(dates)},
        ),
    )
    monkeypatch.setattr(core, "extend_pit_store", lambda *args, **kwargs: [])
    store_df = pd.DataFrame(
        {
            "date": [dates[0], dates[1]],
            "symbol": ["000001", "000002"],
            "log_tv": [np.log1p(350.0), np.log1p(350.0)],
            "log_mc": [np.log1p(2500.0), np.log1p(2500.0)],
        }
    )
    monkeypatch.setattr(core, "read_pit_store", lambda *args, **kwargs: store_df)
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(core, "build_core_training_frame", lambda *args, **kwargs: pd.DataFrame({"x": [1]}))

    def _fake_train(frame, *, spec, **kwargs):
        return _tier_bundle(spec.universe)

    monkeypatch.setattr(core, "train_core_bundle", _fake_train)
    published_dirs: list[str] = []

    def _fake_publish(bundle, *, live_dir, verdict, attempted_at, override_reason=None):
        published_dirs.append(live_dir)

    monkeypatch.setattr(retrain_mod, "_publish_bundle", _fake_publish)
    monkeypatch.setattr(
        "src.strategy.store.strategy_values",
        lambda: SimpleNamespace(label_clip=0.2, ranker_model_params={}, ranker_seeds=(1,)),
    )

    retrain_mod.main(["--train-tier-bundles", "--export-dir", str(tmp_path)])
    assert published_dirs == [
        str(tmp_path / "tiers" / "m2_mid200"),
        str(tmp_path / "tiers" / "m3_large300"),
    ]

    # fail_open=True skips failing bundle; fail_open=False propagates
    def _boom(*args, **kwargs):
        raise RuntimeError("train boom")

    monkeypatch.setattr(core, "train_core_bundle", _boom)
    res = retrain_mod._train_and_publish_tier_bundles(
        pd.DataFrame({"date": dates}),
        np.array(dates),
        {pd.Timestamp(d): i for i, d in enumerate(dates)},
        store=store_df,
        raw_history=pd.DataFrame(),
        export_dir=str(tmp_path),
        attempted_at=pd.Timestamp.now(tz="Asia/Seoul"),
        fail_open=True,
    )
    assert res == []
    with pytest.raises(RuntimeError, match="train boom"):
        retrain_mod._train_and_publish_tier_bundles(
            pd.DataFrame({"date": dates}),
            np.array(dates),
            {pd.Timestamp(d): i for i, d in enumerate(dates)},
            store=store_df,
            raw_history=pd.DataFrame(),
            export_dir=str(tmp_path),
            attempted_at=pd.Timestamp.now(tz="Asia/Seoul"),
            fail_open=False,
        )
