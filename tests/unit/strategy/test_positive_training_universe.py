"""Invariant tests for positive_training_universe and its PIT-CORE training frame wiring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.panel_integrity import prepare_price_panel
from src.ml import pit_core_train as core
from src.ml.topk_contract import RANKER_FEATURE_COLS
from src.strategy.contract import (
    CEILING_CHG_THRESHOLD,
    COST_AWARE_SCREENABLE_UNIVERSE,
    COST_AWARE_UNIVERSE,
    DEFAULT_UNIVERSE,
    POS_TRAINING_CHG_MIN,
    PRODUCTION_STRATEGY,
    SCREENABLE_CLASS_COL,
    positive_training_universe,
    select_universe,
    training_universe,
)


def test_positive_training_universe_expands_chg_band_and_preserves_class_filter() -> None:
    pos = positive_training_universe(COST_AWARE_SCREENABLE_UNIVERSE)

    assert POS_TRAINING_CHG_MIN == 0.0
    assert pos.chg_min == 0.0
    assert pos.chg_max == CEILING_CHG_THRESHOLD
    assert pos.max_tick_cost_bp is None
    assert pos.min_trade_value_100m == COST_AWARE_SCREENABLE_UNIVERSE.min_trade_value_100m
    assert pos.min_market_cap_100m == COST_AWARE_SCREENABLE_UNIVERSE.min_market_cap_100m
    assert pos.exclude_ceiling is COST_AWARE_SCREENABLE_UNIVERSE.exclude_ceiling
    assert pos.exclude_non_screenable_class is True

    # training_universe must remain completely unchanged for certified legacy contracts.
    assert training_universe(COST_AWARE_UNIVERSE) == DEFAULT_UNIVERSE
    assert training_universe(COST_AWARE_SCREENABLE_UNIVERSE).chg_min == COST_AWARE_SCREENABLE_UNIVERSE.chg_min
    assert training_universe(COST_AWARE_SCREENABLE_UNIVERSE).chg_max == COST_AWARE_SCREENABLE_UNIVERSE.chg_max


def test_positive_training_universe_strictly_nests_production_select() -> None:
    chgs = np.array([-0.10, -0.01, 0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.289, 0.29, 0.30], dtype=np.float64)
    n = len(chgs)
    panel = pd.DataFrame(
        {
            "chg_ratio": chgs,
            "tv_clean": np.full(n, 500.0),
            "mc_clean": np.full(n, 3000.0),
            "close": np.full(n, 20000.0),
            "volume": np.full(n, 1_000_000.0),
            "is_ceiling": chgs >= CEILING_CHG_THRESHOLD,
            "tick_cost_bp": np.full(n, 5.0),
            SCREENABLE_CLASS_COL: np.ones(n, dtype=bool),
        }
    )

    sel_mask = select_universe(panel, PRODUCTION_STRATEGY.universe)
    pos_mask = select_universe(panel, positive_training_universe(PRODUCTION_STRATEGY.universe))

    assert sel_mask.any()
    assert (pos_mask[sel_mask]).all()
    assert not pos_mask[chgs < 0.0].any()
    assert not pos_mask[chgs >= CEILING_CHG_THRESHOLD].any()
    assert pos_mask[(chgs >= 0.0) & (chgs < CEILING_CHG_THRESHOLD)].all()


def test_build_core_training_frame_uses_positive_pool_by_default() -> None:
    dates = pd.bdate_range("2023-02-01", periods=45)
    targets = {
        "000001": 0.01,
        "000002": 0.05,
        "000003": 0.15,
        "000004": -0.03,
    }
    rows: list[dict] = []
    for symbol, chg in targets.items():
        prev = 20000.0
        for k, day in enumerate(dates):
            close = prev * (1.0 + chg)
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "open": prev,
                    "high": max(prev, close) * 1.01,
                    "low": min(prev, close) * 0.99,
                    "close": close,
                    "close_raw": close,
                    "prev_close": prev,
                    "volume": 1_000_000.0,
                    "market_cap_100m": 3000.0,
                    "trade_value_100m": 500.0,
                    "market": "KOSPI",
                    "daily_change_pct": chg * 100.0,
                    "inst_netbuy": 10.0,
                    "foreign_netbuy": 5.0,
                    "program_netbuy": 2.0,
                    "kospi_pct": 0.001 * (k + 1),
                    "kosdaq_pct": 0.002,
                    "v_kospi": 18.0,
                    "v_kosdaq": 22.0,
                }
            )
    ph, _ = prepare_price_panel(pd.DataFrame(rows))
    ph[SCREENABLE_CLASS_COL] = True
    ph["screenable_source"] = "real"
    market_dates = np.array(sorted(ph["date"].unique()))
    d_to_idx = {d: i for i, d in enumerate(market_dates)}

    store_days = pd.DatetimeIndex(market_dates[-10:])
    rng = np.random.default_rng(11)
    store = ph.loc[ph["date"].isin(store_days), ["date", "symbol"]].copy()
    store["date"] = pd.to_datetime(store["date"]).dt.normalize()
    store["symbol"] = store["symbol"].astype(str)
    store["tier"] = "exact"
    for col in (*RANKER_FEATURE_COLS, *core.INTRADAY_FEATURES):
        store[col] = rng.normal(size=len(store))
    store = store[list(core.PIT_STORE_COLUMNS)].reset_index(drop=True)

    raw_history = ph[
        ["date", "symbol", "close", "prev_close", "trade_value_100m", "market_cap_100m", "kospi_pct", "kosdaq_pct", "v_kospi"]
    ].copy()

    frame = core.build_core_training_frame(
        ph, market_dates, d_to_idx, store=store, raw_history=raw_history, label_clip=0.2
    )
    eod_symbols = set(frame.loc[frame["tier"] == "eod", "symbol"])
    assert eod_symbols == {"000001", "000002", "000003"}

    legacy_frame = core.build_core_training_frame(
        ph,
        market_dates,
        d_to_idx,
        store=store,
        raw_history=raw_history,
        train_spec=training_universe(PRODUCTION_STRATEGY.universe),
        label_clip=0.2,
    )
    legacy_eod_symbols = set(legacy_frame.loc[legacy_frame["tier"] == "eod", "symbol"])
    assert legacy_eod_symbols == {"000002"}
