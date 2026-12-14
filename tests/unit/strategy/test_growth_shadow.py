def _ph(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["date", "symbol", "open", "close"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def _decisions(date, preds, tick=5.0):
    import pandas as pd
    return pd.DataFrame(
        {"decision_date": date, "symbol": [s for s, _ in preds], "pred": [p for _, p in preds], "tick_cost_bp": tick}
    )


def _realized(n_days, nets_by_day):
    import pandas as pd
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    rows = []
    for i, d in enumerate(dates):
        for r, net in enumerate(nets_by_day(i), start=1):
            rows.append({"decision_date": d, "symbol": f"{r:06d}", "pred": 1.0 / r, "rank": r,
                         "gross_return": net, "net_return": net, "status": "REALIZED"})
    return pd.DataFrame(rows)


def test_realize_decision_returns_net_matches_cost_model():
    import numpy as np
    import pytest
    from src.execution.cost_model import BROKERAGE_FEE_BP, statutory_bp_asof
    from src.strategy.growth_shadow import STATUS_REALIZED, realize_decision_returns

    # Given: 3 picks decided 2026-09-01, next trading day 2026-09-02 opens known
    decisions = _decisions("2026-09-01", [("000002", 0.02), ("000001", 0.03), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 990, 1000), ("2026-09-01", "000002", 1990, 2000), ("2026-09-01", "000003", 3990, 4000),
        ("2026-09-02", "000001", 1010, 1020), ("2026-09-02", "000002", 1980, 1990), ("2026-09-02", "000003", 4000, 4010),
    ])
    # When
    out = realize_decision_returns(decisions, ph).set_index("symbol")
    # Then
    stat = float(statutory_bp_asof(np.array(["2026-09-01"], dtype="datetime64[ns]"))[0])
    assert out.loc["000001", "rank"] == 1
    assert out.loc["000003", "rank"] == 3
    assert (out["status"] == STATUS_REALIZED).all()
    assert out.loc["000001", "gross_return"] == pytest.approx(0.01)
    assert out.loc["000001", "net_return"] == pytest.approx(0.01 - (stat + 2.0 * 5.0 + BROKERAGE_FEE_BP) / 1e4)
    assert out.loc["000002", "net_return"] == pytest.approx(-0.01 - (stat + 10.0 + BROKERAGE_FEE_BP) / 1e4)


def test_realize_decision_returns_marks_pending_when_next_day_not_ingested():
    import numpy as np
    from src.strategy.growth_shadow import STATUS_PENDING, realize_decision_returns

    # Given: price_history ends on the decision date
    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([("2026-09-01", s, 1000, 1000) for s in ("000001", "000002", "000003")])
    # When
    out = realize_decision_returns(decisions, ph)
    # Then
    assert (out["status"] == STATUS_PENDING).all()
    assert np.isnan(out["net_return"]).all()


def test_realize_decision_returns_marks_exit_unavailable_when_no_next_open():
    import numpy as np
    from src.strategy.growth_shadow import STATUS_EXIT_UNAVAILABLE, STATUS_REALIZED, realize_decision_returns

    # Given: 000002 halted (no row) and 000003 open=0 on D+1
    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 1000, 1000), ("2026-09-01", "000002", 1000, 1000), ("2026-09-01", "000003", 1000, 1000),
        ("2026-09-02", "000001", 1010, 1010), ("2026-09-02", "000003", 0, 1000),
    ])
    # When
    out = realize_decision_returns(decisions, ph).set_index("symbol")
    # Then
    assert out.loc["000001", "status"] == STATUS_REALIZED
    assert out.loc["000002", "status"] == STATUS_EXIT_UNAVAILABLE
    assert out.loc["000003", "status"] == STATUS_EXIT_UNAVAILABLE
    assert np.isnan(out.loc[["000002", "000003"], "net_return"]).all()


def test_realize_decision_returns_normalizes_symbol_and_categorical_dtypes():
    import pytest
    from src.strategy.growth_shadow import STATUS_REALIZED, realize_decision_returns

    # Given: production-like dtypes
    decisions = _decisions("2026-09-01", [("1", 0.03), ("2", 0.02), ("3", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 1000, 1000), ("2026-09-01", "000002", 1000, 1000), ("2026-09-01", "000003", 1000, 1000),
        ("2026-09-02", "000001", 1100, 1000), ("2026-09-02", "000002", 1000, 1000), ("2026-09-02", "000003", 1000, 1000),
    ])
    ph["symbol"] = ph["symbol"].astype("category")
    ph["open"] = ph["open"].astype("Int32")
    ph["close"] = ph["close"].astype("Int32")
    # When
    out = realize_decision_returns(decisions, ph).set_index("symbol")
    # Then
    assert (out["status"] == STATUS_REALIZED).all()
    assert out.loc["000001", "gross_return"] == pytest.approx(0.10)


def test_realize_decision_returns_rejects_missing_columns():
    import pytest
    from src.strategy.growth_shadow import realize_decision_returns

    decisions = _decisions("2026-09-01", [("000001", 0.03)]).drop(columns=["tick_cost_bp"])
    ph = _ph([("2026-09-01", "000001", 1000, 1000)])
    with pytest.raises(ValueError, match="missing columns"):
        realize_decision_returns(decisions, ph)
    with pytest.raises(ValueError, match="missing columns"):
        realize_decision_returns(_decisions("2026-09-01", [("000001", 0.03)]), ph.drop(columns=["open"]))


def test_realize_decision_returns_keeps_legal_limit_moves_realized():
    import numpy as np
    import pytest
    from src.strategy.growth_shadow import STATUS_REALIZED, realize_decision_returns

    # Given: 결정일 종가 10,000, 익일 시가 상한 13,000 / 하한 7,000
    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 10000, 10000), ("2026-09-01", "000002", 10000, 10000),
        ("2026-09-01", "000003", 10000, 10000),
        ("2026-09-02", "000001", 13000, 13000), ("2026-09-02", "000002", 7000, 7000),
        ("2026-09-02", "000003", 10100, 10100),
    ])
    # When
    out = realize_decision_returns(decisions, ph).set_index("symbol")
    # Then: 법정 상·하한 이동은 실현 (부동소수점 0.30000000000000004 포함)
    assert out.loc["000001", "status"] == STATUS_REALIZED
    assert out.loc["000002", "status"] == STATUS_REALIZED
    assert out.loc["000001", "gross_return"] == pytest.approx(0.30)
    assert out.loc["000002", "gross_return"] == pytest.approx(-0.30)
    assert np.isfinite(out.loc["000001", "net_return"])


def test_realize_decision_returns_flags_unadjusted_split_day():
    import numpy as np
    from src.strategy.growth_shadow import STATUS_PRICE_DISCONTINUITY, STATUS_REALIZED, realize_decision_returns

    # Given: 종가 10,000 → 익일 시가 5,000 (-50%, 미수정 가격의 액면분할 인공물)
    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 10000, 10000), ("2026-09-01", "000002", 10000, 10000),
        ("2026-09-01", "000003", 10000, 10000),
        ("2026-09-02", "000001", 5000, 5000), ("2026-09-02", "000002", 10100, 10100),
        ("2026-09-02", "000003", 9900, 9900),
    ])
    # When
    out = realize_decision_returns(decisions, ph).set_index("symbol")
    # Then: 불연속 행은 gross/net 모두 NaN, 나머지는 실현
    assert out.loc["000001", "status"] == STATUS_PRICE_DISCONTINUITY
    assert np.isnan(out.loc["000001", "gross_return"])
    assert np.isnan(out.loc["000001", "net_return"])
    assert out.loc["000002", "status"] == STATUS_REALIZED


def test_build_shadow_ledger_discontinuity_voids_the_days_arms():
    import numpy as np
    import pandas as pd
    from src.strategy.growth_shadow import build_shadow_ledger, realize_decision_returns

    # Given: 2일치 3픽, 둘째 날 1픽이 불연속
    decisions = pd.concat(
        [
            _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)]),
            _decisions("2026-09-02", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)]),
        ],
        ignore_index=True,
    )
    ph = _ph([
        ("2026-09-01", "000001", 10000, 10000), ("2026-09-01", "000002", 10000, 10000),
        ("2026-09-01", "000003", 10000, 10000),
        ("2026-09-02", "000001", 10100, 10100), ("2026-09-02", "000002", 10100, 10100),
        ("2026-09-02", "000003", 10100, 10100),
        ("2026-09-03", "000001", 5000, 5000), ("2026-09-03", "000002", 10200, 10200),
        ("2026-09-03", "000003", 10200, 10200),
    ])
    # When
    ledger = build_shadow_ledger(realize_decision_returns(decisions, ph))
    # Then: 불연속일(09-02 결정분)의 세 암은 NaN, 전일(09-01)은 그대로
    row = ledger.set_index("decision_date")
    assert np.isnan(row.loc["2026-09-02", "arm_k3_net"])
    assert np.isnan(row.loc["2026-09-02", "arm_k2_net"])
    assert np.isnan(row.loc["2026-09-02", "arm_k3_scoreprop_net"])
    assert np.isfinite(row.loc["2026-09-01", "arm_k3_net"])


def test_realize_decision_returns_pending_and_exit_unavailable_take_precedence():
    from src.strategy.growth_shadow import (
        STATUS_EXIT_UNAVAILABLE,
        STATUS_PENDING,
        realize_decision_returns,
    )

    # Given: 익일 자체가 없는 픽과 시가 0인 픽
    decisions = _decisions("2026-09-02", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-02", "000001", 10000, 10000), ("2026-09-02", "000002", 10000, 10000),
        ("2026-09-02", "000003", 10000, 10000),
    ])
    out = realize_decision_returns(decisions, ph)
    assert (out["status"] == STATUS_PENDING).all()

    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    ph = _ph([
        ("2026-09-01", "000001", 10000, 10000), ("2026-09-01", "000002", 10000, 10000),
        ("2026-09-01", "000003", 10000, 10000),
        ("2026-09-02", "000001", 0, 10000), ("2026-09-02", "000002", 0, 10000),
        ("2026-09-02", "000003", 0, 10000),
    ])
    out = realize_decision_returns(decisions, ph)
    assert (out["status"] == STATUS_EXIT_UNAVAILABLE).all()


def test_build_shadow_ledger_k2_is_mean_of_top2_by_rank():
    import pytest
    from src.strategy.growth_shadow import build_shadow_ledger

    # Given: one realized day with rank nets 0.03, 0.01, -0.04
    realized = _realized(1, lambda i: [0.03, 0.01, -0.04])
    # When
    ledger = build_shadow_ledger(realized)
    # Then
    row = ledger.iloc[0]
    assert row["n_picks"] == 3
    assert row["arm_k3_net"] == pytest.approx(0.0)
    assert row["arm_k2_net"] == pytest.approx(0.02)
    assert bool(row["trail_gate_open"]) is True
    assert row["arm_k3_trail_net"] == pytest.approx(0.0)


def test_build_shadow_ledger_trail_gate_is_causal_and_closes_on_negative_trailing_mean():
    import numpy as np
    import pytest
    from src.strategy.growth_shadow import TRAIL_GATE_WINDOW_DAYS, build_shadow_ledger

    n = TRAIL_GATE_WINDOW_DAYS + 1
    # Given: first 120 days lose 1%, last day earns 5%
    realized = _realized(n, lambda i: [0.05] * 3 if i == n - 1 else [-0.01] * 3)
    # When
    ledger = build_shadow_ledger(realized).reset_index(drop=True)
    # Then: warm-up rows are open and book the K3 arm
    assert np.isnan(ledger.loc[n - 2, "trail_mean_k3"])
    assert bool(ledger.loc[n - 2, "trail_gate_open"]) is True
    assert ledger.loc[n - 2, "arm_k3_trail_net"] == pytest.approx(-0.01)
    # Then: the last day sees a negative trailing mean -> gate closed -> cash
    assert ledger.loc[n - 1, "trail_mean_k3"] == pytest.approx(-0.01)
    assert bool(ledger.loc[n - 1, "trail_gate_open"]) is False
    assert ledger.loc[n - 1, "arm_k3_trail_net"] == 0.0
    # Then: causality - changing the last day's own outcome leaves its gate input unchanged
    realized2 = _realized(n, lambda i: [-0.5] * 3 if i == n - 1 else [-0.01] * 3)
    ledger2 = build_shadow_ledger(realized2).reset_index(drop=True)
    assert ledger2.loc[n - 1, "trail_mean_k3"] == pytest.approx(ledger.loc[n - 1, "trail_mean_k3"])


def test_build_shadow_ledger_exit_unavailable_yields_nan_arms():
    import numpy as np
    from src.strategy.growth_shadow import STATUS_EXIT_UNAVAILABLE, build_shadow_ledger

    realized = _realized(1, lambda i: [0.03, 0.01, -0.04])
    realized.loc[realized["rank"] == 3, ["net_return", "gross_return"]] = np.nan
    realized.loc[realized["rank"] == 3, "status"] = STATUS_EXIT_UNAVAILABLE
    row = build_shadow_ledger(realized).iloc[0]
    assert np.isnan(row["arm_k3_net"])
    assert np.isnan(row["arm_k2_net"])
    assert np.isnan(row["arm_k3_trail_net"])
    assert np.isnan(row["arm_k3_scoreprop_net"])


def test_build_shadow_ledger_excludes_pending_dates():
    import numpy as np
    from src.strategy.growth_shadow import STATUS_PENDING, build_shadow_ledger

    realized = _realized(2, lambda i: [0.01, 0.01, 0.01])
    last = realized["decision_date"] == realized["decision_date"].max()
    realized.loc[last, "status"] = STATUS_PENDING
    realized.loc[last, ["net_return", "gross_return"]] = np.nan
    ledger = build_shadow_ledger(realized)
    assert len(ledger) == 1
    assert ledger["decision_date"].iloc[0] == realized["decision_date"].min()


def test_build_shadow_ledger_rejects_wrong_pick_count():
    import pytest
    from src.strategy.growth_shadow import build_shadow_ledger

    realized = _realized(1, lambda i: [0.01, 0.02])
    with pytest.raises(ValueError, match="MIN_TOP_K"):
        build_shadow_ledger(realized)


def test_run_growth_shadow_writes_ledger(tmp_path):
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights, run_growth_shadow

    # Given
    dec_path = tmp_path / "topk_decisions.parquet"
    ph_path = tmp_path / "price_history.parquet"
    out_path = tmp_path / "growth_shadow.parquet"
    decisions = _decisions("2026-09-01", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    decisions.to_parquet(dec_path)
    _ph([
        ("2026-09-01", "000001", 1000, 1000), ("2026-09-01", "000002", 1000, 1000), ("2026-09-01", "000003", 1000, 1000),
        ("2026-09-02", "000001", 1030, 1000), ("2026-09-02", "000002", 1010, 1000), ("2026-09-02", "000003", 960, 1000),
    ]).to_parquet(ph_path)
    # When
    n = run_growth_shadow(decisions_path=dec_path, price_history_path=ph_path, out_path=out_path)
    # Then
    assert n == 1
    ledger = pd.read_parquet(out_path)
    assert list(ledger.columns) == [
        "decision_date", "n_picks", "arm_k3_net", "arm_k2_net", "arm_k3_scoreprop_net",
        "trail_mean_k3", "trail_gate_open", "arm_k3_trail_net",
    ]
    assert ledger["arm_k2_net"].iloc[0] - ledger["arm_k3_net"].iloc[0] == pytest.approx((0.03 + 0.01) / 2 - 0.0)
    # All 3 picks share one decision_date and tick_cost_bp, so the per-pick
    # statutory+tick cost is a constant that cancels in any
    # weighted-vs-equal-weighted GROSS difference (weights each sum to 1) --
    # this avoids re-deriving the exact statutory tax rate in the test.
    gross = pd.Series([0.03, 0.01, -0.04])
    w = compute_score_proportional_weights(decisions["pred"], decisions["decision_date"])
    expected_delta = float((w * gross).sum() - gross.mean())
    assert ledger["arm_k3_scoreprop_net"].iloc[0] - ledger["arm_k3_net"].iloc[0] == pytest.approx(expected_delta)


def test_run_growth_shadow_missing_decisions_returns_zero(tmp_path):
    from src.strategy.growth_shadow import run_growth_shadow

    out_path = tmp_path / "growth_shadow.parquet"
    n = run_growth_shadow(
        decisions_path=tmp_path / "absent.parquet", price_history_path=tmp_path / "ph.parquet", out_path=out_path
    )
    assert n == 0
    assert not out_path.exists()


def test_compute_score_proportional_weights_matches_manual_formula_and_sums_to_one():
    import numpy as np
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    # Given: one decision day, 3 picks with distinct pred scores
    pred = pd.Series([0.01, 0.03, 0.02])
    decision_date = pd.Series(["2026-09-01"] * 3)
    # When
    w = compute_score_proportional_weights(pred, decision_date, gamma=1.0, epsilon=1e-3)
    # Then: manual gamma=1 formula, range-normalized then epsilon-floored, renormalized to sum 1
    lo, hi = 0.01, 0.03
    raw = np.array([(v - lo) / (hi - lo) + 1e-3 for v in pred])
    expected = raw / raw.sum()
    assert w == pytest.approx(expected)
    assert float(np.sum(w)) == pytest.approx(1.0)
    assert w[1] > w[2] > w[0]


def test_compute_score_proportional_weights_uniform_fallback_on_tied_pred():
    import numpy as np
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    # Given: one decision day, 3 picks with an identical pred score (day_range == 0)
    pred = pd.Series([0.02, 0.02, 0.02])
    decision_date = pd.Series(["2026-09-01"] * 3)
    # When
    w = compute_score_proportional_weights(pred, decision_date)
    # Then
    assert np.all(np.isfinite(w))
    assert w == pytest.approx(np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]))


def test_compute_score_proportional_weights_rejects_length_mismatch():
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    pred = pd.Series([0.01, 0.02, 0.03])
    decision_date = pd.Series(["2026-09-01", "2026-09-01"])
    with pytest.raises(ValueError, match="length"):
        compute_score_proportional_weights(pred, decision_date)


def test_compute_score_proportional_weights_rejects_non_finite_pred():
    import numpy as np
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    pred = pd.Series([0.01, np.nan, 0.03])
    decision_date = pd.Series(["2026-09-01"] * 3)
    with pytest.raises(ValueError, match="finite"):
        compute_score_proportional_weights(pred, decision_date)

    pred_inf = pd.Series([0.01, np.inf, 0.03])
    with pytest.raises(ValueError, match="finite"):
        compute_score_proportional_weights(pred_inf, decision_date)


def test_compute_score_proportional_weights_rejects_nonpositive_epsilon():
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    pred = pd.Series([0.01, 0.02, 0.03])
    decision_date = pd.Series(["2026-09-01"] * 3)
    with pytest.raises(ValueError, match="epsilon"):
        compute_score_proportional_weights(pred, decision_date, epsilon=0.0)


def test_compute_score_proportional_weights_groups_independently_across_dates():
    import numpy as np
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import compute_score_proportional_weights

    # Given: day1 has a wide pred spread, day2 is tied
    pred = pd.Series([0.01, 0.05, 0.03, 0.02, 0.02])
    decision_date = pd.Series(["2026-09-01"] * 3 + ["2026-09-02"] * 2)
    # When
    w = compute_score_proportional_weights(pred, decision_date)
    # Then: each date's weights independently sum to 1
    day1 = w[:3].sum()
    day2 = w[3:].sum()
    assert day1 == pytest.approx(1.0)
    assert day2 == pytest.approx(1.0)
    assert w[3] == pytest.approx(w[4])


def test_build_shadow_ledger_scoreprop_concentrates_toward_higher_pred_rank():
    import pandas as pd
    import pytest
    from src.strategy.growth_shadow import build_shadow_ledger, compute_score_proportional_weights

    # Given: rank1 (pred=0.03) earns the best return, rank3 (pred=0.01) the worst
    realized = pd.DataFrame({
        "decision_date": pd.to_datetime(["2026-09-01"] * 3),
        "symbol": ["000001", "000002", "000003"],
        "pred": [0.03, 0.02, 0.01],
        "rank": [1, 2, 3],
        "gross_return": [0.05, 0.01, -0.03],
        "net_return": [0.05, 0.01, -0.03],
        "status": ["REALIZED"] * 3,
    })
    # When
    ledger = build_shadow_ledger(realized)
    row = ledger.iloc[0]
    # Then: manual expected value from the same weight formula
    w = compute_score_proportional_weights(realized["pred"], realized["decision_date"])
    expected = float((w * realized["net_return"].to_numpy()).sum())
    assert row["arm_k3_scoreprop_net"] == pytest.approx(expected)
    assert row["arm_k3_scoreprop_net"] > row["arm_k3_net"]


def test_build_shadow_ledger_unrealized_day_does_not_reopen_closed_gate():
    import numpy as np
    import pandas as pd

    from src.strategy.growth_shadow import STATUS_PRICE_DISCONTINUITY, STATUS_REALIZED, build_shadow_ledger

    days = pd.bdate_range("2025-01-01", periods=300)
    rows = []
    for i, day in enumerate(days):
        for rank in (1, 2, 3):
            unrealized = i == 150 and rank == 1
            rows.append({
                "decision_date": day, "symbol": f"{rank:06d}", "pred": 1.0 / rank, "rank": rank,
                "gross_return": np.nan if unrealized else -0.01,
                "net_return": np.nan if unrealized else -0.012,
                "status": STATUS_PRICE_DISCONTINUITY if unrealized else STATUS_REALIZED,
            })

    ledger = build_shadow_ledger(pd.DataFrame(rows))

    after_warmup = ledger.iloc[121:]
    assert not bool(after_warmup["trail_gate_open"].any())
    assert bool((after_warmup["arm_k3_trail_net"] == 0.0).all())
    assert bool(ledger.iloc[:120]["trail_gate_open"].all())


def test_run_growth_shadow_ignores_history_before_first_decision(tmp_path):
    import pandas as pd
    import pandas.testing as pdt
    from src.strategy.growth_shadow import build_shadow_ledger, realize_decision_returns, run_growth_shadow

    dec_path = tmp_path / "topk_decisions.parquet"
    ph_path = tmp_path / "price_history.parquet"
    out_path = tmp_path / "growth_shadow.parquet"
    picks = [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)]
    # Two decision dates: the lower bound must be the earliest one, not the latest.
    decisions = pd.concat([_decisions("2026-09-01", picks), _decisions("2026-09-02", picks)], ignore_index=True)
    decisions.to_parquet(dec_path)
    history = _ph([
        ("2026-09-03", "000001", 1050, 1000), ("2026-09-03", "000002", 990, 1000), ("2026-09-03", "000003", 1010, 1000),
        ("2026-08-28", "000001", 900, 900), ("2026-08-31", "000002", 900, 900),
        ("2026-09-01", "000001", 1000, 1000), ("2026-09-01", "000002", 1000, 1000), ("2026-09-01", "000003", 1000, 1000),
        ("2026-09-02", "000001", 1030, 1000), ("2026-09-02", "000002", 1010, 1000), ("2026-09-02", "000003", 960, 1000),
    ])
    # A duplicate key before the first decision would make an unrestricted read fail, so success proves the restriction.
    pd.concat([history[history["date"] == "2026-08-28"], history], ignore_index=True).to_parquet(ph_path)

    assert run_growth_shadow(decisions_path=dec_path, price_history_path=ph_path, out_path=out_path) == 2

    expected = build_shadow_ledger(realize_decision_returns(decisions, history))
    pdt.assert_frame_equal(pd.read_parquet(out_path), expected)


def test_run_growth_shadow_pending_when_all_decisions_are_after_history(tmp_path):
    import pandas as pd
    import pandas.testing as pdt
    from src.strategy.growth_shadow import build_shadow_ledger, realize_decision_returns, run_growth_shadow

    dec_path = tmp_path / "topk_decisions.parquet"
    ph_path = tmp_path / "price_history.parquet"
    out_path = tmp_path / "growth_shadow.parquet"
    decisions = _decisions("2026-09-10", [("000001", 0.03), ("000002", 0.02), ("000003", 0.01)])
    decisions.to_parquet(dec_path)
    history = _ph([
        ("2026-09-01", "000001", 1000, 1000), ("2026-09-02", "000002", 1010, 1000),
    ])
    history.to_parquet(ph_path)

    expected = build_shadow_ledger(realize_decision_returns(decisions, history))
    assert run_growth_shadow(decisions_path=dec_path, price_history_path=ph_path, out_path=out_path) == len(expected)
    pdt.assert_frame_equal(pd.read_parquet(out_path), expected)


def test_run_growth_shadow_empty_decisions(tmp_path):
    import pandas as pd
    from src.strategy.growth_shadow import run_growth_shadow

    dec_path = tmp_path / "topk_decisions.parquet"
    ph_path = tmp_path / "price_history.parquet"
    out_path = tmp_path / "growth_shadow.parquet"
    _decisions("2026-09-01", []).iloc[0:0].to_parquet(dec_path)
    _ph([("2026-09-01", "000001", 1000, 1000)]).to_parquet(ph_path)

    assert run_growth_shadow(decisions_path=dec_path, price_history_path=ph_path, out_path=out_path) == 0
    assert out_path.exists()
    assert len(pd.read_parquet(out_path)) == 0
