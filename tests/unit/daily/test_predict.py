"""일일 예측 진입점 wiring 및 Fast Inference 단위 테스트 (live serving 경로).

SCENARIO_MODEL_PIPELINE_TRAIN_EVAL 의 wiring 단계가 일일 예측 진입점에
연결되었는지 확인하고, 저장된 모델 아티팩트 기반 Fast Inference 동작과
단일 BUY/ABSTAIN 결정을 검증합니다. 학습/재학습 관련 케이스는
``legacy/tests/unit/daily/test_predict.py`` 로 이동되었습니다.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

import src.daily.predict as predict

from tests.unit.serving.realtime.fixtures import (
    build_fixed_serving_bundle,
    daily_snapshot_df,
    snapshot_feature_cols,
)

FEATURE_COLS = snapshot_feature_cols()


@pytest.fixture(autouse=True)
def _standard_session(monkeypatch) -> None:
    """Pre-gate scenarios run under a STANDARD session; gate scenarios inject their own resolver."""
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind

    def _resolve(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    monkeypatch.setattr(predict, "resolve_session_day", _resolve)


def test_legacy_gmm_logic_removed() -> None:
    """레거시 GMM/Static 의사결정 및 하드코딩 Safety Floor 가 제거되었는지 확인한다."""
    assert not hasattr(predict, "get_decision_batch")
    assert not hasattr(predict, "GaussianMixture")
    assert not hasattr(predict, "HAS_SKLEARN")
    assert not hasattr(predict, "SAFETY_MAX_FLOOR")
    assert not hasattr(predict, "SAFETY_EXPAND_FLOOR")
    assert not hasattr(predict, "ABSOLUTE_MIN_SCORE")
    assert not hasattr(predict, "MIN_SAMPLES_FOR_GMM")


def test_predict_exposes_only_live_control_apis() -> None:
    """예측 진입점은 학습/재학습 진입점을 노출하지 않습니다."""
    assert callable(predict.load_model_bundle)
    assert not hasattr(predict, "run_model_pipeline")
    assert not hasattr(predict, "train_and_save_real_model_bundle")
    assert not hasattr(predict, "ensure_valid_model_bundle")


def test_main_automated_mode_prints_only_topk_decision_table(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    # Given: a populated top-3 sleeve
    sleeve_df = pd.DataFrame({
        "symbol": ["000001", "000002", "000003"],
        "name": ["AAA", "BBB", "CCC"],
        "pred": [0.021, 0.017, 0.011],
        "allocation": [1.0 / 3.0] * 3,
    })
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", Mock(return_value=sleeve_df))
    persist_mock = Mock(return_value=3)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    print_table_mock = Mock()
    monkeypatch.setattr(predict_mod, "print_table", print_table_mock)
    monkeypatch.setattr(predict_mod, "record_run_outcome", Mock())

    # When
    predict_mod.main()

    # Then: the reranker table is the single decision surface, and the decision was persisted once
    assert print_table_mock.call_count == 1
    rows = print_table_mock.call_args_list[0].args[0]
    assert [r["Code"] for r in rows] == ["000001", "000002", "000003"]
    assert rows[0]["Alloc%"] == pytest.approx(33.3, abs=0.1)
    persist_mock.assert_called_once()


def test_main_automated_mode_warns_and_prints_nothing_when_no_decision(monkeypatch, caplog) -> None:
    import logging
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    # Given: the sleeve yields no actionable decision
    monkeypatch.setattr(
        predict_mod, "run_topk_ranker_sleeve", Mock(return_value=pd.DataFrame())
    )
    persist_mock = Mock()
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    print_table_mock = Mock()
    monkeypatch.setattr(predict_mod, "print_table", print_table_mock)
    monkeypatch.setattr(predict_mod, "record_run_outcome", Mock())

    # When
    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        predict_mod.main()

    # Then: silence is made explicit as a no-participation banner, and nothing is persisted
    print_table_mock.assert_not_called()
    persist_mock.assert_not_called()
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)


def test_run_topk_ranker_sleeve_uses_stored_admitted_without_recompute(monkeypatch) -> None:
    import numpy as np
    import pandas as pd

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    # Given: a 4-name wide snapshot where the store already marked one rejected
    wide = pd.DataFrame({
        "종목코드": ["000001", "000002", "000003", "000004"],
        "종목명": ["AAA", "BBB", "CCC", "DDD"],
        "종가": [18000.0, 18100.0, 17900.0, 30000.0],
        "전일종가": [17142.86, 17238.10, 17047.62, 28571.43],
        "고가": [18100.0, 18200.0, 18000.0, 30100.0],
        "저가": [17800.0, 17900.0, 17700.0, 29800.0],
        "시가": [17900.0, 18000.0, 17800.0, 29900.0],
        "거래량": [1_000_000, 900_000, 1_100_000, 800_000],
        "거래대금": [500.0, 450.0, 550.0, 400.0],
        "시가총액": [3000.0, 2800.0, 3200.0, 5000.0],
        "기관_순매수": [10.0, -5.0, 20.0, 8.0],
        "외국인_순매수": [5.0, 12.0, -3.0, 6.0],
        "시장구분": ["KOSPI", "KOSPI", "KOSPI", "KOSPI"],
        "kospi": [0.52] * 4,
        "kosdaq": [-0.31] * 4,
        "v_kospi": [15.2] * 4,
        "지수_실패": [False] * 4,
        "is_screenable": True,
        "admitted": [True, True, True, False],
    })
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)

    # When
    out = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"))

    # Then: the stored verdict alone decides eligibility
    assert len(out) == 3
    assert sorted(out["symbol"].tolist()) == ["000001", "000002", "000003"]
    assert np.allclose(out["allocation"].to_numpy(dtype=np.float64), 1.0 / 3.0)
    assert sorted(out["name"].tolist()) == ["AAA", "BBB", "CCC"]


def test_run_topk_ranker_sleeve_warns_when_bundle_missing(monkeypatch, caplog) -> None:
    import logging

    import pandas as pd

    import src.daily.predict as predict_mod

    wide = pd.DataFrame({
        "종목코드": ["000001"], "종목명": ["AAA"], "종가": [18000.0], "전일종가": [17142.86],
        "고가": [18100.0], "저가": [17800.0], "시가": [17900.0], "거래량": [1_000_000],
        "거래대금": [500.0], "시가총액": [3000.0], "기관_순매수": [10.0], "외국인_순매수": [5.0],
        "시장구분": ["KOSPI"], "kospi": [0.52], "kosdaq": [-0.31], "v_kospi": [15.2],
        "is_screenable": True,
        "admitted": [True],
    })
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)

    def _missing(import_dir=None):
        raise FileNotFoundError("model artifact bundle not found")

    monkeypatch.setattr(predict_mod, "load_model_bundle", _missing)

    # When
    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"))

    # Then: fails soft, never silently
    assert out.empty
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)


def test_predict_module_drops_champion_surface() -> None:
    import src.daily.predict as predict_mod

    # Then: no champion grading/display helpers and no CSV loader remain
    for gone in (
        "load_condition_snapshot",
        "convert_amount_units_to_krw",
        "load_and_preprocess_data",
        "build_result_rows",
        "select_top_actionable",
        "explain_predictions_with_shap",
        "load_label_encoder_map",
        "LABEL_ENCODER_MAP",
        "predict_daily_sizing",
    ):
        assert not hasattr(predict_mod, gone), gone


def test_persist_topk_decision_writes_new_parquet_and_returns_row_count(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    sleeve_df = pd.DataFrame({
        "symbol": ["000001", "000002"],
        "name": ["AAA", "BBB"],
        "pred": [0.02, 0.01],
        "allocation": [0.5, 0.5],
    })

    written = predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), sleeve_df)

    assert written == 2
    saved = pd.read_parquet(tmp_path / "topk_decisions.parquet")
    assert len(saved) == 2
    assert set(saved["symbol"]) == {"000001", "000002"}
    assert (saved["decision_date"] == "2026-09-10").all()
    assert "decided_at" in saved.columns
    assert "bundle_dir" in saved.columns


def test_persist_topk_decision_returns_zero_for_empty_sleeve(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    written = predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), pd.DataFrame())

    assert written == 0
    assert not (tmp_path / "topk_decisions.parquet").exists()


def test_persist_topk_decision_dedups_same_date_symbol_on_rerun(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    first = pd.DataFrame({"symbol": ["000001"], "name": ["AAA"], "pred": [0.02], "allocation": [1.0]})
    predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), first)

    second = pd.DataFrame({"symbol": ["000001"], "name": ["AAA-updated"], "pred": [0.03], "allocation": [1.0]})
    predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), second)

    saved = pd.read_parquet(tmp_path / "topk_decisions.parquet")
    assert len(saved) == 1
    assert saved["name"].iloc[0] == "AAA-updated"


def test_persist_topk_decision_refuses_to_overwrite_unreadable_history(tmp_path, monkeypatch, caplog) -> None:
    import logging

    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod
    from src.data.io_utils import ExistingStoreUnreadableError

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    target = tmp_path / "topk_decisions.parquet"
    target.write_bytes(b"not a valid parquet file")

    sleeve_df = pd.DataFrame({"symbol": ["000001"], "name": ["AAA"], "pred": [0.02], "allocation": [1.0]})

    with caplog.at_level(logging.ERROR, logger=predict_mod.logger.name), pytest.raises(
        ExistingStoreUnreadableError, match="topk_decisions\\.parquet"
    ):
        predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), sleeve_df)

    assert target.read_bytes() == b"not a valid parquet file"
    assert any(
        rec.levelno >= logging.ERROR and "history_unreadable" in rec.message for rec in caplog.records
    )


def _sleeve_wide_and_history():
    import numpy as np
    import pandas as pd

    wide = pd.DataFrame({
        "종목코드": ["000001", "000002", "000003", "000004"],
        "종목명": ["AAA", "BBB", "CCC", "DDD"],
        "종가": [18000.0, 18100.0, 17900.0, 30000.0],
        "전일종가": [17142.86, 17238.10, 17047.62, 28571.43],
        "고가": [18100.0, 18200.0, 18000.0, 30100.0],
        "저가": [17800.0, 17900.0, 17700.0, 29800.0],
        "시가": [17900.0, 18000.0, 17800.0, 29900.0],
        "거래량": [1_000_000, 900_000, 1_100_000, 800_000],
        "거래대금": [500.0, 450.0, 550.0, 400.0],
        "시가총액": [3000.0, 2800.0, 3200.0, 5000.0],
        "기관_순매수": [10.0, -5.0, 20.0, 8.0],
        "외국인_순매수": [5.0, 12.0, -3.0, 6.0],
        "시장구분": ["KOSPI", "KOSPI", "KOSPI", "KOSPI"],
        "kospi": [0.52] * 4,
        "kosdaq": [-0.31] * 4,
        "v_kospi": [15.2] * 4,
        "지수_실패": [False] * 4,
        "is_screenable": True,
        "admitted": [True, True, True, False],
    })
    decision = pd.Timestamp("2026-09-09")
    rng = np.random.default_rng(4)
    hist = pd.DataFrame([
        {"date": d, "symbol": s, "open": 17000.0, "close": 17000.0 * (1.0 + 0.02 * float(rng.normal())),
         "prev_close": 17000.0, "volume": 1e6, "inst_netbuy": 1e7, "foreign_netbuy": -1e7}
        for s in wide["종목코드"]
        for d in pd.bdate_range(end=decision - pd.Timedelta(days=1), periods=70)
    ])
    return wide, hist, decision


def test_run_topk_ranker_sleeve_loads_history_when_bundle_needs_it(monkeypatch) -> None:
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    # Given: a v2 bundle whose feature_cols include history features
    wide, hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(thf.TOPK_FEATURE_COLS_V2))
    bundle["top_k"] = 3
    calls = []

    def _fake_loader(d):
        calls.append(d)
        return hist

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", _fake_loader)

    # When
    out = predict_mod.run_topk_ranker_sleeve(decision)

    # Then: history is read once for the decision day and the admitted top-3 is selected
    assert calls == [decision]
    assert len(out) == 3
    assert sorted(out["symbol"].tolist()) == ["000001", "000002", "000003"]
    assert sorted(out["name"].tolist()) == ["AAA", "BBB", "CCC"]


def test_run_topk_ranker_sleeve_stale_history_yields_no_decision(monkeypatch, caplog) -> None:
    import logging

    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(thf.TOPK_FEATURE_COLS_V2))
    bundle["top_k"] = 3

    def _stale(_d):
        raise ValueError("stale price_history: latest=2026-09-07 < prev_trading_day=2026-09-08")

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", _stale)

    # When
    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(decision)

    # Then: fail-closed no participation, never a decision on stale features
    assert out.empty
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)


def test_run_topk_ranker_sleeve_skips_history_for_v1_bundle(monkeypatch) -> None:
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3

    def _must_not_load(_d):
        raise AssertionError("v1 bundle must not read price_history")

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", _must_not_load)

    # When
    out = predict_mod.run_topk_ranker_sleeve(decision)

    # Then
    assert len(out) == 3


def test_restrict_to_rank_pool_drops_rows_outside_training_screen() -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    # Given: 학습 풀 4행 + 거래대금이 큰 음수 등락 행(Toss union형, 랭크만 왜곡)
    wide, _hist, decision = _sleeve_wide_and_history()
    extra = wide.iloc[[0]].copy()
    extra["종목코드"] = "000005"
    extra["종가"] = 9500.0
    extra["전일종가"] = 10000.0
    extra["고가"] = 9800.0
    extra["저가"] = 9400.0
    extra["시가"] = 9900.0
    extra["거래대금"] = 90000.0
    extra["admitted"] = False
    wide = pd.concat([wide, extra], ignore_index=True)

    # When
    out = predict_mod.restrict_to_rank_pool(wide, decision)

    # Then
    assert out["종목코드"].tolist() == ["000001", "000002", "000003", "000004"]
    assert out.index.tolist() == [0, 1, 2, 3]


def test_restrict_to_rank_pool_fails_closed_on_inconsistent_or_empty_snapshot() -> None:
    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    # Given: 풀 밖(음수 등락)인데 admitted로 기록된 모순 행
    wide, _hist, decision = _sleeve_wide_and_history()
    bad = wide.iloc[[0]].copy()
    bad["종목코드"] = "000005"
    bad["종가"] = 9500.0
    bad["전일종가"] = 10000.0
    bad["고가"] = 9800.0
    bad["admitted"] = True
    wide = pd.concat([wide, bad], ignore_index=True)

    # When / Then
    with pytest.raises(ValueError, match="outside the training rank pool"):
        predict_mod.restrict_to_rank_pool(wide, decision)
    with pytest.raises(ValueError, match="empty"):
        predict_mod.restrict_to_rank_pool(wide.iloc[0:0], decision)


def test_run_topk_ranker_sleeve_ranks_within_training_pool(monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod
    import src.serving.realtime.features as features_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    # Given: 학습 풀 4행 + 풀 밖 음수 등락 대형 거래대금 행
    wide, _hist, decision = _sleeve_wide_and_history()
    extra = wide.iloc[[0]].copy()
    extra["종목코드"] = "000005"
    extra["종목명"] = "EEE"
    extra["종가"] = 9500.0
    extra["전일종가"] = 10000.0
    extra["고가"] = 9800.0
    extra["거래대금"] = 90000.0
    extra["admitted"] = False
    wide = pd.concat([wide, extra], ignore_index=True)
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3
    seen = []
    real_build = features_mod.build_topk_ranker_features

    def _spy(df, decision_date, price_history=None):
        seen.append(df["종목코드"].tolist())
        return real_build(df, decision_date, price_history=price_history)

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(features_mod, "build_topk_ranker_features", _spy)

    # When
    out = predict_mod.run_topk_ranker_sleeve(decision)

    # Then
    assert seen == [["000001", "000002", "000003", "000004"]]
    assert sorted(out["symbol"].tolist()) == ["000001", "000002", "000003"]


def test_load_topk_decision_returns_rows_for_decision_date_only(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    # Given: 저장소 부재
    assert predict_mod.load_topk_decision(pd.Timestamp("2026-09-14")).empty

    # Given: 다른 날짜 1행 + 당일 재실행으로 중복된 000660
    pd.DataFrame({
        "decision_date": ["2026-09-11", "2026-09-14", "2026-09-14", "2026-09-14"],
        "symbol": ["000001", "000660", "005930", "000660"],
        "allocation": [1.0 / 3.0] * 4,
        "pred": [0.1, 0.2, 0.3, 0.25],
    }).to_parquet(tmp_path / "topk_decisions.parquet", index=False)

    # When
    out = predict_mod.load_topk_decision(pd.Timestamp("2026-09-14"))

    # Then
    assert out["symbol"].tolist() == ["005930", "000660"]
    assert out["pred"].tolist() == [0.3, 0.25]
    assert out.index.tolist() == [0, 1]


def test_restrict_to_rank_pool_raises_when_no_row_passes_training_screen() -> None:
    import pytest

    import src.daily.predict as predict_mod

    # Given: 전 종목이 음수 등락이라 학습 스크린 밖, admitted 없음
    wide, _hist, decision = _sleeve_wide_and_history()
    wide["종가"] = 9500.0
    wide["전일종가"] = 10000.0
    wide["고가"] = 9800.0
    wide["admitted"] = False

    # When / Then
    with pytest.raises(ValueError, match="rank pool is empty"):
        predict_mod.restrict_to_rank_pool(wide, decision)


def test_restrict_to_rank_pool_fails_closed_without_class_verdict() -> None:
    import pytest

    import src.daily.predict as predict_mod

    wide, _hist, decision = _sleeve_wide_and_history()
    verdict_free = wide.drop(columns=["is_screenable"])

    with pytest.raises(ValueError, match="is_screenable"):
        predict_mod.restrict_to_rank_pool(verdict_free, decision)


def test_run_topk_ranker_sleeve_returns_empty_without_class_verdict(monkeypatch) -> None:
    import src.daily.predict as predict_mod

    wide, _hist, decision = _sleeve_wide_and_history()
    monkeypatch.setattr(
        predict_mod, "load_daily_snapshot",
        lambda _d, **_kw: wide.drop(columns=["is_screenable"]))

    failures: list = []
    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1 and isinstance(failures[0], ValueError)



def test_run_topk_ranker_sleeve_reports_failure_to_callback(monkeypatch, caplog) -> None:
    import logging

    import pandas as pd

    import src.daily.predict as predict_mod

    wide = pd.DataFrame({"종목코드": ["000001"], "종목명": ["AAA"], "admitted": [True]})
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "restrict_to_rank_pool", lambda w, _d: w)

    def _missing(import_dir=None):
        raise FileNotFoundError("model artifact bundle not found")

    monkeypatch.setattr(predict_mod, "load_model_bundle", _missing)
    failures: list[Exception] = []

    # When
    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"), on_failure=failures.append)

    # Then
    assert out.empty
    assert len(failures) == 1 and isinstance(failures[0], FileNotFoundError)
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert any("stage=topk_sleeve" in m and "status=NO_DECISION" in m for m in messages)
    assert not any("\x1b[" in m for m in messages)


def test_run_automated_topk_decision_records_no_decision_on_systemic_failure(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    def _sleeve(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        on_failure(ValueError("stale price_history: latest=2026-09-10"))
        return pd.DataFrame()

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _sleeve)
    persist_mock = Mock()
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    recorder = Mock()

    # When
    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-09-14"), record_fn=recorder, trading_day_fn=lambda _d: True
    )

    # Then
    persist_mock.assert_not_called()
    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("NO_DECISION",)
    assert kwargs["run_date"] == "2026-09-14"
    assert kwargs["reason"] == "ValueError: stale price_history: latest=2026-09-10"
    assert kwargs["metrics"] == {"n_picks": 0, "day": "trading"}


def test_run_automated_topk_decision_treats_holiday_failure_as_ok(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    def _sleeve(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        on_failure(ValueError("live_rows is empty; nothing to decide on"))
        return pd.DataFrame()

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _sleeve)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", Mock())
    recorder = Mock()

    # When: 2026-09-25(금) 추석 연휴
    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-09-25"), record_fn=recorder, trading_day_fn=lambda _d: False
    )

    # Then
    args, kwargs = recorder.call_args
    assert args == ("SKIPPED",)
    assert kwargs["reason"] == "non_trading_day"
    assert kwargs["metrics"] == {"n_picks": 0, "day": "holiday"}


def test_run_automated_topk_decision_records_ok_for_empty_pool_and_picks(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    def _no_calendar(_d):
        raise AssertionError("calendar lookup only on failure")

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", lambda _d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None: pd.DataFrame())
    recorder = Mock()

    # When: 정상 무결정(admitted < top_k)
    predict_mod.run_automated_topk_decision(pd.Timestamp("2026-09-14"), record_fn=recorder, trading_day_fn=_no_calendar)

    # Then
    args, kwargs = recorder.call_args
    assert args == ("OK",)
    assert kwargs["reason"] == "admitted_below_top_k"
    assert kwargs["metrics"] == {"n_picks": 0}

    sleeve_df = pd.DataFrame(
        {"symbol": ["000001", "000002", "000003"], "name": ["A", "B", "C"], "pred": [0.02, 0.01, 0.005], "allocation": [1 / 3] * 3}
    )
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", lambda _d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None: sleeve_df)
    persist_mock = Mock(return_value=3)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    monkeypatch.setattr(predict_mod, "print_table", Mock())
    recorder_picks = Mock()

    # When: 정상 결정
    predict_mod.run_automated_topk_decision(pd.Timestamp("2026-09-14"), record_fn=recorder_picks, trading_day_fn=_no_calendar)

    # Then
    persist_mock.assert_called_once()
    args, kwargs = recorder_picks.call_args
    assert args == ("OK",)
    assert kwargs["reason"] == ""
    assert kwargs["metrics"] == {"n_picks": 3}


def test_predict_main_wires_run_outcome_recorder(monkeypatch) -> None:
    from unittest.mock import Mock

    import src.daily.predict as predict_mod

    captured: dict = {}

    def _fake_decision(decision_date, **kwargs):
        captured["date"] = decision_date
        captured.update(kwargs)

    recorder = Mock(return_value={})
    monkeypatch.setattr(predict_mod, "run_automated_topk_decision", _fake_decision)
    monkeypatch.setattr(predict_mod, "record_run_outcome", recorder)

    # When
    predict_mod.main()
    captured["record_fn"]("NO_DECISION", run_date="2026-09-14", reason="x", metrics={"n_picks": 0})

    # Then
    recorder.assert_called_once_with("predict", "NO_DECISION", run_date="2026-09-14", reason="x", metrics={"n_picks": 0})


def test_build_rank_pool_frame_ranks_by_pred_and_flags_selected() -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    # Given
    scored = pd.DataFrame({
        "symbol": ["000001", "000002", "000003", "000004"],
        "admitted": [True, True, False, True],
        "pred": [0.01, 0.03, 0.05, -0.02],
    })
    picks = pd.DataFrame({"symbol": ["000002", "000001", "000004"]})
    names = {"000001": "AAA", "000002": "BBB", "000003": "CCC", "000004": "DDD"}

    # When
    out = predict_mod.build_rank_pool_frame(scored, picks, names, "S@C")

    # Then: pred 내림차순 1-based 순위, 선정 여부, 이름, 모델 버전
    assert out["symbol"].tolist() == ["000003", "000002", "000001", "000004"]
    assert out["rank"].tolist() == [1, 2, 3, 4]
    assert out["selected"].tolist() == [False, True, True, True]
    assert out["name"].tolist() == ["CCC", "BBB", "AAA", "DDD"]
    assert set(out["model_version"]) == {"S@C"}
    assert "rank" not in scored.columns

    # And: 빈 픽(admitted < top_k)이면 전부 미선정
    none_selected = predict_mod.build_rank_pool_frame(scored, pd.DataFrame(), names, "S@C")
    assert not none_selected["selected"].any()
    assert len(none_selected) == 4


def test_persist_rank_pool_predictions_writes_and_dedups_per_date_symbol(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    pool = pd.DataFrame({
        "symbol": ["000001", "000002"],
        "pred": [0.02, 0.01],
        "rank": [1, 2],
        "selected": [True, False],
        "model_version": ["S@C", "S@C"],
    })

    # When: 같은 날 재실행 + 다른 날 기록
    assert predict_mod.persist_rank_pool_predictions(pd.Timestamp("2026-09-15"), pool, code_commit="abc123") == 2
    rerun = pool.assign(pred=[0.03, 0.01])
    assert predict_mod.persist_rank_pool_predictions(pd.Timestamp("2026-09-15"), rerun, code_commit="def456") == 2
    assert predict_mod.persist_rank_pool_predictions(pd.Timestamp("2026-09-16"), pool, code_commit="def456") == 2
    assert predict_mod.persist_rank_pool_predictions(pd.Timestamp("2026-09-16"), pool.iloc[0:0], code_commit="x") == 0

    # Then
    stored = pd.read_parquet(tmp_path / "rank_pool_predictions.parquet")
    assert len(stored) == 4
    day = stored[stored["decision_date"] == "2026-09-15"].sort_values("rank")
    assert day["pred"].tolist() == [0.03, 0.01]
    assert set(day["code_commit"]) == {"def456"}
    assert stored["decided_at"].notna().all()


def test_resolve_code_commit_prefers_kca_code_commit_env_over_git(monkeypatch) -> None:
    import subprocess

    import src.daily.predict as predict_mod

    monkeypatch.setenv("KCA_CODE_COMMIT", "  f7b15ea0c1d2 ")

    def _must_not_be_called(cmd, **kwargs):
        raise AssertionError("git must not be invoked when KCA_CODE_COMMIT is set")

    assert predict_mod.resolve_code_commit(run_fn=_must_not_be_called) == "f7b15ea0c1d2"


def test_resolve_code_commit_falls_back_to_git_when_env_unset(monkeypatch) -> None:
    import subprocess
    from pathlib import Path

    import src.daily.predict as predict_mod

    monkeypatch.delenv("KCA_CODE_COMMIT", raising=False)
    repo_root = str(Path(predict_mod.__file__).resolve().parents[2])

    def _ok(cmd, **kwargs):
        assert cmd == ["git", "rev-parse", "--short=12", "HEAD"]
        assert kwargs == {"cwd": repo_root, "capture_output": True, "text": True, "check": True, "timeout": 10}
        return subprocess.CompletedProcess(cmd, 0, stdout="b846de0abc12\n", stderr="")

    def _fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(128, cmd)

    def _missing(cmd, **kwargs):
        raise FileNotFoundError("git")

    def _slow(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 10)

    assert predict_mod.resolve_code_commit(run_fn=_ok) == "b846de0abc12"
    assert predict_mod.resolve_code_commit(run_fn=_fail) == "UNKNOWN"
    assert predict_mod.resolve_code_commit(run_fn=_missing) == "UNKNOWN"
    assert predict_mod.resolve_code_commit(run_fn=_slow) == "UNKNOWN"


def test_run_topk_ranker_sleeve_emits_scored_rank_pool_to_callback(monkeypatch) -> None:
    import numpy as np
    import pandas as pd

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    # Given: 4행 랭크풀 중 000004만 비적격
    wide = pd.DataFrame({
        "종목코드": ["000001", "000002", "000003", "000004"],
        "종목명": ["AAA", "BBB", "CCC", "DDD"],
        "종가": [18000.0, 18100.0, 17900.0, 30000.0],
        "전일종가": [17142.86, 17238.10, 17047.62, 28571.43],
        "고가": [18100.0, 18200.0, 18000.0, 30100.0],
        "저가": [17800.0, 17900.0, 17700.0, 29800.0],
        "시가": [17900.0, 18000.0, 17800.0, 29900.0],
        "거래량": [1_000_000, 900_000, 1_100_000, 800_000],
        "거래대금": [500.0, 450.0, 550.0, 400.0],
        "시가총액": [3000.0, 2800.0, 3200.0, 5000.0],
        "기관_순매수": [10.0, -5.0, 20.0, 8.0],
        "외국인_순매수": [5.0, 12.0, -3.0, 6.0],
        "시장구분": ["KOSPI", "KOSPI", "KOSPI", "KOSPI"],
        "kospi": [0.52] * 4,
        "kosdaq": [-0.31] * 4,
        "v_kospi": [15.2] * 4,
        "지수_실패": [False] * 4,
        "is_screenable": True,
        "admitted": [True, True, True, False],
    })
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    pools: list[pd.DataFrame] = []

    # When
    out = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"), on_rank_pool=pools.append)

    # Then: 픽에 모델 버전이 찍히고, 전체 풀이 1회 콜백된다
    assert len(out) == 3
    assert set(out["model_version"]) == {"UNKNOWN@UNKNOWN@UNKNOWN"}
    assert len(pools) == 1
    pool = pools[0]
    assert sorted(pool["symbol"].tolist()) == ["000001", "000002", "000003", "000004"]
    assert pool["rank"].tolist() == [1, 2, 3, 4]
    preds = pool["pred"].to_numpy(dtype=np.float64)
    assert (preds[:-1] >= preds[1:]).all()
    assert int(pool["selected"].sum()) == 3
    assert pool.loc[pool["symbol"] == "000004", "selected"].tolist() == [False]
    assert set(pool.loc[pool["selected"], "symbol"]) == set(out["symbol"])
    assert pool.set_index("symbol").loc["000001", "name"] == "AAA"
    assert set(pool["model_version"]) == {"UNKNOWN@UNKNOWN@UNKNOWN"}

    # And: 콜백이 없으면 동일한 픽만 반환
    again = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"))
    assert again["symbol"].tolist() == out["symbol"].tolist()


def test_run_automated_topk_decision_persists_rank_pool_with_code_commit(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod

    pool_df = pd.DataFrame({"symbol": ["000001"], "pred": [0.02], "rank": [1], "selected": [True], "model_version": ["S@C"]})
    sleeve_df = pd.DataFrame({
        "symbol": ["000001", "000002", "000003"], "name": ["A", "B", "C"],
        "pred": [0.02, 0.01, 0.005], "allocation": [1 / 3] * 3,
    })

    def _no_calendar(_d):
        raise AssertionError("calendar lookup only on failure")

    def _sleeve(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        on_rank_pool(pool_df)
        return sleeve_df

    pool_persist = Mock(return_value=1)
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _sleeve)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", Mock(return_value=3))
    monkeypatch.setattr(predict_mod, "persist_rank_pool_predictions", pool_persist)
    monkeypatch.setattr(predict_mod, "resolve_code_commit", lambda: "abc123")
    monkeypatch.setattr(predict_mod, "print_table", Mock())

    # When: 정상 결정
    predict_mod.run_automated_topk_decision(pd.Timestamp("2026-09-15"), record_fn=Mock(), trading_day_fn=_no_calendar)

    # Then
    pool_persist.assert_called_once()
    args, kwargs = pool_persist.call_args
    assert args[0] == pd.Timestamp("2026-09-15")
    assert args[1] is pool_df
    assert kwargs == {"code_commit": "abc123"}

    # And: 빈 픽(admitted < top_k)이어도 풀 예측은 기록된다
    def _empty(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        on_rank_pool(pool_df)
        return pd.DataFrame()

    pool_persist.reset_mock()
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _empty)
    predict_mod.run_automated_topk_decision(pd.Timestamp("2026-09-15"), record_fn=Mock(), trading_day_fn=_no_calendar)
    pool_persist.assert_called_once()

    # And: 시스템 실패 경로는 풀 기록 없음
    def _fail(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        on_failure(ValueError("stale price_history"))
        return pd.DataFrame()

    pool_persist.reset_mock()
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _fail)
    predict_mod.run_automated_topk_decision(pd.Timestamp("2026-09-15"), record_fn=Mock(), trading_day_fn=lambda _d: True)
    pool_persist.assert_not_called()


def test_run_topk_ranker_sleeve_loads_history_for_flow_only_bundle(monkeypatch) -> None:
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    # Given: a bundle needs inst_density/inst_rank but no f_* history feature
    wide, hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle([*FEATURE_COLS, *thf.TOPK_FLOW_FEATURE_COLS])
    bundle["top_k"] = 3
    calls = []

    def _fake_loader(d):
        calls.append(d)
        return hist

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", _fake_loader)

    # When
    out = predict_mod.run_topk_ranker_sleeve(decision)

    # Then: the flow-only feature need still triggers the history load (previously skipped)
    assert calls == [decision]
    assert len(out) == 3


def test_bundle_model_version_formats_strategy_cutoff_and_trained_at() -> None:
    import src.daily.predict as predict_mod

    # Then
    assert (
        predict_mod.bundle_model_version(
            {"strategy_id": "KCA-TOPK-COSTAWARE-001", "training_cutoff": "2026-09-11 00:00:00", "trained_at": "2026-09-19T22:05:00+09:00"}
        )
        == "KCA-TOPK-COSTAWARE-001@2026-09-11 00:00:00@2026-09-19T22:05:00+09:00"
    )
    assert (
        predict_mod.bundle_model_version({"strategy_id": "KCA-TOPK-COSTAWARE-001", "training_cutoff": "2026-09-11 00:00:00"})
        == "KCA-TOPK-COSTAWARE-001@2026-09-11 00:00:00@UNKNOWN"
    )
    assert predict_mod.bundle_model_version({}) == "UNKNOWN@UNKNOWN@UNKNOWN"


# ---------------------------------------------------------------------------
# closing_capture_06 decision-input invariant guards
# ---------------------------------------------------------------------------

def _certified_wide_frame(completed_at, run_label="run-early"):
    import pandas as pd

    return pd.DataFrame([
        {"종목코드": "000001", "symbol": "000001", "종가": 18000.0, "admitted": True,
         "snapshot_timestamp": pd.Timestamp("2026-09-14 15:20:01", tz="Asia/Seoul"),
         "feature_available_timestamp": completed_at},
        {"종목코드": "000002", "symbol": "000002", "종가": 30000.0, "admitted": False,
         "snapshot_timestamp": pd.Timestamp("2026-09-14 15:20:02", tz="Asia/Seoul"),
         "feature_available_timestamp": completed_at},
    ])


def _publish_certified_run(store, cohort, frame, run_id, completed_at):
    from src.data.capture_contracts import CaptureDataset, CaptureStatus, CoverageEntry

    entries = (CoverageEntry(
        symbol=None, dataset=CaptureDataset.PRICE, venue="KRX", session="regular",
        scheduled_at=None, status=CaptureStatus.COMPLETE, rows=len(frame),
        first_event_time=None, last_event_time=None, reason="decision-input", raw_refs=(),
    ),)
    return store.publish_decision(frame, cohort=cohort, run_id=run_id, completed_at=completed_at, entries=entries)


def test_load_daily_snapshot_replays_certified_input_before_cutoff(tmp_path, monkeypatch) -> None:
    """Immutable 15:20 input survives later legacy changes and late captures."""
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.capture_contracts import build_cohort
    from src.data.capture_store import CaptureStore

    kst = ZoneInfo("Asia/Seoul")
    store = CaptureStore(tmp_path / "capture")
    monkeypatch.setattr(predict_mod, "_capture_root", lambda: tmp_path / "capture")
    cohort = build_cohort(
        date(2026, 9, 14), ["000001", "000002"], ["000001", "000002"], {},
        eligibility_rule_version="price_history_panel@v1",
    )
    early_at = datetime(2026, 9, 14, 15, 20, 30, tzinfo=kst)
    late_at = datetime(2026, 9, 14, 15, 25, 30, tzinfo=kst)
    _publish_certified_run(store, cohort, _certified_wide_frame(early_at), "run-early", early_at)
    late_frame = _certified_wide_frame(late_at)
    late_frame.loc[late_frame["종목코드"] == "000001", "종가"] = 99999.0
    _publish_certified_run(store, cohort, late_frame, "run-late", late_at)

    out = predict_mod.load_daily_snapshot(
        pd.Timestamp("2026-09-14"), available_by=datetime(2026, 9, 14, 15, 22, 0, tzinfo=kst)
    )
    assert out[out["종목코드"] == "000001"]["종가"].iloc[0] == 18000.0
    assert out["capture_run_id"].iloc[0] == "run-early"
    assert out["cohort_id"].iloc[0] == cohort.cohort_id
    assert out["종목코드"].tolist() == ["000001", "000002"]


def test_load_daily_snapshot_fails_closed_without_legacy_substitution(tmp_path, monkeypatch) -> None:
    """New-mode input absence never falls back to finalized legacy archive."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod, "_capture_root", lambda: tmp_path / "capture")
    with pytest.raises(FileNotFoundError):
        predict_mod.load_daily_snapshot(
            pd.Timestamp("2026-09-14"),
            available_by=datetime(2026, 9, 14, 15, 22, 0, tzinfo=ZoneInfo("Asia/Seoul")),
        )


def test_load_daily_snapshot_rejects_naive_cutoff(monkeypatch) -> None:
    """Inference cutoff must be an aware timestamp."""
    from datetime import datetime

    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    with pytest.raises(ValueError, match="aware cutoff"):
        predict_mod.load_daily_snapshot(pd.Timestamp("2026-09-14"), available_by=datetime(2026, 9, 14, 15, 22, 0))


def test_sleeve_binds_inference_cutoff_and_provenance(monkeypatch) -> None:
    """Input reference is bound before scoring with certified provenance."""
    from datetime import datetime

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide = pd.DataFrame({
        "종목코드": ["000001", "000002", "000003", "000004"],
        "종목명": ["AAA", "BBB", "CCC", "DDD"],
        "종가": [18000.0, 18100.0, 17900.0, 30000.0],
        "전일종가": [17142.86, 17238.10, 17047.62, 28571.43],
        "고가": [18100.0, 18200.0, 18000.0, 30100.0],
        "저가": [17800.0, 17900.0, 17700.0, 29800.0],
        "시가": [17900.0, 18000.0, 17800.0, 29900.0],
        "거래량": [1_000_000, 900_000, 1_100_000, 800_000],
        "거래대금": [500.0, 450.0, 550.0, 400.0],
        "시가총액": [3000.0, 2800.0, 3200.0, 5000.0],
        "기관_순매수": [10.0, -5.0, 20.0, 8.0],
        "외국인_순매수": [5.0, 12.0, -3.0, 6.0],
        "시장구분": ["KOSPI"] * 4,
        "kospi": [0.52] * 4, "kosdaq": [-0.31] * 4, "v_kospi": [15.2] * 4,
        "지수_실패": [False] * 4,
        "is_screenable": True,
        "admitted": [True, True, True, False],
        "capture_run_id": ["run-early"] * 4,
        "cohort_id": ["cohort-x"] * 4,
        "feature_available_timestamp": [pd.Timestamp("2026-09-09 15:20:01", tz="Asia/Seoul")] * 4,
    })
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3
    seen = {}

    def _fake_load(decision_date, **kwargs):
        seen.update(kwargs)
        return wide

    pools = []
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", _fake_load)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)

    out = predict_mod.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"), on_rank_pool=pools.append)

    assert isinstance(seen.get("available_by"), datetime)
    assert seen["available_by"].tzinfo is not None
    assert set(out["capture_run_id"]) == {"run-early"}
    assert set(out["cohort_id"]) == {"cohort-x"}
    assert out["inference_started_at"].notna().all()
    assert out["input_available_at"].notna().all()
    assert len(pools) == 1
    assert set(pools[0]["capture_run_id"]) == {"run-early"}


def test_capture_root_resolution_follows_settings_override(tmp_path, monkeypatch) -> None:
    """Capture root honors configured overrides and the history default."""
    from pathlib import Path

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "COLLECTION_ROOT", tmp_path / "custom")
    assert predict_mod._capture_root() == Path(tmp_path / "custom")
    monkeypatch.setattr(predict_mod.settings, "COLLECTION_ROOT", None)
    assert predict_mod._capture_root() == Path(predict_mod.settings.HISTORY_DIR) / "capture"


def test_load_daily_snapshot_defaults_cutoff_to_call_time(tmp_path, monkeypatch) -> None:
    """Omitted cutoff uses the actual call time without legacy substitution."""
    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod, "_capture_root", lambda: tmp_path / "capture")
    with pytest.raises(FileNotFoundError):
        predict_mod.load_daily_snapshot(pd.Timestamp("2026-09-14"))


def test_predict_fails_closed_on_degraded_snapshot(tmp_path, monkeypatch) -> None:
    """Degraded PARTIAL input never becomes a persisted top-k decision."""
    from datetime import date, datetime
    from unittest.mock import Mock
    from zoneinfo import ZoneInfo

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.capture_contracts import CaptureDataset, CaptureStatus, CoverageEntry, build_cohort
    from src.data.capture_store import CaptureStore

    kst = ZoneInfo("Asia/Seoul")
    monkeypatch.setattr(predict_mod, "_capture_root", lambda: tmp_path / "capture")
    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path / "parquet")

    cohort = build_cohort(
        date(2026, 9, 14), ["000001", "000002"], ["000001", "000002"], {},
        eligibility_rule_version="price_history_panel@v1",
    )
    completed_at = datetime(2026, 9, 14, 15, 20, 30, tzinfo=kst)
    frame = pd.DataFrame([
        {"종목코드": "000001", "symbol": "000001", "종가": 18000.0, "admitted": True,
         "snapshot_timestamp": pd.Timestamp("2026-09-14 15:20:01", tz="Asia/Seoul"),
         "feature_available_timestamp": completed_at},
        {"종목코드": "000002", "symbol": "000002", "종가": 30000.0, "admitted": False,
         "snapshot_timestamp": pd.Timestamp("2026-09-14 15:20:02", tz="Asia/Seoul"),
         "feature_available_timestamp": completed_at},
    ])
    store = CaptureStore(tmp_path / "capture")
    store.publish_decision(
        frame,
        cohort=cohort,
        run_id="run-degraded",
        completed_at=completed_at,
        entries=(CoverageEntry(
            symbol=None, dataset=CaptureDataset.PRICE, venue="KRX", session="regular",
            scheduled_at=None, status=CaptureStatus.PARTIAL, rows=2,
            first_event_time=None, last_event_time=None,
            reason="coverage_below_threshold:0.9800", raw_refs=(),
        ),),
    )

    recorder = Mock()
    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-09-14"), record_fn=recorder, trading_day_fn=lambda _d: True
    )

    assert not (tmp_path / "parquet" / "topk_decisions.parquet").exists()
    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("NO_DECISION",)


def _session_day(kind, trading_day):
    from datetime import date

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay

    target = trading_day if isinstance(trading_day, date) else trading_day.date()
    clock = None if kind.value in ("CLOSED", "UNKNOWN") else SessionClock.standard(target)
    return SessionDay(trading_date=target, kind=kind, clock=clock, provenance="test")


def test_run_automated_topk_decision_skips_inference_on_shifted_session(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.session_calendar import SessionKind

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", Mock(side_effect=AssertionError("must not infer")))
    persist_mock = Mock()
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    recorder = Mock()

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-10-06"),
        record_fn=recorder,
        trading_day_fn=lambda _d: True,
        session_day_fn=lambda d: _session_day(SessionKind.SHIFTED, d),
    )

    persist_mock.assert_not_called()
    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("NO_DECISION",)
    assert kwargs["run_date"] == "2026-10-06"
    assert kwargs["reason"] == "session_shifted"
    assert kwargs["metrics"] == {"n_picks": 0, "session": "SHIFTED"}


def test_run_automated_topk_decision_skips_inference_on_unverified_calendar(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.session_calendar import SessionKind

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", Mock(side_effect=AssertionError("must not infer")))
    recorder = Mock()

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2027-01-04"),
        record_fn=recorder,
        trading_day_fn=lambda _d: True,
        session_day_fn=lambda d: _session_day(SessionKind.UNKNOWN, d),
    )

    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("NO_DECISION",)
    assert kwargs["reason"] == "calendar_unverified"
    assert kwargs["metrics"] == {"n_picks": 0, "session": "UNKNOWN"}


def test_run_automated_topk_decision_reports_calendar_disagreement(monkeypatch, tmp_path) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.session_calendar import SessionKind

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", Mock(side_effect=AssertionError("must not infer")))
    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    recorder = Mock()

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-10-09"),
        record_fn=recorder,
        trading_day_fn=lambda _d: True,
        session_day_fn=lambda d: _session_day(SessionKind.CLOSED, d),
    )

    assert not (tmp_path / "topk_decisions.parquet").exists()
    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("NO_DECISION",)
    assert kwargs["reason"] == "calendar_disagreement"


def test_run_automated_topk_decision_treats_confirmed_closure_as_holiday(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.session_calendar import SessionKind

    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", Mock(side_effect=AssertionError("must not infer")))
    recorder = Mock()

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-10-09"),
        record_fn=recorder,
        trading_day_fn=lambda _d: False,
        session_day_fn=lambda d: _session_day(SessionKind.CLOSED, d),
    )

    recorder.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("SKIPPED",)
    assert kwargs["reason"] == "non_trading_day"
    assert kwargs["metrics"] == {"n_picks": 0, "day": "holiday", "session": "CLOSED"}


def test_run_automated_topk_decision_standard_session_behaves_as_before(monkeypatch) -> None:
    from unittest.mock import Mock

    import pandas as pd

    import src.daily.predict as predict_mod
    from src.data.session_calendar import SessionKind

    sleeve_df = pd.DataFrame({
        "symbol": ["000001", "000002", "000003"], "name": ["A", "B", "C"],
        "pred": [0.02, 0.01, 0.005], "allocation": [1 / 3] * 3,
    })
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", lambda _d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None: sleeve_df)
    persist_mock = Mock(return_value=3)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_mock)
    monkeypatch.setattr(predict_mod, "persist_rank_pool_predictions", Mock())
    monkeypatch.setattr(predict_mod, "print_table", Mock())
    recorder = Mock()

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-10-06"),
        record_fn=recorder,
        trading_day_fn=lambda _d: True,
        session_day_fn=lambda d: _session_day(SessionKind.STANDARD, d),
    )

    persist_mock.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("OK",)
    assert kwargs["metrics"] == {"n_picks": 3}


def test_persist_topk_decision_merges_readable_history(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)

    prior = pd.DataFrame({"symbol": ["000001"], "name": ["AAA"], "pred": [0.02], "allocation": [1.0]})
    predict_mod.persist_topk_decision(pd.Timestamp("2026-09-09"), prior)

    today = pd.DataFrame({"symbol": ["000001", "000002"], "name": ["AAA-new", "BBB"], "pred": [0.03, 0.01], "allocation": [0.5, 0.5]})
    assert predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), today) == 2

    saved = pd.read_parquet(tmp_path / "topk_decisions.parquet")
    assert set(saved["decision_date"].astype(str).unique()) == {"2026-09-09", "2026-09-10"}
    assert saved.loc[saved["symbol"] == "000001", "name"].iloc[-1] == "AAA-new"


def test_run_topk_ranker_sleeve_no_decision_on_index_failure(monkeypatch, caplog) -> None:
    import logging

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    wide["지수_실패"] = True
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    failures: list[Exception] = []

    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1 and isinstance(failures[0], ValueError)
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert any("stage=topk_sleeve" in m and "status=NO_DECISION" in m for m in messages)


def test_run_topk_ranker_sleeve_no_decision_on_invalid_vkospi(monkeypatch, caplog) -> None:
    import logging

    import numpy as np

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    for bad in (float("nan"), 0.0):
        wide, _hist, decision = _sleeve_wide_and_history()
        wide["v_kospi"] = np.full(len(wide), bad)
        monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, _w=wide, **_kw: _w)
        failures: list[Exception] = []
        with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
            out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)
        assert out.empty
        assert len(failures) == 1 and isinstance(failures[0], ValueError)
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert any("stage=topk_sleeve" in m and "status=NO_DECISION" in m for m in messages)


def test_run_topk_ranker_sleeve_no_decision_without_index_flag(monkeypatch, caplog) -> None:
    import logging

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    wide = wide.drop(columns=["지수_실패"])
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    failures: list[Exception] = []

    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1 and isinstance(failures[0], ValueError)
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert any("stage=topk_sleeve" in m and "status=NO_DECISION" in m for m in messages)


@pytest.mark.parametrize("live_col", ["kospi_pct", "kosdaq_pct"])
def test_legacy_bundle_with_single_live_index_column_still_abstains(monkeypatch, live_col) -> None:
    import numpy as np

    import src.daily.predict as predict_mod
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    wide["지수_실패"] = True
    wide["kospi"] = np.nan
    wide["kosdaq"] = np.nan
    wide["v_kospi"] = np.nan
    bundle = build_fixed_serving_bundle(["chg_ratio", live_col])
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)
    assert str(failures[0]).startswith("index flag set: 지수_실패 is not False n_bad=4 n_rows=4")


def test_bundle_requires_live_index_accepts_array_and_pandas_index() -> None:
    import numpy as np
    import pandas as pd

    import src.daily.predict as predict_mod
    from src.ml.pit_core_features import PIT_CORE_INDEX_LAG_FEATURES

    lag_names = list(PIT_CORE_INDEX_LAG_FEATURES)
    assert predict_mod.bundle_requires_live_index({"feature_cols": np.array(lag_names)}) is False
    assert predict_mod.bundle_requires_live_index({"feature_cols": pd.Index(lag_names)}) is False
    assert predict_mod.bundle_requires_live_index({"feature_cols": np.array([*lag_names, "v_kospi"])}) is True
    assert predict_mod.bundle_requires_live_index({"feature_cols": np.array([], dtype=object)}) is True
    assert predict_mod.bundle_requires_live_index({"feature_cols": None}) is True
    assert predict_mod.bundle_requires_live_index({"feature_cols": 5}) is True


def test_pit_core_bundle_ignores_failed_index(monkeypatch, caplog) -> None:
    import logging

    import numpy as np

    predict_mod, wide, decision = _core_sleeve_patches(
        monkeypatch, fetch=lambda symbols, _d, _ref: _pool_bars(symbols)
    )
    baseline = predict_mod.run_topk_ranker_sleeve(decision)

    wide["지수_실패"] = True
    wide["kospi"] = np.nan
    wide["kosdaq"] = np.nan
    wide["v_kospi"] = np.nan
    failures: list[Exception] = []
    with caplog.at_level(logging.WARNING, logger=predict_mod.logger.name):
        out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert failures == []
    assert out["symbol"].tolist() == baseline["symbol"].tolist()
    assert out["pred"].tolist() == baseline["pred"].tolist()
    ignored = [rec for rec in caplog.records if "stage=index_inputs status=IGNORED" in rec.getMessage()]
    assert len(ignored) == 1


def test_legacy_bundle_with_live_index_still_abstains(monkeypatch) -> None:
    import numpy as np

    import src.daily.predict as predict_mod
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    wide["지수_실패"] = True
    wide["kospi"] = np.nan
    wide["kosdaq"] = np.nan
    wide["v_kospi"] = np.nan
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)
    assert str(failures[0]).startswith("index flag set: 지수_실패 is not False n_bad=4 n_rows=4")


def test_bundle_requires_live_index_fails_closed_without_feature_cols() -> None:
    import src.daily.predict as predict_mod

    assert predict_mod.bundle_requires_live_index({}) is True
    assert predict_mod.bundle_requires_live_index({"feature_cols": []}) is True
    assert predict_mod.bundle_requires_live_index({"feature_cols": "kospi_pct"}) is True


def test_bundle_requires_live_index_ignores_lag_columns() -> None:
    import src.daily.predict as predict_mod
    from src.ml.pit_core_features import PIT_CORE_INDEX_LAG_FEATURES

    assert predict_mod.bundle_requires_live_index({"feature_cols": list(PIT_CORE_INDEX_LAG_FEATURES)}) is False
    assert predict_mod.bundle_requires_live_index({"feature_cols": [*PIT_CORE_INDEX_LAG_FEATURES, "v_kospi"]}) is True


def test_index_input_problem_matches_validate() -> None:
    import re

    import numpy as np
    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    usable = pd.DataFrame({"지수_실패": [False, np.bool_(False)], "v_kospi": [15.2, 20.0]})
    assert predict_mod.index_input_problem(usable) is None

    cases = [
        pd.DataFrame({"v_kospi": [15.2]}),
        pd.DataFrame({"지수_실패": [False]}),
        pd.DataFrame({"지수_실패": [True, False], "v_kospi": [15.2, 15.2]}),
        pd.DataFrame({"지수_실패": [None, False], "v_kospi": [15.2, 15.2]}),
        pd.DataFrame({"지수_실패": [False, False], "v_kospi": [float("nan"), 15.2]}),
        pd.DataFrame({"지수_실패": [False, False], "v_kospi": [0.0, 15.2]}),
    ]
    assert predict_mod.index_input_problem(
        pd.DataFrame({"지수_실패": [True, False], "v_kospi": [15.2, 15.2]})
    ) == "index flag set: 지수_실패 is not False n_bad=1 n_rows=2"
    assert predict_mod.index_input_problem(
        pd.DataFrame({"지수_실패": [False, False], "v_kospi": [float("nan"), 15.2]})
    ) == "index value invalid: v_kospi non-finite or <= 0 n_bad=1 n_rows=2"
    assert predict_mod.index_input_problem(pd.DataFrame({"v_kospi": [15.2]})) == (
        "index flag absent: 지수_실패 column missing n_rows=1"
    )
    for frame in cases:
        problem = predict_mod.index_input_problem(frame)
        assert problem is not None
        with pytest.raises(ValueError, match=re.escape(problem)):
            predict_mod.validate_index_inputs(frame)


def test_nan_index_survives_persistence(monkeypatch, tmp_path) -> None:
    import pandas as pd

    predict_mod, _wide, decision = _core_sleeve_patches(
        monkeypatch, fetch=lambda symbols, _d, _ref: _pool_bars(symbols)
    )
    wide = _wide
    wide["지수_실패"] = True
    wide["kospi"] = float("nan")
    wide["kosdaq"] = float("nan")
    wide["v_kospi"] = float("nan")
    pools: list[pd.DataFrame] = []
    out = predict_mod.run_topk_ranker_sleeve(decision, on_rank_pool=pools.append)
    assert len(out) == 3 and len(pools) == 1

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    assert predict_mod.persist_rank_pool_predictions(decision, pools[0], code_commit="abc123") == len(pools[0])
    stored = pd.read_parquet(tmp_path / "rank_pool_predictions.parquet")
    assert stored[["kospi_pct", "kosdaq_pct", "v_kospi"]].isna().all().all()

    index_cols = [c for c in ("kospi_pct", "kosdaq_pct", "v_kospi") if c in out.columns]
    assert index_cols
    assert predict_mod.persist_topk_decision(decision, out) == len(out)
    saved_picks = pd.read_parquet(tmp_path / "topk_decisions.parquet")
    assert saved_picks[index_cols].isna().all().all()


def test_validate_index_inputs_contract() -> None:
    import numpy as np
    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod

    def _frame(flag_values, v_values):
        return pd.DataFrame({"지수_실패": list(flag_values), "v_kospi": list(v_values)})

    ok = _frame([False, np.bool_(False)], [15.2, 20.0])
    before = ok.copy(deep=True)
    predict_mod.validate_index_inputs(ok)
    pd.testing.assert_frame_equal(ok, before)

    empty = pd.DataFrame({"지수_실패": pd.Series([], dtype=bool), "v_kospi": pd.Series([], dtype=float)})
    predict_mod.validate_index_inputs(empty)

    with pytest.raises(ValueError, match="지수_실패"):
        predict_mod.validate_index_inputs(_frame([True, False], [15.2, 15.2]))
    with pytest.raises(ValueError, match="지수_실패"):
        predict_mod.validate_index_inputs(_frame([None, False], [15.2, 15.2]))
    with pytest.raises(ValueError, match="지수_실패"):
        predict_mod.validate_index_inputs(_frame([np.nan, False], [15.2, 15.2]))
    with pytest.raises(ValueError, match="v_kospi"):
        predict_mod.validate_index_inputs(_frame([False, False], [float("nan"), 15.2]))
    with pytest.raises(ValueError, match="v_kospi"):
        predict_mod.validate_index_inputs(_frame([False, False], [0.0, 15.2]))
    with pytest.raises(ValueError, match="지수_실패"):
        predict_mod.validate_index_inputs(pd.DataFrame({"v_kospi": [15.2]}))
    with pytest.raises(ValueError, match="v_kospi"):
        predict_mod.validate_index_inputs(pd.DataFrame({"지수_실패": [False]}))


def _hold_predict_sidecar(target, monkeypatch) -> object:
    import contextlib
    import fcntl

    from src.data import io_utils
    from src.utils.file_lock import sidecar_lock_path

    monkeypatch.setattr(io_utils, "STORE_LOCK_TIMEOUT_SECONDS", 0.0)

    @contextlib.contextmanager
    def _guard():
        lock_path = sidecar_lock_path(target)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder = open(lock_path, "w")  # noqa: PTH123, SIM115 - lock held across the block
        try:
            fcntl.flock(holder, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(holder, fcntl.LOCK_UN)
            holder.close()

    return _guard()


def _sleeve_frame(symbols: list[str]) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame({
        "symbol": symbols,
        "name": [f"N-{s}" for s in symbols],
        "pred": [0.02] * len(symbols),
        "allocation": [1.0 / len(symbols)] * len(symbols),
    })


def _pool_frame(symbols: list[str]) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame({
        "symbol": symbols,
        "pred": [0.02] * len(symbols),
        "rank": list(range(1, len(symbols) + 1)),
        "selected": [True] * len(symbols),
        "model_version": ["S@C"] * len(symbols),
    })


def _interleaved_persist(monkeypatch, persist_fn, run_b, wrap_attr: str) -> dict:
    import threading
    import time

    import src.daily.predict as predict_mod

    real_write = getattr(predict_mod, wrap_attr)
    state: dict = {"calls": 0}

    def _wrapping(merged, target):
        if state["calls"] == 0:
            state["calls"] += 1

            def _run() -> None:
                try:
                    run_b()
                except BaseException as exc:  # noqa: BLE001 - surfaced to the main thread
                    state["error"] = exc

            worker = threading.Thread(target=_run)
            state["worker"] = worker
            worker.start()
            time.sleep(0.5)
            state["blocked"] = worker.is_alive()
        return real_write(merged, target)

    monkeypatch.setattr(predict_mod, wrap_attr, _wrapping)
    persist_fn()
    worker = state["worker"]
    worker.join(timeout=30)
    state["joined"] = not worker.is_alive()
    return state


def test_interleaved_topk_persists_both_survive(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    d1, d2 = pd.Timestamp("2026-09-10"), pd.Timestamp("2026-09-11")

    state = _interleaved_persist(
        monkeypatch,
        lambda: predict_mod.persist_topk_decision(d1, _sleeve_frame(["000001"])),
        lambda: predict_mod.persist_topk_decision(d2, _sleeve_frame(["000002"])),
        "atomic_write_parquet",
    )

    assert state.get("error") is None
    assert state["blocked"] is True
    assert state["joined"] is True
    saved = pd.read_parquet(tmp_path / "topk_decisions.parquet")
    assert set(saved["decision_date"]) == {"2026-09-10", "2026-09-11"}


def test_interleaved_rank_pool_persists_both_survive(tmp_path, monkeypatch) -> None:
    import pandas as pd

    import src.daily.predict as predict_mod

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    d1, d2 = pd.Timestamp("2026-09-10"), pd.Timestamp("2026-09-11")

    state = _interleaved_persist(
        monkeypatch,
        lambda: predict_mod.persist_rank_pool_predictions(d1, _pool_frame(["000001"]), code_commit="aaa"),
        lambda: predict_mod.persist_rank_pool_predictions(d2, _pool_frame(["000002"]), code_commit="bbb"),
        "atomic_write_parquet",
    )

    assert state.get("error") is None
    assert state["blocked"] is True
    assert state["joined"] is True
    saved = pd.read_parquet(tmp_path / "rank_pool_predictions.parquet")
    assert set(saved["decision_date"]) == {"2026-09-10", "2026-09-11"}


def test_topk_persist_lock_timeout_fails_closed(tmp_path, monkeypatch) -> None:
    import pandas as pd
    import pytest

    import src.daily.predict as predict_mod
    from src.data.io_utils import StoreLockTimeoutError

    monkeypatch.setattr(predict_mod.settings, "PARQUET_DIR", tmp_path)
    target = tmp_path / "topk_decisions.parquet"
    before = None
    if target.exists():
        before = target.read_bytes()

    with (
        _hold_predict_sidecar(target, monkeypatch),
        pytest.raises(StoreLockTimeoutError),
    ):
        predict_mod.persist_topk_decision(pd.Timestamp("2026-09-10"), _sleeve_frame(["000001"]))

    if before is None:
        assert not target.exists()
    else:
        assert target.read_bytes() == before


def test_predict_no_decision_on_example_store(monkeypatch) -> None:
    from src.strategy import store

    monkeypatch.setattr(store, "strategy_values", lambda: store.load_strategy_values(store.EXAMPLE_STORE_ROOT))
    failures: list[Exception] = []
    out = predict.run_topk_ranker_sleeve(pd.Timestamp("2026-09-09"), on_failure=failures.append)
    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], store.StrategyStoreError)


def test_run_topk_ranker_sleeve_requires_certified_top_k(monkeypatch) -> None:
    """A bundle without its certified top_k never falls back to a code default."""
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(thf.TOPK_FEATURE_COLS_V2))
    bundle.pop("top_k", None)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", lambda _d: hist)
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1
    assert "top_k" in str(failures[0])


def _core_history(symbols: list[str]) -> pd.DataFrame:
    from src.ml.pit_core_features import CORE_HISTORY_COLUMNS

    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2026-06-01", periods=60)
    index = pd.DataFrame(
        {
            "date": dates,
            "kospi_pct": rng.normal(0, 0.01, len(dates)),
            "kosdaq_pct": rng.normal(0, 0.01, len(dates)),
            "v_kospi": 20 + rng.normal(0, 1, len(dates)),
        }
    )
    frames = []
    for symbol in symbols:
        close = 10_000 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        frames.append(
            index.assign(
                symbol=symbol,
                close=close,
                prev_close=np.concatenate([[close[0]], close[:-1]]),
                trade_value_100m=rng.uniform(50, 500, len(dates)),
                market_cap_100m=rng.uniform(1000, 5000, len(dates)),
            )
        )
    return pd.concat(frames, ignore_index=True)[list(CORE_HISTORY_COLUMNS)]


def _pool_bars(symbols: list[str], *, unverified: tuple[str, ...] = ()) -> pd.DataFrame:
    from src.daily.decision_bars import DECISION_BARS_COLUMNS

    rng = np.random.default_rng(13)
    end = np.arange(541, 921)
    frames = []
    for symbol in symbols:
        close = 10_000 + np.cumsum(rng.integers(-20, 21, size=len(end)))
        accepted = symbol not in unverified
        frames.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "end_min": end,
                    "open": close,
                    "high": close + 10,
                    "low": close - 10,
                    "close": close,
                    "volume": rng.integers(1, 1000, size=len(end)).astype(float),
                    "vendor": "kiwoom",
                    "fetched_at": pd.Timestamp("2026-09-09 15:21", tz="Asia/Seoul"),
                    "volume_ratio": 1.0 if accepted else 1.4,
                    "accepted": accepted,
                }
            )[list(DECISION_BARS_COLUMNS)]
        )
    return pd.concat(frames, ignore_index=True)


def _core_sleeve_patches(monkeypatch, *, fetch, persist=None):
    import src.daily.decision_bars as decision_bars
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from src.ml.topk_contract import PIT_CORE_FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(PIT_CORE_FEATURE_COLS))
    bundle["top_k"] = 3
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    from src.ml.pit_core_features import CORE_HISTORY_COLUMNS

    def _load(_d, *, columns=None, **_kw):
        if tuple(columns or ()) == CORE_HISTORY_COLUMNS:
            return _core_history(wide["종목코드"].tolist())
        return hist

    monkeypatch.setattr(thf, "load_serving_price_history", _load)
    monkeypatch.setattr(predict_mod, "fetch_pool_decision_bars", fetch)
    monkeypatch.setattr(decision_bars, "persist_decision_bars", persist or (lambda *_a, **_k: None))
    return predict_mod, wide, decision


def test_run_topk_ranker_sleeve_core_bundle_fetches_bars_and_attaches_features(monkeypatch) -> None:
    import src.ml.topk_contract as contract

    fetched = []

    def _fetch(symbols, d, reference_volume):
        fetched.append((list(symbols), d, dict(reference_volume)))
        return _pool_bars(symbols)

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=_fetch)
    seen = {}
    real_select = contract.select_topk_equal_weight

    def _spy_select(features_df, bundle, *, top_k):
        seen["columns"] = list(features_df.columns)
        return real_select(features_df, bundle, top_k=top_k)

    monkeypatch.setattr(contract, "select_topk_equal_weight", _spy_select)

    out = predict_mod.run_topk_ranker_sleeve(decision)

    expected_reference = dict(zip(wide["종목코드"].astype(str), wide["거래량"].astype(float), strict=True))
    assert fetched == [(wide["종목코드"].astype(str).tolist(), decision, expected_reference)]
    assert set(contract.PIT_CORE_EXTRA_FEATURE_COLS) <= set(seen["columns"])
    assert len(out) == 3


def test_run_topk_ranker_sleeve_core_bundle_low_bar_coverage_is_no_decision(monkeypatch) -> None:
    from src.daily.decision_bars import DECISION_BARS_COLUMNS

    predict_mod, _wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda _symbols, _d, _ref: pd.DataFrame(columns=list(DECISION_BARS_COLUMNS)),
    )
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)


def test_run_topk_ranker_sleeve_base_bundle_never_fetches_bars(monkeypatch) -> None:
    import src.daily.predict as predict_mod
    import src.ml.topk_history_features as thf
    from src.ml.topk_contract import FEATURE_COLS
    from tests.unit.serving.realtime.fixtures import build_fixed_serving_bundle

    wide, _hist, decision = _sleeve_wide_and_history()
    bundle = build_fixed_serving_bundle(list(FEATURE_COLS))
    bundle["top_k"] = 3

    def _must_not_fetch(_symbols, _d, _ref):
        raise AssertionError("base bundle must not fetch decision bars")

    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "load_model_bundle", lambda import_dir=None: bundle)
    monkeypatch.setattr(thf, "load_serving_price_history", lambda _d, **_kw: pytest.fail("no history read"))
    monkeypatch.setattr(predict_mod, "fetch_pool_decision_bars", _must_not_fetch)

    out = predict_mod.run_topk_ranker_sleeve(decision)

    assert len(out) == 3


def test_run_topk_ranker_sleeve_persist_failure_does_not_block_decision(monkeypatch) -> None:
    def _broken_persist(*_a, **_k):
        raise OSError("disk full")

    predict_mod, _wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda symbols, _d, _ref: _pool_bars(symbols),
        persist=_broken_persist,
    )

    out = predict_mod.run_topk_ranker_sleeve(decision)

    assert len(out) == 3


def test_fetch_pool_decision_bars_runs_fetch_over_one_session(monkeypatch) -> None:
    import src.daily.decision_bars as decision_bars
    import src.daily.predict as predict_mod

    client = object()
    recorded = {}

    async def _fake_fetch(c, session, symbols, d, *, reference_volume):
        recorded.update(client=c, session=session, symbols=list(symbols), decision=d, reference=reference_volume)
        return _pool_bars(list(symbols))

    monkeypatch.setattr(decision_bars, "build_decision_bars_clients", lambda: client)
    monkeypatch.setattr(decision_bars, "fetch_decision_bars", _fake_fetch)
    decision = pd.Timestamp("2026-09-09")

    out = predict_mod.fetch_pool_decision_bars(["000001", "000002"], decision, {"000001": 1.0e6})

    assert recorded["client"] is client
    assert recorded["symbols"] == ["000001", "000002"]
    assert recorded["decision"] == decision
    assert recorded["reference"] == {"000001": 1.0e6}
    assert set(out["symbol"]) == {"000001", "000002"}


def test_run_topk_ranker_sleeve_persists_rejected_bars(monkeypatch) -> None:
    persisted = []

    def _fetch(symbols, _d, _ref):
        return _pool_bars(symbols, unverified=("000002",))

    predict_mod, _wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=_fetch,
        persist=lambda _d, bars, **_k: persisted.append(bars.copy()),
    )

    predict_mod.run_topk_ranker_sleeve(decision)

    assert len(persisted) == 1
    assert (~persisted[0]["accepted"]).any()
    assert set(persisted[0].loc[~persisted[0]["accepted"], "symbol"]) == {"000002"}


def _six_admitted_wide(monkeypatch, wide: pd.DataFrame) -> pd.DataFrame:
    import src.daily.predict as predict_mod

    extra = []
    for code in ("000005", "000006", "000007"):
        row = wide.iloc[[0]].copy()
        row["종목코드"] = code
        row["종목명"] = code
        row["거래량"] = 900_000 + int(code[-1]) * 10_000
        row["admitted"] = True
        extra.append(row)
    extended = pd.concat([wide[wide["admitted"]], *extra], ignore_index=True)
    monkeypatch.setattr(predict_mod, "restrict_to_rank_pool", lambda w, _d: w.reset_index(drop=True))
    return extended


def test_run_topk_ranker_sleeve_never_selects_unverified_symbol(monkeypatch) -> None:
    import src.ml.topk_contract as contract

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    first = predict_mod.run_topk_ranker_sleeve(decision)
    assert len(first) == 3
    unverified = first["symbol"].iloc[0]

    seen = {}
    real_select = contract.select_topk_equal_weight

    def _spy_select(features_df, bundle, *, top_k):
        seen["features"] = features_df.copy()
        return real_select(features_df, bundle, top_k=top_k)

    monkeypatch.setattr(contract, "select_topk_equal_weight", _spy_select)
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=(unverified,)),
    )

    out = predict_mod.run_topk_ranker_sleeve(decision)

    assert unverified not in set(out["symbol"])
    row = seen["features"].loc[seen["features"]["symbol"] == unverified].iloc[0]
    assert not row["decision_bar_accepted"]
    assert np.isnan(row["x_r30"])
    assert not row["admitted"]


def test_run_topk_ranker_sleeve_empty_picks_with_capture_metadata_does_not_raise(monkeypatch) -> None:
    import pandas as pd

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    stamped = extended.assign(
        admitted=[True, True, False, False, False, False],
        capture_run_id="run-1",
        cohort_id="cohort-1",
        feature_available_timestamp=pd.Timestamp("2026-09-09 15:20", tz="Asia/Seoul"),
    )
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: stamped)
    pools: list[pd.DataFrame] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_rank_pool=pools.append)

    assert out.empty
    assert len(pools) == 1
    assert set(pools[0]["capture_run_id"]) == {"run-1"}
    assert set(pools[0]["cohort_id"]) == {"cohort-1"}


def test_run_topk_ranker_sleeve_never_selects_name_without_path_features(monkeypatch) -> None:
    import pandas as pd

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    baseline = predict_mod.run_topk_ranker_sleeve(decision)
    short = baseline["symbol"].iloc[0]

    def _fetch_with_short_bars(symbols, _d, _r):
        bars = _pool_bars(list(symbols))
        keep = (bars["symbol"] != short) | (bars["end_min"] <= 550)
        return bars[keep].reset_index(drop=True)

    monkeypatch.setattr(predict_mod, "fetch_pool_decision_bars", _fetch_with_short_bars)

    out = predict_mod.run_topk_ranker_sleeve(decision)

    assert len(out) == 3
    assert short not in set(out["symbol"])


def test_run_topk_ranker_sleeve_low_verified_coverage_is_no_decision(monkeypatch) -> None:
    predict_mod, wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=tuple(list(symbols)[1:])),
    )
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)


def test_run_topk_ranker_sleeve_empty_fetch_does_not_overwrite_evidence(monkeypatch) -> None:
    from src.daily.decision_bars import _empty_frame

    persisted = []
    predict_mod, _wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda _symbols, _d, _ref: _empty_frame(),
        persist=lambda _d, bars, **_k: persisted.append(bars),
    )
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert persisted == []
    assert out.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)


def _gate_picks(n: int) -> pd.DataFrame:
    codes = ["000001", "000002", "000003", "000004"][:n]
    return pd.DataFrame({"symbol": codes, "name": codes, "pred": [0.02] * n, "allocation": [1 / n] * n})

def _gate_sleeve(monkeypatch, picks: pd.DataFrame, stats=(), pools=()) -> tuple[Mock, Mock]:
    import src.daily.predict as predict_mod

    def _sleeve(_d, *, on_failure=None, on_rank_pool=None, on_gate_stats=None):
        for item in stats:
            on_gate_stats(item)
        for pool in pools:
            on_rank_pool(pool)
        return picks

    persist_topk = Mock(return_value=len(picks))
    persist_rank = Mock()
    monkeypatch.setattr(predict_mod, "run_topk_ranker_sleeve", _sleeve)
    monkeypatch.setattr(predict_mod, "persist_topk_decision", persist_topk)
    monkeypatch.setattr(predict_mod, "persist_rank_pool_predictions", persist_rank)
    monkeypatch.setattr(predict_mod, "resolve_code_commit", lambda: "test-commit")
    monkeypatch.setattr(predict_mod, "print_table", Mock())
    return persist_topk, persist_rank

def _run_gate_decision(recorder: Mock) -> None:
    import src.daily.predict as predict_mod

    predict_mod.run_automated_topk_decision(
        pd.Timestamp("2026-09-14"), record_fn=recorder, trading_day_fn=lambda _d: True
    )

def test_degraded_when_acceptance_below_threshold(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    persist_topk, _ = _gate_sleeve(
        monkeypatch, _gate_picks(3), stats=[DecisionBarsGateStats(requested=64, accepted=60, excluded_admitted=0, top_k=3)]
    )
    recorder = Mock()

    _run_gate_decision(recorder)

    persist_topk.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("DEGRADED",)
    assert kwargs["reason"] == "decision_bars_acceptance:60of64"
    assert kwargs["metrics"] == {
        "n_picks": 3,
        "accepted": 60,
        "requested": 64,
        "excluded_admitted": 0,
        "masked_admitted": 0,
        "masked_picks": 0,
    }

def test_degraded_when_picks_short_with_exclusions(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    persist_topk, _ = _gate_sleeve(
        monkeypatch, _gate_picks(2), stats=[DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=4, top_k=3)]
    )
    recorder = Mock()

    _run_gate_decision(recorder)

    persist_topk.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("DEGRADED",)
    assert kwargs["reason"] == "picks_short:2of3_excluded:4"

def test_empty_sleeve_with_exclusions_is_degraded(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    stats = [DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=4, top_k=3)]
    pool = pd.DataFrame({"symbol": ["000001"], "pred": [0.01]})
    persist_topk, persist_rank = _gate_sleeve(monkeypatch, pd.DataFrame(), stats=stats, pools=[pool])
    recorder = Mock()

    _run_gate_decision(recorder)

    persist_topk.assert_not_called()
    persist_rank.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("DEGRADED",)
    assert kwargs["reason"] == "admitted_below_top_k;picks_short:0of3_excluded:4"

def test_healthy_gate_stays_ok(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    _gate_sleeve(
        monkeypatch, _gate_picks(3), stats=[DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=0, top_k=3)]
    )
    recorder = Mock()

    _run_gate_decision(recorder)

    args, kwargs = recorder.call_args
    assert args == ("OK",)
    assert kwargs == {"run_date": "2026-09-14", "reason": "", "metrics": {"n_picks": 3}}

def test_short_picks_without_exclusions_stay_ok(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    healthy = DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=0, top_k=3)
    _gate_sleeve(monkeypatch, _gate_picks(2), stats=[healthy])
    recorder = Mock()
    _run_gate_decision(recorder)
    assert recorder.call_args.args == ("OK",)
    assert recorder.call_args.kwargs["reason"] == ""

    _gate_sleeve(monkeypatch, pd.DataFrame(), stats=[healthy])
    empty_recorder = Mock()
    _run_gate_decision(empty_recorder)
    assert empty_recorder.call_args.args == ("OK",)
    assert empty_recorder.call_args.kwargs["reason"] == "admitted_below_top_k"

def test_no_decision_paths_do_not_report_gate_stats(monkeypatch) -> None:
    import src.daily.predict as predict_mod

    def _missing(import_dir=None):
        raise FileNotFoundError("model artifact bundle not found")

    wide = pd.DataFrame({"종목코드": ["000001"], "종목명": ["AAA"], "admitted": [True]})
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: wide)
    monkeypatch.setattr(predict_mod, "restrict_to_rank_pool", lambda w, _d: w)
    monkeypatch.setattr(predict_mod, "load_model_bundle", _missing)
    gate_callback = Mock()
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(
        pd.Timestamp("2026-09-09"), on_failure=failures.append, on_gate_stats=gate_callback
    )

    assert out.empty and len(failures) == 1
    gate_callback.assert_not_called()

def test_run_topk_ranker_sleeve_reports_gate_counts(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    unverified = predict_mod.run_topk_ranker_sleeve(decision)["symbol"].iloc[0]
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=(unverified,)),
    )
    stats: list[DecisionBarsGateStats] = []

    predict_mod.run_topk_ranker_sleeve(decision, on_gate_stats=stats.append)

    assert len(stats) == 1
    assert (stats[0].requested, stats[0].accepted, stats[0].excluded_admitted) == (len(extended), len(extended) - 1, 1)
    assert stats[0].top_k == 3

def test_degraded_reason_threshold_boundary() -> None:
    from src.daily.predict import DecisionBarsGateStats, degraded_reason

    assert degraded_reason(DecisionBarsGateStats(requested=100, accepted=98, excluded_admitted=0, top_k=3), 3) is None
    assert (
        degraded_reason(DecisionBarsGateStats(requested=100, accepted=97, excluded_admitted=0, top_k=3), 3)
        == "decision_bars_acceptance:97of100"
    )

@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan"), float("inf")])
def test_config_rejects_bad_acceptance_threshold(bad) -> None:
    from src.daily.decision_bars import DecisionBarsConfig

    with pytest.raises(ValueError, match="acceptance_alert_min"):
        DecisionBarsConfig(acceptance_alert_min=bad)


def _masked_bundle(predict_mod, monkeypatch, share: float = 0.62, now_hhmmss: str = "152200") -> dict:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.ml.topk_contract import PIT_CORE_PATH_NAN_SHARE_KEY

    fixed = datetime.strptime(f"2026-12-02 {now_hhmmss}", "%Y-%m-%d %H%M%S").replace(tzinfo=ZoneInfo("Asia/Seoul"))
    monkeypatch.setattr(predict_mod, "_kst_now", lambda: fixed)
    bundle = predict_mod.load_model_bundle(import_dir=None)
    bundle[PIT_CORE_PATH_NAN_SHARE_KEY] = share
    return bundle


def test_sleeve_masks_rejected_name_instead_of_excluding(monkeypatch) -> None:
    import src.ml.topk_contract as contract
    from src.ml.pit_core_features import PIT_CORE_PATH_FEATURES

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    _masked_bundle(predict_mod, monkeypatch)
    unverified = str(extended.loc[extended["admitted"], "종목코드"].iloc[0])
    seen = {}
    real_select = contract.select_topk_equal_weight

    def _spy_select(features_df, bundle, *, top_k):
        seen["features"] = features_df.copy()
        return real_select(features_df, bundle, top_k=top_k)

    monkeypatch.setattr(contract, "select_topk_equal_weight", _spy_select)
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=(unverified,)),
    )

    out = predict_mod.run_topk_ranker_sleeve(decision)

    assert len(out) == 3
    feats = seen["features"]
    row = feats.loc[feats["symbol"] == unverified].iloc[0]
    assert bool(row["admitted"]) and bool(row["path_masked"])
    assert row[list(PIT_CORE_PATH_FEATURES)].isna().all()
    others = feats.loc[feats["symbol"] != unverified]
    assert others["admitted"].all()
    assert not others["path_masked"].any()
    assert np.isfinite(others[list(PIT_CORE_PATH_FEATURES)].to_numpy(dtype=float)).all()


def test_sleeve_masks_whole_path_vector_when_accepted_name_has_partial_path(monkeypatch) -> None:
    import src.ml.topk_contract as contract
    import src.serving.realtime.features as serving_features
    from src.ml.pit_core_features import PIT_CORE_PATH_FEATURES

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    _masked_bundle(predict_mod, monkeypatch)
    partial = str(extended.loc[extended["admitted"], "종목코드"].iloc[0])
    real_path = serving_features.path_features

    def _partial_path(bars):
        out = real_path(bars)
        out.loc[out["symbol"] == partial, "x_rv_late"] = np.nan
        return out

    monkeypatch.setattr(serving_features, "path_features", _partial_path)
    seen = {}
    real_select = contract.select_topk_equal_weight

    def _spy_select(features_df, bundle, *, top_k):
        seen["features"] = features_df.copy()
        return real_select(features_df, bundle, top_k=top_k)

    monkeypatch.setattr(contract, "select_topk_equal_weight", _spy_select)

    predict_mod.run_topk_ranker_sleeve(decision)

    feats = seen["features"]
    row = feats.loc[feats["symbol"] == partial].iloc[0]
    assert bool(row["path_masked"]) and bool(row["admitted"])
    assert row[list(PIT_CORE_PATH_FEATURES)].isna().all()


def test_sleeve_masked_row_reaches_model_with_nan_path(monkeypatch) -> None:
    from src.ml.pit_core_features import PIT_CORE_PATH_FEATURES

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    bundle = _masked_bundle(predict_mod, monkeypatch)
    unverified = str(extended.loc[extended["admitted"], "종목코드"].iloc[0])
    model = bundle["return_model"]
    seen: list[pd.DataFrame] = []

    class _Spy:
        def predict(self, features):
            seen.append(features.copy())
            return model.predict(features)

    bundle["return_model"] = _Spy()
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=(unverified,)),
    )
    codes = extended["종목코드"].astype(str).tolist()

    predict_mod.run_topk_ranker_sleeve(decision)

    scored = seen[0]
    nan_rows = scored[list(PIT_CORE_PATH_FEATURES)].isna().all(axis=1)
    assert int(nan_rows.sum()) == 1
    assert codes.index(unverified) == int(scored.index[nan_rows][0])


def test_kst_now_is_aware_seoul_time() -> None:
    import src.daily.predict as predict_mod

    now = predict_mod._kst_now()

    assert now.utcoffset().total_seconds() == 9 * 3600


def test_sleeve_late_rerun_does_not_mask_after_order_entry_deadline(monkeypatch) -> None:
    predict_mod, wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=tuple(symbols)),
    )
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    _masked_bundle(predict_mod, monkeypatch, now_hhmmss="152801")
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert out.empty
    assert len(failures) == 1


def test_sleeve_masking_tolerates_missing_admitted_flag(monkeypatch) -> None:
    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide).astype({"admitted": "object"})
    extended.loc[extended.index[-1], "admitted"] = pd.NA
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    _masked_bundle(predict_mod, monkeypatch)
    failures: list[Exception] = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert failures == []
    assert len(out) == 3


def test_sleeve_whole_pool_bar_failure_still_decides_when_masking_allowed(monkeypatch) -> None:
    predict_mod, wide, decision = _core_sleeve_patches(
        monkeypatch,
        fetch=lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=tuple(symbols)),
    )
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    _masked_bundle(predict_mod, monkeypatch)
    failures: list[Exception] = []
    stats: list = []

    out = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append, on_gate_stats=stats.append)

    assert failures == []
    assert len(out) == 3
    assert out["path_masked"].all()
    assert len(stats) == 1
    assert stats[0].masked_picks == 3
    assert stats[0].accepted == 0


def test_sleeve_without_key_keeps_exclusion_and_coverage_raise(monkeypatch) -> None:
    from src.ml.topk_contract import PIT_CORE_PATH_NAN_SHARE_KEY

    predict_mod, wide, decision = _core_sleeve_patches(monkeypatch, fetch=lambda s, _d, _r: _pool_bars(s))
    extended = _six_admitted_wide(monkeypatch, wide)
    monkeypatch.setattr(predict_mod, "load_daily_snapshot", lambda _d, **_kw: extended)
    bundle = predict_mod.load_model_bundle(import_dir=None)
    assert PIT_CORE_PATH_NAN_SHARE_KEY not in bundle
    unverified = str(extended.loc[extended["admitted"], "종목코드"].iloc[0])
    stats: list = []
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=(unverified,)),
    )

    out = predict_mod.run_topk_ranker_sleeve(decision, on_gate_stats=stats.append)

    assert len(out) == 3
    assert unverified not in set(out["symbol"])
    assert not out["path_masked"].any()
    assert stats[0].excluded_admitted == 1
    assert stats[0].masked_picks == 0

    failures: list[Exception] = []
    monkeypatch.setattr(
        predict_mod,
        "fetch_pool_decision_bars",
        lambda symbols, _d, _ref: _pool_bars(list(symbols), unverified=tuple(symbols)),
    )
    empty = predict_mod.run_topk_ranker_sleeve(decision, on_failure=failures.append)

    assert empty.empty
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)


def test_degraded_reason_reports_masked_picks() -> None:
    from src.daily.predict import DecisionBarsGateStats, degraded_reason

    masked = DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=0, top_k=3, masked_picks=1)
    assert degraded_reason(masked, 3) == "picks_path_masked:1of3"
    clean = DecisionBarsGateStats(requested=64, accepted=64, excluded_admitted=0, top_k=3, masked_picks=0)
    assert degraded_reason(clean, 3) is None


def test_masked_decision_records_degraded_outcome(monkeypatch) -> None:
    from src.daily.predict import DecisionBarsGateStats

    persist_topk, _ = _gate_sleeve(
        monkeypatch,
        _gate_picks(3),
        stats=[
            DecisionBarsGateStats(
                requested=6, accepted=0, excluded_admitted=0, top_k=3, masked_admitted=6, masked_picks=3
            )
        ],
    )
    recorder = Mock()

    _run_gate_decision(recorder)

    persist_topk.assert_called_once()
    args, kwargs = recorder.call_args
    assert args == ("DEGRADED",)
    assert kwargs["reason"] == "decision_bars_acceptance:0of6;picks_path_masked:3of3"
    assert kwargs["metrics"]["masked_picks"] == 3
    assert kwargs["metrics"]["masked_admitted"] == 6
