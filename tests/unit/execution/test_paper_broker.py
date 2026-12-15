from __future__ import annotations


def test_decide_fill_buy_limit_and_market_paths() -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperOrder, decide_fill

    placed = pd.Timestamp("2026-09-10 15:19:00", tz="Asia/Seoul")
    limit_order = PaperOrder(
        order_id="o1", decision_date="2026-09-10", symbol="005930", side="buy",
        qty=10, limit_price=70_000, placed_at=placed, reason="entry",
    )

    # When: 지정가보다 비싼 프린트 -> 미체결
    assert decide_fill(limit_order, 70_100, placed + pd.Timedelta(seconds=1)) is None

    # When: 지정가 이하 프린트 -> 체결, 체결가는 원시 프린트 그대로(수수료 미가산)
    fill = decide_fill(limit_order, 69_900, placed + pd.Timedelta(seconds=2))
    assert fill is not None
    assert fill.fill_price == 69_900
    assert fill.order_id == "o1"
    assert fill.qty == 10

    # And: 시장가 등가(limit_price=None)는 첫 프린트에 즉시 체결
    mkt_order = PaperOrder(
        order_id="o2", decision_date="2026-09-10", symbol="005930", side="buy",
        qty=10, limit_price=None, placed_at=placed, reason="entry",
    )
    mkt_fill = decide_fill(mkt_order, 71_500, placed + pd.Timedelta(seconds=1))
    assert mkt_fill is not None
    assert mkt_fill.fill_price == 71_500


def test_decide_fill_sell_take_profit_threshold() -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperOrder, decide_fill

    placed = pd.Timestamp("2026-09-11 09:00:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="s1", decision_date="2026-09-10", symbol="005930", side="sell",
        qty=10, limit_price=73_500, placed_at=placed, reason="take_profit",
    )

    # When: 지정가 미만 -> 미체결
    assert decide_fill(order, 73_400, placed + pd.Timedelta(seconds=1)) is None

    # When: 지정가 이상 -> 체결
    fill = decide_fill(order, 73_600, placed + pd.Timedelta(seconds=5))
    assert fill is not None
    assert fill.fill_price == 73_600
    assert fill.side == "sell"


def test_decide_fill_rejects_print_before_order_placement() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperOrder, decide_fill

    placed = pd.Timestamp("2026-09-10 15:19:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="o1", decision_date="2026-09-10", symbol="005930", side="buy",
        qty=10, limit_price=None, placed_at=placed, reason="entry",
    )

    # When / Then: 주문보다 이른 프린트는 fail-closed
    with pytest.raises(ValueError, match="placed_at"):
        decide_fill(order, 70_000, placed - pd.Timedelta(seconds=1))


def test_paper_ledger_records_and_rejects_unknown_kind(tmp_path) -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When: fills 기록
    n = ledger.record(
        [{"order_id": "o1", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000}],
        kind="fills",
    )
    assert n == 1
    assert (tmp_path / "fills.parquet").exists()

    # And: 같은 order_id 재기록은 append-only 계약 위반으로 거부되고 파일은 그대로다
    before = (tmp_path / "fills.parquet").read_bytes()
    with pytest.raises(ValueError, match="already stored"):
        ledger.record(
            [{"order_id": "o1", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000}],
            kind="fills",
        )
    assert (tmp_path / "fills.parquet").read_bytes() == before

    # And: 알 수 없는 kind는 fail-closed
    with pytest.raises(ValueError, match="kind"):
        ledger.record([{"order_id": "x"}], kind="positions")


def test_paper_ledger_record_no_decision_is_explicit(tmp_path) -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When
    n = ledger.record_no_decision("2026-09-10", reason="admitted_below_top_k")

    # Then: 침묵이 아니라 행으로 남는다
    assert n == 1
    df = pd.read_parquet(tmp_path / "decisions.parquet")
    assert len(df) == 1
    assert df.iloc[0]["decision_date"] == "2026-09-10"
    assert df.iloc[0]["symbol"] == ""
    assert df.iloc[0]["reason"] == "admitted_below_top_k"


def test_build_auction_fill_confirms_only_when_close_confirmed() -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperOrder, build_auction_fill

    placed_at = pd.Timestamp("2026-09-10 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="2026-09-10:005930:entry", decision_date="2026-09-10", symbol="005930",
        side="buy", qty=10, limit_price=None, placed_at=placed_at, reason="entry",
    )

    # Given: 미확정 행
    unconfirmed = {"종가_확정": False, "종가": 70_000, "execution_timestamp": placed_at + pd.Timedelta(minutes=11)}
    assert build_auction_fill(order, unconfirmed) is None

    # When: 확정 행
    confirmed = {"종가_확정": True, "종가": 70_500, "execution_timestamp": placed_at + pd.Timedelta(minutes=11)}
    fill = build_auction_fill(order, confirmed)

    # Then: 확정 종가 그대로 체결
    assert fill is not None
    assert fill.fill_price == 70_500
    assert fill.trigger == "auction_close"
    assert fill.symbol == "005930"


def test_build_auction_fill_treats_nan_confirmation_as_unconfirmed() -> None:
    import math

    import pandas as pd

    from src.execution.paper_broker import PaperOrder, build_auction_fill

    placed_at = pd.Timestamp("2026-09-10 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="2026-09-10:005930:entry", decision_date="2026-09-10", symbol="005930",
        side="buy", qty=10, limit_price=None, placed_at=placed_at, reason="entry",
    )

    # Given: fetch_archive_snapshot이 실제로 반환하는 float64 컬럼 형태
    # (bool True/False가 NaN 혼재 컬럼에서 1.0/0.0/NaN으로 업캐스트됨).
    # not float('nan')은 False라 NaN이 확정으로 오판될 수 있는 함정 케이스.
    row = {"종가_확정": math.nan, "종가": 70_500, "execution_timestamp": placed_at + pd.Timedelta(minutes=11)}

    # When / Then: 확정 여부 불명은 미확정과 동일하게 취급되어 체결하지 않는다
    assert build_auction_fill(order, row) is None


def test_build_auction_fill_rejects_lookahead_and_nonpositive_price() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperOrder, build_auction_fill

    placed_at = pd.Timestamp("2026-09-10 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="o1", decision_date="2026-09-10", symbol="005930",
        side="buy", qty=10, limit_price=None, placed_at=placed_at, reason="entry",
    )

    # When / Then: 확정시각이 주문시각보다 이르면 룩어헤드 금지 위반
    stale = {"종가_확정": True, "종가": 70_000, "execution_timestamp": placed_at - pd.Timedelta(seconds=1)}
    with pytest.raises(ValueError, match="placed_at"):
        build_auction_fill(order, stale)

    # And: 종가<=0은 거부
    zero_price = {"종가_확정": True, "종가": 0, "execution_timestamp": placed_at + pd.Timedelta(minutes=10)}
    with pytest.raises(ValueError, match="종가"):
        build_auction_fill(order, zero_price)


def test_order_record_carries_terminal_status_and_rejects_unknown() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import ORDER_STATUS_FILLED, ORDER_STATUSES, PaperOrder, order_record

    # Given
    placed = pd.Timestamp("2026-09-15 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="2026-09-15:005930:entry", decision_date="2026-09-15", symbol="005930",
        side="buy", qty=35, limit_price=None, placed_at=placed, reason="entry",
    )

    # When
    row = order_record(order, ORDER_STATUS_FILLED)

    # Then
    assert row["order_id"] == "2026-09-15:005930:entry"
    assert row["decision_date"] == "2026-09-15"
    assert row["symbol"] == "005930"
    assert row["side"] == "buy"
    assert row["qty"] == 35
    assert row["limit_price"] is None
    assert row["placed_at"] == placed
    assert row["reason"] == "entry"
    assert row["status"] == "FILLED"
    assert pd.Timestamp(row["recorded_at"]).tzinfo is not None
    assert set(ORDER_STATUSES) == {"FILLED", "UNCONFIRMED", "NO_SNAPSHOT_ROW", "ZERO_QTY", "UNFILLED", "MISSED_AUCTION", "INSUFFICIENT_CASH"}

    # And: 미정의 상태는 거부
    with pytest.raises(ValueError, match="status"):
        order_record(order, "PARTIAL")


def test_order_record_carries_entry_order_id_link() -> None:
    import pandas as pd

    from src.execution.paper_broker import ORDER_STATUS_UNFILLED, PaperOrder, order_record

    placed = pd.Timestamp("2026-09-11 09:00:00", tz="Asia/Seoul")
    # Given: 청산 주문은 원 진입 주문을 참조하고 진입 주문은 참조가 없다
    exit_order = PaperOrder(
        order_id="2026-09-10:005930:entry:exit:2026-09-11", decision_date="2026-09-11", symbol="005930",
        side="sell", qty=10, limit_price=73_500, placed_at=placed, reason="take_profit",
        entry_order_id="2026-09-10:005930:entry",
    )
    entry_order = PaperOrder(
        order_id="2026-09-11:005930:entry", decision_date="2026-09-11", symbol="005930",
        side="buy", qty=10, limit_price=None, placed_at=placed, reason="entry",
    )

    # When
    exit_row = order_record(exit_order, ORDER_STATUS_UNFILLED)
    entry_row = order_record(entry_order, ORDER_STATUS_UNFILLED)

    # Then
    assert exit_row["entry_order_id"] == "2026-09-10:005930:entry"
    assert entry_row["entry_order_id"] is None
    assert entry_order.entry_order_id is None


def test_build_round_trips_pairs_by_entry_link_and_applies_explicit_costs() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import ROUND_TRIP_COLUMNS, build_round_trips

    kst = "Asia/Seoul"
    # Given: 같은 종목 두 로트가 동시에 열려 있고, 매도는 기록순이 진입순과 반대다(FIFO였다면 오페어링)
    fills = pd.DataFrame([
        {"order_id": "2026-09-10:005930:entry", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
         "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst), "decision_date": "2026-09-10", "trigger": "auction_close",
         "entry_order_id": None},
        {"order_id": "2026-09-11:005930:entry", "symbol": "005930", "side": "buy", "qty": 12, "fill_price": 71_000,
         "filled_at": pd.Timestamp("2026-09-11 15:30:20", tz=kst), "decision_date": "2026-09-11", "trigger": "auction_close",
         "entry_order_id": None},
        {"order_id": "2026-09-11:005930:entry:exit:2026-09-12", "symbol": "005930", "side": "sell", "qty": 12, "fill_price": 74_600,
         "filled_at": pd.Timestamp("2026-09-12 10:00:00", tz=kst), "decision_date": "2026-09-12", "trigger": "limit",
         "entry_order_id": "2026-09-11:005930:entry"},
        {"order_id": "2026-09-10:005930:entry:exit:2026-09-11", "symbol": "005930", "side": "sell", "qty": 10, "fill_price": 73_600,
         "filled_at": pd.Timestamp("2026-09-12 10:05:00", tz=kst), "decision_date": "2026-09-12", "trigger": "limit",
         "entry_order_id": "2026-09-10:005930:entry"},
    ])

    # When
    trips = build_round_trips(fills)

    # Then: 매도 기록순으로 행이 나오고 각 매도는 자신이 참조한 로트와 짝지어진다
    assert list(trips.columns) == list(ROUND_TRIP_COLUMNS)
    assert trips["entry_order_id"].tolist() == ["2026-09-11:005930:entry", "2026-09-10:005930:entry"]
    assert trips["qty"].astype(int).tolist() == [12, 10]
    second_lot, first_lot = trips.iloc[0], trips.iloc[1]
    assert int(second_lot["buy_fee"]) == 31
    assert int(second_lot["sell_fee"]) == 32
    assert int(second_lot["sell_tax"]) == 1_790
    assert int(second_lot["cost"]) == 1_853
    assert int(second_lot["gross_pnl"]) == 43_200
    assert int(second_lot["net_pnl"]) == 41_347
    assert second_lot["decision_date"] == "2026-09-11"
    assert int(first_lot["cost"]) == 1_523
    assert int(first_lot["net_pnl"]) == 34_477
    assert first_lot["gross_ret"] == pytest.approx(73_600 / 70_000 - 1.0)
    assert first_lot["net_ret"] == pytest.approx(34_477 / 700_000)


def test_build_round_trips_fails_closed_on_inconsistent_ledger() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import ROUND_TRIP_COLUMNS, build_round_trips

    kst = "Asia/Seoul"
    buy = {"order_id": "b1", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
           "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst), "decision_date": "2026-09-10",
           "trigger": "auction_close", "entry_order_id": None}
    sell = {"order_id": "s1", "symbol": "005930", "side": "sell", "qty": 10, "fill_price": 73_600,
            "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst), "decision_date": "2026-09-11",
            "trigger": "limit", "entry_order_id": "b1"}

    # Then: 진입 참조 없는 매도
    with pytest.raises(ValueError, match="entry_order_id"):
        build_round_trips(pd.DataFrame([buy, {**sell, "entry_order_id": None}]))
    # Then: 존재하지 않는 진입 참조
    with pytest.raises(ValueError, match="unknown or closed entry"):
        build_round_trips(pd.DataFrame([buy, {**sell, "entry_order_id": "b9"}]))
    # Then: 같은 진입을 두 번 청산
    with pytest.raises(ValueError, match="unknown or closed entry"):
        build_round_trips(pd.DataFrame([buy, sell, {**sell, "order_id": "s2"}]))
    # Then: 수량 불일치(부분청산 미지원)
    with pytest.raises(ValueError, match="qty"):
        build_round_trips(pd.DataFrame([buy, {**sell, "qty": 4}]))
    # Then: 종목 불일치
    with pytest.raises(ValueError, match="symbol"):
        build_round_trips(pd.DataFrame([buy, {**sell, "symbol": "000660"}]))
    # Then: 청산 체결시각 없음(세율 기준일 불명)
    with pytest.raises(ValueError, match="filled_at"):
        build_round_trips(pd.DataFrame([buy, {**sell, "filled_at": pd.NaT}]))
    # Then: 미정의 side
    with pytest.raises(ValueError, match="side"):
        build_round_trips(pd.DataFrame([{**buy, "side": "short"}]))

    # And: 빈 원장/미청산만 있는 원장은 빈 프레임(스키마 유지)
    assert list(build_round_trips(pd.DataFrame()).columns) == list(ROUND_TRIP_COLUMNS)
    assert build_round_trips(pd.DataFrame([buy])).empty


def test_build_nav_snapshot_reconciles_accounting_identity() -> None:
    import pandas as pd

    from src.execution.paper_broker import NAV_COLUMNS, build_nav_snapshot

    kst = "Asia/Seoul"
    # Given: 청산 완료 1건 + 미청산 1건
    fills = pd.DataFrame([
        {"order_id": "2026-09-10:005930:entry", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
         "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst), "decision_date": "2026-09-10", "trigger": "auction_close",
         "entry_order_id": None},
        {"order_id": "2026-09-10:005930:entry:exit:2026-09-11", "symbol": "005930", "side": "sell", "qty": 10, "fill_price": 73_600,
         "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst), "decision_date": "2026-09-11", "trigger": "limit",
         "entry_order_id": "2026-09-10:005930:entry"},
        {"order_id": "2026-09-11:000660:entry", "symbol": "000660", "side": "buy", "qty": 5, "fill_price": 100_000,
         "filled_at": pd.Timestamp("2026-09-11 15:30:20", tz=kst), "decision_date": "2026-09-11", "trigger": "auction_close",
         "entry_order_id": None},
    ])

    # When
    nav = build_nav_snapshot(fills, seed_capital=10_000_000, as_of_date="2026-09-11")

    # Then
    assert list(nav.columns) == list(NAV_COLUMNS)
    assert len(nav) == 1
    row = nav.iloc[0]
    assert row["as_of_date"] == "2026-09-11"
    assert int(row["seed_capital"]) == 10_000_000
    assert int(row["cash"]) == 9_534_459
    assert int(row["open_cost_basis"]) == 500_000
    assert int(row["open_buy_fees"]) == 18
    assert int(row["realized_net_pnl"]) == 34_477
    assert int(row["cumulative_cost"]) == 1_541
    assert int(row["nav"]) == 10_034_459
    assert int(row["n_open_positions"]) == 1
    assert int(row["n_closed_trades"]) == 1
    # And: 회계 항등식(원 단위 오차 0)
    assert int(row["nav"]) == int(row["cash"]) + int(row["open_cost_basis"])
    assert int(row["nav"]) == 10_000_000 + int(row["realized_net_pnl"]) - int(row["open_buy_fees"])

    # And: 체결 없음 -> 현금=NAV=시드
    empty = build_nav_snapshot(pd.DataFrame(), seed_capital=10_000_000, as_of_date="2026-09-11").iloc[0]
    assert int(empty["cash"]) == 10_000_000
    assert int(empty["nav"]) == 10_000_000
    assert int(empty["n_open_positions"]) == 0


def test_carry_days_counts_only_trading_sessions_past_the_first_exit_session() -> None:
    import pandas as pd

    from src.execution.paper_broker import carry_days

    kst = "Asia/Seoul"

    def at(day: str) -> pd.Timestamp:
        return pd.Timestamp(f"{day} 15:30:35", tz=kst)

    # 다음 거래일 청산, 주말 통과, 대체공휴일(2026-10-05) 통과는 이월이 아니다
    assert carry_days(at("2026-09-28"), pd.Timestamp("2026-09-29 09:00", tz=kst)) == 0
    assert carry_days(at("2026-10-02"), pd.Timestamp("2026-10-06 09:00", tz=kst)) == 0
    # 거래일 하루/이틀 밀린 청산
    assert carry_days(at("2026-09-28"), pd.Timestamp("2026-09-30 09:00", tz=kst)) == 1
    assert carry_days(at("2026-09-28"), pd.Timestamp("2026-10-01 09:00", tz=kst)) == 2
    # 검증 범위(2026-09-25~) 밖의 날짜는 거래일로 세어 이월을 과소평가하지 않는다
    assert carry_days(at("2026-09-23"), pd.Timestamp("2026-09-28 09:00", tz=kst)) == 1


def test_build_round_trips_records_carry_days_for_a_slipped_exit() -> None:
    import pandas as pd

    from src.execution.paper_broker import build_round_trips

    kst = "Asia/Seoul"
    fills = pd.DataFrame([
        {"order_id": "2026-09-28:005930:entry", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
         "filled_at": pd.Timestamp("2026-09-28 15:30:20", tz=kst), "decision_date": "2026-09-28", "trigger": "auction_close",
         "entry_order_id": None},
        {"order_id": "2026-09-28:005930:entry:exit:2026-09-30", "symbol": "005930", "side": "sell", "qty": 10, "fill_price": 69_000,
         "filled_at": pd.Timestamp("2026-09-30 09:00:00", tz=kst), "decision_date": "2026-09-30", "trigger": "auction_open",
         "entry_order_id": "2026-09-28:005930:entry"},
    ])

    trips = build_round_trips(fills)

    assert int(trips.iloc[0]["carry_days"]) == 1


def _open_lot_fills():
    import pandas as pd

    kst = "Asia/Seoul"
    return pd.DataFrame([
        {"order_id": "2026-09-29:005930:entry", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
         "filled_at": pd.Timestamp("2026-09-29 15:30:20", tz=kst), "decision_date": "2026-09-29", "trigger": "auction_close",
         "entry_order_id": None},
        {"order_id": "2026-09-29:000660:entry", "symbol": "000660", "side": "buy", "qty": 5, "fill_price": 100_000,
         "filled_at": pd.Timestamp("2026-09-29 15:30:20", tz=kst), "decision_date": "2026-09-29", "trigger": "auction_close",
         "entry_order_id": None},
    ])


def test_nav_mtm_values_carried_lots_at_marks_and_keeps_cost_nav_unchanged() -> None:
    from src.execution.paper_broker import build_nav_snapshot

    fills = _open_lot_fills()

    marked = build_nav_snapshot(fills, 10_000_000, "2026-09-30", marks={"005930": 63_000, "000660": 104_000}).iloc[0]
    unmarked = build_nav_snapshot(fills, 10_000_000, "2026-09-30", marks=None).iloc[0]

    # 원가 NAV는 가격과 무관, 평가 NAV는 (63,000-70,000)*10 + (104,000-100,000)*5 = -50,000 만큼 다르다
    assert int(marked["nav"]) == int(unmarked["nav"])
    assert int(marked["open_market_value"]) == 63_000 * 10 + 104_000 * 5
    assert int(marked["nav_mtm"]) == int(marked["nav"]) - 50_000
    assert int(marked["n_open_unmarked"]) == 0
    # 평가가가 없으면 원가로 두되 결측을 숨기지 않는다
    assert int(unmarked["nav_mtm"]) == int(unmarked["nav"])
    assert int(unmarked["n_open_unmarked"]) == 2


def test_nav_mtm_treats_lots_filled_on_the_snapshot_date_as_marked_at_entry() -> None:
    from src.execution.paper_broker import build_nav_snapshot

    row = build_nav_snapshot(_open_lot_fills(), 10_000_000, "2026-09-29", marks=None).iloc[0]

    assert int(row["n_open_unmarked"]) == 0
    assert int(row["nav_mtm"]) == int(row["nav"])


def test_assert_nav_conservation_rejects_drift() -> None:
    import pytest

    from src.execution.paper_broker import _assert_nav_conservation

    valid = {
        "seed_capital": 10_000_000,
        "cash": 9_500_000,
        "open_cost_basis": 530_000,
        "open_buy_fees": 1_000,
        "realized_net_pnl": 31_000,
        "nav": 10_030_000,
        "open_market_value": 540_000,
        "nav_mtm": 10_040_000,
    }
    _assert_nav_conservation(**valid)

    for key in ("nav", "cash", "seed_capital", "nav_mtm"):
        drifted = dict(valid)
        drifted[key] = valid[key] + 1
        with pytest.raises(ValueError, match="conservation violated"):
            _assert_nav_conservation(**drifted)


def test_build_nav_snapshot_conserves_across_open_and_closed_lots() -> None:
    import pandas as pd

    from src.execution.paper_broker import build_nav_snapshot

    kst = "Asia/Seoul"
    fills = pd.DataFrame([
        {
            "order_id": "2026-09-10:005930:entry",
            "symbol": "005930",
            "side": "buy",
            "qty": 10,
            "fill_price": 70_000,
            "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst),
            "decision_date": "2026-09-10",
            "trigger": "auction_close",
            "entry_order_id": None,
        },
        {
            "order_id": "2026-09-10:005930:entry:exit:2026-09-11",
            "symbol": "005930",
            "side": "sell",
            "qty": 10,
            "fill_price": 73_600,
            "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst),
            "decision_date": "2026-09-11",
            "trigger": "limit",
            "entry_order_id": "2026-09-10:005930:entry",
        },
        {
            "order_id": "2026-09-11:000660:entry",
            "symbol": "000660",
            "side": "buy",
            "qty": 5,
            "fill_price": 100_000,
            "filled_at": pd.Timestamp("2026-09-11 15:30:20", tz=kst),
            "decision_date": "2026-09-11",
            "trigger": "auction_close",
            "entry_order_id": None,
        },
        {
            "order_id": "2026-09-11:035420:entry",
            "symbol": "035420",
            "side": "buy",
            "qty": 4,
            "fill_price": 200_000,
            "filled_at": pd.Timestamp("2026-09-11 15:30:20", tz=kst),
            "decision_date": "2026-09-11",
            "trigger": "auction_close",
            "entry_order_id": None,
        },
    ])

    row = build_nav_snapshot(
        fills,
        seed_capital=10_000_000,
        as_of_date="2026-09-12",
        marks={"000660": 104_000},
    ).iloc[0]

    assert int(row["n_closed_trades"]) == 1
    assert int(row["n_open_positions"]) == 2
    assert int(row["n_open_unmarked"]) == 1
    assert int(row["nav"]) == int(row["seed_capital"]) + int(row["realized_net_pnl"]) - int(row["open_buy_fees"])
    assert int(row["nav"]) == int(row["cash"]) + int(row["open_cost_basis"])
    assert int(row["nav_mtm"]) == int(row["cash"]) + int(row["open_market_value"])


def test_build_nav_snapshot_rejects_duplicate_buy_conservation_violation() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import build_nav_snapshot

    kst = "Asia/Seoul"
    corrupt_fills = pd.DataFrame([
        {
            "order_id": "dup-buy",
            "symbol": "005930",
            "side": "buy",
            "qty": 10,
            "fill_price": 70_000,
            "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst),
            "decision_date": "2026-09-10",
            "trigger": "auction_close",
            "entry_order_id": None,
        },
        {
            "order_id": "dup-buy",
            "symbol": "005930",
            "side": "buy",
            "qty": 10,
            "fill_price": 70_000,
            "filled_at": pd.Timestamp("2026-09-10 15:30:21", tz=kst),
            "decision_date": "2026-09-10",
            "trigger": "auction_close",
            "entry_order_id": None,
        },
        {
            "order_id": "dup-sell",
            "symbol": "005930",
            "side": "sell",
            "qty": 10,
            "fill_price": 73_600,
            "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst),
            "decision_date": "2026-09-11",
            "trigger": "limit",
            "entry_order_id": "dup-buy",
        },
    ])

    with pytest.raises(ValueError, match="conservation violated"):
        build_nav_snapshot(corrupt_fills, seed_capital=10_000_000, as_of_date="2026-09-11")


def test_refresh_trade_ledgers_aborts_before_mutating_trades_on_nav_violation(tmp_path) -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperLedger, refresh_trade_ledgers

    kst = "Asia/Seoul"
    buy1 = {
        "order_id": "2026-09-10:005930:entry",
        "symbol": "005930",
        "side": "buy",
        "qty": 10,
        "fill_price": 70_000,
        "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst),
        "decision_date": "2026-09-10",
        "trigger": "auction_close",
        "entry_order_id": None,
    }
    sell1 = {
        "order_id": "2026-09-10:005930:entry:exit:2026-09-11",
        "symbol": "005930",
        "side": "sell",
        "qty": 10,
        "fill_price": 73_600,
        "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst),
        "decision_date": "2026-09-11",
        "trigger": "limit",
        "entry_order_id": "2026-09-10:005930:entry",
    }
    ledger = PaperLedger(root=tmp_path)
    ledger.record([buy1, sell1], kind="fills")
    assert refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11") == 1
    before_trades = ledger.load("trades").copy()

    # Corrupt fills parquet with a second round-trip AND a duplicate buy order_id so build_round_trips
    # succeeds (2 trips) while build_nav_snapshot fails conservation before trades is rewritten.
    buy2 = {
        "order_id": "dup-buy",
        "symbol": "000660",
        "side": "buy",
        "qty": 5,
        "fill_price": 100_000,
        "filled_at": pd.Timestamp("2026-09-11 15:30:20", tz=kst),
        "decision_date": "2026-09-11",
        "trigger": "auction_close",
        "entry_order_id": None,
    }
    buy2_dup = dict(buy2, filled_at=pd.Timestamp("2026-09-11 15:30:21", tz=kst))
    sell2 = {
        "order_id": "dup-sell",
        "symbol": "000660",
        "side": "sell",
        "qty": 5,
        "fill_price": 102_000,
        "filled_at": pd.Timestamp("2026-09-12 09:31:00", tz=kst),
        "decision_date": "2026-09-12",
        "trigger": "limit",
        "entry_order_id": "dup-buy",
    }
    pd.DataFrame([buy1, sell1, buy2, buy2_dup, sell2]).to_parquet(tmp_path / "fills.parquet", index=False)

    with pytest.raises(ValueError, match="conservation violated"):
        refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-12")

    pd.testing.assert_frame_equal(ledger.load("trades"), before_trades)


def test_refresh_trade_ledgers_writes_trades_and_nav_idempotently(tmp_path) -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import ROUND_TRIP_COLUMNS, PaperLedger, refresh_trade_ledgers

    kst = "Asia/Seoul"
    buy = {"order_id": "2026-09-10:005930:entry", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
           "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst), "decision_date": "2026-09-10", "trigger": "auction_close",
           "entry_order_id": None}
    sell = {"order_id": "2026-09-10:005930:entry:exit:2026-09-11", "symbol": "005930", "side": "sell", "qty": 10,
            "fill_price": 73_600, "filled_at": pd.Timestamp("2026-09-11 09:31:00", tz=kst), "decision_date": "2026-09-11",
            "trigger": "limit", "entry_order_id": "2026-09-10:005930:entry"}
    ledger = PaperLedger(root=tmp_path)

    # Given: 원장 파일이 없으면 load는 빈 프레임, 미정의 kind는 거부
    assert ledger.load("fills").empty
    with pytest.raises(ValueError, match="kind"):
        ledger.load("positions")
    ledger.record([buy, sell], kind="fills")

    # When: 같은 날 두 번 갱신
    n1 = refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")
    n2 = refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")

    # Then: 멱등(중복 왕복/NAV 행 없음)
    assert n1 == 1 and n2 == 1
    trades = pd.read_parquet(tmp_path / "trades.parquet")
    assert len(trades) == 1
    assert int(trades.iloc[0]["net_pnl"]) == 34_477
    nav = pd.read_parquet(tmp_path / "nav.parquet")
    assert len(nav) == 1
    assert int(nav.iloc[0]["nav"]) == 10_034_477
    assert ledger.load("trades")["exit_order_id"].tolist() == ["2026-09-10:005930:entry:exit:2026-09-11"]

    # And: 미청산만 있으면 빈 trades 프레임(스키마 유지)을 쓰고 NAV만 기록
    solo_root = tmp_path / "solo"
    solo_root.mkdir()
    solo = PaperLedger(root=solo_root)
    solo.record([buy], kind="fills")
    assert refresh_trade_ledgers(solo, seed_capital=10_000_000, as_of_date="2026-09-10") == 0
    solo_trades = pd.read_parquet(solo_root / "trades.parquet")
    assert solo_trades.empty
    assert list(solo_trades.columns) == list(ROUND_TRIP_COLUMNS)
    solo_nav = pd.read_parquet(solo_root / "nav.parquet")
    assert int(solo_nav.iloc[0]["n_open_positions"]) == 1
    assert int(solo_nav.iloc[0]["cash"]) == 10_000_000 - 700_025


def test_load_open_positions_excludes_closed_and_returns_schema(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    # Given: 원장 파일이 아직 없다
    ledger = PaperLedger(root=tmp_path)
    empty = ledger.load_open_positions()

    # Then: 스키마는 고정이고 비어 있다
    assert list(empty.columns) == ["entry_order_id", "symbol", "qty", "entry_price", "decision_date"]
    assert len(empty) == 0

    # When: 두 종목 매수 후 한 종목만 진입 참조 매도 체결
    ledger.record(
        [
            {"order_id": "b1", "symbol": "005930", "side": "buy", "qty": 10,
             "fill_price": 70_000, "decision_date": "2026-09-10", "entry_order_id": None},
            {"order_id": "b2", "symbol": "000660", "side": "buy", "qty": 5,
             "fill_price": 200_000, "decision_date": "2026-09-10", "entry_order_id": None},
            {"order_id": "s1", "symbol": "000660", "side": "sell", "qty": 5,
             "fill_price": 210_000, "decision_date": "2026-09-11", "entry_order_id": "b2"},
        ],
        kind="fills",
    )
    open_pos = ledger.load_open_positions()

    # Then: 청산된 로트는 빠지고 미청산만 남는다
    assert list(open_pos["symbol"]) == ["005930"]
    assert open_pos.iloc[0]["entry_order_id"] == "b1"
    assert int(open_pos.iloc[0]["qty"]) == 10
    assert int(open_pos.iloc[0]["entry_price"]) == 70_000

    # And: 진입 참조 없는 매도가 섞인 원장은 거부(POSITION-LINK)
    broken = PaperLedger(root=tmp_path / "broken")
    (tmp_path / "broken").mkdir()
    broken.record(
        [
            {"order_id": "b1", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000,
             "decision_date": "2026-09-10", "entry_order_id": None},
            {"order_id": "s1", "symbol": "005930", "side": "sell", "qty": 10, "fill_price": 73_500,
             "decision_date": "2026-09-11", "entry_order_id": None},
        ],
        kind="fills",
    )
    with pytest.raises(ValueError, match="entry_order_id"):
        broken.load_open_positions()


def test_load_open_positions_survives_symbol_reentry_after_close(tmp_path) -> None:
    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # Given: 진입 후 익일 청산 완료
    ledger.record(
        [{"order_id": "b1", "symbol": "005930", "side": "buy", "qty": 10,
          "fill_price": 70_000, "decision_date": "2026-09-01", "entry_order_id": None}],
        kind="fills",
    )
    ledger.record(
        [{"order_id": "s1", "symbol": "005930", "side": "sell", "qty": 10,
          "fill_price": 73_500, "decision_date": "2026-09-02", "entry_order_id": "b1"}],
        kind="fills",
    )
    assert len(ledger.load_open_positions()) == 0

    # When: 같은 종목을 두 번 연속 재진입해 두 로트가 동시에 열린다
    ledger.record(
        [{"order_id": "b2", "symbol": "005930", "side": "buy", "qty": 8,
          "fill_price": 71_000, "decision_date": "2026-09-08", "entry_order_id": None},
         {"order_id": "b3", "symbol": "005930", "side": "buy", "qty": 6,
          "fill_price": 72_000, "decision_date": "2026-09-09", "entry_order_id": None}],
        kind="fills",
    )
    open_pos = ledger.load_open_positions()

    # Then: 과거 청산 이력에 가려지지 않고 두 로트가 각각 남는다
    assert open_pos["entry_order_id"].tolist() == ["b2", "b3"]
    assert open_pos["qty"].astype(int).tolist() == [8, 6]
    assert open_pos["entry_price"].astype(int).tolist() == [71_000, 72_000]
    assert open_pos["decision_date"].tolist() == ["2026-09-08", "2026-09-09"]


def test_build_open_auction_fill_uses_open_price_and_auction_timestamp() -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperOrder, build_open_auction_fill

    # Given: 09:00:00 시가단일가 시장가 매도 주문
    auction = pd.Timestamp("2026-09-11 09:00:00", tz="Asia/Seoul")
    order = PaperOrder(order_id="b1:exit:2026-09-11", decision_date="2026-09-11", symbol="005930", side="sell",
                       qty=10, limit_price=None, placed_at=auction, reason="open_exit", entry_order_id="b1")

    # When
    fill = build_open_auction_fill(order, 71_000, pd.Timestamp("2026-09-11 09:01:05", tz="Asia/Seoul"))

    # Then
    assert fill is not None
    assert fill.fill_price == 71_000
    assert fill.filled_at == auction
    assert fill.trigger == "auction_open"
    assert (fill.order_id, fill.symbol, fill.side, fill.qty) == ("b1:exit:2026-09-11", "005930", "sell", 10)


def test_build_open_auction_fill_returns_none_for_non_positive_open() -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperOrder, build_open_auction_fill

    auction = pd.Timestamp("2026-09-11 09:00:00", tz="Asia/Seoul")
    order = PaperOrder(order_id="b1:exit:2026-09-11", decision_date="2026-09-11", symbol="005930", side="sell",
                       qty=10, limit_price=None, placed_at=auction, reason="open_exit", entry_order_id="b1")
    observed = pd.Timestamp("2026-09-11 09:01:00", tz="Asia/Seoul")

    # Then: 시가 미형성(거래정지 등)은 미체결
    assert build_open_auction_fill(order, 0, observed) is None
    assert build_open_auction_fill(order, -1, observed) is None


def test_build_open_auction_fill_rejects_observation_before_auction() -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperOrder, build_open_auction_fill

    auction = pd.Timestamp("2026-09-11 09:00:00", tz="Asia/Seoul")
    order = PaperOrder(order_id="b1:exit:2026-09-11", decision_date="2026-09-11", symbol="005930", side="sell",
                       qty=10, limit_price=None, placed_at=auction, reason="open_exit", entry_order_id="b1")

    # When / Then
    with pytest.raises(ValueError, match="lookahead"):
        build_open_auction_fill(order, 71_000, pd.Timestamp("2026-09-11 08:59:59", tz="Asia/Seoul"))


def _seed_round_trip(ledger) -> tuple[dict, dict]:
    import pandas as pd

    kst = "Asia/Seoul"
    buy = {"order_id": "2026-09-10:005930:entry", "symbol": "005930", "side": "buy", "qty": 10,
           "fill_price": 70_000, "filled_at": pd.Timestamp("2026-09-10 15:30:20", tz=kst),
           "decision_date": "2026-09-10", "trigger": "auction_close", "entry_order_id": None}
    sell = {"order_id": "2026-09-10:005930:entry:exit:2026-09-11", "symbol": "005930", "side": "sell", "qty": 10,
            "fill_price": 73_600, "filled_at": pd.Timestamp("2026-09-11 09:00:00", tz=kst),
            "decision_date": "2026-09-11", "trigger": "auction_open",
            "entry_order_id": "2026-09-10:005930:entry"}
    ledger.record([buy, sell], kind="fills")
    return buy, sell


def test_record_rejects_in_batch_duplicate_fill(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When: 한 호출 안에 같은 order_id 두 행
    with pytest.raises(ValueError, match="duplicate"):
        ledger.record(
            [
                {"order_id": "x1", "symbol": "005930", "side": "buy", "qty": 1, "fill_price": 100},
                {"order_id": "x1", "symbol": "005930", "side": "buy", "qty": 1, "fill_price": 100},
            ],
            kind="fills",
        )

    # Then: 아무것도 쓰지 않는다
    assert not (tmp_path / "fills.parquet").exists()


def test_record_keeps_order_status_update_semantics(tmp_path) -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # Given: UNFILLED 주문 행
    ledger.record([{"order_id": "o9", "symbol": "005930", "side": "buy", "qty": 5, "status": "UNFILLED"}], kind="orders")

    # When: 같은 order_id가 FILLED로 갱신
    ledger.record([{"order_id": "o9", "symbol": "005930", "side": "buy", "qty": 5, "status": "FILLED"}], kind="orders")

    # Then: 한 행으로 합쳐지고 상태는 FILLED
    df = pd.read_parquet(tmp_path / "orders.parquet")
    assert len(df) == 1
    assert df.iloc[0]["status"] == "FILLED"


def test_void_fill_reopens_lot_and_restates_nav(tmp_path) -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperLedger, refresh_trade_ledgers

    ledger = PaperLedger(root=tmp_path)
    buy, sell = _seed_round_trip(ledger)
    refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")
    assert len(ledger.load_open_positions()) == 0

    # When: 매도 체결을 void하고 파생 원장을 갱신
    row = ledger.void_fill(
        sell["order_id"], reason="holiday_phantom_exit", evidence="oracle says holiday",
        operator="tester", as_of_date="2026-09-11",
    )
    assert row["correction_id"] == f"2026-09-11:VOID_FILL:{sell['order_id']}"
    refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")

    # Then: 로트가 다시 열리고, trades에서 매도 행이 사라지고, NAV 현금은 매수 지출만 반영
    open_pos = ledger.load_open_positions()
    assert open_pos["entry_order_id"].tolist() == [buy["order_id"]]
    trades = pd.read_parquet(tmp_path / "trades.parquet")
    assert trades.empty
    nav = pd.read_parquet(tmp_path / "nav.parquet").set_index("as_of_date")
    assert int(nav.loc["2026-09-11", "cash"]) == 10_000_000 - 700_025
    assert int(nav.loc["2026-09-11", "n_open_positions"]) == 1
    # And: 원시 fills에는 매도 행이 그대로 남는다(증거 보존)
    raw = pd.read_parquet(tmp_path / "fills.parquet")
    assert sell["order_id"] in set(raw["order_id"].astype(str).tolist())


def test_void_fill_rejects_entry_while_sell_effective(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    buy, sell = _seed_round_trip(ledger)

    # When / Then: 매도가 유효한 동안 진입 void는 거부
    with pytest.raises(ValueError, match="still referenced"):
        ledger.void_fill(
            buy["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
        )

    # And: 매도를 먼저 void하면 진입 void가 성공하고 로트는 사라진다
    ledger.void_fill(
        sell["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
    )
    ledger.void_fill(
        buy["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
    )
    assert ledger.load_effective_fills().empty
    assert len(ledger.load_open_positions()) == 0


def test_void_fill_rejects_double_void_and_unknown(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    _, sell = _seed_round_trip(ledger)
    ledger.void_fill(
        sell["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
    )

    # When / Then: 같은 체결을 다시 void하면 거부
    with pytest.raises(ValueError, match="already voided"):
        ledger.void_fill(
            sell["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
        )
    # And: 없는 order_id도 거부
    with pytest.raises(ValueError, match="unknown fill"):
        ledger.void_fill(
            "no-such-order", reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
        )
    # And: 빈 reason/operator도 거부
    with pytest.raises(ValueError, match="reason"):
        ledger.void_fill(
            sell["order_id"], reason="  ", evidence="e", operator="tester", as_of_date="2026-09-12",
        )


def test_record_note_changes_no_economic_state(tmp_path) -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    buy, sell = _seed_round_trip(ledger)
    before_fills = ledger.load_effective_fills()
    before_open = ledger.load_open_positions()

    # When: 존재하지 않는 id를 향한 NOTE 기록
    row = ledger.record_note(
        target_order_ids=("ghost:1", "ghost:2"), reason="retro_doc", evidence="manual repair log",
        operator="tester", as_of_date="2026-09-24",
    )

    # Then: 경제 상태는 동일하고 corrections 행만 남는다
    assert row["correction_id"] == "2026-09-24:NOTE:retro_doc"
    pd.testing.assert_frame_equal(ledger.load_effective_fills().reset_index(drop=True), before_fills.reset_index(drop=True))
    pd.testing.assert_frame_equal(ledger.load_open_positions().reset_index(drop=True), before_open.reset_index(drop=True))
    corrections = pd.read_parquet(tmp_path / "corrections.parquet")
    assert len(corrections) == 1
    assert corrections.iloc[0]["action"] == "NOTE"
    _ = (buy, sell)


def test_refresh_trade_ledgers_rewrites_trades_without_merge(tmp_path) -> None:
    import pandas as pd

    from src.execution.paper_broker import PaperLedger, refresh_trade_ledgers

    ledger = PaperLedger(root=tmp_path)
    buy, sell = _seed_round_trip(ledger)
    refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")
    assert len(pd.read_parquet(tmp_path / "trades.parquet")) == 1

    # When: 매도를 void한 뒤 파생 원장을 갱신
    ledger.void_fill(
        sell["order_id"], reason="r", evidence="e", operator="tester", as_of_date="2026-09-11",
    )
    refresh_trade_ledgers(ledger, seed_capital=10_000_000, as_of_date="2026-09-11")

    # Then: void된 매도의 trades 행은 병합 잔재 없이 사라진다
    trades = pd.read_parquet(tmp_path / "trades.parquet")
    assert trades.empty
    _ = buy


def test_rewrite_derived_rejects_non_trades_kind(tmp_path) -> None:
    import pandas as pd
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When / Then: trades가 아닌 kind는 거부
    with pytest.raises(ValueError, match="only 'trades'"):
        ledger.rewrite_derived(pd.DataFrame([{"a": 1}]), "fills")
    with pytest.raises(ValueError, match="only 'trades'"):
        ledger.rewrite_derived(pd.DataFrame([{"a": 1}]), "nav")


def test_ledger_lock_serializes_two_holders(tmp_path) -> None:
    import threading

    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def _holder() -> None:
        with ledger.exclusive():
            entered.set()
            assert release.wait(timeout=10)

    t = threading.Thread(target=_holder, daemon=True)
    t.start()
    assert entered.wait(timeout=10)

    # When: 다른 핸들이 짧은 타임아웃으로 진입 시도
    other = PaperLedger(root=tmp_path, lock_timeout_seconds=0.5)
    with pytest.raises(TimeoutError), other.exclusive():
        pass

    # Then: 해제 후에는 새로 진입할 수 있다
    release.set()
    t.join(timeout=10)
    with other.exclusive():
        pass


def test_ledger_lock_acquires_on_readonly_lock_file(tmp_path) -> None:
    import os

    from src.execution.paper_broker import PAPER_LEDGER_LOCK_FILENAME, PaperLedger

    ledger = PaperLedger(root=tmp_path)
    lock_path = tmp_path / PAPER_LEDGER_LOCK_FILENAME
    lock_path.touch()
    os.chmod(lock_path, 0o444)

    # When / Then: 읽기 전용 락 파일이어도 flock 진입에 성공한다
    with ledger.exclusive():
        pass


def test_ledger_rejects_nonpositive_lock_timeout(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    # When / Then: 0 이하 타임아웃은 fail-closed
    with pytest.raises(ValueError, match="lock_timeout_seconds"):
        PaperLedger(root=tmp_path, lock_timeout_seconds=0)
    with pytest.raises(ValueError, match="lock_timeout_seconds"):
        PaperLedger(root=tmp_path, lock_timeout_seconds=-1.0)


def test_ledger_lock_is_not_reentrant(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When / Then: 같은 핸들로 중첩 진입은 거부된다
    ctx = ledger.exclusive()
    ctx.__enter__()
    try:
        with pytest.raises(RuntimeError, match="re-entrant"), ledger.exclusive():
            pass
    finally:
        ctx.__exit__(None, None, None)


def test_effective_fills_skips_malformed_correction_targets(tmp_path) -> None:
    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    ledger.record(
        [{"order_id": "b1", "symbol": "005930", "side": "buy", "qty": 10, "fill_price": 70_000}],
        kind="fills",
    )
    # Given: 수기로 망가진 corrections 행(VOID_FILL인데 target NaN)
    ledger.record(
        [{"correction_id": "2026-09-24:VOID_FILL:b1", "action": "VOID_FILL", "target_order_ids": None,
          "reason": "broken", "evidence": "e", "operator": "tester", "as_of_date": "2026-09-24"}],
        kind="corrections",
    )

    # When / Then: NaN 타깃은 건너뛰고 fills는 그대로 유효하다
    assert len(ledger.load_effective_fills()) == 1


def test_void_fill_rejects_empty_operator(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)
    _, sell = _seed_round_trip(ledger)

    # When / Then
    with pytest.raises(ValueError, match="operator"):
        ledger.void_fill(
            sell["order_id"], reason="r", evidence="e", operator="  ", as_of_date="2026-09-11",
        )


def test_record_note_rejects_empty_reason_and_operator(tmp_path) -> None:
    import pytest

    from src.execution.paper_broker import PaperLedger

    ledger = PaperLedger(root=tmp_path)

    # When / Then
    with pytest.raises(ValueError, match="reason"):
        ledger.record_note(
            target_order_ids=("a",), reason="  ", evidence="e", operator="tester", as_of_date="2026-09-24",
        )
    with pytest.raises(ValueError, match="operator"):
        ledger.record_note(
            target_order_ids=("a",), reason="r", evidence="e", operator="", as_of_date="2026-09-24",
        )


def test_order_record_accepts_missed_auction_and_insufficient_cash() -> None:
    import pandas as pd

    from src.execution.paper_broker import (
        ORDER_STATUS_INSUFFICIENT_CASH,
        ORDER_STATUS_MISSED_AUCTION,
        PaperOrder,
        order_record,
    )

    placed = pd.Timestamp("2026-09-25 15:20:00", tz="Asia/Seoul")
    order = PaperOrder(
        order_id="2026-09-25:005930:entry", decision_date="2026-09-25", symbol="005930",
        side="buy", qty=100, limit_price=None, placed_at=placed, reason="entry",
    )

    # When / Then: 신규 종결 상태 두 건을 모두 수용한다
    assert order_record(order, ORDER_STATUS_MISSED_AUCTION)["status"] == "MISSED_AUCTION"
    assert order_record(order, ORDER_STATUS_INSUFFICIENT_CASH)["status"] == "INSUFFICIENT_CASH"


def test_paper_ledger_side_fee_is_kis_preferential_single_source() -> None:
    import src.execution.cost_model as cost_model
    import src.execution.paper_broker as paper_broker

    # Given the module; When compared; Then single source
    assert paper_broker.PAPER_BROKERAGE_SIDE_BP == cost_model.BROKERAGE_SIDE_BP
    assert paper_broker.PAPER_BROKERAGE_SIDE_BP == 0.36396


def test_side_fee_floors_to_whole_won() -> None:
    import math

    from src.execution.paper_broker import PAPER_BROKERAGE_SIDE_BP, side_fee_krw

    for notional in (0, 1, 13_736, 1_000_000, 987_654_321):
        assert side_fee_krw(notional) == math.floor(notional * PAPER_BROKERAGE_SIDE_BP / 10_000)
        assert isinstance(side_fee_krw(notional), int)


def test_side_fee_is_defined_only_in_side_fee_krw() -> None:
    import ast
    from pathlib import Path

    offenders: list[str] = []
    for path in sorted(Path("src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "PAPER_BROKERAGE_SIDE_BP / 10_000" not in text:
            continue
        if path.name != "paper_broker.py":
            offenders.append(str(path))
            continue
        tree = ast.parse(text)
        allowed = {"side_fee_krw"}
        for index, line in enumerate(text.splitlines(), start=1):
            if "PAPER_BROKERAGE_SIDE_BP / 10_000" not in line:
                continue
            owner = next(
                (
                    node.name
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.lineno <= index <= (node.end_lineno or node.lineno)
                ),
                "<module>",
            )
            assert owner in allowed, f"{path}:{index} in {owner}"
    assert offenders == []


def test_ledger_conservation_matches_golden_values() -> None:
    import pandas as pd

    from src.execution.paper_broker import build_nav_snapshot, build_round_trips

    fills = pd.DataFrame(
        [
            {
                "order_id": "o1", "symbol": "005930", "side": "buy", "qty": 10,
                "fill_price": 100_000, "filled_at": pd.Timestamp("2026-09-17 15:30", tz="Asia/Seoul"),
                "decision_date": "2026-09-17", "trigger": "auction_close", "entry_order_id": None,
            },
            {
                "order_id": "o2", "symbol": "005930", "side": "sell", "qty": 10,
                "fill_price": 110_000, "filled_at": pd.Timestamp("2026-09-18 09:00", tz="Asia/Seoul"),
                "decision_date": "2026-09-17", "trigger": "auction_open", "entry_order_id": "o1",
            },
            {
                "order_id": "o3", "symbol": "000660", "side": "buy", "qty": 5,
                "fill_price": 200_000, "filled_at": pd.Timestamp("2026-09-18 15:30", tz="Asia/Seoul"),
                "decision_date": "2026-09-18", "trigger": "auction_close", "entry_order_id": None,
            },
        ]
    )

    trips = build_round_trips(fills)
    assert len(trips) == 1
    row = trips.iloc[0]
    assert (row["buy_fee"], row["sell_fee"], row["sell_tax"]) == (36, 40, 2200)
    assert (row["cost"], row["gross_pnl"], row["net_pnl"]) == (2276, 100_000, 97_724)

    nav = build_nav_snapshot(fills, 10_000_000, "2026-09-18").iloc[0]
    assert nav["cash"] == 9_097_688
    assert nav["open_cost_basis"] == 1_000_000
    assert nav["open_buy_fees"] == 36
    assert nav["realized_net_pnl"] == 97_724
    assert nav["cumulative_cost"] == 2312
    assert nav["nav"] == 10_097_688
    assert (nav["n_open_positions"], nav["n_closed_trades"]) == (1, 1)


def _open_frame(symbols):
    import pandas as pd

    n = len(symbols)
    return pd.DataFrame(
        {
            "entry_order_id": [f"o{i}" for i in range(n)],
            "symbol": list(symbols),
            "qty": [1] * n,
            "entry_price": [1000] * n,
            "decision_date": ["2026-09-29"] * n,
        }
    )


def test_held_roster_reads_open_lots_normalized() -> None:
    from src.execution.paper_broker import load_held_roster

    class _Ledger:
        def load_open_positions(self):
            return _open_frame(["000660", "5930", "000660"])

    roster = load_held_roster(_Ledger())  # type: ignore[arg-type]

    assert roster.symbols == ("000660", "005930")
    assert roster.ok is True
    assert roster.failure_reason is None


def test_held_roster_ledger_failure_is_not_ok(monkeypatch) -> None:
    from src.execution.paper_broker import load_held_roster

    def _boom(self):
        raise OSError("locked")

    monkeypatch.setattr("src.execution.paper_broker.PaperLedger.load_open_positions", _boom)

    roster = load_held_roster()

    assert roster.ok is False
    assert roster.failure_reason == "OSError"
    assert roster.symbols == ()


def test_held_roster_construction_failure_is_not_ok(monkeypatch) -> None:
    from src.execution.paper_broker import load_held_roster

    def _boom_factory(*args, **kwargs):
        raise RuntimeError("no ledger")

    monkeypatch.setattr("src.execution.paper_broker.PaperLedger", _boom_factory)

    roster = load_held_roster()

    assert roster.ok is False
    assert roster.failure_reason == "RuntimeError"


def test_held_roster_empty_ledger_is_ok(tmp_path) -> None:
    from src.execution.paper_broker import PaperLedger, load_held_roster

    roster = load_held_roster(PaperLedger(tmp_path / "ledger"))

    assert roster.ok is True
    assert roster.symbols == ()


def test_held_roster_unidentified_symbol_fails_closed() -> None:
    from src.execution.paper_broker import HELD_ROSTER_UNIDENTIFIED_SYMBOL, load_held_roster

    class _Ledger:
        def load_open_positions(self):
            return _open_frame(["000001", " ", None])

    roster = load_held_roster(_Ledger())  # type: ignore[arg-type]

    assert roster.symbols == ("000001",)
    assert roster.ok is False
    assert roster.failure_reason == HELD_ROSTER_UNIDENTIFIED_SYMBOL


def test_held_roster_missing_symbol_column_fails_closed() -> None:
    import pandas as pd

    from src.execution.paper_broker import HELD_ROSTER_MISSING_SYMBOL_COLUMN, load_held_roster

    class _Ledger:
        def load_open_positions(self):
            return pd.DataFrame({"entry_order_id": ["o1"], "qty": [1]})

    roster = load_held_roster(_Ledger())  # type: ignore[arg-type]

    assert roster.ok is False
    assert roster.failure_reason == HELD_ROSTER_MISSING_SYMBOL_COLUMN


def test_held_roster_rejects_inconsistent_flags() -> None:
    import pytest

    from src.execution.paper_broker import HeldRoster

    with pytest.raises(ValueError, match="ok xor failure_reason"):
        HeldRoster(symbols=(), ok=True, failure_reason="X")
    with pytest.raises(ValueError, match="ok xor failure_reason"):
        HeldRoster(symbols=(), ok=False, failure_reason=None)


def test_no_src_module_references_order_transmission_trs() -> None:
    from pathlib import Path

    from src.api.kis.trading import (
        TR_SUFFIX_BALANCE,
        TR_SUFFIX_BUY,
        TR_SUFFIX_BUYING_POWER,
        TR_SUFFIX_DAILY_ORDERS,
        TR_SUFFIX_REVISE_CANCEL,
        TR_SUFFIX_SELL,
    )

    # Given: 실주문 전송 경로의 문자열과 TR 접미사 (유일한 소유자는 trading.py)
    order_markers = (
        "order-cash",
        "order-rvsecncl",
        TR_SUFFIX_BUY,
        TR_SUFFIX_SELL,
        TR_SUFFIX_REVISE_CANCEL,
        TR_SUFFIX_BALANCE,
        TR_SUFFIX_DAILY_ORDERS,
        TR_SUFFIX_BUYING_POWER,
    )

    # When / Then: src/ 전체에서 trading.py를 제외한 어떤 모듈도 주문 경로를 참조하지 않는다
    offenders = [
        str(path)
        for path in sorted(Path("src").rglob("*.py"))
        if path != Path("src/api/kis/trading.py")
        and any(marker in path.read_text(encoding="utf-8") for marker in order_markers)
    ]
    assert offenders == [], f"order transmission references must live only in trading.py: {offenders}"

    # And: 페이퍼 경로는 실주문 모듈을 어떤 형태로도 참조하지 않는다
    forbidden = (
        "src.api.kis.trading",
        "src.execution.order_gateway",
        "src.execution.order_journal",
        "src.daily.order_session",
    )
    for name in ("src/execution/paper_broker.py", "src/daily/paper_trade.py"):
        text = Path(name).read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"{name} must not reference {marker}"
