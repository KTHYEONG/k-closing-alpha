"""Invariant scenarios for the nightly extended-session 1m backfill."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from src.backfill.intraday.extended_session_backfill import (
    ExtendedBackfillLedger,
    ExtendedBackfillSummary,
    ExtendedBackfillTask,
    RegularBackfillPlan,
    _select_backfill_tasks,
    classify_extended_backfill_outcome,
    enumerate_extended_session_tasks,
    enumerate_regular_session_tasks,
    run_extended_session_backfill,
    summarize_regular_backfill_coverage,
)
from src.config.collection import CollectionSettings
from src.config.market_session import KRX_AFTERMARKET_START_DATE
from src.data.capture_contracts import SEOUL, CaptureDataset, CaptureStatus, CoverageEntry
from src.data.capture_store import CaptureStore

AS_OF = date(2026, 9, 28)


def _ph(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "symbol", "close", "prev_close"])


def _pairs(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["snapshot_date", "symbol"])


def _enum(ph: pd.DataFrame, pairs: pd.DataFrame | None = None, **kw) -> list[ExtendedBackfillTask]:
    return enumerate_extended_session_tasks(
        as_of=kw.get("as_of", AS_OF),
        retention_days=kw.get("retention_days", 365),
        min_change_ratio=kw.get("min_change_ratio", 0.025),
        price_history=ph,
        candidate_pairs=pairs if pairs is not None else _pairs([]),
    )


def _by_key(tasks: list[ExtendedBackfillTask]) -> dict[tuple[str, str], tuple[str, ...]]:
    return {(t.snapshot_date, t.session): t.symbols for t in tasks}


def test_entry_day_universe_unions_candidates_and_change_screen() -> None:
    ph = _ph([
        ("2026-03-02", "000001", 103.0, 100.0),
        ("2026-03-02", "000002", 101.0, 100.0),
        ("2026-03-02", "000003", 100.0, 100.0),
        ("2026-03-03", "000001", 100.0, 100.0),
    ])
    tasks = _by_key(_enum(ph, _pairs([("2026-03-02", "000002")])))
    assert tasks[("2026-03-02", "nxt_aftermarket")] == ("000001", "000002")


def test_premarket_task_targets_next_trading_day_from_calendar() -> None:
    ph = _ph([
        ("2026-03-06", "000001", 110.0, 100.0),  # 금요일
        ("2026-03-09", "000001", 100.0, 110.0),  # 다음 거래일(월)
    ])
    tasks = _by_key(_enum(ph))
    assert tasks[("2026-03-09", "nxt_premarket")] == ("000001",)
    assert ("2026-03-07", "nxt_premarket") not in tasks


def test_retention_and_as_of_bounds_are_exclusive() -> None:
    old = (AS_OF - timedelta(days=400)).isoformat()
    ph = _ph([
        (old, "000001", 110.0, 100.0),
        (AS_OF.isoformat(), "000001", 110.0, 100.0),
        ("2026-03-02", "000001", 110.0, 100.0),
    ])
    days = {t.snapshot_date for t in _enum(ph)}
    assert old not in days
    assert AS_OF.isoformat() not in days
    assert "2026-03-02" in days


def test_krx_aftermarket_tasks_start_at_krx_start_date() -> None:
    start = date.fromisoformat(KRX_AFTERMARKET_START_DATE)
    before = (start - timedelta(days=3)).isoformat()
    after = (start + timedelta(days=1)).isoformat()
    ph = _ph([(before, "000001", 110.0, 100.0), (after, "000001", 110.0, 100.0)])
    tasks = _by_key(_enum(ph))
    assert (after, "krx_aftermarket") in tasks
    assert (before, "krx_aftermarket") not in tasks


def test_tasks_are_ordered_oldest_first_and_deterministic() -> None:
    rows = [
        ("2026-05-04", "000002", 110.0, 100.0),
        ("2026-03-02", "000001", 110.0, 100.0),
        ("2026-04-01", "000003", 110.0, 100.0),
    ]
    first = _enum(_ph(rows))
    second = _enum(_ph(list(reversed(rows))))
    assert first == second
    keys = [(t.snapshot_date, t.session) for t in first]
    assert keys == sorted(keys)


def test_no_lookahead_in_the_screen() -> None:
    base = [("2026-03-02", "000001", 110.0, 100.0), ("2026-03-03", "000002", 100.0, 100.0)]
    changed = [("2026-03-02", "000001", 110.0, 100.0), ("2026-03-03", "000002", 150.0, 100.0)]
    t_base = _by_key(_enum(_ph(base)))[("2026-03-02", "nxt_aftermarket")]
    t_changed = _by_key(_enum(_ph(changed)))[("2026-03-02", "nxt_aftermarket")]
    assert t_base == t_changed == ("000001",)


def test_nonpositive_prev_close_is_excluded() -> None:
    tasks = _enum(_ph([("2026-03-02", "000001", 110.0, 0.0)]))
    assert tasks == []


# ---------------------------------------------------------------- runner


def _row(h: str, close: str, vol: str, cum: str, day: str) -> dict:
    return {
        "stck_bsop_date": day.replace("-", ""), "stck_cntg_hour": h, "stck_oprc": close,
        "stck_hgpr": close, "stck_lwpr": close, "stck_prpr": close, "cntg_vol": vol, "acml_tr_pbmn": cum,
    }


class _FakeKis:
    """Historical-only KIS stand-in keyed by symbol."""

    def __init__(
        self,
        day: str,
        traded: set[str],
        fail: set[str] | None = None,
        bars: dict[str, tuple[str, str, str]] | None = None,
        hms: str = "160000",
    ) -> None:
        self._day = day
        self._hms = hms
        self._traded = traded
        self._fail = fail or set()
        self._bars = dict(bars) if bars else {}
        self.requested: list[str] = []

    async def get_historical_minute_chart(self, session, code, target_date, **kwargs):
        self.requested.append(code)
        if code in self._fail:
            raise RuntimeError("down")
        if code in self._traded:
            close, vol, cum = self._bars.get(code, ("1000", "10", "10000"))
            return {"rt_cd": "0", "output2": [_row(self._hms, close, vol, cum, self._day)]}
        return {"rt_cd": "0", "output2": []}


def _kw_row(day: str, hms: str, price: str, vol: str) -> dict:
    return {"cntr_tm": day.replace("-", "") + hms, "cur_prc": price, "open_pric": price, "high_pric": price,
            "low_pric": price, "trde_qty": vol}


class _FakeKiwoom:
    """Kiwoom raw-basis stand-in: per-symbol raw bars, or empty (symbol dropped from NXT)."""

    def __init__(self, day: str, raw: dict[str, str], error: set[str] | None = None) -> None:
        self._day = day
        self._raw = dict(raw)
        self._error = set(error or set())
        self.calls: list[tuple[str, str]] = []

    async def _chart(self, method: str, session, code: str, target_date: str) -> dict:
        self.calls.append((method, code))
        if code in self._error:
            raise RuntimeError("kiwoom down")
        if code not in self._raw:
            return {"rt_cd": "0", "output2": [], "vendor": "kiwoom"}
        hms = "160000" if method == "get_nxt_minute_chart" else "080500"
        return {"rt_cd": "0", "output2": [_kw_row(self._day, hms, self._raw[code], "770")], "vendor": "kiwoom"}

    async def get_nxt_minute_chart(self, session, code, target_date):
        return await self._chart("get_nxt_minute_chart", session, code, target_date)

    async def get_nxt_premarket_chart(self, session, code, target_date):
        return await self._chart("get_nxt_premarket_chart", session, code, target_date)


def _ref(rows: list[tuple[str, str, float, float]]):
    from src.backfill.intraday.price_basis import PriceReference

    return PriceReference.from_price_history(
        pd.DataFrame(rows, columns=["date", "symbol", "close", "close_raw"])
    )


def _raw_ref(day: str, symbols: set[str] | list[str], raw: int = 1000) -> object:
    return _ref([(day, symbol, float(raw), float(raw)) for symbol in symbols])


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.data import intraday_store

    monkeypatch.setattr(intraday_store.settings, "HISTORY_DIR", tmp_path, raising=False)
    profile = CollectionSettings(COLLECTION_ROOT=tmp_path / "capture")
    store = CaptureStore(tmp_path / "capture")
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    return profile, store, ledger


def _run(profile, store, ledger, clients, tasks, price_reference, now_fn=None, stop_at=None, raw_client=None):
    stop = stop_at or datetime(2099, 1, 1, tzinfo=SEOUL)
    return asyncio.run(run_extended_session_backfill(
        as_of=AS_OF, stop_at=stop, profile=profile, clients=clients, store=store,
        ledger=ledger, tasks=tasks, price_reference=price_reference, now_fn=now_fn, raw_client=raw_client,
    ))


def _entry(symbol: str, status: CaptureStatus, session: str = "nxt_aftermarket") -> CoverageEntry:
    return CoverageEntry(
        symbol=symbol, dataset=CaptureDataset.MINUTE_BARS, venue="NXT", session=session,
        scheduled_at=None, status=status, rows=0, first_event_time=None, last_event_time=None,
        reason="seed", raw_refs=(),
    )


@pytest.mark.parametrize("raw_transport", [False, True])
def test_transport_outages_remain_retryable_across_nights(env, raw_transport) -> None:
    profile, store, ledger = env
    day, symbol = "2026-03-02", "000001"
    kis = _FakeKis(day, traded={symbol}, fail=set() if raw_transport else {symbol})
    raw = _FakeKiwoom(day, raw={symbol: "1000"}, error={symbol}) if raw_transport else None
    reference = _ref([(day, symbol, 500.0, 1000.0)]) if raw_transport else _raw_ref(day, {symbol})
    task = ExtendedBackfillTask(day, "nxt_aftermarket", (symbol,))
    for _ in range(4):
        summary = _run(profile, store, ledger, [kis], [task], reference, raw_client=raw)
        assert summary.failed == 1 and summary.exhausted == 0
        assert classify_extended_backfill_outcome(summary)[0] == "DEGRADED"
        row = ledger._read_all().iloc[0]
        assert row["status"] == "FAILED" and row["attempts"] == 0
        assert not ledger.terminal_symbols(day, task.session)
    assert kis.requested == [symbol] * 4
    if raw is not None:
        assert len(raw.calls) == 4


def test_ledger_terminal_and_stored_symbols_are_not_refetched(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import write_intraday_partition

    profile, store, ledger = env
    day = "2026-03-02"
    ledger.record(day, "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="seed", attempted_at=datetime.now(SEOUL))
    stored = normalize_bar_frame(pd.DataFrame([_row("160000", "1000", "10", "10000", day)]), "kis", day, "000002")
    write_intraday_partition(stored, 1, day, "nxt_aftermarket")
    kis = _FakeKis(day, traded={"000003"})
    summary = _run(profile, store, ledger, [kis],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002", "000003"))],
                   _raw_ref(day, {"000003"}))
    assert kis.requested == ["000003"]
    assert summary.complete == 1 and summary.tasks_done == 1


def _manifest_files(store) -> list[str]:
    root = store.root / "manifests"
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()) if root.exists() else []


def test_noop_task_publishes_no_manifest_and_leaves_store_untouched(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    ledger.record(day, "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="seed", attempted_at=datetime.now(SEOUL))
    ledger_before = ledger._read_all().copy()
    kis = _FakeKis(day, traded=set())
    task = ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))

    first = _run(profile, store, ledger, [kis], [task], _raw_ref(day, {"000001"}))
    second = _run(profile, store, ledger, [kis], [task], _raw_ref(day, {"000001"}))

    assert kis.requested == []
    assert _manifest_files(store) == []
    assert ledger._read_all().equals(ledger_before)
    assert first.tasks_done == 1 and second.tasks_done == 1
    assert first.complete == 0 and first.failed == 0 and first.exhausted == 0


def test_pending_task_publishes_exactly_one_manifest_even_when_all_fail(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    kis = _FakeKis(day, traded={"000003"}, fail={"000003"})

    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000003",))],
                   _raw_ref(day, {"000003"}))

    run_dirs = {name.rsplit("/", 1)[0] for name in _manifest_files(store)}
    assert summary.failed == 1
    assert len(run_dirs) == 1
    assert any(name.endswith("manifest-partial.json") for name in _manifest_files(store))


def test_failed_symbols_are_retried_on_next_run(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    ledger.record(day, "nxt_aftermarket", [_entry("000003", CaptureStatus.FAILED)],
                  run_id="seed", attempted_at=datetime.now(SEOUL))
    kis = _FakeKis(day, traded={"000003"})
    _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000003",))],
         _raw_ref(day, {"000003"}))
    assert kis.requested == ["000003"]
    assert "000003" in ledger.terminal_symbols(day, "nxt_aftermarket")


def test_deadline_stops_before_next_task(env) -> None:
    profile, store, ledger = env
    stop = datetime(2026, 9, 29, 6, 50, tzinfo=SEOUL)
    ticks = iter([stop - timedelta(minutes=1)] * 3 + [stop] * 20)
    kis = _FakeKis("2026-03-02", traded={"000001"})
    tasks = [
        ExtendedBackfillTask("2026-03-02", "nxt_aftermarket", ("000001",)),
        ExtendedBackfillTask("2026-03-03", "nxt_aftermarket", ("000001",)),
    ]
    summary = _run(profile, store, ledger, [kis], tasks, _ref([
        ("2026-03-02", "000001", 1000.0, 1000.0),
        ("2026-03-03", "000001", 1000.0, 1000.0),
    ]), now_fn=lambda: next(ticks), stop_at=stop)
    assert summary.tasks_done == 1
    assert summary.tasks_remaining == 1
    assert summary.stopped_by_deadline is True
    assert kis.requested == ["000001"]


def test_unlisted_nxt_symbols_are_terminal_without_partition_rows(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    summary = _run(profile, store, ledger, [_FakeKis(day, traded=set())],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("000009",))], _ref([]))
    assert summary.not_listed == 1
    assert "000009" in ledger.terminal_symbols(day, "nxt_aftermarket")
    assert not intraday_partition_path(1, day, "nxt_aftermarket").exists()
    manifests = [m for m in store.read_manifests(day) if m.context.capture_reason == "extended-backfill"]
    assert manifests and manifests[0].status is CaptureStatus.COMPLETE


def test_symbols_spread_round_robin_over_clients(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    a, b = _FakeKis(day, traded={"000001", "000002"}), _FakeKis(day, traded={"000001", "000002"})
    _run(profile, store, ledger, [a, b], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
         _raw_ref(day, {"000001", "000002"}))
    assert a.requested == ["000001"] and b.requested == ["000002"]


def test_persistence_failure_is_loud_and_non_terminal(env, monkeypatch) -> None:
    from src.backfill.intraday import extended_session_backfill as mod

    profile, store, ledger = env
    day = "2026-03-02"

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(mod, "write_intraday_partition", _boom)
    with pytest.raises(OSError, match="disk full"):
        _run(profile, store, ledger, [_FakeKis(day, traded={"000001"})],
             [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))],
             _raw_ref(day, {"000001"}))
    assert "000001" not in ledger.terminal_symbols(day, "nxt_aftermarket")


def test_run_ids_are_unique_per_task_run(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    task = ExtendedBackfillTask(day, "nxt_aftermarket", ("000009",))
    _run(profile, store, ledger, [_FakeKis(day, traded=set())], [task], _ref([]))
    ledger_path = ledger.path
    ledger_path.unlink()
    _run(profile, store, ledger, [_FakeKis(day, traded=set())], [task], _ref([]))
    run_ids = {m.context.run_id for m in store.read_manifests(day) if m.context.capture_reason == "extended-backfill"}
    assert len(run_ids) == 2


def test_runner_rejects_empty_clients_and_naive_stop(env) -> None:
    profile, store, ledger = env
    with pytest.raises(ValueError, match="clients must be nonempty"):
        _run(profile, store, ledger, [], [], _ref([]))
    with pytest.raises(ValueError, match="timezone-aware"):
        asyncio.run(run_extended_session_backfill(
            as_of=AS_OF, stop_at=datetime(2099, 1, 1), profile=profile, clients=[object()],
            store=store, ledger=ledger, tasks=[], price_reference=_ref([]),
        ))


def test_default_ledger_path_lives_in_history_tree(tmp_path, monkeypatch) -> None:
    from src.backfill.intraday import extended_session_backfill as mod

    monkeypatch.setattr(mod.settings, "HISTORY_DIR", tmp_path, raising=False)
    assert ExtendedBackfillLedger().path == tmp_path / "intraday" / "backfill_ledger" / "extended_sessions.parquet"


def test_candidates_alone_emit_tasks_without_price_history() -> None:
    tasks = _by_key(_enum(_ph([]), _pairs([("2026-03-02", "7")])))
    # 달력이 없으면 다음 거래일을 추측하지 않으므로 프리마켓 과제는 없다
    assert tasks == {("2026-03-02", "nxt_aftermarket"): ("000007",)}


def test_ledger_scopes_by_date_and_ignores_empty_records(tmp_path) -> None:
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    ledger.record("2026-03-02", "nxt_aftermarket", [], run_id="r", attempted_at=datetime.now(SEOUL))
    assert not ledger.path.exists()
    ledger.record("2026-03-02", "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="r", attempted_at=datetime.now(SEOUL))
    assert ledger.terminal_symbols("2026-03-03", "nxt_aftermarket") == frozenset()
    assert ledger.terminal_symbols("2026-03-02", "nxt_aftermarket") == frozenset({"000001"})


def test_unreadable_stored_partition_fails_loud(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    target = intraday_partition_path(1, day, "nxt_aftermarket")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"not parquet")
    with pytest.raises(OSError, match="existing partition evidence"):
        _run(profile, store, ledger, [_FakeKis(day, traded=set())],
             [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))], _ref([]))


class _SessionClient(_FakeKis):
    def __init__(self, day: str, produced) -> None:
        super().__init__(day, traded={"000001"})
        self._produced = produced
        self.seen_sessions: list = []

    def create_session(self):
        return self._produced

    async def get_historical_minute_chart(self, session, code, target_date, **kwargs):
        self.seen_sessions.append(session)
        return await super().get_historical_minute_chart(session, code, target_date, **kwargs)


class _AsyncCM:
    async def __aenter__(self):
        return "entered-session"

    async def __aexit__(self, *exc):
        return False


def test_client_sessions_are_opened_from_async_and_plain_factories(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    async_client = _SessionClient(day, _AsyncCM())
    plain_client = _SessionClient(day, "plain-session")
    _run(profile, store, ledger, [async_client, plain_client],
         [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
         _raw_ref(day, {"000001"}))
    assert set(async_client.seen_sessions) == {"entered-session"}
    assert async_client.seen_sessions.count("entered-session") == 1
    assert plain_client.seen_sessions == ["plain-session"]


def test_empty_stored_partition_does_not_block_fetch(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    target = intraday_partition_path(1, day, "nxt_aftermarket")
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": pd.Series([], dtype="string")}).to_parquet(target, index=False)
    kis = _FakeKis(day, traded=set())
    _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))], _ref([]))
    assert kis.requested == ["000001"]


def test_universe_helper_preserves_kis_enumeration() -> None:
    from src.backfill.intraday.extended_session_backfill import _entry_day_universes

    ph = _ph([("2026-03-02", "000001", 103.0, 100.0), ("2026-03-03", "000002", 100.0, 100.0)])
    calendar, universes = _entry_day_universes(ph, _pairs([("2026-03-03", "7")]), 0.025)
    assert calendar == ["2026-03-02", "2026-03-03"]
    assert universes == {"2026-03-02": {"000001"}, "2026-03-03": {"000007"}}
    tasks = _by_key(_enum(ph, _pairs([("2026-03-03", "7")])))
    assert tasks[("2026-03-02", "nxt_aftermarket")] == ("000001",)
    assert tasks[("2026-03-03", "nxt_aftermarket")] == ("000007",)


def test_legacy_ledger_without_vendor_still_works(tmp_path) -> None:
    path = tmp_path / "ledger.parquet"
    pd.DataFrame([{
        "snapshot_date": "2026-03-02", "session": "nxt_aftermarket", "symbol": "000001", "status": "COMPLETE",
        "rows": 1, "reason": "seed", "run_id": "old", "attempted_at": "2026-03-02T23:00:00+09:00",
    }]).to_parquet(path, index=False)
    ledger = ExtendedBackfillLedger(path)
    ledger.record("2026-03-02", "nxt_aftermarket", [_entry("000002", CaptureStatus.COMPLETE)],
                  run_id="new", attempted_at=datetime.now(SEOUL))
    rows = pd.read_parquet(path)
    assert set(rows["symbol"]) == {"000001", "000002"}
    assert rows.set_index("symbol")["vendor"].to_dict() == {"000001": "kis", "000002": "kis"}
    assert ledger.terminal_symbols("2026-03-02", "nxt_aftermarket") == frozenset({"000001", "000002"})


def test_ledger_vendor_is_recorded_but_not_part_of_the_key(tmp_path) -> None:
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    ledger.record("2026-03-02", "nxt_aftermarket", [_entry("000001", CaptureStatus.FAILED)],
                  run_id="a", attempted_at=datetime.now(SEOUL))
    assert ledger.terminal_symbols("2026-03-02", "nxt_aftermarket") == frozenset()
    ledger.record("2026-03-02", "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="b", attempted_at=datetime.now(SEOUL), vendor="kis")
    rows = pd.read_parquet(ledger.path)
    assert len(rows) == 1 and rows.iloc[0]["vendor"] == "kis"
    assert ledger.terminal_symbols("2026-03-02", "nxt_aftermarket") == frozenset({"000001"})


def _adj_ref(day: str, symbol: str, adjusted: float = 358565.0, raw: float = 466000.0) -> object:
    return _ref([(day, symbol, adjusted, raw)])


def _ledger_row(ledger: ExtendedBackfillLedger, symbol: str) -> pd.Series:
    rows = pd.read_parquet(ledger.path)
    return rows[rows["symbol"] == symbol].iloc[0]


def test_raw_panel_day_keeps_kis_bars_without_raw_source_call(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    kiwoom = _FakeKiwoom(day, raw={"000001": "999"})
    summary = _run(profile, store, ledger, [_FakeKis(day, traded={"000001"})],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))],
                   _raw_ref(day, {"000001"}), raw_client=kiwoom)
    assert summary.complete == 1
    assert kiwoom.calls == []
    assert _ledger_row(ledger, "000001")["price_basis"] == "kis_raw"


def test_adjusted_day_is_stored_from_kiwoom_raw_bars(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2025-09-29"
    kis = _FakeKis(day, traded={"196170"}, bars={"196170": ("358565", "1000", "358565000")})
    kiwoom = _FakeKiwoom(day, raw={"196170": "466000"})
    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("196170",))],
                   _adj_ref(day, "196170"), raw_client=kiwoom)
    assert summary.complete == 1
    stored = pd.read_parquet(intraday_partition_path(1, day, "nxt_aftermarket"))
    assert stored["close"].tolist() == [466000]
    assert stored["vendor"].tolist() == ["kiwoom"]
    assert kiwoom.calls == [("get_nxt_minute_chart", "196170")]
    row = _ledger_row(ledger, "196170")
    assert row["status"] == "COMPLETE" and row["price_basis"] == "kiwoom_raw"


def test_adjusted_premarket_day_uses_the_premarket_raw_chart(env) -> None:
    profile, store, ledger = env
    day = "2025-09-30"
    kis = _FakeKis(day, traded={"196170"}, hms="080500")
    kiwoom = _FakeKiwoom(day, raw={"196170": "466000"})
    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_premarket", ("196170",))],
                   _adj_ref(day, "196170"), raw_client=kiwoom)
    assert summary.complete == 1
    assert kiwoom.calls == [("get_nxt_premarket_chart", "196170")]


def test_adjusted_day_without_kiwoom_bars_fails_closed(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2025-09-29"
    summary = _run(profile, store, ledger, [_FakeKis(day, traded={"067310"})],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("067310",))],
                   _adj_ref(day, "067310"), raw_client=_FakeKiwoom(day, raw={}))
    assert summary.failed == 0 and summary.deterministic_failed == 1 and summary.complete == 0
    assert summary.deterministic_exhausted == 0
    assert not intraday_partition_path(1, day, "nxt_aftermarket").exists()
    row = _ledger_row(ledger, "067310")
    assert row["reason"] == "price_basis_raw_basis_unavailable"
    assert "067310" not in ledger.terminal_symbols(day, "nxt_aftermarket")


def test_kiwoom_transport_error_fails_closed_with_reason(env) -> None:
    profile, store, ledger = env
    day = "2025-09-29"
    _run(profile, store, ledger, [_FakeKis(day, traded={"196170"})],
         [ExtendedBackfillTask(day, "nxt_aftermarket", ("196170",))],
         _adj_ref(day, "196170"), raw_client=_FakeKiwoom(day, raw={}, error={"196170"}))
    assert _ledger_row(ledger, "196170")["reason"].startswith("price_basis_raw_basis_transport:")


def test_adjusted_day_without_raw_source_fails_closed(env) -> None:
    profile, store, ledger = env
    krx_day = "2026-09-20"
    summary = _run(profile, store, ledger, [_FakeKis(krx_day, traded={"000001"})],
                   [ExtendedBackfillTask(krx_day, "krx_aftermarket", ("000001",))],
                   _adj_ref(krx_day, "000001", 5300.0, 1060.0), raw_client=_FakeKiwoom(krx_day, raw={"000001": "1060"}))
    assert summary.failed == 0 and summary.deterministic_failed == 1
    assert summary.deterministic_exhausted == 1 and summary.exhausted == 0
    row = _ledger_row(ledger, "000001")
    assert row["status"] == "EXHAUSTED" and int(row["attempts"]) == 1
    assert row["reason"] == "exhausted:price_basis_no_raw_source"
    assert "000001" in ledger.terminal_symbols(krx_day, "krx_aftermarket")
    nxt_day = "2026-03-02"
    _run(profile, store, ledger, [_FakeKis(nxt_day, traded={"000002"})],
         [ExtendedBackfillTask(nxt_day, "nxt_aftermarket", ("000002",))],
         _adj_ref(nxt_day, "000002", 5300.0, 1060.0), raw_client=None)
    row2 = _ledger_row(ledger, "000002")
    assert row2["status"] == "EXHAUSTED" and row2["reason"] == "exhausted:price_basis_no_raw_source"


def test_unknown_panel_day_fails_closed(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    kiwoom = _FakeKiwoom(day, raw={"000001": "1000"})
    summary = _run(profile, store, ledger, [_FakeKis(day, traded={"000001"})],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))], _ref([]), raw_client=kiwoom)
    assert summary.failed == 0 and summary.deterministic_failed == 1 and kiwoom.calls == []
    assert _ledger_row(ledger, "000001")["reason"] == "price_basis_unknown"


def test_not_listed_and_no_trade_symbols_make_no_raw_source_call(env) -> None:
    profile, store, ledger = env
    krx_day = "2026-09-20"
    kiwoom = _FakeKiwoom(krx_day, raw={"000009": "1"})
    summary = _run(profile, store, ledger, [_FakeKis(krx_day, traded=set())],
                   [ExtendedBackfillTask(krx_day, "krx_aftermarket", ("000009",))], _ref([]), raw_client=kiwoom)
    assert summary.no_trades == 1
    nxt_day = "2026-03-02"
    nxt_summary = _run(profile, store, ledger, [_FakeKis(nxt_day, traded=set())],
                       [ExtendedBackfillTask(nxt_day, "nxt_aftermarket", ("000007",))], _ref([]), raw_client=kiwoom)
    assert nxt_summary.not_listed == 1
    assert kiwoom.calls == []


def _seed_legacy_adjusted(ledger: ExtendedBackfillLedger, day: str, symbol: str) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import write_intraday_partition

    adjusted = normalize_bar_frame(
        pd.DataFrame([_row("160000", "358565", "1000", "358565000", day)]), "kis", day, symbol,
    )
    write_intraday_partition(adjusted, 1, day, "nxt_aftermarket")
    ledger.record(day, "nxt_aftermarket", [_entry(symbol, CaptureStatus.COMPLETE)],
                  run_id="old", attempted_at=datetime.now(SEOUL))


def test_legacy_adjusted_rows_are_replaced_by_raw_bars(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2025-09-29"
    _seed_legacy_adjusted(ledger, day, "196170")
    assert ledger.unverified_complete_symbols(day, "nxt_aftermarket") == frozenset({"196170"})
    kis = _FakeKis(day, traded={"196170"}, bars={"196170": ("358565", "1000", "358565000")})
    _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("196170",))],
         _adj_ref(day, "196170"), raw_client=_FakeKiwoom(day, raw={"196170": "466000"}))
    assert kis.requested == ["196170"]
    stored = pd.read_parquet(intraday_partition_path(1, day, "nxt_aftermarket"))
    assert stored["close"].tolist() == [466000]
    assert ledger.unverified_complete_symbols(day, "nxt_aftermarket") == frozenset()


def test_failed_repair_removes_adjusted_rows_and_stays_pending(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2025-09-29"
    _seed_legacy_adjusted(ledger, day, "067310")
    task = [ExtendedBackfillTask(day, "nxt_aftermarket", ("067310",))]
    _run(profile, store, ledger, [_FakeKis(day, traded={"067310"})], task,
         _adj_ref(day, "067310"), raw_client=_FakeKiwoom(day, raw={}))
    assert not intraday_partition_path(1, day, "nxt_aftermarket").exists()
    assert "067310" not in ledger.terminal_symbols(day, "nxt_aftermarket")
    retry = _FakeKis(day, traded={"067310"})
    _run(profile, store, ledger, [retry], task, _adj_ref(day, "067310"), raw_client=_FakeKiwoom(day, raw={}))
    assert retry.requested == ["067310"]


def test_legacy_raw_day_rows_are_not_refetched(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import write_intraday_partition

    profile, store, ledger = env
    day = "2026-03-02"
    stored = normalize_bar_frame(pd.DataFrame([_row("160000", "1000", "10", "10000", day)]), "kis", day, "000001")
    write_intraday_partition(stored, 1, day, "nxt_aftermarket")
    ledger.record(day, "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="old", attempted_at=datetime.now(SEOUL))
    kis = _FakeKis(day, traded={"000001"})
    _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))],
         _raw_ref(day, {"000001"}))
    assert kis.requested == []


def test_legacy_ledger_without_basis_column_loads(tmp_path) -> None:
    assert ExtendedBackfillLedger(tmp_path / "empty.parquet").unverified_complete_symbols(
        "2026-03-02", "nxt_aftermarket") == frozenset()
    path = tmp_path / "ledger.parquet"
    pd.DataFrame([{
        "snapshot_date": "2026-03-02", "session": "nxt_aftermarket", "symbol": "000001", "status": "COMPLETE",
        "rows": 1, "reason": "seed", "run_id": "old", "attempted_at": "2026-03-02T23:00:00+09:00",
    }]).to_parquet(path, index=False)
    ledger = ExtendedBackfillLedger(path)
    assert ledger.unverified_complete_symbols("2026-03-02", "nxt_aftermarket") == frozenset({"000001"})
    ledger.record("2026-03-02", "nxt_aftermarket", [_entry("000002", CaptureStatus.COMPLETE)],
                  run_id="new", attempted_at=datetime.now(SEOUL), price_bases={"000002": "kiwoom_raw"})
    rows = pd.read_parquet(path).set_index("symbol")
    assert rows.loc["000001", "price_basis"] == "" and rows.loc["000002", "price_basis"] == "kiwoom_raw"
    assert ledger.unverified_complete_symbols("2026-03-02", "nxt_aftermarket") == frozenset({"000001"})
    assert ledger.unverified_complete_symbols("2026-03-03", "nxt_aftermarket") == frozenset()


def test_kiwoom_raw_helper_rejects_sessions_without_raw_source(env) -> None:
    from src.backfill.intraday.collector import backfill_kiwoom_raw_bars

    profile, store, _ledger = env
    with pytest.raises(ValueError, match="No Kiwoom raw source"):
        asyncio.run(backfill_kiwoom_raw_bars(
            _FakeKiwoom("2026-09-20", raw={}), None, "000001", "2026-09-20",
            session_tag="krx_aftermarket", profile=profile, capture_store=store, run_id="r",
        ))


def test_kiwoom_raw_helper_classifies_vendor_errors(env) -> None:
    from src.backfill.intraday.collector import backfill_kiwoom_raw_bars

    profile, store, _ledger = env

    class _ErrKiwoom(_FakeKiwoom):
        async def get_nxt_minute_chart(self, session, code, target_date):
            return {"rt_cd": "1", "msg1": "x", "output2": []}

    frame, entry = asyncio.run(backfill_kiwoom_raw_bars(
        _ErrKiwoom("2025-09-29", raw={}), None, "000001", "2025-09-29",
        session_tag="nxt_aftermarket", profile=profile, capture_store=store, run_id="r",
    ))
    assert frame.empty and entry.status is CaptureStatus.FAILED and entry.reason == "raw_basis_vendor_error"
    assert len(entry.raw_refs) == 1


def test_remove_intraday_symbols_keeps_other_symbols(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import intraday_partition_path, remove_intraday_symbols, write_intraday_partition

    day = "2026-03-02"
    frames = [normalize_bar_frame(pd.DataFrame([_row("160000", "1000", "10", "10000", day)]), "kis", day, s)
              for s in ("000001", "000002")]
    write_intraday_partition(pd.concat(frames, ignore_index=True), 1, day, "nxt_aftermarket")
    assert remove_intraday_symbols(1, day, "nxt_aftermarket", set()) == 2
    assert remove_intraday_symbols(1, day, "nxt_aftermarket", {"000001"}) == 1
    assert pd.read_parquet(intraday_partition_path(1, day, "nxt_aftermarket"))["symbol"].tolist() == ["000002"]
    assert remove_intraday_symbols(1, "2026-03-03", "nxt_aftermarket", {"000001"}) == 0


def test_kiwoom_raw_helper_refuses_uncertified_venue_and_malformed_rows(env) -> None:
    from src.backfill.intraday.collector import backfill_kiwoom_raw_bars

    profile, store, _ledger = env
    day = "2025-09-29"
    uncertified = CollectionSettings(COLLECTION_ROOT=profile.COLLECTION_ROOT, COLLECTION_VERIFIED_CHART_ROUTES={"kiwoom:ka10080": "UNKNOWN"})
    _frame, entry = asyncio.run(backfill_kiwoom_raw_bars(
        _FakeKiwoom(day, raw={"000001": "1000"}), None, "000001", day,
        session_tag="nxt_aftermarket", profile=uncertified, capture_store=store, run_id="r",
    ))
    assert entry.status is CaptureStatus.FAILED and entry.reason == "raw_basis_uncertified_venue"
    _frame, entry = asyncio.run(backfill_kiwoom_raw_bars(
        _FakeKiwoom(day, raw={"000001": "not-a-price"}), None, "000001", day,
        session_tag="nxt_aftermarket", profile=profile, capture_store=store, run_id="r2",
    ))
    assert entry.status is CaptureStatus.FAILED and entry.reason.startswith("raw_basis_normalize:")


def _record(ledger: ExtendedBackfillLedger, symbol: str, status: CaptureStatus, day: str = "2026-03-02") -> None:
    ledger.record(day, "nxt_aftermarket", [_entry(symbol, status)], run_id="r", attempted_at=datetime.now(SEOUL))


def test_third_consecutive_failure_becomes_terminal(tmp_path) -> None:
    from src.backfill.intraday.extended_session_backfill import EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS

    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    for _ in range(EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS - 1):
        _record(ledger, "000001", CaptureStatus.FAILED)
    assert "000001" not in ledger.terminal_symbols("2026-03-02", "nxt_aftermarket")
    _record(ledger, "000001", CaptureStatus.FAILED)
    row = _ledger_row(ledger, "000001")
    assert row["status"] == "EXHAUSTED"
    assert int(row["attempts"]) == EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS
    assert row["reason"].startswith("exhausted:")
    assert "000001" in ledger.terminal_symbols("2026-03-02", "nxt_aftermarket")


def test_success_resets_the_attempt_count(tmp_path) -> None:
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    _record(ledger, "000001", CaptureStatus.FAILED)
    _record(ledger, "000001", CaptureStatus.FAILED)
    _record(ledger, "000001", CaptureStatus.COMPLETE)
    row = _ledger_row(ledger, "000001")
    assert (row["status"], int(row["attempts"])) == ("COMPLETE", 0)
    _record(ledger, "000001", CaptureStatus.FAILED)
    row = _ledger_row(ledger, "000001")
    assert (row["status"], int(row["attempts"])) == ("FAILED", 1)


def test_attempts_are_scoped_per_date_and_session(tmp_path) -> None:
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    _record(ledger, "000001", CaptureStatus.FAILED, day="2026-03-02")
    _record(ledger, "000001", CaptureStatus.FAILED, day="2026-03-02")
    _record(ledger, "000001", CaptureStatus.FAILED, day="2026-03-03")
    rows = pd.read_parquet(ledger.path).set_index("snapshot_date")
    assert int(rows.loc["2026-03-03", "attempts"]) == 1
    assert rows.loc["2026-03-03", "status"] == "FAILED"


def test_legacy_ledger_without_attempts_is_upgraded(tmp_path) -> None:
    path = tmp_path / "ledger.parquet"
    pd.DataFrame([{
        "snapshot_date": "2026-03-02", "session": "nxt_aftermarket", "symbol": "000001", "status": "FAILED",
        "rows": 0, "reason": "seed", "run_id": "old", "attempted_at": "2026-03-02T23:00:00+09:00",
        "vendor": "kis", "price_basis": "",
    }]).to_parquet(path, index=False)
    ledger = ExtendedBackfillLedger(path)
    _record(ledger, "000001", CaptureStatus.FAILED)
    row = _ledger_row(ledger, "000001")
    assert (row["status"], int(row["attempts"])) == ("FAILED", 2)


def test_exhausted_keys_are_not_refetched_and_counted(env) -> None:
    from src.backfill.intraday.extended_session_backfill import EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS

    profile, store, ledger = env
    day = "2025-09-29"
    tasks = [ExtendedBackfillTask(day, "nxt_aftermarket", ("067310",))]
    summaries = [
        _run(profile, store, ledger, [_FakeKis(day, traded={"067310"})], tasks,
             _adj_ref(day, "067310"), raw_client=_FakeKiwoom(day, raw={}))
        for _ in range(EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS)
    ]
    assert [s.exhausted for s in summaries] == [0] * EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS
    assert [s.failed for s in summaries] == [0] * EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS
    assert [s.deterministic_exhausted for s in summaries] == [0] * (EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS - 1) + [1]
    assert [s.deterministic_failed for s in summaries] == [1] * EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS
    assert "067310" in ledger.terminal_symbols(day, "nxt_aftermarket")
    kis = _FakeKis(day, traded={"067310"})
    after = _run(profile, store, ledger, [kis], tasks, _adj_ref(day, "067310"), raw_client=_FakeKiwoom(day, raw={}))
    assert after.failed == 0 and after.exhausted == 0


# ---------------------------------------------------------------- regular stream


def _prepared(rows: list[tuple[str, str, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["date", "symbol", "chg_ratio", "tv_clean", "mc_clean", "volume"])


def _superset_screen():
    from src.data.eod_superset import EodSupersetScreen

    return EodSupersetScreen(
        min_change_ratio=0.01,
        max_change_ratio=0.12,
        min_trade_value_100m=100.0,
        min_market_cap_100m=495.0,
        common_stock_only=False,
    )


def _regular_plan(panel: pd.DataFrame, ref, as_of: date | None = None, retention_days: int = 365):
    return enumerate_regular_session_tasks(
        as_of=as_of or date(2026, 3, 3),
        retention_days=retention_days,
        prepared_panel=panel,
        screen=_superset_screen(),
        price_reference=ref,
    )


def test_regular_tasks_use_eod_superset_universe() -> None:
    day = "2026-03-02"
    panel = _prepared([
        (day, "000001", 0.015, 150.0, 600.0, 100.0),
        (day, "000002", 0.005, 500.0, 900.0, 100.0),
        (day, "000003", 0.11, 99.0, 900.0, 100.0),
    ])
    plan = _regular_plan(panel, _raw_ref(day, {"000001", "000002", "000003"}))
    assert plan.tasks == (ExtendedBackfillTask(day, "regular", ("000001",)),)


def test_regular_tasks_respect_retention_and_as_of() -> None:
    retention = 10
    earliest = (AS_OF - timedelta(days=retention)).isoformat()
    before = (AS_OF - timedelta(days=retention + 1)).isoformat()
    panel = _prepared([
        (AS_OF.isoformat(), "000001", 0.05, 500.0, 900.0, 100.0),
        (earliest, "000001", 0.05, 500.0, 900.0, 100.0),
        (before, "000001", 0.05, 500.0, 900.0, 100.0),
    ])
    ref = _ref([
        (AS_OF.isoformat(), "000001", 1000.0, 1000.0),
        (earliest, "000001", 1000.0, 1000.0),
        (before, "000001", 1000.0, 1000.0),
    ])
    plan = _regular_plan(panel, ref, as_of=AS_OF, retention_days=retention)
    assert [task.snapshot_date for task in plan.tasks] == [earliest]


def test_regular_adjusted_symbol_days_are_skipped_without_fetch(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    panel = _prepared([(day, "000001", 0.05, 500.0, 900.0, 100.0)])
    ref = _ref([(day, "000001", 900.0, 1000.0)])
    plan = _regular_plan(panel, ref)
    assert plan.tasks == ()
    assert (plan.skipped_adjusted, plan.skipped_unknown_basis) == (1, 0)
    kis = _FakeKis(day, traded={"000001"}, hms="090000")
    summary = _run(profile, store, ledger, [kis], list(plan.tasks), ref)
    assert kis.requested == []
    assert summary.tasks_done == 0


def test_regular_unknown_basis_is_skipped() -> None:
    day = "2026-03-02"
    panel = _prepared([(day, "000001", 0.05, 500.0, 900.0, 100.0)])
    plan = _regular_plan(panel, _ref([]))
    assert plan.tasks == ()
    assert (plan.skipped_adjusted, plan.skipped_unknown_basis) == (0, 1)


def test_regular_universe_ignores_future_rows() -> None:
    day, nxt = "2026-03-02", "2026-03-03"
    base = _prepared([
        (day, "000001", 0.05, 500.0, 900.0, 100.0),
        (nxt, "000002", 0.05, 500.0, 900.0, 100.0),
    ])
    varied = _prepared([
        (day, "000001", 0.05, 500.0, 900.0, 100.0),
        (nxt, "000001", 0.50, 5.0, 10.0, 0.0),
        (nxt, "000009", 0.50, 5.0, 10.0, 0.0),
    ])
    ref = _ref([
        (day, "000001", 1000.0, 1000.0),
        (nxt, "000001", 1000.0, 1000.0),
        (nxt, "000002", 1000.0, 1000.0),
        (nxt, "000009", 1000.0, 1000.0),
    ])
    # as_of after T+1 keeps the T+1 rows inside the planning window, so only the per-day mask can exclude them.
    later = date(2026, 3, 5)
    first = [task for task in _regular_plan(base, ref, as_of=later).tasks if task.snapshot_date == day]
    second = [task for task in _regular_plan(varied, ref, as_of=later).tasks if task.snapshot_date == day]
    assert first == second == [ExtendedBackfillTask(day, "regular", ("000001",))]


def test_regular_stored_symbols_are_not_refetched_or_overwritten(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import intraday_partition_path, write_intraday_partition

    profile, store, ledger = env
    day = "2026-03-02"
    stored_a = normalize_bar_frame(
        pd.DataFrame([_row("090000", "1000", "10", "10000", day)]), "kis", day, "000001"
    )
    write_intraday_partition(stored_a, 1, day, "regular")
    before = pd.read_parquet(intraday_partition_path(1, day, "regular"))
    kis = _FakeKis(day, traded={"000001", "000002"}, hms="090000")
    summary = _run(
        profile, store, ledger, [kis],
        [ExtendedBackfillTask(day, "regular", ("000001", "000002"))],
        _raw_ref(day, {"000001", "000002"}),
    )
    assert kis.requested == ["000002"]
    assert summary.complete == 1
    after = pd.read_parquet(intraday_partition_path(1, day, "regular"))
    before_a = before[before["symbol"] == "000001"].reset_index(drop=True)
    after_a = after[after["symbol"] == "000001"].reset_index(drop=True)
    assert after_a.equals(before_a)
    assert after[after["symbol"] == "000002"]["vendor"].tolist() == ["kis"]


def test_unreadable_partition_fails_loud_after_finishing_readable_tasks(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    bad_day, good_day = "2026-03-02", "2026-03-03"
    corrupt = intraday_partition_path(1, bad_day, "regular")
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"not a parquet file")
    kis = _FakeKis(good_day, traded={"000002"}, hms="090000")

    with pytest.raises(OSError, match=f"existing partition evidence.*{bad_day}/regular"):
        _run(
            profile, store, ledger, [kis],
            [
                ExtendedBackfillTask(bad_day, "regular", ("000001",)),
                ExtendedBackfillTask(good_day, "regular", ("000002",)),
            ],
            _ref([(bad_day, "000001", 1000.0, 1000.0), (good_day, "000002", 1000.0, 1000.0)]),
        )

    assert kis.requested == ["000002"]
    assert ledger.terminal_symbols(good_day, "regular") == frozenset({"000002"})


def test_regular_backfill_resumes_from_ledger(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day1, day2 = "2026-03-02", "2026-03-03"
    ledger.record(
        day1, "regular", [_entry("000002", CaptureStatus.COMPLETE, session="regular")],
        run_id="seed", attempted_at=datetime.now(SEOUL),
    )
    tasks = [
        ExtendedBackfillTask(day1, "regular", ("000001", "000002")),
        ExtendedBackfillTask(day2, "regular", ("000003",)),
    ]
    ref = _ref([
        (day1, "000001", 1000.0, 1000.0),
        (day1, "000002", 1000.0, 1000.0),
        (day2, "000003", 1000.0, 1000.0),
    ])
    stop = datetime(2026, 9, 29, 6, 50, tzinfo=SEOUL)
    ticks = iter([stop - timedelta(minutes=1)] * 4 + [stop] * 30)
    kis1 = _FakeKis(day1, traded={"000001", "000003"}, hms="090000")
    first = _run(profile, store, ledger, [kis1], tasks, ref, now_fn=lambda: next(ticks), stop_at=stop)
    assert first.tasks_done == 1 and first.stopped_by_deadline is True
    assert kis1.requested == ["000001"]
    part1_before = pd.read_parquet(intraday_partition_path(1, day1, "regular"))
    kis2 = _FakeKis(day2, traded={"000001", "000003"}, hms="090000")
    _run(profile, store, ledger, [kis2], tasks, ref)
    assert kis2.requested == ["000003"]
    assert pd.read_parquet(intraday_partition_path(1, day1, "regular")).equals(part1_before)
    assert ledger.terminal_symbols(day1, "regular") == frozenset({"000001", "000002"})


def test_unified_order_puts_oldest_regular_first(env) -> None:
    profile, store, ledger = env
    old, new = "2026-03-02", "2026-03-10"
    tasks = [
        ExtendedBackfillTask(new, "nxt_aftermarket", ("000002",)),
        ExtendedBackfillTask(old, "regular", ("000001",)),
    ]
    ref = _ref([(old, "000001", 1000.0, 1000.0), (new, "000002", 1000.0, 1000.0)])
    stop = datetime(2026, 9, 29, 6, 50, tzinfo=SEOUL)
    ticks = iter([stop - timedelta(minutes=1)] * 4 + [stop] * 30)
    kis = _FakeKis(old, traded={"000001", "000002"}, hms="090000")
    summary = _run(profile, store, ledger, [kis], tasks, ref, now_fn=lambda: next(ticks), stop_at=stop)
    assert summary.tasks_done == 1
    assert kis.requested == ["000001"]


def test_extended_only_task_list_is_unchanged() -> None:
    ph = _ph([("2026-03-02", "000001", 110.0, 100.0)])
    kis_tasks = enumerate_extended_session_tasks(
        as_of=AS_OF, retention_days=365, min_change_ratio=0.025,
        price_history=ph, candidate_pairs=_pairs([]),
    )
    regular_plan = RegularBackfillPlan(
        tasks=(ExtendedBackfillTask("2026-03-02", "regular", ("000001",)),),
        skipped_adjusted=0,
        skipped_unknown_basis=0,
    )
    assert _select_backfill_tasks(kis_tasks, regular_plan, run_extended=True, run_regular=False) == kis_tasks
    assert _select_backfill_tasks(kis_tasks, None, run_extended=True, run_regular=False) == kis_tasks


def test_regular_coverage_summary_counts_resolved_and_expiry(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import write_intraday_partition

    profile, store, ledger = env
    day1, day2 = "2026-03-02", "2026-03-03"
    plan = RegularBackfillPlan(
        tasks=(
            ExtendedBackfillTask(day1, "regular", ("000001", "000002")),
            ExtendedBackfillTask(day2, "regular", ("000003", "000004")),
        ),
        skipped_adjusted=0,
        skipped_unknown_basis=0,
    )
    ledger.record(
        day1, "regular", [_entry("000001", CaptureStatus.COMPLETE, session="regular")],
        run_id="seed", attempted_at=datetime.now(SEOUL),
    )
    stored = normalize_bar_frame(
        pd.DataFrame([_row("090000", "1000", "10", "10000", day2)]), "kis", day2, "000003"
    )
    write_intraday_partition(stored, 1, day2, "regular")
    coverage = summarize_regular_backfill_coverage(plan, ledger, as_of=AS_OF, retention_days=365)
    assert (coverage.symbol_days_total, coverage.symbol_days_resolved, coverage.symbol_days_pending) == (4, 2, 2)
    assert (coverage.days_total, coverage.days_resolved) == (2, 0)
    assert coverage.oldest_pending_date == day1
    assert coverage.oldest_pending_expiry_days == 365 - (AS_OF - date.fromisoformat(day1)).days


def test_regular_coverage_summary_propagates_unreadable_partition(env) -> None:
    profile, store, ledger = env
    plan = RegularBackfillPlan(
        tasks=(ExtendedBackfillTask("2026-03-02", "regular", ("000001",)),),
        skipped_adjusted=0,
        skipped_unknown_basis=0,
    )

    def _boom(snapshot_date: str, session: str) -> set[str]:
        raise OSError("unreadable evidence")

    with pytest.raises(OSError, match="unreadable evidence"):
        summarize_regular_backfill_coverage(
            plan, ledger, as_of=AS_OF, retention_days=365, stored_symbols=_boom
        )


def test_regular_empty_answers_exhaust_after_attempt_cap(env) -> None:
    from src.backfill.intraday.extended_session_backfill import EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    tasks = [ExtendedBackfillTask(day, "regular", ("000009",))]
    ref = _raw_ref(day, {"000009"})
    statuses: list[str] = []
    for _ in range(EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS):
        _run(profile, store, ledger, [_FakeKis(day, traded=set())], tasks, ref)
        rows = pd.read_parquet(ledger.path)
        statuses.append(str(rows[rows["symbol"] == "000009"].iloc[-1]["status"]))
    assert statuses == ["FAILED"] * (EXTENDED_BACKFILL_MAX_FAILED_ATTEMPTS - 1) + ["EXHAUSTED"]
    assert "000009" in ledger.terminal_symbols(day, "regular")
    target = intraday_partition_path(1, day, "regular")
    assert not target.exists() or "000009" not in pd.read_parquet(
        target, columns=["symbol"]
    )["symbol"].tolist()


def _run_dir_pending(store, day: str) -> dict[str, list]:
    from src.data.capture_contracts import CaptureStatus

    out: dict[str, list] = {}
    for manifest in store.read_manifests(day):
        if manifest.status is not CaptureStatus.PENDING:
            continue
        key = manifest.context.run_id
        out.setdefault(key, []).append(manifest)
    return out


def test_two_client_task_publishes_single_full_pending_checkpoint(env, caplog) -> None:
    import logging

    profile, store, ledger = env
    day = "2026-03-02"
    symbols = ("000001", "000002", "000003", "000004")
    clients = [_FakeKis(day, traded=set(symbols)), _FakeKis(day, traded=set(symbols))]
    with caplog.at_level(logging.WARNING):
        _run(profile, store, ledger, clients, [ExtendedBackfillTask(day, "nxt_aftermarket", symbols)],
             _raw_ref(day, set(symbols)))
    pending = _run_dir_pending(store, day)
    assert len(pending) == 1
    manifest = next(iter(pending.values()))[0]
    assert [e.symbol for e in manifest.entries] == list(symbols)
    assert all(e.status is CaptureStatus.PENDING for e in manifest.entries)
    assert "pending_manifest_conflict" not in caplog.text


def test_pending_checkpoint_and_final_manifest_share_run_id(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    symbols = ("000001", "000002", "000003", "000004")
    clients = [_FakeKis(day, traded=set(symbols)), _FakeKis(day, traded=set(symbols))]
    _run(profile, store, ledger, clients, [ExtendedBackfillTask(day, "nxt_aftermarket", symbols)],
         _raw_ref(day, set(symbols)))
    run_dirs = [d for d in (store.root / "manifests" / day).iterdir() if d.is_dir()]
    assert len(run_dirs) == 1
    names = sorted(p.name for p in run_dirs[0].iterdir())
    assert names == ["manifest-complete.json", "manifest-pending.json"]
    manifests = {m.status: m for m in store.read_manifests(day)}
    assert manifests[CaptureStatus.PENDING].context.run_id == manifests[CaptureStatus.COMPLETE].context.run_id
    assert {e.symbol for e in manifests[CaptureStatus.COMPLETE].entries} == set(symbols)


def test_pending_checkpoint_lists_only_pending_symbols(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import write_intraday_partition

    profile, store, ledger = env
    day = "2026-03-02"
    ledger.record(day, "nxt_aftermarket", [_entry("000001", CaptureStatus.COMPLETE)],
                  run_id="seed", attempted_at=datetime.now(SEOUL))
    stored = normalize_bar_frame(pd.DataFrame([_row("160000", "1000", "10", "10000", day)]), "kis", day, "000002")
    write_intraday_partition(stored, 1, day, "nxt_aftermarket")
    _run(profile, store, ledger, [_FakeKis(day, traded={"000003"})],
         [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002", "000003"))],
         _raw_ref(day, {"000003"}))
    pending = _run_dir_pending(store, day)
    assert len(pending) == 1
    assert [e.symbol for e in next(iter(pending.values()))[0].entries] == ["000003"]


def test_single_client_task_publishes_single_pending_checkpoint(env, caplog) -> None:
    import logging

    profile, store, ledger = env
    day = "2026-03-02"
    symbols = ("000001", "000002")
    with caplog.at_level(logging.WARNING):
        _run(profile, store, ledger, [_FakeKis(day, traded=set(symbols))],
             [ExtendedBackfillTask(day, "nxt_aftermarket", symbols)], _raw_ref(day, set(symbols)))
    pending = _run_dir_pending(store, day)
    assert len(pending) == 1
    assert [e.symbol for e in next(iter(pending.values()))[0].entries] == list(symbols)
    assert "pending_manifest_conflict" not in caplog.text


def test_pending_checkpoint_precedes_vendor_requests(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    symbols = ("000001", "000002")
    seen: list[bool] = []

    class _OrderKis(_FakeKis):
        async def get_historical_minute_chart(self, session, code, target_date, **kwargs):
            run_dirs = list((store.root / "manifests" / day).glob("*/manifest-pending.json"))
            seen.append(bool(run_dirs))
            return await super().get_historical_minute_chart(session, code, target_date, **kwargs)

    _run(profile, store, ledger, [_OrderKis(day, traded=set(symbols))],
         [ExtendedBackfillTask(day, "nxt_aftermarket", symbols)], _raw_ref(day, set(symbols)))
    assert seen and all(seen)


def _summary(**kw) -> ExtendedBackfillSummary:
    base = {
        "tasks_done": 1, "tasks_remaining": 0, "complete": 5, "no_trades": 2,
        "not_listed": 1, "failed": 0, "stopped_by_deadline": False,
        "exhausted": 0, "pending_conflicts": 0,
    }
    base.update(kw)
    return ExtendedBackfillSummary(**base)


def test_classify_clean_run_is_ok() -> None:
    assert classify_extended_backfill_outcome(_summary()) == ("OK", "")


def test_classify_failed_entries_degrade() -> None:
    assert classify_extended_backfill_outcome(_summary(failed=2, complete=0)) == ("DEGRADED", "failed")


def test_classify_exhausted_leads_reason() -> None:
    assert classify_extended_backfill_outcome(_summary(failed=1, exhausted=1, complete=0)) == (
        "DEGRADED", "exhausted,failed")


def test_classify_pending_conflict_degrades() -> None:
    assert classify_extended_backfill_outcome(_summary(pending_conflicts=1)) == (
        "DEGRADED", "pending_manifest_conflict")


def test_classify_all_tokens_fixed_order() -> None:
    summary = _summary(failed=3, exhausted=1, pending_conflicts=2, complete=0)
    assert classify_extended_backfill_outcome(summary) == (
        "DEGRADED", "exhausted,failed,pending_manifest_conflict")


def test_classify_deadline_stop_alone_is_ok() -> None:
    summary = _summary(stopped_by_deadline=True, tasks_remaining=4)
    assert classify_extended_backfill_outcome(summary) == ("OK", "")


def test_runner_counts_pending_conflict_without_aborting_task(env) -> None:
    from src.data.capture_contracts import CaptureStatus

    profile, store, ledger = env
    day = "2026-03-02"
    real_publish = store.publish_manifest

    def _conflict(manifest) -> None:
        if manifest.status is CaptureStatus.PENDING:
            raise ValueError("conflicting immutable artifact identity")
        real_publish(manifest)

    store.publish_manifest = _conflict  # type: ignore[method-assign]
    summary = _run(profile, store, ledger, [_FakeKis(day, traded={"000001"})],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))],
                   _raw_ref(day, {"000001"}))
    assert summary.pending_conflicts == 1
    assert summary.complete == 1
    assert any(m.status is CaptureStatus.COMPLETE for m in store.read_manifests(day))
    assert "000001" in ledger.terminal_symbols(day, "nxt_aftermarket")


def test_runner_without_conflict_reports_zero(env) -> None:
    profile, store, ledger = env
    day = "2026-03-02"
    symbols = ("000001", "000002")
    summary = _run(profile, store, ledger,
                   [_FakeKis(day, traded=set(symbols)), _FakeKis(day, traded=set(symbols))],
                   [ExtendedBackfillTask(day, "nxt_aftermarket", symbols)],
                   _raw_ref(day, set(symbols)))
    assert summary.pending_conflicts == 0


def test_structural_failure_terminates_on_first_attempt(tmp_path) -> None:
    from src.backfill.intraday.extended_session_backfill import (
        RecordResult,
        STRUCTURAL_FAILURE_REASONS,
        _DETERMINISTIC_FAILURE_REASONS,
        is_structural_failure,
    )

    assert STRUCTURAL_FAILURE_REASONS < _DETERMINISTIC_FAILURE_REASONS
    assert is_structural_failure("price_basis_no_raw_source") is True
    assert is_structural_failure("exhausted:price_basis_no_raw_source") is True
    assert is_structural_failure("price_basis_raw_basis_unavailable") is False
    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    result = ledger.record(
        "2026-03-02", "nxt_aftermarket", [_entry("000001", CaptureStatus.FAILED)],
        run_id="r", attempted_at=datetime.now(SEOUL),
    )
    assert isinstance(result, RecordResult)
    assert result == RecordResult(newly_exhausted=0, newly_exhausted_actionable=0)
    ledger2 = ExtendedBackfillLedger(tmp_path / "ledger2.parquet")
    structural = _entry("000001", CaptureStatus.FAILED).model_copy(
        update={"reason": "price_basis_no_raw_source"}
    )
    first = ledger2.record(
        "2026-03-02", "nxt_aftermarket", [structural],
        run_id="r", attempted_at=datetime.now(SEOUL),
    )
    assert first == RecordResult(newly_exhausted=1, newly_exhausted_actionable=0)
    row = _ledger_row(ledger2, "000001")
    assert row["status"] == "EXHAUSTED" and row["reason"] == "exhausted:price_basis_no_raw_source"
    assert int(row["attempts"]) == 1
    assert "000001" in ledger2.terminal_symbols("2026-03-02", "nxt_aftermarket")


def test_deterministic_only_night_is_ok_and_actionable_degrades() -> None:
    assert classify_extended_backfill_outcome(_summary(
        failed=0, exhausted=0, deterministic_failed=2, deterministic_exhausted=1)) == ("OK", "")
    assert classify_extended_backfill_outcome(_summary(failed=1)) == ("DEGRADED", "failed")
    assert classify_extended_backfill_outcome(_summary(exhausted=1)) == ("DEGRADED", "exhausted")
    assert classify_extended_backfill_outcome(_summary(pending_conflicts=1)) == (
        "DEGRADED", "pending_manifest_conflict")


def test_structural_and_transient_split_in_runner(env, caplog) -> None:
    import logging

    profile, store, ledger = env
    day = "2026-09-20"
    krx_task = ExtendedBackfillTask(day, "krx_aftermarket", ("000001", "000002"))
    kis = _FakeKis(day, traded={"000001", "000002"}, fail={"000002"})
    ref = _ref([(day, "000001", 5300.0, 1060.0), (day, "000002", 1000.0, 1000.0)])
    with caplog.at_level(logging.INFO):
        summary = _run(profile, store, ledger, [kis], [krx_task], ref, raw_client=None)
    assert summary.failed == 1
    assert summary.deterministic_failed == 1
    assert summary.deterministic_exhausted == 1
    assert summary.exhausted == 0
    metrics = asdict(summary)
    assert metrics["deterministic_failed"] == 1 and metrics["deterministic_exhausted"] == 1
    assert "deterministic_failed=1" in caplog.text
    retry = _FakeKis(day, traded={"000001", "000002"}, fail={"000002"})
    _run(profile, store, ledger, [retry], [krx_task], ref)
    assert retry.requested == ["000002"]


@pytest.mark.parametrize("prior_attempts", [0, 1, 2])
@pytest.mark.parametrize("marker", ["", "reopened:exhausted:"])
def test_structural_failure_resets_prior_attempts(env, prior_attempts, marker) -> None:
    _, _, ledger = env
    day = "2026-03-02"
    for _ in range(prior_attempts):
        _record(ledger, "000001", CaptureStatus.FAILED)
    entry = _entry("000001", CaptureStatus.FAILED).model_copy(
        update={"reason": f"{marker}price_basis_no_raw_source"}
    )
    result = ledger.record(day, "nxt_aftermarket", [entry], run_id="r", attempted_at=datetime.now(SEOUL))
    assert (result.newly_exhausted, result.newly_exhausted_actionable) == (1, 0)
    assert _ledger_row(ledger, "000001")["attempts"] == 1


@pytest.mark.parametrize(("reason", "actionable"), [
    ("price_basis_raw_basis_unavailable", 0), ("price_basis_unknown", 0), ("normalize:ValueError", 1),
])
def test_nonstructural_failure_ladder_returns_actionability(env, reason, actionable) -> None:
    _, _, ledger = env
    entry = _entry("000001", CaptureStatus.FAILED).model_copy(update={"reason": reason})
    for attempt in range(1, 4):
        result = ledger.record("2026-03-02", "nxt_aftermarket", [entry], run_id="r", attempted_at=datetime.now(SEOUL))
        exhausted = int(attempt == 3)
        assert (result.newly_exhausted, result.newly_exhausted_actionable) == (exhausted, exhausted * actionable)
        row = _ledger_row(ledger, "000001")
        assert row["attempts"] == attempt
        assert row["status"] == ("EXHAUSTED" if exhausted else "FAILED")


@pytest.mark.parametrize("actionable", [False, True])
def test_main_logs_split_and_records_outcome_without_deterministic_alerts(monkeypatch, tmp_path, caplog, actionable) -> None:
    import json
    import logging
    import sys

    from src.api.kis import key_pool
    from src.backfill.intraday import extended_session_backfill as mod
    from src.tools import run_outcome

    summary = _summary(failed=int(actionable), deterministic_failed=1, deterministic_exhausted=1)
    monkeypatch.setattr(sys, "argv", ["extended-backfill", "--as-of", "2026-10-23"])
    monkeypatch.setattr(key_pool, "resolve_research_credentials", lambda *a, **kw: [object()])
    monkeypatch.setattr(mod, "CollectionSettings", lambda: CollectionSettings(COLLECTION_BACKFILL_SLOTS=("2",)))

    def finish(coro):
        coro.close()
        return summary

    monkeypatch.setattr(mod.asyncio, "run", finish)
    monkeypatch.setattr(run_outcome.settings, "DATA_DIR", tmp_path)
    sent = []
    monkeypatch.setattr("src.tools.alerts.dispatch_page", lambda *args: sent.append(args) or {"email": True})
    with caplog.at_level(logging.INFO):
        mod.main()
    done = [rec.message for rec in caplog.records if "stage=extended_backfill status=DONE" in rec.message]
    assert len(done) == 1
    assert f"failed={int(actionable)} exhausted=0 deterministic_failed=1 deterministic_exhausted=1" in done[0]
    assert "price_basis" not in done[0]
    event = json.loads(run_outcome.run_events_path("2026-10-23").read_text())
    assert event["metrics"] == asdict(summary)
    assert event["outcome"] == ("DEGRADED" if actionable else "OK")
    assert event["reason"] == ("failed" if actionable else "")
    assert sent == []  # extended backfill is SILENT under the paging policy


def test_summary_construction_defaults_remain_compatible() -> None:
    summary = ExtendedBackfillSummary(1, 0, 1, 0, 0, 0, False)
    assert (summary.deterministic_failed, summary.deterministic_exhausted) == (0, 0)
    assert classify_extended_backfill_outcome(summary) == ("OK", "")


# ---------------------------------------------------------------- adjusted copy


def _adjusted_case(kind: str) -> tuple[str, str, object, object]:
    """(day, session, price reference, raw client) for one adjusted-copy outcome."""
    if kind == "no_raw_source_krx":
        day = "2026-09-20"
        return day, "krx_aftermarket", _adj_ref(day, "000001", 5300.0, 1060.0), _FakeKiwoom(day, raw={"000001": "1060"})
    day = "2026-03-02"
    if kind == "no_raw_source_unconfigured":
        return day, "nxt_aftermarket", _adj_ref(day, "000001", 5300.0, 1060.0), None
    if kind == "raw_basis_unavailable":
        return day, "nxt_aftermarket", _adj_ref(day, "000001", 5300.0, 1060.0), _FakeKiwoom(day, raw={})
    if kind == "kis_raw":
        return day, "nxt_aftermarket", _raw_ref(day, {"000001"}), _FakeKiwoom(day, raw={})
    if kind == "kiwoom_raw":
        return day, "nxt_aftermarket", _adj_ref(day, "000001", 5300.0, 1060.0), _FakeKiwoom(day, raw={"000001": "1060"})
    if kind == "unknown":
        return day, "nxt_aftermarket", _ref([]), _FakeKiwoom(day, raw={"000001": "1060"})
    if kind == "raw_transport":
        return day, "nxt_aftermarket", _adj_ref(day, "000001", 5300.0, 1060.0), _FakeKiwoom(day, raw={}, error={"000001"})
    raise AssertionError(kind)


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("no_raw_source_krx", "exhausted:price_basis_no_raw_source"),
        ("no_raw_source_unconfigured", "exhausted:price_basis_no_raw_source"),
        ("raw_basis_unavailable", "price_basis_raw_basis_unavailable"),
    ],
)
def test_discarded_kis_bars_are_kept_in_the_separate_adjusted_store(env, caplog, kind, reason) -> None:
    import logging

    from src.data.intraday_store import intraday_partition_path, kis_adjusted_partition_path

    profile, store, ledger = env
    day, session, reference, raw = _adjusted_case(kind)
    kis = _FakeKis(day, traded={"000001"}, bars={"000001": ("5300", "10", "53000")}, hms="160000")
    with caplog.at_level(logging.INFO):
        summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, session, ("000001",))],
                       reference, raw_client=raw)
    assert summary.adjusted_kept == 1 and summary.complete == 0 and summary.deterministic_failed == 1
    assert not intraday_partition_path(1, day, session).exists()
    kept = pd.read_parquet(kis_adjusted_partition_path(day, session))
    assert kept["symbol"].tolist() == ["000001"] and kept["close"].tolist() == [5300]
    assert set(kept["price_basis"]) == {"kis_adjusted"} and set(kept["session"]) == {session}
    assert set(kept["snapshot_date"]) == {day} and set(kept["vendor"]) == {"kis"}
    row = _ledger_row(ledger, "000001")
    assert row["reason"] == reason and bool(row["adjusted_copy"]) is True
    assert row["status"] == ("EXHAUSTED" if reason.startswith("exhausted:") else "FAILED")
    assert sum("adjusted_kept=1" in rec.message for rec in caplog.records) == 1


@pytest.mark.parametrize("kind", ["kis_raw", "kiwoom_raw", "unknown", "raw_transport"])
def test_other_basis_outcomes_write_no_adjusted_copy(env, kind) -> None:
    from src.data.intraday_store import kis_adjusted_partition_path

    profile, store, ledger = env
    day, session, reference, raw = _adjusted_case(kind)
    summary = _run(profile, store, ledger, [_FakeKis(day, traded={"000001"})],
                   [ExtendedBackfillTask(day, session, ("000001",))], reference, raw_client=raw)
    assert summary.adjusted_kept == 0
    assert not kis_adjusted_partition_path(day, session).exists()
    assert bool(_ledger_row(ledger, "000001")["adjusted_copy"]) is False


def test_adjusted_copy_never_enters_the_raw_basis_partition(env) -> None:
    from src.data.intraday_store import intraday_partition_path, kis_adjusted_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    reference = _ref([(day, "000001", 1000.0, 1000.0), (day, "000002", 5300.0, 1060.0)])
    kis = _FakeKis(day, traded={"000001", "000002"}, bars={"000002": ("5300", "10", "53000")})
    _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
         reference, raw_client=_FakeKiwoom(day, raw={}))
    raw_rows = pd.read_parquet(intraday_partition_path(1, day, "nxt_aftermarket"))
    assert raw_rows["symbol"].tolist() == ["000001"] and "price_basis" not in raw_rows.columns
    kept = pd.read_parquet(kis_adjusted_partition_path(day, "nxt_aftermarket"))
    assert kept["symbol"].tolist() == ["000002"]


def test_rerun_replaces_the_adjusted_copy_without_duplicates(env) -> None:
    from src.data.intraday_store import kis_adjusted_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    reference = _ref([(day, "000001", 5300.0, 1060.0), (day, "000002", 5300.0, 1060.0)])
    task = [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))]
    _run(profile, store, ledger, [_FakeKis(day, traded={"000001", "000002"})], task, reference,
         raw_client=_FakeKiwoom(day, raw={}))
    first = pd.read_parquet(kis_adjusted_partition_path(day, "nxt_aftermarket"))
    _run(profile, store, ledger, [_FakeKis(day, traded={"000001"}, bars={"000001": ("5400", "10", "54000")})],
         [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))], reference, raw_client=_FakeKiwoom(day, raw={}))
    second = pd.read_parquet(kis_adjusted_partition_path(day, "nxt_aftermarket")).set_index("symbol")
    assert len(first) == 2 and len(second) == 2
    assert second.loc["000001", "close"] == 5400 and second.loc["000002", "close"] == 1000
    _run(profile, store, ledger, [_FakeKis(day, traded={"000001"}, bars={"000001": ("5400", "10", "54000")})],
         [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001",))], reference, raw_client=_FakeKiwoom(day, raw={}))
    third = pd.read_parquet(kis_adjusted_partition_path(day, "nxt_aftermarket"))
    pd.testing.assert_frame_equal(third.set_index("symbol"), second)


def test_adjusted_writer_rejects_foreign_rows_and_ignores_empty_input(env) -> None:
    from src.data.intraday_schema import normalize_bar_frame
    from src.data.intraday_store import kis_adjusted_partition_path, write_kis_adjusted_partition

    day = "2026-03-02"
    assert write_kis_adjusted_partition({}, day, "nxt_aftermarket") == 0
    assert not kis_adjusted_partition_path(day, "nxt_aftermarket").exists()
    bars = normalize_bar_frame(pd.DataFrame([_row("160000", "1000", "10", "10000", day)]), "kis", day, "000001")
    with pytest.raises(ValueError, match="Empty adjusted frame"):
        write_kis_adjusted_partition({"000001": bars.iloc[0:0]}, day, "nxt_aftermarket")
    with pytest.raises(ValueError, match="another symbol"):
        write_kis_adjusted_partition({"000002": bars}, day, "nxt_aftermarket")
    with pytest.raises(ValueError, match="Unknown intraday session"):
        write_kis_adjusted_partition({"000001": bars}, day, "bogus")
    assert not kis_adjusted_partition_path(day, "nxt_aftermarket").exists()


def test_legacy_ledger_without_adjusted_copy_column_loads_and_reopens(env) -> None:
    from src.backfill.intraday.extended_session_backfill import ReopenSelector
    from src.data.intraday_store import kis_adjusted_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    legacy = pd.DataFrame([
        {"snapshot_date": day, "session": "nxt_aftermarket", "symbol": "000001", "status": "EXHAUSTED", "rows": 0,
         "reason": "exhausted:price_basis_raw_basis_unavailable", "run_id": "old",
         "attempted_at": "2026-03-03T01:00:00+09:00", "vendor": "kis", "price_basis": "", "attempts": 3},
        {"snapshot_date": day, "session": "nxt_aftermarket", "symbol": "000002", "status": "COMPLETE", "rows": 1,
         "reason": "", "run_id": "old", "attempted_at": "2026-03-03T01:00:00+09:00", "vendor": "kis",
         "price_basis": "kis_raw", "attempts": 0},
    ])
    legacy.to_parquet(ledger.path, index=False)
    assert ledger.terminal_symbols(day, "nxt_aftermarket") == frozenset({"000001", "000002"})
    ledger.record_cached_absent(day, "nxt_aftermarket", ["000009"], reason="cached", run_id="c",
                                attempted_at=datetime.now(SEOUL))
    plan = ledger.reopen_exhausted(
        ReopenSelector(reason_prefix="price_basis_raw_basis_unavailable", date_from=day),
        as_of=AS_OF, retention_days=365, apply=True, run_id="reopen-t", attempted_at=datetime.now(SEOUL),
    )
    assert plan.reopened == 1 and plan.keys == ((day, "nxt_aftermarket", "000001"),)
    reference = _ref([(day, "000001", 5300.0, 1060.0), (day, "000002", 1000.0, 1000.0)])
    kis = _FakeKis(day, traded={"000001", "000002"})
    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
                   reference, raw_client=_FakeKiwoom(day, raw={}))
    assert kis.requested == ["000001"] and summary.adjusted_kept == 1
    assert kis_adjusted_partition_path(day, "nxt_aftermarket").exists()
    rows = pd.read_parquet(ledger.path).set_index("symbol")
    assert rows.loc["000001", "status"] == "EXHAUSTED"
    assert rows.loc["000001", "reason"] == "exhausted:price_basis_raw_basis_unavailable"
    assert bool(rows.loc["000001", "adjusted_copy"]) is True and bool(rows.loc["000002", "adjusted_copy"]) is False


def _evict_partition(path, symbols) -> None:
    import json

    from src.data.partition_eviction import tombstone_path

    path.parent.mkdir(parents=True, exist_ok=True)
    tombstone_path(path).write_text(json.dumps({
        "partition": "p", "remote_path": "r", "md5": "0" * 32, "size": 1, "rows": 1,
        "symbols": list(symbols), "evicted_at": "t",
    }))


def test_evicted_partition_counts_tombstone_symbols_as_stored(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    _evict_partition(intraday_partition_path(1, day, "nxt_aftermarket"), ("000001", "000002"))
    kis = _FakeKis(day, traded={"000001", "000002"})

    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
                   _raw_ref(day, {"000001", "000002"}))

    assert kis.requested == [] and summary.evicted == 0


def test_evicted_write_is_terminal_skip(env) -> None:
    from src.data.intraday_store import intraday_partition_path

    profile, store, ledger = env
    day = "2026-03-02"
    _evict_partition(intraday_partition_path(1, day, "nxt_aftermarket"), ("000001",))
    kis = _FakeKis(day, traded={"000002"})

    summary = _run(profile, store, ledger, [kis], [ExtendedBackfillTask(day, "nxt_aftermarket", ("000001", "000002"))],
                   _raw_ref(day, {"000002"}))

    assert summary.evicted == 1 and summary.failed == 0 and summary.complete == 0
    assert kis.requested == [] and summary.tasks_done == 1
    assert classify_extended_backfill_outcome(summary)[0] == "OK"
    assert not ledger.terminal_symbols(day, "nxt_aftermarket")


def test_backfill_change_threshold_prefers_env_then_private_store() -> None:
    from src.backfill.intraday.extended_session_backfill import _backfill_min_change_ratio
    from src.config.collection import CollectionSettings
    from src.strategy.store import strategy_values

    # Given: one profile with an operator override and one without
    overridden = CollectionSettings(COLLECTION_BACKFILL_MIN_CHANGE_RATIO=0.045, _env_file=None)
    unset = CollectionSettings(COLLECTION_BACKFILL_MIN_CHANGE_RATIO=None, _env_file=None)

    # When / Then: the override wins; otherwise the store's training-screen lower bound applies
    assert _backfill_min_change_ratio(overridden) == pytest.approx(0.045)
    assert _backfill_min_change_ratio(unset) == strategy_values().universe_chg_min


def test_regular_backfill_follows_sessions_arg() -> None:
    """The regular stream runs whenever selected, with no separate enable switch."""
    regular_task = ExtendedBackfillTask("2026-03-02", "regular", ("000001",))
    regular_plan = RegularBackfillPlan(tasks=(regular_task,), skipped_adjusted=0, skipped_unknown_basis=0)

    assert _select_backfill_tasks([], regular_plan, run_extended=False, run_regular=True) == [regular_task]
    assert _select_backfill_tasks([], regular_plan, run_extended=False, run_regular=False) == []


def test_noop_tasks_demoted_to_debug(env, caplog) -> None:
    import logging

    profile, store, ledger = env
    done_day, work_day, settled = "2026-03-02", "2026-03-03", "000001"
    ledger.record(done_day, "nxt_aftermarket", [_entry(settled, CaptureStatus.COMPLETE)],
                  run_id="seed", attempted_at=datetime.now(SEOUL))
    tasks = [
        ExtendedBackfillTask(done_day, "nxt_aftermarket", (settled,)),
        ExtendedBackfillTask(work_day, "nxt_aftermarket", ("000003",)),
    ]
    with caplog.at_level(logging.DEBUG, logger="src.backfill.intraday.extended_session_backfill"):
        _run(profile, store, ledger, [_FakeKis(work_day, traded={"000003"})], tasks, _raw_ref(work_day, {"000003"}))
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    per_task = [m for m in infos if "stage=extended_backfill date=" in m]
    assert len(per_task) == 1 and f"date={work_day}" in per_task[0]
    adjusted = [m for m in infos if "stage=extended_backfill_adjusted_copy" in m]
    assert len(adjusted) == 1 and "tasks_noop=1" in adjusted[0]
