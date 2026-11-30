"""NXT premarket order-book capture invariant guards."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Any

import pytest

_SPARSE = ("080100", "082000", "083500", "084500")
_SKIP = ("083930-084130",)


def _seoul(hour: int, minute: int, second: int = 0) -> dt.datetime:
    from src.data.capture_contracts import SEOUL

    return dt.datetime(2026, 9, 29, hour, minute, second, tzinfo=SEOUL)


def _rounds(**overrides: Any) -> tuple[Any, ...]:
    from src.daily.premarket_book import premarket_book_rounds

    kwargs: dict[str, Any] = {
        "dense_seconds": 60,
        "sparse_times": _SPARSE,
        "sparse_span_seconds": 150,
        "skip_windows": _SKIP,
    }
    kwargs.update(overrides)
    return premarket_book_rounds(dt.date(2026, 9, 29), **kwargs)


def _listed_book() -> dict[str, Any]:
    return {"rt_cd": "0", "output1": {"aspr_acpt_hour": "080511", "askp1": "1000"}}


def _unlisted_book() -> dict[str, Any]:
    return {"rt_cd": "0", "output1": {"aspr_acpt_hour": None}, "output2": {"stck_prpr": "0"}}


class _Session:
    async def __aenter__(self) -> Any:
        return object()

    async def __aexit__(self, *args: Any) -> bool:
        return False


class _FakeClient:
    """Records every order-book request; no network, no order or balance surface."""

    def __init__(self, handler: Any, clock: dict[str, dt.datetime] | None = None, step_seconds: int = 0) -> None:
        self._handler = handler
        self._clock = clock
        self._step = step_seconds
        self.calls: list[tuple[str | None, str]] = []

    def create_session(self) -> _Session:
        return _Session()

    async def get_orderbook_snapshot(self, session: Any, code: str, market_div_code: str | None = None) -> dict[str, Any]:
        self.calls.append((market_div_code, code))
        if self._clock is not None and self._step:
            self._clock["now"] += dt.timedelta(seconds=self._step)
        return self._handler(market_div_code, code)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _timed(start: dt.datetime) -> tuple[dict[str, dt.datetime], Any]:
    state = {"now": start}

    async def _sleep(seconds: float) -> None:
        state["now"] += dt.timedelta(seconds=seconds)

    return state, _sleep


def _profile(tmp_path: Path, **overrides: Any) -> Any:
    from src.config.collection import CollectionSettings

    base: dict[str, Any] = {"COLLECTION_ROOT": tmp_path / "capture"}
    base.update(overrides)
    return CollectionSettings(**base)


def test_rounds_respect_window() -> None:
    """Every round lies inside (08:00, 08:50), is sorted and unique, and includes the sparse instants."""
    rounds = _rounds()
    instants = [item.scheduled_at for item in rounds]

    assert instants == sorted(instants)
    assert len(set(instants)) == len(instants)
    assert all(_seoul(8, 0) < at < _seoul(8, 50) for at in instants)
    sparse = {item.scheduled_at for item in rounds if item.kind == "sparse"}
    assert sparse == {_seoul(8, 1, 0), _seoul(8, 20), _seoul(8, 35), _seoul(8, 45)}


def test_rounds_skip_sparse_span() -> None:
    """No dense round starts inside a sparse sweep span."""
    rounds = _rounds(sparse_times=("082000",), skip_windows=())

    assert not [item for item in rounds if item.kind == "dense" and _seoul(8, 20) <= item.scheduled_at < _seoul(8, 22, 30)]
    assert _seoul(8, 23) in {item.scheduled_at for item in rounds}


def test_rounds_skip_windows() -> None:
    """No round starts inside a skip window; the window end is exclusive."""
    rounds = _rounds(sparse_times=(), skip_windows=("083930-084130",))
    instants = {item.scheduled_at for item in rounds}

    assert not [at for at in instants if _seoul(8, 39, 30) <= at < _seoul(8, 41, 30)]
    assert _seoul(8, 42) in instants


def test_rounds_reject_nonpositive_dense() -> None:
    """A non-positive dense spacing is refused rather than looping forever."""
    with pytest.raises(ValueError, match="dense_seconds must be positive"):
        _rounds(dense_seconds=0)


def test_plan_is_nxt_only(tmp_path: Path) -> None:
    """Every request uses the NX market code and only the order-book method is called."""
    from src.daily.premarket_book import build_premarket_plan
    from src.daily.aftermarket_book import run_book_capture
    from src.data.capture_store import CaptureStore

    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("080100",), COLLECTION_PREMARKET_BOOK_DENSE_SECONDS=60)
    plan = build_premarket_plan(dt.date(2026, 9, 29), profile)
    state, sleep = _timed(_seoul(7, 59, 50))
    client = _FakeClient(lambda div, code: _listed_book())

    asyncio.run(
        run_book_capture(
            "2026-09-29",
            plan=plan,
            store=CaptureStore(tmp_path / "capture"),
            clients=[client],
            dense_symbols=("000001",),
            sparse_symbols=("000001", "000002"),
            concurrency_per_key=8,
            now_fn=lambda: state["now"],
            sleep_fn=sleep,
        )
    )

    assert client.calls
    assert {div for div, _ in client.calls} == {"NX"}


def test_unlisted_nx_learned_once(tmp_path: Path) -> None:
    """After one unlisted NX response, later rounds record the symbol without requesting it again."""
    from src.daily.aftermarket_book import run_book_capture
    from src.daily.premarket_book import build_premarket_plan
    from src.data.capture_store import CaptureStore

    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=(), COLLECTION_PREMARKET_BOOK_DENSE_SECONDS=60)
    plan = build_premarket_plan(dt.date(2026, 9, 29), profile)
    state, sleep = _timed(_seoul(8, 0, 30))
    client = _FakeClient(lambda div, code: _unlisted_book())

    manifests = asyncio.run(
        run_book_capture(
            "2026-09-29",
            plan=plan,
            store=CaptureStore(tmp_path / "capture"),
            clients=[client],
            dense_symbols=("000007",),
            sparse_symbols=("000007",),
            concurrency_per_key=8,
            now_fn=lambda: state["now"],
            sleep_fn=sleep,
        )
    )

    assert len(client.calls) == 1
    reasons = {entry.reason for manifest in manifests for entry in manifest.entries}
    assert reasons == {"nxt_not_listed"}


def test_outputs_are_premarket_labeled(tmp_path: Path, monkeypatch: Any) -> None:
    """Manifests carry the premarket capture reason and rows land under the premarket orderbook partition."""
    from src.daily.aftermarket_book import run_book_capture
    from src.daily.premarket_book import build_premarket_plan
    from src.data import orderbook_store
    from src.data.capture_store import CaptureStore

    monkeypatch.setattr(orderbook_store.settings, "HISTORY_DIR", tmp_path / "history")
    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("080100",))
    plan = build_premarket_plan(dt.date(2026, 9, 29), profile)
    state, sleep = _timed(_seoul(7, 59, 50))
    client = _FakeClient(lambda div, code: _listed_book())

    manifests = asyncio.run(
        run_book_capture(
            "2026-09-29",
            plan=plan,
            store=CaptureStore(tmp_path / "capture"),
            clients=[client],
            dense_symbols=(),
            sparse_symbols=("000001",),
            concurrency_per_key=8,
            now_fn=lambda: state["now"],
            sleep_fn=sleep,
        )
    )

    assert manifests
    assert {m.context.capture_reason for m in manifests} == {"premarket-book"}
    assert {e.session for m in manifests for e in m.entries} == {"nxt_premarket"}
    assert (tmp_path / "history" / "orderbook" / "premarket" / "2026-09" / "2026-09-29.parquet").exists()


def test_deadline_marks_partial(tmp_path: Path) -> None:
    """A request that would start after the next round's instant is recorded as a deadline PARTIAL."""
    from src.daily.aftermarket_book import run_book_capture
    from src.daily.premarket_book import build_premarket_plan
    from src.data.capture_store import CaptureStore

    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=(), COLLECTION_PREMARKET_BOOK_DENSE_SECONDS=60)
    plan = build_premarket_plan(dt.date(2026, 9, 29), profile)
    state, sleep = _timed(_seoul(8, 1, 0))
    client = _FakeClient(lambda div, code: _listed_book(), clock=state, step_seconds=120)

    manifests = asyncio.run(
        run_book_capture(
            "2026-09-29",
            plan=plan,
            store=CaptureStore(tmp_path / "capture"),
            clients=[client],
            dense_symbols=("000001", "000002"),
            sparse_symbols=("000001", "000002"),
            concurrency_per_key=1,
            now_fn=lambda: state["now"],
            sleep_fn=sleep,
        )
    )

    entries = [e for m in manifests for e in m.entries]
    assert any(e.reason == "deadline" and e.status.value == "PARTIAL" for e in entries)
    assert any(m.status.value == "PARTIAL" for m in manifests)


def test_universe_uses_previous_day(tmp_path: Path) -> None:
    """Rank pool and cohort come from the basis day; held lots are added to the dense universe."""
    import pandas as pd

    from src.daily.aftermarket_book import resolve_book_universes
    from src.data.capture_store import CaptureStore
    from src.execution.paper_broker import HeldRoster
    from tests.unit.daily.test_aftermarket_book import _publish_cohort

    store = CaptureStore(tmp_path / "capture")
    _publish_cohort(store, "2026-09-28", ["000100"])
    _publish_cohort(store, "2026-09-29", ["000900"])
    pool = tmp_path / "rank_pool.parquet"
    pd.DataFrame(
        [
            {"symbol": "000100", "decision_date": "2026-09-28"},
            {"symbol": "000900", "decision_date": "2026-09-29"},
        ]
    ).to_parquet(pool, index=False)
    held = HeldRoster(symbols=("000555",), ok=True, failure_reason=None)

    dense, sparse = resolve_book_universes(
        "2026-09-28", store=store, now=_seoul(8, 0), held=held, rank_pool_path=pool, stage="premarket_book"
    )

    assert dense == ("000100", "000555")
    assert "000900" not in sparse
    assert set(sparse) == {"000100", "000555"}


def test_main_skips_closed_and_nonstandard(tmp_path: Path, monkeypatch: Any) -> None:
    """A closed day records a skipped run outcome; a shifted session never starts a capture."""
    import src.daily.premarket_book as book
    from src.data.session_calendar import SessionKind

    class _Day:
        def __init__(self, kind: SessionKind) -> None:
            self.kind = kind

    started: list[str] = []

    async def _must_not_run(snapshot_date: str, profile: Any) -> None:
        started.append(snapshot_date)
        return None

    monkeypatch.setattr(book, "_run_async", _must_not_run)
    outcomes: list[str] = []
    monkeypatch.setattr(book, "record_run_outcome", lambda name, outcome, **kwargs: outcomes.append(name))

    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Day(SessionKind.CLOSED))
    book.main(["--date", "2026-09-29"])
    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Day(SessionKind.SHIFTED))
    book.main(["--date", "2026-09-29"])

    assert outcomes == ["premarket_book"]
    assert started == []


class _KisStub(_FakeClient):
    """Stands in for KisApiClient: accepts the constructor shape and needs no token."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(lambda div, code: _listed_book())

    async def ensure_token(self, session: Any) -> None:
        return None


def _env_for_slot_two(monkeypatch: Any) -> None:
    monkeypatch.setenv("KIS_DATA_SLOTS", "2")
    monkeypatch.setenv("KIS_DATA_2_APP_KEY", "key-2")
    monkeypatch.setenv("KIS_DATA_2_APP_SECRET", "secret-2")


def test_run_async_captures_previous_day_universe(tmp_path: Path, monkeypatch: Any) -> None:
    """The async runner resolves the basis day, takes held lots and records premarket-labelled manifests."""
    import pandas as pd

    import src.daily.premarket_book as book
    from src.execution.paper_broker import HeldRoster

    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SLOTS=("2",), COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("080100",))
    monkeypatch.setattr("src.api.kis.client.KisApiClient", _KisStub)
    _env_for_slot_two(monkeypatch)
    monkeypatch.setattr(book.settings, "PARQUET_DIR", tmp_path / "parquet")
    monkeypatch.setattr(book.settings, "HISTORY_DIR", tmp_path / "history")
    seen_basis: list[str] = []

    async def _trading_day(client: Any, session: Any, snapshot_date: str) -> bool:
        return True

    async def _prev_day(client: Any, session: Any, decision_date: pd.Timestamp) -> pd.Timestamp:
        seen_basis.append(decision_date.strftime("%Y-%m-%d"))
        return pd.Timestamp("2026-09-28")

    monkeypatch.setattr(book, "is_kis_trading_day", _trading_day)
    monkeypatch.setattr(book, "resolve_prev_trading_day_kis", _prev_day)
    monkeypatch.setattr(book, "load_held_roster", lambda: HeldRoster(symbols=("000001",), ok=True, failure_reason=None))

    manifests = _run(book._run_async("2026-09-29", profile))

    assert seen_basis == ["2026-09-29"]
    assert manifests
    assert {m.context.capture_reason for m in manifests} == {"premarket-book"}


def test_run_async_skips_closed_and_holiday(tmp_path: Path, monkeypatch: Any) -> None:
    """A closed calendar day and a KIS holiday both end without any capture."""
    import src.daily.premarket_book as book
    from src.data.session_calendar import SessionKind

    class _Day:
        kind = SessionKind.CLOSED

    outcomes: list[str] = []
    monkeypatch.setattr(book, "record_run_outcome", lambda name, outcome, **kwargs: outcomes.append(name))
    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Day())
    assert _run(book._run_async("2026-09-29", _profile(tmp_path))) is None

    class _Standard:
        kind = SessionKind.STANDARD

    async def _holiday(client: Any, session: Any, snapshot_date: str) -> bool:
        return False

    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Standard())
    monkeypatch.setattr("src.api.kis.client.KisApiClient", _KisStub)
    _env_for_slot_two(monkeypatch)
    monkeypatch.setattr(book, "is_kis_trading_day", _holiday)
    profile = _profile(tmp_path, COLLECTION_PREMARKET_BOOK_SLOTS=("2",))

    assert _run(book._run_async("2026-09-29", profile)) is None
    assert outcomes == ["premarket_book"]


def test_main_rejects_invalid_date_and_skips_weekend(tmp_path: Path, monkeypatch: Any) -> None:
    """An unparseable date is refused; a weekend date is skipped before any session lookup."""
    import src.daily.premarket_book as book

    started: list[str] = []

    async def _must_not_run(snapshot_date: str, profile: Any) -> None:
        started.append(snapshot_date)
        return None

    monkeypatch.setattr(book, "_run_async", _must_not_run)
    with pytest.raises(ValueError, match="Invalid snapshot_date"):
        book.main(["--date", "2026-13-01"])
    book.main(["--date", "2026-10-03"])

    assert started == []


def test_main_logs_completion_summary(monkeypatch: Any, caplog: Any) -> None:
    """A completed standard session logs one COMPLETE summary line with the manifest count."""
    import src.daily.premarket_book as book
    from src.data.session_calendar import SessionKind

    class _Standard:
        kind = SessionKind.STANDARD

    async def _captured(snapshot_date: str, profile: Any) -> tuple[Any, ...]:
        return ()

    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Standard())
    monkeypatch.setattr(book, "_run_async", _captured)
    with caplog.at_level("INFO"):
        book.main(["--date", "2026-09-29"])

    assert "[DATA] stage=premarket_book status=COMPLETE date=2026-09-29 manifests=0" in caplog.text


def test_main_records_skip_when_kis_reports_holiday(monkeypatch: Any) -> None:
    """A standard calendar day that KIS reports as a holiday records the skipped run outcome."""
    import src.daily.premarket_book as book
    from src.data.session_calendar import SessionKind

    class _Standard:
        kind = SessionKind.STANDARD

    async def _holiday(snapshot_date: str, profile: Any) -> None:
        return None

    outcomes: list[str] = []
    monkeypatch.setattr(book, "resolve_session_day", lambda day, overrides: _Standard())
    monkeypatch.setattr(book, "_run_async", _holiday)
    monkeypatch.setattr(book, "record_run_outcome", lambda name, outcome, **kwargs: outcomes.append(name))
    book.main(["--date", "2026-09-29"])

    assert outcomes == ["premarket_book"]
