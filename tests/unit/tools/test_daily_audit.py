from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _standard_session(monkeypatch) -> None:
    """Pre-gate scenarios run under a STANDARD session; gate scenarios inject their own resolver."""
    from src.tools import daily_audit
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind

    def _resolve(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    monkeypatch.setattr(daily_audit, "resolve_session_day", _resolve)


@pytest.fixture(autouse=True)
def _isolate_credential_registry(monkeypatch, tmp_path_factory) -> None:
    """Full-audit scenarios read an empty shared registry, never the host's quant-secrets file."""
    from src import settings

    registry = tmp_path_factory.mktemp("credential_registry") / "credential-registry.toml"
    registry.write_text('schema = "credential-registry.v1"\n', encoding="utf-8")
    monkeypatch.setattr(settings, "CREDENTIAL_REGISTRY_PATH", registry)


@pytest.fixture(autouse=True)
def _isolate_ops_measurement(monkeypatch) -> None:
    """Full-audit scenarios isolate from host systemd; ops measurement is covered by dedicated p5 tests."""
    import src.tools.ops_sentinel as _sentinel

    monkeypatch.setattr(_sentinel, "measure_ops", lambda _at, **_kwargs: ())


def _collection_profile(tmp_path):
    from src.config.collection import CollectionSettings

    kwargs: dict = {
        "COLLECTION_ROOT": tmp_path / "capture",
        "COLLECTION_RESEARCH_SLOTS": ("1",),
        "_env_file": None,
    }
    return CollectionSettings(**kwargs)


def _session_clock(day):
    from datetime import date

    from src.data.capture_contracts import SessionClock

    return SessionClock.standard(date.fromisoformat(day))


def _audit_moment(day, clock="20:15:00"):
    from datetime import datetime

    return datetime.fromisoformat(f"{day}T{clock}+09:00")



def _archived() -> list[tuple[str, str]]:
    """Digests archived by run_daily_audit under the isolated DATA_DIR, oldest snapshot first."""
    from src.tools import daily_audit

    root = Path(daily_audit.settings.DATA_DIR) / daily_audit.AUDIT_DIGEST_ARCHIVE_RELDIR
    out = []
    for path in sorted(root.glob("*.txt")):
        subject, _, body = path.read_text(encoding="utf-8").partition("\n\n")
        out.append((subject, body.rstrip("\n")))
    return out

def _capture_context(day, run_id, dataset, reason, session="regular"):
    from datetime import date

    from src.data.capture_contracts import CaptureContext

    return CaptureContext(
        trading_date=date.fromisoformat(day),
        run_id=run_id,
        dataset=dataset,
        vendor="kis",
        endpoint="test-endpoint",
        symbol=None,
        venue="KRX",
        session=session,
        capture_reason=reason,
        cohort_id=None,
        scheduled_at=None,
    )


def _publish_cohort_decision(store, day, eligible, *, run_id="run-decision", admitted=None):
    from datetime import date, datetime

    import pandas as pd

    from src.data.capture_contracts import build_cohort

    trading_day = date.fromisoformat(day)
    rejected = {} if "999999" in eligible else {"999999": "out_of_band"}
    cohort = build_cohort(trading_day, [*eligible, *rejected], list(eligible), rejected, eligibility_rule_version="v1")
    flags = list(admitted) if admitted is not None else [True] * len(eligible)
    stamp = datetime.fromisoformat(f"{day}T15:19:00+09:00")
    frame = pd.DataFrame(
        {
            "symbol": list(eligible),
            "admitted": flags,
            "snapshot_timestamp": [stamp] * len(eligible),
            "feature_available_timestamp": [stamp] * len(eligible),
        }
    )
    store.publish_decision(
        frame,
        cohort=cohort,
        run_id=run_id,
        completed_at=datetime.fromisoformat(f"{day}T15:20:00+09:00"),
        entries=(),
    )
    return cohort


def _evidence_ref(store, day):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CapturedResponse, CaptureStatus

    stamp = datetime.fromisoformat(f"{day}T16:00:00+09:00")
    return store.append_response(
        CapturedResponse(
            context=_capture_context(day, "run-evidence", CaptureDataset.TRADE_TICKS, "evidence"),
            request_started_at=stamp,
            received_at=stamp,
            payload={"rt_cd": "0", "output2": []},
            status=CaptureStatus.COMPLETE,
            source_timestamp=None,
            source_published_at=None,
            page_index=0,
            attempt_index=0,
            continuation={},
            error_type=None,
        )
    )


def _publish_chart_manifest(
    store,
    day,
    run_id,
    dataset,
    symbols,
    *,
    status=None,
    reason="exhausted:regular=10",
    first_time="09:00:00",
    last_time="15:30:00",
    raw_refs=(),
    completed_time="19:00:00",
):
    from datetime import datetime

    from src.data.capture_contracts import CaptureManifest, CaptureStatus, CoverageEntry

    first = datetime.fromisoformat(f"{day}T{first_time}+09:00")
    last = datetime.fromisoformat(f"{day}T{last_time}+09:00")
    entries = [
        CoverageEntry(
            symbol=symbol,
            dataset=dataset,
            venue="KRX",
            session="regular",
            scheduled_at=None,
            status=status or CaptureStatus.COMPLETE,
            rows=10,
            first_event_time=first,
            last_event_time=last,
            reason=reason,
            raw_refs=raw_refs,
        )
        for symbol in symbols
    ]
    manifest_status = (
        CaptureStatus.COMPLETE if all(e.status == CaptureStatus.COMPLETE for e in entries) else CaptureStatus.PARTIAL
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, dataset, f"intraday-{dataset.value.lower()}"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T{completed_time}+09:00"),
        entries=tuple(entries),
        artifacts=(),
        status=manifest_status,
    )
    return store.publish_manifest(manifest)


def _publish_slow_manifest(store, day, run_id, *, status):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest

    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.SHORTING, "altdata-backfill"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T21:40:00+09:00"),
        entries=(),
        artifacts=(),
        status=status,
    )
    return store.publish_manifest(manifest)


def _publish_aftermarket_manifest(store, day, run_id, *, status):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest

    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.ORDERBOOK, "aftermarket-book"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T21:40:00+09:00"),
        entries=(),
        artifacts=(),
        status=status,
    )
    return store.publish_manifest(manifest)


def _publish_market_context_manifest(store, day, run_id, *, status):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest

    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.EXPECTED_INDEX_PATH, "market-context"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T15:40:00+09:00"),
        entries=(),
        artifacts=(),
        status=status,
    )
    return store.publish_manifest(manifest)


def _publish_premarket_manifest(store, day, run_id, *, status):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest

    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.ORDERBOOK, "premarket-book"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T08:50:00+09:00"),
        entries=(),
        artifacts=(),
        status=status,
    )
    return store.publish_manifest(manifest)


def _premarket_manifest(entry_statuses):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    day = "2026-09-18"
    entries = tuple(
        CoverageEntry(
            symbol="005930",
            dataset=CaptureDataset.ORDERBOOK,
            venue="NXT",
            session="nxt_premarket",
            scheduled_at=datetime(2026, 9, 18, 8, 1, tzinfo=ZoneInfo("Asia/Seoul")),
            status=status,
            rows=0,
            first_event_time=None,
            last_event_time=None,
            reason="test",
            raw_refs=(),
        )
        for status in entry_statuses
    )
    return CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-premarket", CaptureDataset.ORDERBOOK, "premarket-book"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T08:50:00+09:00"),
        entries=entries,
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )


def test_premarket_missing_is_issue() -> None:
    """A standard day without any premarket-book manifest is reported as missing."""
    from src.tools import daily_audit

    assert daily_audit._audit_premarket_book(()) == ["collection:premarket_book:0:missing"]


def test_premarket_failed_is_issue() -> None:
    """FAILED premarket entries are reported with their count."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _premarket_manifest([CaptureStatus.COMPLETE, CaptureStatus.FAILED, CaptureStatus.FAILED])

    assert daily_audit._audit_premarket_book([manifest]) == ["collection:premarket_book:2:failed"]


def test_premarket_partial_only_is_clean() -> None:
    """Deadline PARTIAL entries on a contended morning are expected and stay out of the audit."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _premarket_manifest([CaptureStatus.COMPLETE, CaptureStatus.PARTIAL])

    assert daily_audit._audit_premarket_book([manifest]) == []


def _publish_auction_close(store, day, run_id, symbols, *, clock, interval=60):
    from datetime import datetime

    from src.daily.auction_capture import close_rounds, program_rounds

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    rounds = [(slot, CaptureDataset.ORDERBOOK) for slot in close_rounds(clock, interval)]
    rounds.extend((slot, CaptureDataset.PROGRAM) for slot in program_rounds(clock))
    entries = [
        CoverageEntry(
            symbol=symbol,
            dataset=dataset,
            venue="KRX",
            session="regular",
            scheduled_at=slot,
            status=CaptureStatus.COMPLETE,
            rows=1,
            first_event_time=slot,
            last_event_time=slot,
            reason="auction-close",
            raw_refs=(),
        )
        for symbol in symbols
        for slot, dataset in rounds
    ]
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.ORDERBOOK, "auction-close"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T15:40:00+09:00"),
        entries=tuple(entries),
        artifacts=(),
        status=CaptureStatus.COMPLETE,
    )
    return store.publish_manifest(manifest)


def _publish_auction_open(store, day, run_id, symbols, *, clock, status=None):
    from datetime import datetime, timedelta

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    floor = clock.open_at + timedelta(seconds=30)
    entries = [
        CoverageEntry(
            symbol=symbol,
            dataset=CaptureDataset.PRICE,
            venue="KRX",
            session="regular",
            scheduled_at=floor,
            status=status or CaptureStatus.COMPLETE,
            rows=1,
            first_event_time=floor,
            last_event_time=floor,
            reason="auction-open",
            raw_refs=(),
        )
        for symbol in symbols
    ]
    manifest_status = (
        CaptureStatus.COMPLETE if all(e.status == CaptureStatus.COMPLETE for e in entries) else CaptureStatus.PARTIAL
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.PRICE, "auction-open"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T09:05:00+09:00"),
        entries=tuple(entries),
        artifacts=(),
        status=manifest_status,
    )
    return store.publish_manifest(manifest)


def _publish_open_entries(store, day, run_id, rows):
    """rows: (symbol, dataset, status, reason) for each auction-open entry."""
    from datetime import datetime, timedelta

    import pandas as pd

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    floor = _session_clock(day).open_at + timedelta(seconds=30)
    entries = []
    for symbol, dataset, status, reason in rows:
        # NO_TRADES needs stored evidence; the store verifies every referenced artifact on publish.
        evidence = ()
        if status == CaptureStatus.NO_TRADES:
            context = _capture_context(day, run_id, dataset, "auction-open").model_copy(update={"symbol": symbol})
            evidence = (store.publish_frame(pd.DataFrame({"symbol": [symbol]}), context=context),)
        entries.append(
            CoverageEntry(
                symbol=symbol,
                dataset=dataset,
                venue="KRX",
                session="regular",
                scheduled_at=floor,
                status=status,
                rows=0 if status == CaptureStatus.NO_TRADES else 1,
                first_event_time=floor,
                last_event_time=floor,
                reason=reason,
                raw_refs=evidence,
            )
        )
    entries = tuple(entries)
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.PRICE, "auction-open"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T09:05:00+09:00"),
        entries=entries,
        artifacts=(),
        status=(
            CaptureStatus.COMPLETE if all(e.status == CaptureStatus.COMPLETE for e in entries) else CaptureStatus.PARTIAL
        ),
    )
    return store.publish_manifest(manifest)


def _audit(store, day, profile, clock, moment):
    from datetime import date

    from src.tools import daily_audit

    return daily_audit.audit_collection_manifests(
        date.fromisoformat(day),
        store=store,
        profile=profile,
        session_clock=clock,
        audit_at=moment,
    )


def test_systemd_units_encode_persistence_and_timezone_policy() -> None:
    from pathlib import Path

    root = Path("deploy/systemd")

    # Given: 결정창에 묶인 타이머들은 지연 캐치업이 무의미하다
    for name in ("kca-collect", "kca-predict", "kca-finalize-close"):
        text = (root / f"{name}.timer").read_text(encoding="utf-8")
        assert "Persistent=false" in text, f"{name} must not catch up outside the decision window"
        assert "Asia/Seoul" in text, f"{name} must pin KST explicitly"

    # And: 저녁 아카이브만 지연 캐치업이 유효하다
    evening = (root / "kca-archive-intraday.timer").read_text(encoding="utf-8")
    assert "Persistent=true" in evening
    assert "Asia/Seoul" in evening

    # And: 부팅 감사 유닛은 타이머가 아니라 부팅시 1회 서비스다
    audit = (root / "kca-daily-audit.service").read_text(encoding="utf-8")
    assert "Type=oneshot" in audit


def test_daily_audit_runs_after_tape_sweep() -> None:
    import re
    from pathlib import Path

    from src.config.market_session import TAPE_SWEEP_DEADLINE_HHMMSS

    def _slot(unit: str) -> str:
        text = Path(f"deploy/systemd/{unit}.timer").read_text(encoding="utf-8")
        m = re.search(r"OnCalendar=Mon\.\.Fri (\d{2}):(\d{2}):(\d{2})", text)
        assert m, f"no weekday OnCalendar in {unit}"
        return "".join(m.groups())

    audit_slot = _slot("kca-daily-audit")
    assert _slot("kca-tape-sweep") < TAPE_SWEEP_DEADLINE_HHMMSS < audit_slot
    # And: 같은 시각에 스윕이 아직 돌고 있으면 감사는 스윕 종료를 기다린다
    unit_text = Path("deploy/systemd/kca-daily-audit.service").read_text(encoding="utf-8")
    after = re.search(r"^After=(.*)$", unit_text, re.MULTILINE)
    assert after and "kca-tape-sweep.service" in after.group(1).split()


def test_systemd_timers_align_with_decision_and_finalize_gates() -> None:
    import re
    from pathlib import Path

    from src.config.market_session import DECISION_WINDOW_END_HHMMSS, DECISION_WINDOW_START_HHMMSS

    def _hhmmss(unit: str) -> str:
        text = Path(f"deploy/systemd/{unit}.timer").read_text(encoding="utf-8")
        m = re.search(r"OnCalendar=.*?(\d{2}):(\d{2}):(\d{2})", text)
        assert m, f"no OnCalendar in {unit}"
        return "".join(m.groups())

    collect_hhmmss = _hhmmss("kca-collect")
    predict_hhmmss = _hhmmss("kca-predict")

    # collect는 반드시 결정창 안에서 발화해야 한다(그렇지 않으면 매일 RuntimeError)
    assert DECISION_WINDOW_START_HHMMSS <= collect_hhmmss <= DECISION_WINDOW_END_HHMMSS
    # predict는 collect 이후
    assert predict_hhmmss > collect_hhmmss

    # paper-entry는 finalize-close 종료(성공/실패 무관) ExecStopPost 체이닝이 1차 경로이고,
    # 체이닝이 조용히 끊기는 경우를 대비한 독립 백스톱 타이머(kca-paper-entry.timer)가 보증 경로다
    finalize_lines = Path("deploy/systemd/kca-finalize-close.service").read_text(encoding="utf-8").splitlines()
    assert "ExecStopPost=/usr/bin/systemctl --user start --no-block kca-paper-entry.service" in finalize_lines
    assert not any(line.startswith("OnSuccess=") for line in finalize_lines)


def test_audit_daily_completeness_reports_all_steps_from_topk_log_and_fills(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    pd.DataFrame({"decision_date": ["2026-09-14"], "symbol": ["005930"]}).to_parquet(
        parquet_dir / "topk_decisions.parquet"
    )
    pd.DataFrame(
        {
            "order_id": ["2026-09-14:005930:entry"],
            "symbol": ["005930"],
            "side": ["buy"],
            "qty": [10],
            "fill_price": [70_000],
            "decision_date": ["2026-09-14"],
        }
    ).to_parquet(paper_dir / "fills.parquet")
    price_history = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-11"])}).to_parquet(price_history)
    bars = tmp_path / "bars.parquet"
    bars.write_text("x")
    monkeypatch.setattr(daily_audit.settings, "PRICE_HISTORY_PARQUET_PATH", price_history, raising=False)
    monkeypatch.setattr(
        daily_audit,
        "fetch_archive_snapshot",
        lambda snapshot_date=None, **kw: pd.DataFrame(
            {"종목코드": ["005930"], daily_audit.CLOSE_CONFIRMED_COL: [True]}
        ),
    )
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: "2026-09-11")
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: bars)
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {})

    # When
    result = daily_audit.audit_daily_completeness("2026-09-14")

    # Then
    assert set(result) == set(daily_audit.AUDIT_STEPS) - {"intraday_complete"}
    assert all(result.values()), result


def test_audit_daily_completeness_accepts_explicit_no_decision_record(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    pd.DataFrame({"decision_date": ["2026-09-14"], "symbol": [""], "reason": ["admitted_below_top_k"]}).to_parquet(
        paper_dir / "decisions.parquet"
    )
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: None)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {"predict": "OK"})

    # When
    result = daily_audit.audit_daily_completeness("2026-09-14")

    # Then
    assert result["decision"] is True
    assert result["paper_entry"] is True
    assert result["archive"] is False
    assert result["close_confirmed"] is False
    assert result["minute_bars"] is False
    # 직전 아카이브 영업일이 없으면 기대치가 없어 신선도는 판정 보류(True)
    assert result["price_history_fresh"] is True


def test_audit_daily_completeness_flags_stale_or_missing_price_history(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    price_history = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-09"])}).to_parquet(price_history)
    monkeypatch.setattr(daily_audit.settings, "PRICE_HISTORY_PARQUET_PATH", price_history, raising=False)
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: "2026-09-11")
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {})

    # When: 적재가 2영업일 밀림
    stale = daily_audit.audit_daily_completeness("2026-09-14")

    # Then
    assert stale["price_history_fresh"] is False
    assert stale["decision"] is False
    assert stale["paper_entry"] is False

    # Given: price_history 파일 자체가 없음
    monkeypatch.setattr(daily_audit.settings, "PRICE_HISTORY_PARQUET_PATH", tmp_path / "absent.parquet", raising=False)

    # Then
    assert daily_audit.audit_daily_completeness("2026-09-14")["price_history_fresh"] is False


def test_audit_daily_completeness_tolerates_empty_or_schema_drifted_ledgers(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    # Given: 컬럼이 빠진 결정 로그, side 없는 체결 원장, 행이 없는 price_history
    pd.DataFrame({"symbol": ["005930"]}).to_parquet(parquet_dir / "topk_decisions.parquet")
    pd.DataFrame({"order_id": ["x"], "decision_date": ["2026-09-14"]}).to_parquet(paper_dir / "fills.parquet")
    price_history = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.Series([], dtype="datetime64[ns]")}).to_parquet(price_history)
    monkeypatch.setattr(daily_audit.settings, "PRICE_HISTORY_PARQUET_PATH", price_history, raising=False)
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: "2026-09-11")
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {})

    # When
    result = daily_audit.audit_daily_completeness("2026-09-14")

    # Then: 예외 없이 전부 미수행으로 판정
    assert result["decision"] is False
    assert result["paper_entry"] is False
    assert result["price_history_fresh"] is False


def test_classify_day_weekend_holiday_trading_and_lookup_failure() -> None:
    from src.tools import daily_audit

    calls = {"n": 0}

    def _never(_date: str) -> bool:
        calls["n"] += 1
        return True

    # Given/When/Then: 주말은 오라클을 호출하지 않는다
    assert daily_audit.classify_day("2026-09-12", _never) == daily_audit.DAY_WEEKEND
    assert calls["n"] == 0

    # And: 평일 휴장일(추석)과 거래일
    assert daily_audit.classify_day("2026-09-24", lambda _d: False) == daily_audit.DAY_HOLIDAY
    assert daily_audit.classify_day("2026-09-14", lambda _d: True) == daily_audit.DAY_TRADING

    # And: 오라클 장애는 휴장일로 단정하지 않는다
    def _boom(_date: str) -> bool:
        raise RuntimeError("KIS trading-day oracle failed")

    assert daily_audit.classify_day("2026-09-14", _boom) == daily_audit.DAY_UNKNOWN


def test_list_failed_kca_units_parses_plain_output_and_surfaces_unavailable() -> None:
    import subprocess

    from src.tools import daily_audit

    seen: dict = {}

    def _fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=(
                "kca-price-ingest.service loaded failed failed KCA price_history ingest\n"
                "kca-backup.service loaded failed failed KCA offsite backup\n"
            ),
            stderr="",
        )

    # When
    units = daily_audit.list_failed_kca_units(_fake_run)

    # Then
    assert units == ["kca-backup.service", "kca-price-ingest.service"]
    assert "--failed" in seen["cmd"] and "kca-*" in seen["cmd"]

    # Given: systemctl 실행 불가
    def _missing(cmd, **kwargs):
        raise FileNotFoundError("systemctl")

    # Then: 빈 목록으로 숨기지 않는다
    assert daily_audit.list_failed_kca_units(_missing) == ["<systemctl unavailable: FileNotFoundError>"]


def test_list_stale_kis_tokens_reports_missing_pool_slots_and_declared_keys(tmp_path) -> None:
    import json

    from src.api.kis.key_pool import token_cache_path
    from src.tools import daily_audit

    env = {
        "KIS_DATA_SLOTS": "1,2,3",
        "KIS_HOST_DATA_SLOTS": "1,2,3",
        "KIS_DATA_1_APP_KEY": "key1",
        "KIS_DATA_1_APP_SECRET": "sec1",
        "KIS_DATA_2_APP_KEY": "key2",
        "KIS_DATA_2_APP_SECRET": "sec2",
        "KIS_DATA_3_APP_KEY": "key3",
        "KIS_DATA_3_APP_SECRET": "sec3",
        "KIS_APP_KEY": "primary",
        "KIS_APP_SECRET": "psec",
        "KIS_HTS_ID": "phts",
    }

    # Given: 슬롯1은 오늘자 토큰, 슬롯2는 어제자(구식), 슬롯3과 선언키는 파일 자체 없음
    token_cache_path("key1", tmp_path).write_text(
        json.dumps({"issued_at": "2026-09-16T07:05:01+09:00"}), encoding="utf-8"
    )
    token_cache_path("key2", tmp_path).write_text(
        json.dumps({"issued_at": "2026-09-15T07:05:01+09:00"}), encoding="utf-8"
    )

    # When
    stale = daily_audit.list_stale_kis_tokens("2026-09-16", env=env, cache_dir=tmp_path)

    # Then: 풀 슬롯뿐 아니라 선언된 비풀 키(PRIMARY) 누락도 드러난다
    assert stale == ["DATA_2", "DATA_3", "PRIMARY"]

    # And: 키 선언 자체가 어긋나면 숨기지 않고 표식을 반환한다
    broken_env = {
        "KIS_DATA_SLOTS": "1,2",
        "KIS_HOST_DATA_SLOTS": "1,2",
        "KIS_DATA_1_APP_KEY": "key1",
        "KIS_DATA_1_APP_SECRET": "sec1",
    }
    result = daily_audit.list_stale_kis_tokens("2026-09-16", env=broken_env, cache_dir=tmp_path)
    assert len(result) == 1 and result[0].startswith("<kis host key config invalid")


def test_build_digest_ok_warning_and_holiday_subjects() -> None:
    import pytest

    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)

    # When/Then: 정상
    digest = daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [])
    subject, body = digest.subject, digest.body
    assert subject == "[kca] 🟢 2026-09-14 일일점검 완료 (정상)"
    assert "failed_units=none" in body
    assert "stale_kis_tokens=none" in body

    # And: 누락 + 실패유닛 + KIS 토큰 누락
    partial = dict(all_ok, paper_entry=False)
    digest = daily_audit.build_digest(
        "2026-09-14", daily_audit.DAY_TRADING, partial, ["kca-backup.service"], ["DATA_3"]
    )
    subject, body = digest.subject, digest.body
    assert "경고" in subject and "paper_entry" in subject and "kca-backup.service" in subject and "DATA_3" in subject
    assert "paper_entry=MISSING" in body
    assert "stale_kis_tokens=DATA_3" in body

    # And: 휴장일
    digest = daily_audit.build_digest("2026-09-24", daily_audit.DAY_HOLIDAY, None, [], [])
    subject = digest.subject
    assert subject == "[kca] ⏸️ 2026-09-24 휴장일 SKIP"

    # And: 거래일인데 감사 결과가 없으면 거부
    with pytest.raises(ValueError, match="audit result required"):
        daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, None, [], [])


def test_run_daily_audit_sends_exactly_one_digest_per_weekday(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind
    from src.tools import daily_audit
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())

    def _standard(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    def _closed(trading_day, **_kwargs):
        return SessionDay(trading_date=trading_day, kind=SessionKind.CLOSED, clock=None, provenance="test")

    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())

    audited: list[str] = []
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: audited.append(d) or dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    # When/Then: 주말은 아무것도 보내지 않는다
    assert (
        daily_audit.run_daily_audit(
            "2026-09-13",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )
        is None
    )
    assert sent == [] and audited == []

    # And: 휴장일 + 정적 개장 세션 = 달력 불일치 경고 발송
    subject = daily_audit.run_daily_audit(
        "2026-09-24",
        trading_day_fn=lambda _d: False,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert "calendar_disagreement" in subject
    assert audited == [] and len(sent) == 1

    # And: 합의된 휴장일(CLOSED)은 정상 스킵
    monkeypatch.setattr(daily_audit, "resolve_session_day", _closed)
    subject = daily_audit.run_daily_audit(
        "2026-09-24",
        trading_day_fn=lambda _d: False,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert subject == "[kca] ⏸️ 2026-09-24 휴장일 SKIP"
    assert audited == [] and len(sent) == 1
    monkeypatch.setattr(daily_audit, "resolve_session_day", _standard)

    # And: 거래일 정상 동작(OK)은 요약 발송
    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=lambda: [],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert subject == "[kca] 🟢 2026-09-14 일일점검 완료 (정상)"
    assert audited == ["2026-09-14"] and len(sent) == 1
    assert subject in [s for s, _ in _archived()]

    # And: 경고 발생 시에는 요약 발송
    subject = daily_audit.run_daily_audit(
        "2026-09-15",
        trading_day_fn=lambda _d: True,
        failed_units_fn=lambda: ["kca-predict.service"],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert "경고" in subject
    assert len(sent) == 2
    assert sent[1][0] == subject

    # And: WARNING issue keys go to the pager; a pager failure never breaks the audit
    paged: list[list[str]] = []

    def _page(keys, at):
        paged.append(list(keys))
        raise RuntimeError("pager down")

    subject = daily_audit.run_daily_audit(
        "2026-09-15",
        trading_day_fn=lambda _d: True,
        failed_units_fn=lambda: ["kca-predict.service"],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
        page_fn=_page,
    )
    assert "경고" in subject
    assert len(paged) == 1 and "failed_unit:kca-predict.service" in paged[0]


def test_audit_decision_requires_topk_or_predict_ok_outcome(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    pd.DataFrame({"decision_date": ["2026-09-14"], "symbol": [""], "reason": ["no_persisted_decision"]}).to_parquet(
        paper_dir / "decisions.parquet"
    )
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: None)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    asked: list[str] = []

    def _outcomes(run_date):
        asked.append(run_date)
        return {"predict": "NO_DECISION"}

    monkeypatch.setattr(daily_audit, "load_run_outcomes", _outcomes)

    # When: 시스템성 무결정 -> 페이퍼 무결정 기록만으로 OK 처리 금지
    degraded = daily_audit.audit_daily_completeness("2026-09-14")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {"predict": "OK"})
    normal = daily_audit.audit_daily_completeness("2026-09-14")

    # Then
    assert asked == ["2026-09-14"]
    assert degraded["decision"] is False
    assert degraded["paper_entry"] is True
    assert normal["decision"] is True


def test_audit_decision_skipped_predict_is_missing(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    pd.DataFrame({"decision_date": ["2026-09-14"], "symbol": [""], "reason": ["no_persisted_decision"]}).to_parquet(
        paper_dir / "decisions.parquet"
    )
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: None)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {"predict": "SKIPPED"})

    result = daily_audit.audit_daily_completeness("2026-09-14")

    assert result["decision"] is False


def test_audit_daily_completeness_flags_stale_open_position(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    pd.DataFrame({"decision_date": ["2026-09-14"], "symbol": ["005930"]}).to_parquet(
        parquet_dir / "topk_decisions.parquet"
    )
    price_history = tmp_path / "price_history.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-09-11"])}).to_parquet(price_history)
    bars = tmp_path / "bars.parquet"
    bars.write_text("x")
    monkeypatch.setattr(daily_audit.settings, "PRICE_HISTORY_PARQUET_PATH", price_history, raising=False)
    monkeypatch.setattr(
        daily_audit,
        "fetch_archive_snapshot",
        lambda snapshot_date=None, **kw: pd.DataFrame(
            {"종목코드": ["005930"], daily_audit.CLOSE_CONFIRMED_COL: [True]}
        ),
    )
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: "2026-09-11")
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: bars)
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {})

    def _write_fills(rows: list[dict]) -> None:
        pd.DataFrame(rows).to_parquet(paper_dir / "fills.parquet")

    today_buy = {
        "order_id": "2026-09-14:005930:entry",
        "symbol": "005930",
        "side": "buy",
        "qty": 10,
        "fill_price": 70_000,
        "decision_date": "2026-09-14",
        "entry_order_id": None,
    }
    old_buy = {
        "order_id": "2026-09-11:000660:entry",
        "symbol": "000660",
        "side": "buy",
        "qty": 5,
        "fill_price": 200_000,
        "decision_date": "2026-09-11",
        "entry_order_id": None,
    }
    old_sell = {
        "order_id": "2026-09-11:000660:entry:exit:2026-09-14",
        "symbol": "000660",
        "side": "sell",
        "qty": 5,
        "fill_price": 210_000,
        "decision_date": "2026-09-14",
        "entry_order_id": "2026-09-11:000660:entry",
    }

    # When: 직전 결정일 로트가 오늘 청산되지 않고 남아 있다
    _write_fills([today_buy, old_buy])
    stale = daily_audit.audit_daily_completeness("2026-09-14")

    # Then
    assert "paper_exit" in daily_audit.AUDIT_STEPS
    assert stale["paper_exit"] is False
    assert stale["paper_entry"] is True

    # When: 같은 로트가 청산되었다
    _write_fills([today_buy, old_buy, old_sell])
    healthy = daily_audit.audit_daily_completeness("2026-09-14")

    # Then: 당일 진입 로트만 남아 있으면 정상
    assert healthy["paper_exit"] is True


def test_audit_collection_uses_whole_candidate_denominator(tmp_path) -> None:
    """454 defines coverage."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    eligible = [f"{i:06d}" for i in range(1, 455)]
    _publish_cohort_decision(store, day, eligible, admitted=[i <= 30 for i in range(1, 455)])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, eligible[:30])

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then: admitted 30이 아니라 eligible 454이 분모다
    assert "collection:charts:424:missing_entries" in issues
    assert "collection:ticks:454:missing_entries" in issues


def test_audit_collection_reports_partial_chart_as_incomplete(tmp_path) -> None:
    """Incompleteness is reported."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(
        store,
        day,
        "run-bars",
        CaptureDataset.MINUTE_BARS,
        ["005930"],
        status=CaptureStatus.PARTIAL,
        reason="incomplete:capped",
    )

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then: 파일 존재가 아니라 터미널 상태로 판정한다
    assert "collection:charts:1:incomplete_entries" in issues
    assert not any("terminal_proof_missing" in issue for issue in issues)


def test_audit_collection_accepts_proven_no_trade_ticks_only(tmp_path) -> None:
    """A halted symbol with vendor-proven no trades settles ticks; unproven NO_TRADES does not."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(
        store,
        day,
        "run-ticks",
        CaptureDataset.TRADE_TICKS,
        ["005930"],
        status=CaptureStatus.NO_TRADES,
        reason="no_trades_in_window",
        raw_refs=(_evidence_ref(store, day),),
    )

    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))
    assert not any("collection:ticks" in issue for issue in issues)

    other = CaptureStore(tmp_path / "capture2")
    _publish_cohort_decision(other, day, ["005930"])
    _publish_chart_manifest(other, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(
        other,
        day,
        "run-ticks",
        CaptureDataset.TRADE_TICKS,
        ["005930"],
        status=CaptureStatus.NO_TRADES,
        reason="krx_after_no_trades",
        raw_refs=(_evidence_ref(other, day),),
    )
    issues = _audit(other, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))
    assert "collection:ticks:1:incomplete_entries" in issues


def test_audit_collection_accepts_duplicate_tick_events(tmp_path) -> None:
    """No event deduplication assumption."""
    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    pending = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-pending", CaptureDataset.MINUTE_BARS, "intraday-minute_bars"),
        cohort=None,
        completed_at=_audit_moment(day, "19:00:00"),
        entries=(),
        artifacts=(),
        status=CaptureStatus.PENDING,
    )
    store.publish_manifest(pending)

    # When: 동일 이벤트가 중복 적재돼도(행 수준 중복) 커버리지는 정상이다
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert not any(issue.startswith("collection:ticks") for issue in issues)
    assert not any(issue.startswith("collection:charts") for issue in issues)


def test_audit_collection_exposes_wrong_session_event(tmp_path) -> None:
    """Venue/session violation is reported."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930", "000660"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930", "000660"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"], last_time="20:00:00")
    _publish_chart_manifest(
        store, day, "run-ticks-early", CaptureDataset.TRADE_TICKS, ["000660"], first_time="08:00:00"
    )

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then: 정규 세션 파일을 벗어난 20:00 이벤트와 이른 08:00 이벤트가 드러난다
    assert "collection:ticks:2:session_violation" in issues


def test_audit_collection_requires_chart_terminal_proof(tmp_path) -> None:
    """Terminal proof is required."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"], reason="capped:regular=5")
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:charts:1:terminal_proof_missing" in issues


def test_audit_collection_accepts_tape_certified_ticks_as_terminal(tmp_path) -> None:
    """Tape-recovered ticks certified by the vendor total are terminal proof, uncertified reasons still are not."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(
        store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"], reason="tape_complete:regular=1879:vendor_total=1982"
    )

    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    assert not any("terminal_proof_missing" in issue for issue in issues)

    other = CaptureStore(tmp_path / "capture2")
    _publish_cohort_decision(other, day, ["005930"])
    _publish_chart_manifest(other, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(other, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"], reason="capped:regular=5")
    uncertified = _audit(other, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))
    assert "collection:ticks:1:terminal_proof_missing" in uncertified


def test_audit_collection_reports_tampered_decision_evidence(tmp_path) -> None:
    """Integrity failure is reported."""
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])

    # Given: 불변 결정 산출물이 사후 변경됐다
    inputs = list((tmp_path / "capture").rglob("input.parquet"))
    assert len(inputs) == 1
    with open(inputs[0], "ab") as handle:
        handle.write(b"\x00")

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:manifest:1:unreadable_evidence" in issues


def test_audit_collection_keeps_future_slow_data_pending(tmp_path) -> None:
    """Future task is not failed."""
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])

    # When: 20:15 감사는 21:35 슬로우데이터를 실패로 단정하지 않는다
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert not any(issue.startswith("collection:slow_data") for issue in issues)


def test_audit_collection_reports_overdue_slow_data_run(tmp_path) -> None:
    """Missing run is reported."""
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, "2026-09-17", ["005930"])

    # When: 다음날 감사가 전날 밤 due였던 실행의 부재를 본다
    issues = _audit(
        store,
        "2026-09-17",
        _collection_profile(tmp_path),
        _session_clock("2026-09-17"),
        _audit_moment("2026-09-18"),
    )

    # Then
    assert "collection:slow_data:1:missing_run" in issues


def test_audit_collection_reports_incomplete_slow_data_run(tmp_path) -> None:
    """Partial slow-data acquisition is reported."""
    from src.data.capture_contracts import CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_slow_manifest(store, day, "run-slow", status=CaptureStatus.PARTIAL)

    # When
    issues = _audit(
        store,
        day,
        _collection_profile(tmp_path),
        _session_clock(day),
        _audit_moment("2026-09-18", "22:00:00"),
    )

    # Then
    assert "collection:slow_data:1:incomplete_run" in issues


def test_audit_always_checks_auction_and_slow_data(tmp_path) -> None:
    """Auction and slow-data checks run for every day; a day without a cohort reports missing_cohort."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])

    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day, "22:00:00"))

    assert not [issue for issue in issues if issue.endswith(":disabled")]
    assert any(":auction" in issue for issue in issues)
    assert any(":slow_data:" in issue for issue in issues)

    empty_issues = _audit(CaptureStore(tmp_path / "empty"), day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))
    assert any("missing_cohort" in issue for issue in empty_issues)
    assert not [issue for issue in empty_issues if issue.endswith(":disabled")]


def test_audit_collection_rejects_inconsistent_date_and_naive_cutoff(tmp_path) -> None:
    """Inconsistent date or naive audit cutoff."""
    from datetime import date, datetime

    import pytest

    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    store = CaptureStore(tmp_path / "capture")
    profile = _collection_profile(tmp_path)
    clock = _session_clock("2026-09-18")

    with pytest.raises(ValueError, match="trading_date"):
        daily_audit.audit_collection_manifests(
            date.fromisoformat("2026-09-17"),
            store=store,
            profile=profile,
            session_clock=clock,
            audit_at=_audit_moment("2026-09-18"),
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        daily_audit.audit_collection_manifests(
            date.fromisoformat("2026-09-18"),
            store=store,
            profile=profile,
            session_clock=clock,
            audit_at=datetime.fromisoformat("2026-09-18T20:15:00"),
        )


def test_audit_collection_reports_missing_decision_input(tmp_path) -> None:
    """Partial decision publication without qualifying input is reported."""
    from datetime import date, datetime

    import pandas as pd

    from src.data.capture_contracts import (
        CaptureDataset,
        CaptureStatus,
        CoverageEntry,
        build_cohort,
    )
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    cohort = build_cohort(
        date.fromisoformat(day),
        ["005930", "000660", "999999"],
        ["005930", "000660"],
        {"999999": "out_of_band"},
        eligibility_rule_version="v1",
    )
    failed = CoverageEntry(
        symbol="005930",
        dataset=CaptureDataset.SCAN,
        venue="KRX",
        session="regular",
        scheduled_at=None,
        status=CaptureStatus.FAILED,
        rows=0,
        first_event_time=None,
        last_event_time=None,
        reason="vendor_failure",
        raw_refs=(),
    )
    stamp = datetime.fromisoformat(f"{day}T15:19:00+09:00")
    frame = pd.DataFrame(
        {
            "symbol": ["005930", "000660"],
            "admitted": [True, False],
            "snapshot_timestamp": [stamp, stamp],
            "feature_available_timestamp": [stamp, stamp],
        }
    )
    store.publish_decision(
        frame,
        cohort=cohort,
        run_id="run-broken",
        completed_at=datetime.fromisoformat(f"{day}T15:20:00+09:00"),
        entries=(failed,),
    )

    # When: 결정 매니페스트는 있으나 적격 입력이 복원되지 않는다
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:decision:1:missing_decision_input" in issues


def test_audit_collection_reports_decision_without_input_artifact(tmp_path) -> None:
    """Decision manifest without restorable input is reported."""
    from datetime import date

    from src.data.capture_contracts import (
        CaptureDataset,
        CaptureManifest,
        CaptureStatus,
        build_cohort,
    )
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    cohort = build_cohort(
        date.fromisoformat(day),
        ["005930", "999999"],
        ["005930"],
        {"999999": "out_of_band"},
        eligibility_rule_version="v1",
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-hollow", CaptureDataset.SCAN, "decision-input"),
        cohort=cohort,
        completed_at=_audit_moment(day, "15:20:00"),
        entries=(),
        artifacts=(),
        status=CaptureStatus.COMPLETE,
    )
    store.publish_manifest(manifest)

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:decision:1:integrity_failure" in issues


def test_audit_collection_omits_secrets_from_issues(tmp_path) -> None:
    """Credentials and raw request headers are absent."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(
        store,
        day,
        "run-bars",
        CaptureDataset.MINUTE_BARS,
        ["005930"],
        status=CaptureStatus.FAILED,
        reason="auth:appkey=SECRET app_secret=XYZ",
    )
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then: 실패는 보고하되 자격증명은 노출하지 않는다
    assert "collection:charts:1:incomplete_entries" in issues
    joined = " ".join(issues)
    assert "SECRET" not in joined and "appkey" not in joined and "app_secret" not in joined


def test_audit_collection_reconciles_enabled_auction_sweeps(tmp_path) -> None:
    """Elapsed sweeps may not disappear from coverage."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)

    symbols = ["005930", "000660"]
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    _publish_auction_close(store, day, "run-close", symbols, clock=clock)

    # When: open 스윕 매니페스트가 통째로 없다
    issues = _audit(store, day, profile, clock, _audit_moment(day))

    # Then
    assert "collection:auction_open:1:missing_manifest" in issues
    assert not any(issue.startswith("collection:auction_close") for issue in issues)


def test_audit_ignores_research_manifests(tmp_path) -> None:
    """Research sibling manifests never create auction issues."""
    from src.daily.auction_capture import close_rounds
    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    symbols = ["005930"]
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    _publish_auction_close(store, day, "run-close", symbols, clock=clock)
    _publish_auction_open(store, day, "run-open", symbols, clock=clock)
    research = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-close-research", CaptureDataset.ORDERBOOK, "auction-close-research"),
        cohort=None,
        completed_at=_audit_moment(day, "15:40:00"),
        entries=(
            CoverageEntry(
                symbol="000660",
                dataset=CaptureDataset.ORDERBOOK,
                venue="KRX",
                session="regular",
                scheduled_at=close_rounds(clock, 60)[0],
                status=CaptureStatus.PARTIAL,
                rows=0,
                first_event_time=None,
                last_event_time=None,
                reason="deadline",
                raw_refs=(),
            ),
        ),
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )
    store.publish_manifest(research)

    issues = _audit(store, day, profile, clock, _audit_moment(day))

    assert not any(issue.startswith("collection:auction_close") for issue in issues)


def test_audit_collection_reports_partial_auction_close_coverage(tmp_path) -> None:
    """Missing slots and failed entries stay visible."""
    from src.daily.auction_capture import close_rounds, program_rounds
    from src.data.capture_contracts import (
        CaptureDataset,
        CaptureManifest,
        CaptureStatus,
        CoverageEntry,
    )
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    store = CaptureStore(tmp_path / "capture")
    symbols = ["005930", "000660"]
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    rounds = close_rounds(clock, 60)
    prog_rounds = program_rounds(clock)
    prog_slot = prog_rounds[0]
    entries = [
        CoverageEntry(
            symbol="005930",
            dataset=CaptureDataset.ORDERBOOK,
            venue="KRX",
            session="regular",
            scheduled_at=slot,
            status=CaptureStatus.COMPLETE,
            rows=1,
            first_event_time=slot,
            last_event_time=slot,
            reason="auction-close",
            raw_refs=(),
        )
        for slot in rounds
    ]
    entries.append(
        CoverageEntry(
            symbol="005930",
            dataset=CaptureDataset.PROGRAM,
            venue="KRX",
            session="regular",
            scheduled_at=prog_slot,
            status=CaptureStatus.FAILED,
            rows=0,
            first_event_time=prog_slot,
            last_event_time=prog_slot,
            reason="vendor_failure",
            raw_refs=(),
        )
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-close-partial", CaptureDataset.ORDERBOOK, "auction-close"),
        cohort=None,
        completed_at=_audit_moment(day, "15:40:00"),
        entries=tuple(entries),
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )
    store.publish_manifest(manifest)
    _publish_auction_open(store, day, "run-open", symbols, clock=clock)

    # When
    issues = _audit(store, day, profile, clock, _audit_moment(day))

    # Then: 22개 기대 슬롯 중 10개만 있고 실패 1건이 보인다
    assert "collection:auction_close:12:missing_entries" in issues
    assert "collection:auction_close:1:incomplete_entries" in issues


def test_audit_collection_reports_failed_auction_open_entries(tmp_path) -> None:
    """Auction failures stay visible."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])
    _publish_auction_close(store, day, "run-close", ["005930"], clock=clock)
    _publish_auction_open(store, day, "run-open", ["005930"], clock=clock, status=CaptureStatus.FAILED)

    # When
    issues = _audit(store, day, profile, clock, _audit_moment(day))

    # Then
    assert "collection:auction_open:1:incomplete_entries" in issues


def test_audit_collection_passes_clean_when_everything_certified(tmp_path) -> None:
    """Complete acquisition reports no issues."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    store = CaptureStore(tmp_path / "capture")
    symbols = ["005930", "000660"]
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    _publish_auction_close(store, day, "run-close", symbols, clock=clock)
    _publish_auction_open(store, day, "run-open", symbols, clock=clock)
    _publish_slow_manifest(store, day, "run-slow", status=CaptureStatus.COMPLETE)
    _publish_aftermarket_manifest(store, day, "run-aftermarket", status=CaptureStatus.COMPLETE)
    _publish_premarket_manifest(store, day, "run-premarket", status=CaptureStatus.COMPLETE)
    _publish_market_context_manifest(store, day, "run-market-context", status=CaptureStatus.COMPLETE)

    # When
    issues = _audit(store, day, profile, clock, _audit_moment(day, "22:00:00"))

    # Then
    assert issues == ()


def test_audit_collection_ignores_postclose_snapshot_ticks(tmp_path) -> None:
    """Postclose snapshot ticks never stand in for the archived regular tape."""
    from src.daily.postclose_snapshot import POSTCLOSE_REASON
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"])
    _publish_chart_manifest(
        store, day, "run-postclose", CaptureDataset.TRADE_TICKS, ["005930"], reason=POSTCLOSE_REASON, last_time="15:31:00"
    )

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), clock, _audit_moment(day))

    # Then: 장후 스냅샷의 15:31 이벤트는 정규 틱 증명도 세션 위반도 아니다
    assert not any(issue.startswith("collection:ticks:") for issue in issues)


def test_audit_collection_postclose_only_ticks_still_missing(tmp_path) -> None:
    """A symbol backed only by the postclose snapshot has no regular tick proof."""
    from src.daily.postclose_snapshot import POSTCLOSE_REASON
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(
        store, day, "run-postclose", CaptureDataset.TRADE_TICKS, ["005930"], reason=POSTCLOSE_REASON, last_time="15:31:00"
    )

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:ticks:1:missing_entries" in issues


def test_audit_collection_still_flags_archive_tick_violation_with_postclose_present(tmp_path) -> None:
    """Postclose entries do not mask an out-of-session archive tick."""
    from src.daily.postclose_snapshot import POSTCLOSE_REASON
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, ["005930"], last_time="20:00:00")
    _publish_chart_manifest(
        store, day, "run-postclose", CaptureDataset.TRADE_TICKS, ["005930"], reason=POSTCLOSE_REASON, last_time="15:31:00"
    )

    # When
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))

    # Then
    assert "collection:ticks:1:session_violation" in issues


def test_audit_collection_accepts_no_open_trade_price_entries(tmp_path) -> None:
    """A vendor-confirmed empty open settles its PRICE entry."""
    from src.daily.auction_capture import NO_OPEN_TRADE_REASON
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    store = CaptureStore(tmp_path / "capture")
    symbols = ["005930", "000660", "035420"]
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    _publish_auction_close(store, day, "run-close", symbols, clock=clock)
    _publish_open_entries(
        store,
        day,
        "run-open",
        [
            ("005930", CaptureDataset.PRICE, CaptureStatus.COMPLETE, "auction-open"),
            ("000660", CaptureDataset.PRICE, CaptureStatus.NO_TRADES, NO_OPEN_TRADE_REASON),
            ("035420", CaptureDataset.PRICE, CaptureStatus.COMPLETE, "auction-open"),
        ],
    )

    # When
    issues = _audit(store, day, profile, clock, _audit_moment(day))

    # Then
    assert not any(issue.startswith("collection:auction_open:") for issue in issues)


def test_audit_collection_flags_non_price_or_other_reason_no_trades_in_open(tmp_path) -> None:
    """Only PRICE NO_TRADES with the no-open-trade reason settles; other no-trades stay open."""
    from src.daily.auction_capture import NO_OPEN_TRADE_REASON
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    clock = _session_clock(day)
    profile = _collection_profile(tmp_path)
    store = CaptureStore(tmp_path / "capture")
    symbols = ["005930", "000660", "035420"]
    _publish_cohort_decision(store, day, symbols)
    _publish_chart_manifest(store, day, "run-bars", CaptureDataset.MINUTE_BARS, symbols)
    _publish_chart_manifest(store, day, "run-ticks", CaptureDataset.TRADE_TICKS, symbols)
    _publish_auction_close(store, day, "run-close", symbols, clock=clock)
    _publish_open_entries(
        store,
        day,
        "run-open",
        [
            ("005930", CaptureDataset.PRICE, CaptureStatus.NO_TRADES, "open_unresolved"),
            ("000660", CaptureDataset.PRICE, CaptureStatus.PARTIAL, "open_unresolved"),
            ("035420", CaptureDataset.ORDERBOOK, CaptureStatus.NO_TRADES, NO_OPEN_TRADE_REASON),
        ],
    )

    # When
    issues = _audit(store, day, profile, clock, _audit_moment(day))

    # Then
    assert "collection:auction_open:3:incomplete_entries" in issues


def test_build_digest_includes_collection_issues_compatibly() -> None:
    """Prior result format remains valid."""
    import pytest

    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)

    # Given: 기존 위치 인자 호출
    digest = daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [])
    subject, body = digest.subject, digest.body

    # Then: 기존 형식 그대로
    assert subject == "[kca] 🟢 2026-09-14 일일점검 완료 (정상)"
    assert "collection_issues=none" in body

    # When: 수집 이상이 함께 보고된다
    digest = daily_audit.build_digest(
        "2026-09-14",
        daily_audit.DAY_TRADING,
        all_ok,
        [],
        [],
        collection_issues=("collection:charts:2:missing_entries",),
    )
    subject, body = digest.subject, digest.body

    # Then
    assert "경고" in subject and "collection:charts:2:missing_entries" in subject
    assert "collection_issues=collection:charts:2:missing_entries" in body

    # And: 지원하지 않는 일자 구분은 거부된다
    with pytest.raises(ValueError, match="unsupported day_kind"):
        daily_audit.build_digest("2026-09-14", "lunar", all_ok, [], [])


def test_run_daily_audit_keeps_unknown_calendar_visible(monkeypatch) -> None:
    """UNKNOWN remains visible."""
    from src.tools import daily_audit

    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    def _boom(_date: str) -> bool:
        raise RuntimeError("KIS trading-day oracle failed")

    # When: 달력 조회가 실패한 평일
    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=_boom,
        failed_units_fn=lambda: ["kca-backup.service"],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    # Then: 휴장일 면제로 숨지 않고 UNKNOWN이 그대로 보인다
    assert subject is not None and "휴장일" not in subject
    assert len(sent) == 1
    assert "day=unknown" in sent[0][1]


def test_run_daily_audit_includes_collection_gaps(monkeypatch, tmp_path) -> None:
    """Manifest audit wires into the daily digest."""
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, "2026-09-14", ["005930", "000660"])
    _publish_chart_manifest(store, "2026-09-14", "run-bars", CaptureDataset.MINUTE_BARS, ["005930"])
    _publish_chart_manifest(store, "2026-09-14", "run-ticks", CaptureDataset.TRADE_TICKS, ["005930", "000660"])
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    # When
    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    # Then
    assert subject is not None and "경고" in subject
    assert "collection:charts:1:missing_entries" in subject
    assert len(sent) == 1
    assert "collection:charts:1:missing_entries" in sent[0][1]


def test_run_daily_audit_survives_collection_prep_failure(monkeypatch) -> None:
    """Collection audit failure degrades to an explicit issue."""
    from src.tools import daily_audit

    def _boom(*args, **kwargs):
        raise ValueError("bad profile")

    monkeypatch.setattr(daily_audit, "CollectionSettings", _boom)
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    # When
    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    # Then: 기존 감사는 계속되고 수집 감시는 unavailable으로 명시된다
    assert subject is not None and "collection:audit:1:unavailable" in subject
    assert len(sent) == 1


def test_resolve_snapshot_date_treats_post_midnight_delay_as_prior_day() -> None:
    import pandas as pd

    from src.tools import daily_audit

    # Given: 아카이브 지연으로 자정을 넘긴 실행
    now = pd.Timestamp("2026-09-22 00:24", tz="Asia/Seoul")

    # When
    resolved = daily_audit.resolve_snapshot_date(now)

    # Then: 전일자를 감사 대상으로 잡는다
    assert resolved == "2026-09-21"


def test_resolve_snapshot_date_keeps_scheduled_evening_run_on_same_day() -> None:
    import pandas as pd

    from src.tools import daily_audit

    # Given: 정상 스케줄(평일 20:15 KST)
    now = pd.Timestamp("2026-09-21 20:15", tz="Asia/Seoul")

    # When
    resolved = daily_audit.resolve_snapshot_date(now)

    # Then
    assert resolved == "2026-09-21"


def test_resolve_snapshot_date_treats_cutoff_boundary_as_today() -> None:
    import pandas as pd

    from src.tools import daily_audit

    # Given: 정확히 컷오프 시각 실행
    now = pd.Timestamp("2026-09-21 12:00", tz="Asia/Seoul")

    # When
    resolved = daily_audit.resolve_snapshot_date(now, catchup_cutoff_hour=12)

    # Then: 지연실행 창이 아니므로 당일
    assert resolved == "2026-09-21"


def test_resolve_snapshot_date_uses_plain_calendar_arithmetic_across_weekend() -> None:
    import pandas as pd

    from src.tools import daily_audit

    # Given: 토요일 새벽 지연실행 (2026-09-26은 토요일)
    now = pd.Timestamp("2026-09-26 03:00", tz="Asia/Seoul")
    assert now.weekday() == 5

    # When
    resolved = daily_audit.resolve_snapshot_date(now)

    # Then: 요일 보정 없이 하루 전(금요일) 반환
    assert resolved == "2026-09-25"


def test_main_skips_snapshot_resolution_when_date_is_explicit(monkeypatch) -> None:
    import sys

    from src.tools import daily_audit

    calls: list = []
    original = daily_audit.resolve_snapshot_date

    def _spy(now, **kwargs):
        calls.append(now)
        return original(now, **kwargs)

    monkeypatch.setattr(daily_audit, "resolve_snapshot_date", _spy)
    seen: dict = {}
    monkeypatch.setattr(daily_audit, "run_daily_audit", lambda d, **kw: seen.setdefault("date", d))
    monkeypatch.setattr(sys, "argv", ["daily_audit", "--date", "2026-09-01"])

    # When
    daily_audit.main()

    # Then
    assert calls == []
    assert seen["date"] == "2026-09-01"


def test_digest_warns_on_backup_issue() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)

    # Given all steps OK and one backup issue
    digest = daily_audit.build_digest(
        "2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [], backup_issues=["offsite_backup:stale"]
    )
    subject, body = digest.subject, digest.body

    # Then warning subject with backup problem and detail line
    assert "🚨" in subject and "백업이상" in subject
    assert "backup_issues=offsite_backup:stale" in body
    assert "• 백업 이상: offsite_backup:stale" in body


def test_digest_ok_when_no_backup_issue() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)

    # Given all OK and no backup issues
    digest = daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [])
    subject, body = digest.subject, digest.body

    # Then green subject and none detail
    assert "🟢" in subject
    assert "backup_issues=none" in body


def test_default_backup_issues_reads_report_under_capture_root(tmp_path, monkeypatch) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools import daily_audit

    capture_root = tmp_path / "capture"
    report_path = capture_root / "offsite" / "last_run.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "started_at": "2026-09-20T13:30:00+00:00",
                "finished_at": "2026-09-20T13:31:00+00:00",
                "status": "ok",
                "steps": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(daily_audit, "_capture_root", lambda: capture_root)
    audit_at = datetime(2026, 9, 21, 20, 15, tzinfo=ZoneInfo("Asia/Seoul"))

    # When reading through the default injection
    assert daily_audit._default_backup_issues(audit_at) == []


def _publish_slow_manifest_with_entries(store, day, run_id, *, status, entries):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CoverageEntry

    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.SHORTING, "altdata-backfill"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T21:40:00+09:00"),
        entries=tuple(entries),
        artifacts=(),
        status=status,
    )
    return store.publish_manifest(manifest)


def _slow_entry(dataset, status, reason):
    from src.data.capture_contracts import CoverageEntry

    return CoverageEntry(
        symbol=None,
        dataset=dataset,
        venue="KRX",
        session="regular",
        scheduled_at=None,
        status=status,
        rows=0,
        first_event_time=None,
        last_event_time=None,
        reason=reason,
        raw_refs=(),
    )


def test_audit_collection_degraded_run_raises_no_slow_data_issue(tmp_path) -> None:
    """Degraded run raises no slow-data issue."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_slow_manifest_with_entries(
        store,
        day,
        "run-slow-degraded",
        status=CaptureStatus.PARTIAL,
        entries=(
            _slow_entry(CaptureDataset.SHORTING, CaptureStatus.COMPLETE, "ok"),
            _slow_entry(CaptureDataset.DISCLOSURE, CaptureStatus.FAILED, "quota_exceeded"),
        ),
    )
    issues = _audit(
        store,
        day,
        _collection_profile(tmp_path),
        _session_clock(day),
        _audit_moment(day, "22:00:00"),
    )
    assert not any(issue.startswith("collection:slow_data") for issue in issues)


def test_audit_collection_failed_run_still_raises_incomplete_run(tmp_path) -> None:
    """Failed run still raises incomplete_run."""
    from src.data.capture_contracts import CaptureDataset, CaptureStatus
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_slow_manifest_with_entries(
        store,
        day,
        "run-slow-failed",
        status=CaptureStatus.PARTIAL,
        entries=(_slow_entry(CaptureDataset.DISCLOSURE, CaptureStatus.FAILED, "unavailable"),),
    )
    issues = _audit(
        store,
        day,
        _collection_profile(tmp_path),
        _session_clock(day),
        _audit_moment(day, "22:00:00"),
    )
    assert "collection:slow_data:1:incomplete_run" in issues


def test_audit_collection_missing_run_on_trading_day_still_reported(tmp_path) -> None:
    """Missing run on a trading day still reported."""
    from src.data.capture_store import CaptureStore

    day = "2026-09-18"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    issues = _audit(
        store,
        day,
        _collection_profile(tmp_path),
        _session_clock(day),
        _audit_moment(day, "22:00:00"),
    )
    assert "collection:slow_data:1:missing_run" in issues


def test_audit_collection_holiday_raises_no_slow_data_issue(tmp_path) -> None:
    """Holiday raises no slow-data issue."""
    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-24"
    assert daily_audit.classify_day(day, lambda _d: False) == daily_audit.DAY_HOLIDAY
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    issues = _audit(store, day, _collection_profile(tmp_path), _session_clock(day), _audit_moment(day))
    assert not any(issue.startswith("collection:slow_data") for issue in issues)


def test_classify_day_default_oracle_is_shared_sync_helper(monkeypatch) -> None:
    """Calendar oracle default is the shared sync helper."""
    from src.data import trading_calendar
    from src.tools import daily_audit

    assert not hasattr(daily_audit, "_kis_trading_day")
    calls: list[str] = []
    monkeypatch.setattr(
        trading_calendar, "is_kis_trading_day_sync", lambda snapshot_date: calls.append(snapshot_date) or True
    )
    assert daily_audit.classify_day("2026-09-14") == daily_audit.DAY_TRADING
    assert calls == ["2026-09-14"]


def test_run_daily_audit_uses_resolved_clock_and_surfaces_shifted_session(monkeypatch) -> None:
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind
    from src.tools import daily_audit

    target = date(2026, 11, 19)
    seoul = ZoneInfo("Asia/Seoul")
    clock = SessionClock(
        trading_date=target,
        open_at=datetime(2026, 11, 19, 10, 0, 0, tzinfo=seoul),
        close_at=datetime(2026, 11, 19, 16, 30, 0, tzinfo=seoul),
        close_confirmation_deadline=datetime(2026, 11, 19, 16, 33, 0, tzinfo=seoul),
        provenance="csat_delayed_open",
    )
    monkeypatch.setattr(
        daily_audit,
        "resolve_session_day",
        lambda _d, **_k: SessionDay(
            trading_date=target, kind=SessionKind.SHIFTED, clock=clock, provenance="krx_calendar"
        ),
    )
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    seen: dict = {}
    monkeypatch.setattr(
        daily_audit,
        "audit_collection_manifests",
        lambda *a, **k: seen.update(k) or (),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-11-19",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert seen.get("session_clock") is clock
    assert subject is not None
    assert len(sent) == 1
    assert "session=SHIFTED" in sent[0][1]
    assert "session:0:shifted" in sent[0][1]


def _stamp_frame(symbols, stamps):
    import pandas as pd

    return pd.DataFrame(
        {
            "symbol": [symbol for symbol in symbols for _ in stamps],
            "ts_hms": [stamp for _ in symbols for stamp in stamps],
        }
    )


def _standard_grid(day="2026-09-23"):
    from src.tools import daily_audit

    return daily_audit.expected_regular_stamps(_session_clock(day))


def _clean_nxt_reader(regular_frame, krx_frame, *, pre_stamps=(80000, 81000), after_stamps=(154000, 154100)):
    def _read(session):
        if session == "regular":
            return regular_frame
        if session == "krx_aftermarket":
            return krx_frame
        if session == "nxt_premarket":
            return _stamp_frame(["005930"], list(pre_stamps))
        if session == "nxt_aftermarket":
            return _stamp_frame(["005930"], list(after_stamps))
        raise AssertionError(f"unexpected session {session}")

    return _read


def test_expected_regular_stamps_standard_grid() -> None:
    from src.tools import daily_audit

    stamps = daily_audit.expected_regular_stamps(_session_clock("2026-09-23"))

    assert len(stamps) == 381
    assert stamps[0] == 90100
    assert stamps[-2:] == (152000, 153000)


def test_expected_krx_aftermarket_stamps_window() -> None:
    from src.tools import daily_audit

    stamps = daily_audit.expected_krx_aftermarket_stamps()

    assert len(stamps) == 241
    assert stamps[0] == 160000
    assert stamps[-1] == 200000


def test_audit_intraday_partitions_flags_missing_minute_for_all_symbols(caplog) -> None:
    import logging
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    grid = _standard_grid()
    symbols = tuple(f"S{i:05d}" for i in range(357))
    thinned = [stamp for stamp in grid if stamp != 125000]
    regular_frame = _stamp_frame(symbols, thinned)
    krx_frame = _stamp_frame(symbols, daily_audit.expected_krx_aftermarket_stamps())

    with caplog.at_level(logging.DEBUG, logger=daily_audit.logger.name):
        issues = daily_audit.audit_intraday_partitions(
            date(2026, 9, 23),
            clock=_session_clock("2026-09-23"),
            session_kind=SessionKind.STANDARD,
            cohort_symbols=symbols,
            read_partition=_clean_nxt_reader(regular_frame, krx_frame),
        )

    assert issues == ("intraday:regular:357:missing_bars",)
    assert any("125000" in rec.message for rec in caplog.records)


def test_audit_intraday_partitions_flags_missing_nxt_partitions() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    symbols = ("005930", "000660")
    regular_frame = _stamp_frame(symbols, _standard_grid())
    krx_frame = _stamp_frame(symbols, daily_audit.expected_krx_aftermarket_stamps())

    def _read(session):
        if session == "regular":
            return regular_frame
        if session == "krx_aftermarket":
            return krx_frame
        return None

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=symbols,
        read_partition=_read,
    )

    assert "intraday:nxt_premarket:1:missing_partition" in issues
    assert "intraday:nxt_aftermarket:1:missing_partition" in issues


def test_audit_intraday_partitions_flags_every_session_when_nothing_stored() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 18),
        clock=_session_clock("2026-09-18"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("005930",),
        read_partition=lambda _session: None,
    )

    assert set(issues) == {
        "intraday:regular:1:missing_partition",
        "intraday:nxt_premarket:1:missing_partition",
        "intraday:nxt_aftermarket:1:missing_partition",
        "intraday:krx_aftermarket:1:missing_partition",
    }


def test_audit_intraday_partitions_accepts_sparse_nxt_bars() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    symbols = ("005930", "000660")
    regular_frame = _stamp_frame(symbols, _standard_grid())
    krx_frame = _stamp_frame(symbols, daily_audit.expected_krx_aftermarket_stamps())

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=symbols,
        read_partition=_clean_nxt_reader(regular_frame, krx_frame, after_stamps=tuple(range(154000, 154007))),
    )

    assert issues == ()


def test_audit_intraday_partitions_flags_nxt_stamp_out_of_window() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    symbols = ("005930", "000660")
    regular_frame = _stamp_frame(symbols, _standard_grid())
    krx_frame = _stamp_frame(symbols, daily_audit.expected_krx_aftermarket_stamps())

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=symbols,
        read_partition=_clean_nxt_reader(regular_frame, krx_frame, after_stamps=(154000, 200100)),
    )

    assert issues == ("intraday:nxt_aftermarket:1:out_of_window",)


def test_audit_intraday_partitions_accepts_nxt_stamps_at_window_edges() -> None:
    """A bar stamped exactly at the session ceil covers the session's last minute and is in-window."""
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    symbols = ("005930", "000660")
    regular_frame = _stamp_frame(symbols, _standard_grid())
    krx_frame = _stamp_frame(symbols, daily_audit.expected_krx_aftermarket_stamps())

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=symbols,
        read_partition=_clean_nxt_reader(regular_frame, krx_frame, after_stamps=(154000, 200000)),
    )

    assert issues == ()


def test_audit_intraday_partitions_flags_cohort_symbol_absent_from_regular() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    stored = ("005930", "000660")
    regular_frame = _stamp_frame(stored, _standard_grid())
    krx_frame = _stamp_frame(stored, daily_audit.expected_krx_aftermarket_stamps())

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("005930", "000660", "035420"),
        read_partition=_clean_nxt_reader(regular_frame, krx_frame),
    )

    assert issues == ("intraday:regular:1:missing_symbols",)


def test_audit_intraday_partitions_flags_unexpected_regular_stamp() -> None:
    from datetime import date

    import pandas as pd

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    grid = _standard_grid()
    regular_frame = _stamp_frame(("005930",), grid)
    regular_frame = pd.concat(
        [regular_frame, pd.DataFrame({"symbol": ["005930"], "ts_hms": [160000]})], ignore_index=True
    )
    krx_frame = _stamp_frame(("005930",), daily_audit.expected_krx_aftermarket_stamps())

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("005930",),
        read_partition=_clean_nxt_reader(regular_frame, krx_frame),
    )

    assert issues == ("intraday:regular:1:unexpected_bars",)


def _start_stamped_grid(day="2026-09-23") -> list[int]:
    from datetime import datetime, timedelta

    grid = _standard_grid(day)
    starts = [
        int((datetime.strptime(f"{stamp:06d}", "%H%M%S") - timedelta(minutes=1)).strftime("%H%M%S"))
        for stamp in grid[:-1]
    ]
    return [*starts, grid[-1]]


def _vendor_regular_frame(vendor: str, stamps, symbol: str = "005930"):
    import pandas as pd

    return pd.DataFrame({"symbol": symbol, "ts_hms": list(stamps), "vendor": vendor})


def _regular_audit_issues(regular_frame, krx_frame=None) -> tuple[str, ...]:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    if krx_frame is None:
        krx_frame = _stamp_frame(("005930",), daily_audit.expected_krx_aftermarket_stamps())
    return daily_audit.audit_intraday_partitions(
        date(2026, 9, 23),
        clock=_session_clock("2026-09-23"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("005930",),
        read_partition=_clean_nxt_reader(regular_frame, krx_frame),
    )


def test_regular_grid_accepts_start_stamped_dbsec() -> None:
    issues = _regular_audit_issues(_vendor_regular_frame("dbsec", _start_stamped_grid()))

    assert not any(issue.startswith("intraday:regular:") for issue in issues)


def test_regular_grid_accepts_full_start_stamped_kis() -> None:
    issues = _regular_audit_issues(_vendor_regular_frame("kis", _start_stamped_grid()))

    assert not any(issue.startswith("intraday:regular:") for issue in issues)


def test_regular_grid_start_stamped_kis_with_hole_still_missing() -> None:
    stamps = [stamp for stamp in _start_stamped_grid() if stamp != 125900]

    issues = _regular_audit_issues(_vendor_regular_frame("kis", stamps))

    assert "intraday:regular:1:missing_bars" in issues


def test_regular_grid_start_stamped_out_of_session_still_unexpected() -> None:
    frame = _vendor_regular_frame("dbsec", [*_start_stamped_grid(), 83000])

    issues = _regular_audit_issues(frame)

    assert "intraday:regular:1:unexpected_bars" in issues


def test_regular_grid_end_stamped_ls_unchanged() -> None:
    grid = _standard_grid()

    assert not any(
        issue.startswith("intraday:regular:")
        for issue in _regular_audit_issues(_vendor_regular_frame("ls", grid))
    )
    issues = _regular_audit_issues(_vendor_regular_frame("ls", [*grid, 90000]))

    assert issues == ("intraday:regular:1:unexpected_bars",)


def test_regular_grid_unknown_vendor_not_repaired() -> None:
    frame = _vendor_regular_frame("xyz", [*_standard_grid(), 90000])

    issues = _regular_audit_issues(frame)

    assert issues == ("intraday:regular:1:unexpected_bars",)


def test_krx_aftermarket_grid_unchanged_by_regular_remap() -> None:
    from src.tools import daily_audit

    krx_expected = daily_audit.expected_krx_aftermarket_stamps()
    regular = _vendor_regular_frame("kis", _start_stamped_grid())

    assert _regular_audit_issues(regular, _vendor_regular_frame("kis", krx_expected)) == ()
    assert _regular_audit_issues(regular, _vendor_regular_frame("kis", krx_expected[:-1])) == (
        "intraday:krx_aftermarket:1:missing_bars",
    )


def test_audit_intraday_partitions_skips_krx_before_start_date() -> None:
    from datetime import date

    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    symbols = ("005930", "000660")
    regular_frame = _stamp_frame(symbols, daily_audit.expected_regular_stamps(_session_clock("2026-09-11")))

    def _read(session):
        if session == "regular":
            return regular_frame
        return None

    issues = daily_audit.audit_intraday_partitions(
        date(2026, 9, 11),
        clock=_session_clock("2026-09-11"),
        session_kind=SessionKind.STANDARD,
        cohort_symbols=symbols,
        read_partition=_read,
    )

    assert set(issues) == {
        "intraday:nxt_premarket:1:missing_partition",
        "intraday:nxt_aftermarket:1:missing_partition",
    }
    assert not any("krx_aftermarket" in issue for issue in issues)


def test_audit_intraday_partitions_shifted_clock_skips_aftermarket_grids() -> None:
    from datetime import date, datetime

    from src.data.capture_contracts import SEOUL as _SEOUL, SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools import daily_audit

    target = date(2026, 11, 19)
    clock = SessionClock(
        trading_date=target,
        open_at=datetime(2026, 11, 19, 10, 0, 0, tzinfo=_SEOUL),
        close_at=datetime(2026, 11, 19, 16, 30, 0, tzinfo=_SEOUL),
        close_confirmation_deadline=datetime(2026, 11, 19, 16, 33, 0, tzinfo=_SEOUL),
        provenance="csat_delayed_open",
    )
    stamps = daily_audit.expected_regular_stamps(clock)

    assert stamps[-2:] == (162000, 163000)

    regular_frame = _stamp_frame(("005930",), stamps)
    issues = daily_audit.audit_intraday_partitions(
        target,
        clock=clock,
        session_kind=SessionKind.SHIFTED,
        cohort_symbols=("005930",),
        read_partition=lambda session: regular_frame if session == "regular" else None,
    )

    assert "intraday:aftermarket:0:aftermarket_unverified" in issues
    assert not any("nxt_" in issue or "krx_" in issue for issue in issues)


def test_read_stored_partition_prunes_columns_and_reports_absence(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.data.intraday_store import intraday_partition_path
    from src.tools import daily_audit

    monkeypatch.setattr(daily_audit.settings, "HISTORY_DIR", tmp_path, raising=False)
    assert daily_audit._read_stored_partition("2026-09-23", "regular") is None

    path = intraday_partition_path(1, "2026-09-23", "regular")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["005930"], "ts_hms": [90100], "close": [70000], "volume": [10]}).to_parquet(
        path, index=False
    )

    frame = daily_audit._read_stored_partition("2026-09-23", "regular")

    assert frame is not None
    assert list(frame.columns) == ["symbol", "ts_hms"]


def test_build_digest_warns_when_intraday_incomplete() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    result["intraday_complete"] = False

    digest = daily_audit.build_digest("2026-09-23", daily_audit.DAY_TRADING, result, [], [])
    subject, body = digest.subject, digest.body

    assert "경고" in subject
    assert "intraday_complete=MISSING" in body


def test_run_daily_audit_flags_missing_intraday_cohort(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-23",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert subject is not None and "경고" in subject and "intraday_complete" in subject
    assert len(sent) == 1
    assert "intraday_complete=MISSING" in sent[0][1]


def test_run_daily_audit_surfaces_undelivered_alerts(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.tools import alerts, daily_audit

    alerts.enqueue_undelivered("stuck-1", "body-1", kind="digest")
    alerts.enqueue_undelivered("stuck-2", "body-2", kind="digest")
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    monkeypatch.setattr(daily_audit.settings, "ALERT_RETRY_ATTEMPTS", 1, raising=False)
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert subject is not None and "경고" in subject and "미전송알림" in subject
    assert len(sent) == 1
    assert "undelivered_alerts=2" in sent[0][1]


def test_run_daily_audit_survives_drain_failure(monkeypatch, caplog) -> None:
    import logging
    from types import SimpleNamespace

    from src.tools import daily_audit
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())

    def _boom(**kwargs):
        raise OSError("outbox unreadable")

    monkeypatch.setattr(daily_audit, "drain_alert_outbox", _boom)
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    with caplog.at_level(logging.WARNING, logger=daily_audit.logger.name):
        subject = daily_audit.run_daily_audit(
            "2026-09-14",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )

    assert subject == "[kca] 🟢 2026-09-14 일일점검 완료 (정상)"
    assert sent == []
    assert "undelivered_alerts=0" in _archived()[0][1]
    assert any("alert_drain=FAILED" in rec.message for rec in caplog.records)


def _stub_weekday_audit(monkeypatch, tmp_path, dispatch_fn):
    from types import SimpleNamespace

    from src.tools import daily_audit

    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    return {
        "failed_units_fn": list,
        "stale_tokens_fn": lambda _d: [],
        "dispatch_fn": dispatch_fn,
        "backup_issues_fn": lambda _at: [],
        "ops_issues_fn": lambda _at: [],
    }


def _read_heartbeat(tmp_path):
    import json

    return json.loads((tmp_path / "logs" / "heartbeat" / "daily_audit.json").read_text(encoding="utf-8"))


def test_heartbeat_written_on_trading_and_holiday_runs(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)

    daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, **stubs)
    heartbeat = _read_heartbeat(tmp_path)
    assert heartbeat["snapshot_date"] == "2026-09-29"
    assert heartbeat["day_kind"] == "trading"
    assert "+09:00" in heartbeat["finished_at"]

    daily_audit.run_daily_audit("2026-09-25", trading_day_fn=lambda _d: False, **stubs)
    heartbeat = _read_heartbeat(tmp_path)
    assert heartbeat["snapshot_date"] == "2026-09-25"
    assert heartbeat["day_kind"] == "holiday"


def test_heartbeat_not_written_on_weekend(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, lambda subject, body: {"webhook": False, "email": True})

    assert daily_audit.run_daily_audit("2026-09-27", trading_day_fn=lambda _d: True, **stubs) is None
    assert not (tmp_path / "logs" / "heartbeat" / "daily_audit.json").exists()


def test_heartbeat_written_even_when_dispatch_fails(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, lambda subject, body: {"webhook": False, "email": False})

    daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, **stubs)

    assert _read_heartbeat(tmp_path)["snapshot_date"] == "2026-09-29"


def test_heartbeat_write_is_atomic(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools.daily_audit import write_audit_heartbeat

    target = tmp_path / "logs" / "heartbeat" / "daily_audit.json"
    finished_at = datetime(2026, 9, 29, 20, 15, tzinfo=ZoneInfo("Asia/Seoul"))

    written = write_audit_heartbeat(
        "2026-09-29",
        day_kind="trading",
        subject="[kca] test",
        undelivered_alerts=0,
        finished_at=finished_at,
        path=target,
    )

    assert written == target
    assert list(tmp_path.rglob("*.tmp")) == []
    assert set(json.loads(target.read_text(encoding="utf-8"))) == {
        "snapshot_date",
        "day_kind",
        "subject",
        "undelivered_alerts",
        "finished_at",
        "schema_version",
        "severity",
        "open_issues",
        "provisional_reasons",
        "audit_kind",
        "reconciled_at",
        "info_notes",
    }
    assert (target.stat().st_mode & 0o777) == 0o644


def test_heartbeat_write_failure_raises_oserror(tmp_path) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import pytest

    from src.tools.daily_audit import write_audit_heartbeat

    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    with pytest.raises(OSError, match="blocker"):
        write_audit_heartbeat(
            "2026-09-29",
            day_kind="trading",
            subject=None,
            undelivered_alerts=0,
            finished_at=datetime(2026, 9, 29, 20, 15, tzinfo=ZoneInfo("Asia/Seoul")),
            path=blocker / "daily_audit.json",
        )


def test_holiday_with_standard_session_warns_calendar_disagreement() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest("2026-09-25", daily_audit.DAY_HOLIDAY, None, [], [], session_kind="STANDARD")
    subject, body = digest.subject, digest.body

    assert "🚨" in subject and "calendar_disagreement" in subject
    assert "session=STANDARD" in body


def test_holiday_surfaces_failed_units_and_backup_issues() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-09-24",
        daily_audit.DAY_HOLIDAY,
        None,
        ["kca-backup.service"],
        [],
        backup_issues=["backup:stale:1"],
        session_kind="CLOSED",
        undelivered_alerts=3,
    )
    subject, body = digest.subject, digest.body

    assert "🚨" in subject and "kca-backup.service" in subject
    assert "미전송알림 3건" in subject
    assert "failed_units=kca-backup.service" in body
    assert "미전송 알림: 3건 (outbox 적체)" in body


def test_run_daily_audit_dispatches_holiday_warning(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)

    subject = daily_audit.run_daily_audit("2026-09-25", trading_day_fn=lambda _d: False, **stubs)

    assert subject is not None and "🚨" in subject
    assert len(sent) == 1 and sent[0][0] == subject


def test_notice_keeps_healthy_digest_green() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-09-29",
        daily_audit.DAY_TRADING,
        result,
        [],
        [],
        session_kind="STANDARD",
        expiry_notices=("KIS_DATA_1:d20:2026-10-19",),
    )
    subject, body = digest.subject, digest.body

    assert "🟢" in subject and "🔑갱신필요 1건" in subject
    assert "expiry_notices=KIS_DATA_1:d20:2026-10-19" in body
    assert "expiry_warnings=none" in body


def test_expiry_warning_escalates_digest() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-09-29",
        daily_audit.DAY_TRADING,
        result,
        [],
        [],
        session_kind="STANDARD",
        expiry_notices=("KIS_DATA_9:d20:2026-10-19",),
        expiry_warnings=("KIS_DATA_1:d3:2026-10-02",),
    )
    subject, body = digest.subject, digest.body

    assert "🚨" in subject and "만료임박" in subject
    assert "🔑 갱신 필요: KIS_DATA_9:d20:2026-10-19" in body
    assert "expiry_warnings=KIS_DATA_1:d3:2026-10-02" in body


def test_run_daily_audit_passes_expiry_report(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    from src.tools.expiry_notices import ExpiryReport

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)
    monkeypatch.setattr(
        daily_audit,
        "evaluate_expiries",
        lambda _today: ExpiryReport(notices=("KIS_X:d9:2026-10-08",), warnings=()),
    )

    daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, **stubs)

    assert sent == [] and "KIS_X:d9:2026-10-08" in _archived()[0][1]


def test_unreadable_registry_is_a_warning_not_a_crash(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)
    monkeypatch.setattr(daily_audit.settings, "CREDENTIAL_REGISTRY_PATH", tmp_path / "absent.toml")

    subject = daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, **stubs)

    assert subject is not None and "만료임박" in subject
    assert len(sent) == 1
    assert "expiry_warnings=credential_registry:unreadable" in _archived()[0][1]


def test_registry_warning_levels_render_like_before(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    registry = tmp_path / "credential-registry.toml"
    registry.write_text(
        'schema = "credential-registry.v1"\n\n'
        "[[credential]]\n"
        'name = "KIS_DATA_1"\n'
        'status = "active"\n'
        'consumers = ["kca"]\n'
        "expires_on = 2026-10-06\n\n"
        "[[credential]]\n"
        'name = "KIS_DATA_2"\n'
        'status = "active"\n'
        'consumers = ["kca"]\n'
        "expires_on = 2026-10-29\n",
        encoding="utf-8",
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)
    monkeypatch.setattr(daily_audit.settings, "CREDENTIAL_REGISTRY_PATH", registry)

    daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, **stubs)

    body = _archived()[0][1]
    assert len(sent) == 1 and "만료임박" in sent[0][0]
    assert "expiry_warnings=KIS_DATA_1:d7:2026-10-06" in body
    assert "expiry_notices=KIS_DATA_2:d30:2026-10-29" in body
    assert "credential_registry:unreadable" not in body


def test_calendar_expiry_renders_renew_hint() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-12-11",
        daily_audit.DAY_TRADING,
        result,
        [],
        [],
        session_kind="STANDARD",
        expiry_notices=("krx_calendar:d20:2026-12-31",),
    )
    subject, body = digest.subject, digest.body

    assert "🔑갱신필요 1건" in subject
    assert "• 달력 갱신: KRX 다음 해 휴장일·개장시간 공지 반영" in body


def test_holiday_expiry_warning_dispatches() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-09-24",
        daily_audit.DAY_HOLIDAY,
        None,
        [],
        [],
        session_kind="CLOSED",
        expiry_warnings=("KIS_DATA_1:d3:2026-09-27",),
    )
    subject, body = digest.subject, digest.body

    assert "🚨" in subject and "만료임박" in subject
    assert "• 만료 임박: KIS_DATA_1:d3:2026-09-27" in body


def test_holiday_with_only_notices_stays_quiet() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-09-24",
        daily_audit.DAY_HOLIDAY,
        None,
        [],
        [],
        session_kind="CLOSED",
        expiry_notices=("KIS_DATA_1:d20:2026-10-14",),
    )
    subject = digest.subject

    assert subject == "[kca] ⏸️ 2026-09-24 휴장일 SKIP"


def test_audit_aftermarket_ticks_missing_partition_reported() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930"], "volume": [100]})
    issues = daily_audit.audit_aftermarket_ticks(
        date(2026, 9, 30),
        read_ticks=lambda session: None,
        read_bars=lambda session: bars if session == "krx_aftermarket" else None,
    )
    assert issues == ("intraday:krx_aftermarket_ticks:1:missing_partition",)


def test_audit_aftermarket_ticks_volume_mismatch_counts_symbols() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930", "000660"], "volume": [100, 50]})
    ticks = pd.DataFrame(
        {
            "symbol": ["005930", "005930", "000660"],
            "ts_hms": [160100, 160200, 160100],
            "volume": [60, 40, 10],
        }
    )
    issues = daily_audit.audit_aftermarket_ticks(
        date(2026, 9, 30),
        read_ticks=lambda session: ticks if session == "krx_aftermarket" else None,
        read_bars=lambda session: bars if session == "krx_aftermarket" else None,
    )
    assert issues == ("intraday:krx_aftermarket_ticks:1:volume_mismatch",)


def test_audit_aftermarket_ticks_before_start_date_requires_nothing() -> None:
    from datetime import date

    from src.tools import daily_audit

    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 28)) == ()


def _regular_tick_frames(bar_rows, tick_rows, *, with_ts_hms=True):
    import pandas as pd

    bar_cols = {
        "symbol": [r[0] for r in bar_rows],
        "volume": [r[1] for r in bar_rows],
        "open": [1000] * len(bar_rows),
        "high": [1000] * len(bar_rows),
        "low": [1000] * len(bar_rows),
        "close": [1000] * len(bar_rows),
    }
    if with_ts_hms:
        bar_cols["ts_hms"] = [r[2] for r in bar_rows]
    bars = pd.DataFrame(bar_cols)
    ticks = pd.DataFrame({"symbol": [r[0] for r in tick_rows], "volume": [r[1] for r in tick_rows]})
    return bars, ticks


def test_audit_regular_ticks_excludes_close_auction_bar() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 100, 90100), ("005930", 50, 152900), ("005930", 900, 153000)],
        [("005930", 100), ("005930", 50)],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ()


def test_audit_regular_ticks_flags_truncated_ticks() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 100, 90100), ("005930", 50, 152900), ("005930", 900, 153000)],
        [("005930", 60)],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ("intraday:regular_ticks:1:volume_gap",)


def test_audit_regular_ticks_tolerates_small_residual() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 100000, 90100)],
        [("005930", 99900)],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ()


def test_audit_regular_ticks_ignores_ticks_above_bars() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 100, 90100)],
        [("005930", 120)],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ()


def test_audit_regular_ticks_missing_partition_reported() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, _ = _regular_tick_frames([("005930", 100, 90100)], [])
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: None,
        read_bars=lambda: bars,
    )
    assert issues == ("intraday:regular_ticks:1:missing_partition",)


def test_audit_regular_ticks_zero_volume_symbol_absent_from_ticks() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 0, 90100)],
        [],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ()


def test_audit_regular_ticks_before_start_date_requires_nothing() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames([("005930", 100, 90100)], [])
    assert daily_audit.audit_regular_ticks(date(2026, 9, 27), read_ticks=lambda: ticks, read_bars=lambda: bars) == ()


def test_audit_regular_ticks_counts_each_short_symbol_once() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("A", 100, 90100), ("B", 200, 90100), ("C", 300, 90100)],
        [("A", 10), ("B", 20), ("C", 30)],
    )
    issues = daily_audit.audit_regular_ticks(
        date(2026, 9, 30),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert issues == ("intraday:regular_ticks:3:volume_gap",)


def test_audit_regular_ticks_default_readers_use_stored_partitions(monkeypatch, tmp_path) -> None:
    from datetime import date
    from pathlib import Path

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("005930", 100, 90100), ("005930", 50, 152900), ("005930", 900, 153000)],
        [("005930", 100), ("005930", 50)],
    )
    bars_path = tmp_path / "bars.parquet"
    ticks_path = tmp_path / "ticks.parquet"
    bars.to_parquet(bars_path)
    ticks.to_parquet(ticks_path)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *args: Path(bars_path))
    monkeypatch.setattr(daily_audit, "tick_partition_path", lambda *args: Path(ticks_path))
    assert daily_audit.audit_regular_ticks(date(2026, 9, 30)) == ()


def _aftermarket_profile(tmp_path):
    from src.config.collection import CollectionSettings

    return CollectionSettings(
        COLLECTION_ROOT=tmp_path / "capture",
        _env_file=None,
    )


def _publish_aftermarket_book(store, day, run_id, symbols, *, status=None, session="krx_aftermarket"):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    moment = datetime.fromisoformat(f"{day}T20:00:00+09:00")
    entries = [
        CoverageEntry(
            symbol=symbol,
            dataset=CaptureDataset.ORDERBOOK,
            venue="KRX",
            session=session,
            scheduled_at=None,
            status=status or CaptureStatus.COMPLETE,
            rows=1,
            first_event_time=moment,
            last_event_time=moment,
            reason="aftermarket-book",
            raw_refs=(),
        )
        for symbol in symbols
    ]
    manifest_status = (
        CaptureStatus.COMPLETE if all(e.status == CaptureStatus.COMPLETE for e in entries) else CaptureStatus.PARTIAL
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, run_id, CaptureDataset.ORDERBOOK, "aftermarket-book", session=session),
        cohort=None,
        completed_at=moment,
        entries=tuple(entries),
        artifacts=(),
        status=manifest_status,
    )
    return store.publish_manifest(manifest)


def test_audit_reports_missing_aftermarket_book_manifests(tmp_path) -> None:
    """Missing book manifests are reported when enabled."""
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "capture")
    day = "2026-09-29"
    _publish_cohort_decision(store, day, ["000001", "000002"])
    issues = _audit(store, day, _aftermarket_profile(tmp_path), _session_clock(day), _audit_moment(day))

    assert "collection:aftermarket_book:0:missing" in issues


def test_audit_counts_incomplete_aftermarket_book_entries(tmp_path) -> None:
    """Incomplete book entries are counted."""
    from src.data.capture_contracts import CaptureStatus
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "capture")
    day = "2026-09-29"
    _publish_aftermarket_book(store, day, "book-1", ["000001", "000002", "000003"], status=CaptureStatus.PARTIAL)
    issues = _audit(store, day, _aftermarket_profile(tmp_path), _session_clock(day), _audit_moment(day))

    assert "collection:aftermarket_book:3:incomplete" in issues


def test_audit_accepts_complete_aftermarket_book_manifests(tmp_path) -> None:
    """Complete book manifests raise no aftermarket issue."""
    from src.data.capture_store import CaptureStore

    store = CaptureStore(tmp_path / "capture")
    day = "2026-09-29"
    _publish_aftermarket_book(store, day, "book-1", ["000001", "000002"])
    issues = _audit(store, day, _aftermarket_profile(tmp_path), _session_clock(day), _audit_moment(day))

    assert not [issue for issue in issues if issue.startswith("collection:aftermarket_book")]


def _value_frame(rows):
    import pandas as pd

    return pd.DataFrame(rows, columns=["vendor", "volume", "value_krw", "low", "high"])


def test_bar_value_audit_reports_carried_in_value() -> None:
    from datetime import date

    from src.tools.daily_audit import audit_bar_value_consistency

    frames = {
        "krx_aftermarket": _value_frame(
            [
                ("kis", 3, 128_866_376_000, 1_466_000, 1_471_000),
                ("kis", 2, 2_932_000, 1_466_000, 1_466_000),
            ]
        )
    }
    issues = audit_bar_value_consistency(date(2026, 9, 22), sessions=("krx_aftermarket",), read_partition=frames.get)
    assert issues == ("intraday:krx_aftermarket:1:value_out_of_range",)


def test_bar_value_audit_exempts_ls_vendor_noise() -> None:
    from datetime import date

    from src.tools.daily_audit import audit_bar_value_consistency

    frames = {"regular": _value_frame([("ls", 100, 1_000_000, 8000, 8000)])}
    assert audit_bar_value_consistency(date(2026, 9, 22), sessions=("regular",), read_partition=frames.get) == ()


def test_bar_value_audit_clean_and_absent_partitions_are_silent() -> None:
    from datetime import date

    from src.tools.daily_audit import audit_bar_value_consistency

    frames = {
        "regular": _value_frame([("kis", 10, 10_000, 1000, 1000), ("kis", 0, 0, 1000, 1000)]),
        "nxt_aftermarket": _value_frame([("kiwoom", 4, 2_000, 500, 500)]),
    }
    issues = audit_bar_value_consistency(
        date(2026, 9, 22), sessions=("regular", "nxt_aftermarket", "krx_aftermarket"), read_partition=frames.get
    )
    assert issues == ()


def test_bar_value_audit_counts_zero_volume_with_value() -> None:
    from datetime import date

    from src.tools.daily_audit import audit_bar_value_consistency

    frames = {"krx_aftermarket": _value_frame([("kis", 0, 5_000, 1000, 1000)])}
    issues = audit_bar_value_consistency(date(2026, 9, 22), sessions=("krx_aftermarket",), read_partition=frames.get)
    assert issues == ("intraday:krx_aftermarket:1:value_out_of_range",)


def test_bar_value_audit_default_reader_uses_stored_partitions(tmp_path, monkeypatch) -> None:
    from datetime import date

    import pandas as pd

    from src.data import intraday_store
    from src.data.intraday_schema import normalize_bar_frame
    from src.tools.daily_audit import audit_bar_value_consistency

    monkeypatch.setattr(intraday_store.settings, "HISTORY_DIR", tmp_path, raising=False)
    raw = pd.DataFrame(
        [
            {
                "stck_bsop_date": "20260922",
                "stck_cntg_hour": "160000",
                "stck_oprc": "1000",
                "stck_hgpr": "1000",
                "stck_lwpr": "1000",
                "stck_prpr": "1000",
                "cntg_vol": "10",
                "acml_tr_pbmn": "10000",
            }
        ]
    )
    frame = normalize_bar_frame(raw, "kis", "2026-09-22", "000660")
    frame.loc[0, "value_krw"] = 99_999_999
    target = intraday_store.intraday_partition_path(1, "2026-09-22", "krx_aftermarket")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    issues = audit_bar_value_consistency(date(2026, 9, 22), sessions=("krx_aftermarket", "regular"))
    assert issues == ("intraday:krx_aftermarket:1:value_out_of_range",)


def test_aftermarket_tick_audit_default_readers_use_stored_partitions(tmp_path, monkeypatch) -> None:
    from datetime import date

    import pandas as pd

    from src.data import intraday_store
    from src.data.intraday_schema import normalize_bar_frame
    from src.tools.daily_audit import audit_aftermarket_ticks

    monkeypatch.setattr(intraday_store.settings, "HISTORY_DIR", tmp_path, raising=False)
    day = "2026-09-29"
    raw = pd.DataFrame(
        [
            {
                "stck_bsop_date": "20260929",
                "stck_cntg_hour": "160100",
                "stck_oprc": "1000",
                "stck_hgpr": "1000",
                "stck_lwpr": "1000",
                "stck_prpr": "1000",
                "cntg_vol": "10",
                "acml_tr_pbmn": "10000",
            }
        ]
    )
    bars = normalize_bar_frame(raw, "kis", day, "000660")
    target = intraday_store.intraday_partition_path(1, day, "krx_aftermarket")
    target.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(target, index=False)
    issues = audit_aftermarket_ticks(date(2026, 9, 29))
    # KRX 봉은 있는데 틱 파티션이 없음 -> missing_partition; NXT는 봉·틱 모두 없어 조용함
    assert issues == ("intraday:krx_aftermarket_ticks:1:missing_partition",)


def test_aftermarket_tick_audit_default_reader_matches_stored_volumes(tmp_path, monkeypatch) -> None:
    from datetime import date

    import pandas as pd

    from src.data import intraday_store
    from src.data.intraday_schema import normalize_bar_frame
    from src.tools.daily_audit import audit_aftermarket_ticks

    monkeypatch.setattr(intraday_store.settings, "HISTORY_DIR", tmp_path, raising=False)
    day = "2026-09-29"
    raw = pd.DataFrame(
        [
            {
                "stck_bsop_date": "20260929",
                "stck_cntg_hour": "160100",
                "stck_oprc": "1000",
                "stck_hgpr": "1000",
                "stck_lwpr": "1000",
                "stck_prpr": "1000",
                "cntg_vol": "10",
                "acml_tr_pbmn": "10000",
            }
        ]
    )
    bar_target = intraday_store.intraday_partition_path(1, day, "krx_aftermarket")
    bar_target.parent.mkdir(parents=True, exist_ok=True)
    normalize_bar_frame(raw, "kis", day, "000660").to_parquet(bar_target, index=False)
    tick_target = intraday_store.tick_partition_path(day, "krx_aftermarket")
    tick_target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["000660", "000660"], "ts_hms": [160005, 160050], "volume": [4, 6]}).to_parquet(
        tick_target, index=False
    )
    assert audit_aftermarket_ticks(date(2026, 9, 29)) == ()


def _tick_audit_frames(bars, ticks):
    def _read_bars(session):
        return bars if session == "krx_aftermarket" else None

    def _read_ticks(session):
        return ticks if session == "krx_aftermarket" else None

    return _read_bars, _read_ticks


def _nxt_tick_audit_frames(bars, ticks):
    def _read_bars(session):
        return bars if session == "nxt_aftermarket" else None

    def _read_ticks(session):
        return ticks if session == "nxt_aftermarket" else None

    return _read_bars, _read_ticks


def test_aftermarket_tick_audit_excludes_krx_ceiling_bar() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160100, 200000], "volume": [100, 7]})
    ticks = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160105, 160205], "volume": [60, 40]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == ()


def test_aftermarket_tick_audit_flags_real_mismatch_despite_ceiling_bar() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160100, 200000], "volume": [100, 7]})
    ticks = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160105, 160205], "volume": [60, 30]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:krx_aftermarket_ticks:1:volume_mismatch",
    )


def test_aftermarket_tick_audit_keeps_nxt_ceiling_bar() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160100, 200000], "volume": [100, 7]})
    ticks = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160105, 160205], "volume": [60, 40]})
    read_bars, read_ticks = _nxt_tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:nxt_aftermarket_ticks:1:volume_mismatch",
    )


def test_aftermarket_tick_audit_legacy_bars_without_ts_hms_unchanged() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930"], "volume": [107]})
    ticks = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160105, 160205], "volume": [60, 40]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:krx_aftermarket_ticks:1:volume_mismatch",
    )


def test_aftermarket_tick_audit_ceiling_only_partition_still_requires_ticks() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930"], "ts_hms": [200000], "volume": [7]})
    read_bars, read_ticks = _tick_audit_frames(bars, None)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:krx_aftermarket_ticks:1:missing_partition",
    )


def test_aftermarket_tick_audit_ceiling_only_symbol_volume_rules() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930"], "ts_hms": [200000], "volume": [7]})
    empty_ticks = pd.DataFrame(
        {"symbol": pd.Series([], dtype=str), "ts_hms": pd.Series([], dtype=float), "volume": pd.Series([], dtype=float)}
    )
    read_bars, read_ticks = _tick_audit_frames(bars, empty_ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == ()

    ticks = pd.DataFrame({"symbol": ["005930"], "ts_hms": [160105], "volume": [5]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:krx_aftermarket_ticks:1:volume_mismatch",
    )


def test_audit_extended_exhausted_counts_terminal_keys(tmp_path) -> None:
    """EXHAUSTED ledger keys are reported as an informational body line."""
    from datetime import datetime

    from src.backfill.intraday.extended_session_backfill import ExtendedBackfillLedger
    from src.data.capture_contracts import SEOUL, CaptureDataset, CaptureStatus, CoverageEntry
    from src.tools import daily_audit

    assert daily_audit.audit_extended_exhausted(ledger_path=tmp_path / "missing.parquet") == ()
    (tmp_path / "corrupt.parquet").write_bytes(b"not parquet")
    assert daily_audit.audit_extended_exhausted(ledger_path=tmp_path / "corrupt.parquet") == ()

    ledger = ExtendedBackfillLedger(tmp_path / "ledger.parquet")
    now = datetime.now(SEOUL)
    for run in ("r1", "r2", "r3"):
        ledger.record(
            "2025-10-01",
            "nxt_aftermarket",
            [
                CoverageEntry(
                    symbol="000009",
                    dataset=CaptureDataset.MINUTE_BARS,
                    venue="NXT",
                    session="nxt_aftermarket",
                    scheduled_at=None,
                    status=CaptureStatus.FAILED,
                    rows=0,
                    first_event_time=None,
                    last_event_time=None,
                    reason="price_basis_raw_basis_unavailable",
                    raw_refs=(),
                )
            ],
            run_id=run,
            attempted_at=now,
        )
    assert daily_audit.audit_extended_exhausted(ledger_path=ledger.path) == ("intraday:extended_exhausted:1",)


def test_extended_exhausted_line_never_warns() -> None:
    """The exhausted count rides the digest body without flipping the subject."""
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-09-14",
        daily_audit.DAY_TRADING,
        all_ok,
        [],
        [],
        info_lines=("intraday:extended_exhausted:2",),
    )
    subject, body = digest.subject, digest.body
    assert "🟢" in subject
    assert "intraday:extended_exhausted:2" in body


def test_run_daily_audit_reports_extended_exhausted_informationally(monkeypatch, tmp_path, caplog) -> None:
    """The nightly digest carries the exhausted count at INFO severity, never as a failure."""
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_extended_exhausted", lambda **k: ("intraday:extended_exhausted:1",))
    from src.data.capture_store import CaptureStore, resolve_capture_root

    _publish_cohort_decision(CaptureStore(resolve_capture_root(profile)), "2026-09-14", ["005930"])
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    with caplog.at_level("INFO"):
        subject = daily_audit.run_daily_audit(
            "2026-09-14",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )
    assert subject is not None and "🟢" in subject
    assert sent == [] and "intraday:extended_exhausted:1" in _archived()[0][1]
    assert "intraday:extended_exhausted:1" in caplog.text


def test_run_daily_audit_survives_unreadable_exhausted_ledger(monkeypatch, tmp_path) -> None:
    """An unreadable ledger degrades to no informational line, still without warning."""
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())

    def _boom(**kwargs):
        raise OSError("ledger locked")

    monkeypatch.setattr(daily_audit, "audit_extended_exhausted", _boom)
    from src.data.capture_store import CaptureStore, resolve_capture_root

    _publish_cohort_decision(CaptureStore(resolve_capture_root(profile)), "2026-09-14", ["005930"])
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert subject is not None and "🟢" in subject
    assert sent == [] and "extended_exhausted" not in _archived()[0][1]


def test_aftermarket_two_share_surplus_is_not_a_mismatch() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["488280"], "ts_hms": [160100], "volume": [1_191_030]})
    ticks = pd.DataFrame({"symbol": ["488280"], "ts_hms": [160105], "volume": [1_191_032]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 10, 2), read_ticks=read_ticks, read_bars=read_bars) == ()


def test_aftermarket_material_surplus_flagged() -> None:
    import pandas as pd
    from datetime import date

    from src.tools import daily_audit

    bars = pd.DataFrame({"symbol": ["005930"], "ts_hms": [160100], "volume": [1_000]})
    ticks = pd.DataFrame({"symbol": ["005930", "005930"], "ts_hms": [160105, 160205], "volume": [500, 520]})
    read_bars, read_ticks = _tick_audit_frames(bars, ticks)
    assert daily_audit.audit_aftermarket_ticks(date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars) == (
        "intraday:krx_aftermarket_ticks:1:volume_mismatch",
    )


def test_audit_sweep_agreement_on_shortfall() -> None:
    import pandas as pd
    from datetime import date

    from src.backfill.intraday.tape_harvest import TAPE_SESSIONS
    from src.data.tick_bar_consistency import SESSION_POLICIES, TickBarRelation, classify_tick_bar_volume
    from src.tools import daily_audit

    cases = [
        ("regular", 10_000, 9_900, False, False),
        ("regular", 10_000, 9_899, True, True),
        ("regular", 1_000, 5_000, False, False),
        ("krx_aftermarket", 1_000_000, 999_999, True, True),
        ("krx_aftermarket", 1_191_030, 1_191_032, False, False),
        ("krx_aftermarket", 1_000, 1_011, True, False),
        ("nxt_aftermarket", 1_000, 1_011, True, False),
        ("krx_aftermarket", 100, 0, True, True),
    ]
    tape_specs = {s.session: s for s in TAPE_SESSIONS}
    for session, bar, tick, expect_audit, expect_sweep in cases:
        relation = classify_tick_bar_volume(session, float(bar), float(tick))
        assert (relation is TickBarRelation.TICK_SHORT) is expect_sweep
        assert session in SESSION_POLICIES
        assert session in tape_specs
        if session == "regular":
            bars = pd.DataFrame({"symbol": ["S"], "volume": [bar], "ts_hms": [90100]})
            ticks = pd.DataFrame({"symbol": ["S"], "volume": [tick]})
            audit_res = daily_audit.audit_regular_ticks(
                date(2026, 9, 30),
                read_ticks=lambda ticks=ticks: ticks,
                read_bars=lambda bars=bars: bars,
            )
            audit_flags = audit_res == ("intraday:regular_ticks:1:volume_gap",)
        elif session == "krx_aftermarket":
            bars = pd.DataFrame({"symbol": ["S"], "volume": [bar], "ts_hms": [160100]})
            ticks = pd.DataFrame({"symbol": ["S"], "ts_hms": [160105], "volume": [tick]})
            read_bars, read_ticks = _tick_audit_frames(bars, ticks)
            audit_flags = daily_audit.audit_aftermarket_ticks(
                date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars
            ) == ("intraday:krx_aftermarket_ticks:1:volume_mismatch",)
        else:
            bars = pd.DataFrame({"symbol": ["S"], "volume": [bar], "ts_hms": [160100]})
            ticks = pd.DataFrame({"symbol": ["S"], "ts_hms": [160105], "volume": [tick]})
            read_bars, read_ticks = _nxt_tick_audit_frames(bars, ticks)
            audit_flags = daily_audit.audit_aftermarket_ticks(
                date(2026, 9, 30), read_ticks=read_ticks, read_bars=read_bars
            ) == ("intraday:nxt_aftermarket_ticks:1:volume_mismatch",)
        assert audit_flags is expect_audit, (session, bar, tick)


def test_digest_clean_trading_day_is_ok() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [])

    assert digest.severity is daily_audit.DigestSeverity.OK
    assert digest.subject == "[kca] 🟢 2026-09-14 일일점검 완료 (정상)"
    assert "intraday_issues=none" in digest.body


def test_digest_clean_holiday_is_holiday_skip() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest("2026-09-24", daily_audit.DAY_HOLIDAY, None, [], [])

    assert digest.severity is daily_audit.DigestSeverity.HOLIDAY_SKIP
    assert digest.subject == "[kca] ⏸️ 2026-09-24 휴장일 SKIP"
    assert "intraday_issues=" not in digest.body


def test_digest_holiday_with_failed_unit_is_warning() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest("2026-09-24", daily_audit.DAY_HOLIDAY, None, ["kca-backup.service"], [])

    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "🚨" in digest.subject


def test_digest_severity_matches_legacy_subject_predicate() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    missing_step = dict(all_ok, paper_entry=False)
    rows = [
        (daily_audit.DAY_TRADING, missing_step, {}, True),
        (daily_audit.DAY_TRADING, all_ok, {"failed_units": ["kca-backup.service"]}, True),
        (daily_audit.DAY_TRADING, all_ok, {"stale": ["DATA_3"]}, True),
        (
            daily_audit.DAY_TRADING,
            all_ok,
            {"collection_issues": ("collection:charts:2:missing_entries",)},
            True,
        ),
        (
            daily_audit.DAY_TRADING,
            all_ok,
            {"collection_issues": ("collection:charts:2:incomplete_entries",)},
            False,
        ),
        (
            daily_audit.DAY_TRADING,
            all_ok,
            {"backup_issues": ["offsite_backup:stale"]},
            True,
        ),
        (daily_audit.DAY_TRADING, all_ok, {"undelivered_alerts": 2}, True),
        (
            daily_audit.DAY_TRADING,
            all_ok,
            {"expiry_warnings": ("KIS_DATA_1:d3:2026-10-02",)},
            True,
        ),
        (
            daily_audit.DAY_TRADING,
            all_ok,
            {"expiry_notices": ("KIS_DATA_1:d20:2026-10-19",)},
            False,
        ),
        (daily_audit.DAY_HOLIDAY, None, {"session_kind": "STANDARD"}, True),
        (daily_audit.DAY_HOLIDAY, None, {}, False),
        (daily_audit.DAY_TRADING, all_ok, {}, False),
    ]
    for day_kind, result, kwargs, _ in rows:
        failed = kwargs.get("failed_units", [])
        stale = kwargs.get("stale", [])
        digest = daily_audit.build_digest(
            "2026-09-14" if day_kind != daily_audit.DAY_HOLIDAY else "2026-09-24",
            day_kind,
            result,
            failed,
            stale,
            collection_issues=kwargs.get("collection_issues", ()),
            backup_issues=kwargs.get("backup_issues", []),
            session_kind=kwargs.get("session_kind", "CLOSED"),
            undelivered_alerts=kwargs.get("undelivered_alerts", 0),
            expiry_notices=kwargs.get("expiry_notices", ()),
            expiry_warnings=kwargs.get("expiry_warnings", ()),
        )
        legacy_warning = "경고:" in digest.subject or "🚨" in digest.subject
        assert (digest.severity is daily_audit.DigestSeverity.WARNING) == legacy_warning, kwargs


def test_digest_lists_intraday_issues_in_detail_and_summary() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    result["intraday_complete"] = False
    issues = ("intraday:regular:3:missing_bars", "intraday:krx_aftermarket_ticks:2:volume_mismatch")
    digest = daily_audit.build_digest("2026-09-23", daily_audit.DAY_TRADING, result, [], [], intraday_issues=issues)
    plain = daily_audit.build_digest("2026-09-23", daily_audit.DAY_TRADING, result, [], [])

    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert digest.subject == plain.subject
    detail = "intraday_issues=intraday:regular:3:missing_bars,intraday:krx_aftermarket_ticks:2:volume_mismatch"
    assert detail in digest.body
    assert digest.body.index("collection_issues=") < digest.body.index(detail) < digest.body.index("backup_issues=")
    assert (
        "• 장중 이상: intraday:regular:3:missing_bars, intraday:krx_aftermarket_ticks:2:volume_mismatch" in digest.body
    )
    assert "• 백업 이상:" not in digest.body or digest.body.index("• 장중 이상:") < digest.body.index("• 백업 이상:")
    ordered = daily_audit.build_digest(
        "2026-09-23",
        daily_audit.DAY_TRADING,
        result,
        [],
        [],
        collection_issues=("collection:charts:2:missing_entries",),
        intraday_issues=issues,
        backup_issues=["offsite_backup:stale"],
    )
    assert ordered.body.index("• 수집 이상:") < ordered.body.index("• 장중 이상:") < ordered.body.index("• 백업 이상:")


def test_digest_summary_bullet_is_bounded() -> None:
    from src.tools import daily_audit

    result = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    issues = tuple(f"intraday:regular:{i}:missing_bars" for i in range(13))
    digest = daily_audit.build_digest("2026-09-23", daily_audit.DAY_TRADING, result, [], [], intraday_issues=issues)

    expected_bullet = "• 장중 이상: " + ", ".join(issues[:10]) + " 외 3건"
    assert expected_bullet in digest.body
    assert f"intraday_issues={','.join(issues)}" in digest.body


def test_digest_intraday_issues_alone_warn() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-09-23",
        daily_audit.DAY_TRADING,
        all_ok,
        [],
        [],
        intraday_issues=("intraday:regular:1:missing_bars",),
    )

    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "경고" in digest.subject


def test_digest_holiday_rejects_intraday_issues() -> None:
    import pytest

    from src.tools import daily_audit

    with pytest.raises(ValueError, match="intraday_issues must be empty"):
        daily_audit.build_digest(
            "2026-09-24",
            daily_audit.DAY_HOLIDAY,
            None,
            [],
            [],
            intraday_issues=("intraday:regular:1:missing_bars",),
        )


def test_digest_preserves_existing_body_lines() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest("2026-09-14", daily_audit.DAY_TRADING, all_ok, [], [])

    stripped = "\n".join(line for line in digest.body.splitlines() if not line.startswith("intraday_issues="))
    assert stripped.splitlines() == [
        "==================================================",
        "📊 K-Closing Alpha 일일 운영 요약 (2026-09-14)",
        "==================================================",
        "• 상태: 🟢 전 단계 정상 완료 (누락 0 / 실패 0)",
        f"• 자산: 💼 NAV {digest.body.splitlines()[4].split('NAV ', 1)[1]}",
        f"• 진입: 🎯 {digest.body.splitlines()[5].split('🎯 ', 1)[1]}",
        f"• 데이터: 📦 {digest.body.splitlines()[6].split('📦 ', 1)[1]}",
        "",
        "[상세 내역]",
        "date=2026-09-14",
        "day=trading",
        "session=UNKNOWN",
        *[f"{step}=OK" for step in daily_audit.AUDIT_STEPS],
        "failed_units=none",
        "ops_issues=none",
        "stale_kis_tokens=none",
        "collection_issues=none",
        "backup_issues=none",
        "undelivered_alerts=0",
        "expiry_notices=none",
        "expiry_warnings=none",
    ]


def test_run_daily_audit_dispatches_on_severity_not_subject_text(monkeypatch, tmp_path, caplog) -> None:
    import logging

    from src.tools import daily_audit

    sent: list[tuple[str, str]] = []
    stubs = _stub_weekday_audit(monkeypatch, tmp_path, lambda s, b: sent.append((s, b)) or {"ok": True})
    monkeypatch.setattr(
        daily_audit,
        "build_digest",
        lambda *a, **k: daily_audit.AuditDigest(
            subject="[kca] 🚨 경고: text only", body="b", severity=daily_audit.DigestSeverity.OK
        ),
    )

    with caplog.at_level(logging.INFO):
        subject = daily_audit.run_daily_audit("2026-09-14", trading_day_fn=lambda _d: True, **stubs)

    assert subject == "[kca] 🚨 경고: text only"
    assert sent == [] and len(_archived()) == 1
    assert "status=OK" in caplog.text and "status=WARNING" not in caplog.text


def test_run_daily_audit_holiday_skip_never_dispatches(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    sent: list[tuple[str, str]] = []
    stubs = _stub_weekday_audit(monkeypatch, tmp_path, lambda s, b: sent.append((s, b)) or {"ok": True})
    monkeypatch.setattr(
        daily_audit,
        "build_digest",
        lambda *a, **k: daily_audit.AuditDigest(
            subject="[kca] ⏸️ 2026-09-25 휴장일 SKIP",
            body="b",
            severity=daily_audit.DigestSeverity.HOLIDAY_SKIP,
        ),
    )

    subject = daily_audit.run_daily_audit("2026-09-25", trading_day_fn=lambda _d: False, **stubs)

    assert subject is not None
    assert sent == []


def test_run_daily_audit_surfaces_intraday_details(monkeypatch, tmp_path, caplog) -> None:
    import logging

    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_regular_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    with caplog.at_level(logging.INFO):
        subject = daily_audit.run_daily_audit(
            "2026-09-23",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )

    assert subject is not None and "경고" in subject
    assert len(sent) == 1
    assert "intraday:regular:0:missing_cohort" in sent[0][1]
    fail_records = [r for r in caplog.records if "step=intraday_complete status=FAIL" in r.getMessage()]
    assert len(fail_records) == 1
    assert "issues=1" in fail_records[0].getMessage() and "date=2026-09-23" in fail_records[0].getMessage()


def test_run_daily_audit_emits_no_intraday_log_when_clean(monkeypatch, tmp_path, caplog) -> None:
    import logging

    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(
        daily_audit,
        "audit_daily_completeness",
        lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True),
    )
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_regular_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    from src.data.capture_store import CaptureStore, resolve_capture_root

    _publish_cohort_decision(CaptureStore(resolve_capture_root(profile)), "2026-09-14", ["005930"])
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    with caplog.at_level(logging.INFO):
        daily_audit.run_daily_audit(
            "2026-09-14",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )

    assert not [r for r in caplog.records if "step=intraday_complete status=FAIL" in r.getMessage()]


def test_digest_treats_running_backup_as_provisional() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-10-02", daily_audit.DAY_TRADING, all_ok, [], [], backup_issues=["offsite_backup:running"]
    )
    assert digest.severity is daily_audit.DigestSeverity.OK
    assert "경고" not in digest.subject
    assert digest.subject == "[kca] 🟢 2026-10-02 일일점검 완료 (정상)"
    assert digest.provisional_reasons == ("offsite_backup:running",)
    assert "백업 진행 중: 완료 후 자동 재확인됩니다" in digest.body
    assert "backup_issues=offsite_backup:running" in digest.body


def test_digest_interrupted_backup_still_warns() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-10-02", daily_audit.DAY_TRADING, all_ok, [], [], backup_issues=["offsite_backup:interrupted"]
    )
    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "경고" in digest.subject and "offsite_backup:interrupted" in digest.subject
    assert digest.provisional_reasons == ()


def test_digest_warning_with_running_keeps_provisional_line() -> None:
    from src.tools import daily_audit

    all_ok = dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    digest = daily_audit.build_digest(
        "2026-10-02",
        daily_audit.DAY_TRADING,
        all_ok,
        ["kca-backup.service"],
        [],
        backup_issues=["offsite_backup:running"],
    )
    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "kca-backup.service" in digest.subject
    assert "offsite_backup:running" not in digest.subject
    assert digest.provisional_reasons == ("offsite_backup:running",)
    assert "백업 진행 중: 완료 후 자동 재확인됩니다" in digest.body
    assert "backup_issues=offsite_backup:running" in digest.body


def test_digest_holiday_warning_with_running_keeps_provisional_line() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-10-03",
        daily_audit.DAY_HOLIDAY,
        None,
        ["kca-backup.service"],
        [],
        backup_issues=["offsite_backup:running"],
    )
    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "offsite_backup:running" not in digest.subject
    assert digest.provisional_reasons == ("offsite_backup:running",)
    assert "백업 진행 중: 완료 후 자동 재확인됩니다" in digest.body


def test_digest_clean_holiday_with_running_stays_skip() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-10-03", daily_audit.DAY_HOLIDAY, None, [], [], backup_issues=["offsite_backup:running"]
    )
    assert digest.severity is daily_audit.DigestSeverity.HOLIDAY_SKIP
    assert digest.subject == "[kca] ⏸️ 2026-10-03 휴장일 SKIP"
    assert digest.provisional_reasons == ("offsite_backup:running",)
    summary, detail = digest.body.split("[상세 내역]")
    assert summary.count("• 백업 진행 중: 완료 후 자동 재확인됩니다") == 1
    assert "backup_issues=offsite_backup:running" in detail


def test_certified_tick_symbols_accepts_only_vendor_total_proof(tmp_path) -> None:
    from datetime import date

    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-30"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["A", "B", "C"])
    from src.data.capture_contracts import CaptureDataset

    _publish_chart_manifest(
        store,
        day,
        "run-tape",
        CaptureDataset.TRADE_TICKS,
        ["A"],
        reason="tape_complete:regular=1879:vendor_total=1982",
    )
    _publish_chart_manifest(
        store, day, "run-bracket", CaptureDataset.TRADE_TICKS, ["B"], reason="tape_bracketed:regular=10"
    )
    _publish_chart_manifest(
        store, day, "run-empty", CaptureDataset.TRADE_TICKS, ["C"], reason="tape_empty:regular=0"
    )

    assert daily_audit.certified_tick_symbols(store, date.fromisoformat(day)) == frozenset({"A"})


def test_certified_tick_symbols_later_live_entry_uncertifies(tmp_path) -> None:
    from datetime import date

    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-30"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    from src.data.capture_contracts import CaptureDataset

    _publish_chart_manifest(
        store,
        day,
        "run-zzz-tape",
        CaptureDataset.TRADE_TICKS,
        ["005930"],
        reason="tape_complete:regular=1879:vendor_total=1982",
        completed_time="18:00:00",
    )
    _publish_chart_manifest(
        store, day, "run-aaa-live", CaptureDataset.TRADE_TICKS, ["005930"], reason="exhausted:regular=10"
    )

    assert daily_audit.certified_tick_symbols(store, date.fromisoformat(day)) == frozenset()


def test_certified_tick_symbols_store_failure_fails_toward_warning(tmp_path) -> None:
    from datetime import date

    from src.tools import daily_audit

    class _Boom:
        def read_manifests(self, _day):
            raise OSError("locked")

    assert daily_audit.certified_tick_symbols(_Boom(), date(2026, 9, 30)) == frozenset()
    from src.data.capture_store import CaptureStore

    assert daily_audit.certified_tick_symbols(CaptureStore(tmp_path / "absent"), date(2026, 9, 30)) == frozenset()


def test_certified_tick_symbols_skips_pending_and_incomplete(tmp_path) -> None:
    from datetime import date

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus
    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-30"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930", "000660"])
    _publish_chart_manifest(
        store,
        day,
        "run-tape",
        CaptureDataset.TRADE_TICKS,
        ["005930"],
        reason="tape_complete:regular=1879:vendor_total=1982",
    )
    # Given: a PENDING manifest carrying a conflicting non-certified entry
    pending = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-zzz-pending", CaptureDataset.TRADE_TICKS, "intraday-trade_ticks"),
        cohort=None,
        completed_at=_audit_moment(day, "19:00:00"),
        entries=(),
        artifacts=(),
        status=CaptureStatus.PENDING,
    )
    store.publish_manifest(pending)
    # And: a PARTIAL manifest whose tape proof must not certify
    _publish_chart_manifest(
        store,
        day,
        "run-partial",
        CaptureDataset.TRADE_TICKS,
        ["000660"],
        status=CaptureStatus.PARTIAL,
        reason="tape_complete:regular=5:vendor_total=6",
    )

    # Then: pending is skipped, the partial proof does not certify
    assert daily_audit.certified_tick_symbols(store, date.fromisoformat(day)) == frozenset({"005930"})


def test_classify_regular_ticks_certified_within_tolerance_is_info_only() -> None:
    import pytest
    from datetime import date

    from src.tools import daily_audit

    steady = [(f"C{i:04d}", 10_000, 90100) for i in range(30)]
    steady_ticks = [(f"C{i:04d}", 10_000) for i in range(30)]
    bars, ticks = _regular_tick_frames(
        [("005930", 163185, 90100), *steady],
        [("005930", 159553), *steady_ticks],
    )
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30),
        certified=frozenset({"005930"}),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert result.issues == ()
    assert result.compared == 31
    assert len(result.source_diffs) == 1
    assert result.source_diffs[0].symbol == "005930"
    assert result.source_diffs[0].relative_shortfall == pytest.approx((163185 - 159553) / 163185)
    # And: uncertified stays a warning
    lost = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), certified=frozenset(), read_ticks=lambda: ticks, read_bars=lambda: bars
    )
    assert lost.issues == ("intraday:regular_ticks:1:volume_gap",)
    assert lost.source_diffs == ()


def test_classify_regular_ticks_certified_excess_warns() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames([("005930", 10_000, 90100)], [("005930", 9_300)])
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30),
        certified=frozenset({"005930"}),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert result.issues == ("intraday:regular_ticks:1:certified_gap",)


def test_classify_regular_ticks_systemic_guard() -> None:
    from datetime import date

    from src.tools import daily_audit

    symbols = [f"S{i:04d}" for i in range(100)]
    bars, ticks = _regular_tick_frames(
        [(s, 10_000, 90100) for s in symbols],
        [(s, 9_800) for s in symbols],
    )
    certified = frozenset(symbols)
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), certified=certified, read_ticks=lambda: ticks, read_bars=lambda: bars
    )
    assert len(result.source_diffs) == 100
    assert result.issues == ("intraday:regular_ticks:100:source_diff_systemic",)
    shorts = [d.relative_shortfall for d in result.source_diffs]
    assert shorts == sorted(shorts, reverse=True)


def test_audit_regular_ticks_backward_compatible_without_certified() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames([("A", 100, 90100), ("B", 200, 90100)], [("A", 10), ("B", 20)])
    assert daily_audit.audit_regular_ticks(
        date(2026, 9, 30), read_ticks=lambda: ticks, read_bars=lambda: bars
    ) == ("intraday:regular_ticks:2:volume_gap",)
    result = daily_audit.classify_regular_ticks(date(2026, 9, 30), read_ticks=lambda: ticks, read_bars=lambda: bars)
    assert daily_audit.audit_regular_ticks(
        date(2026, 9, 30), read_ticks=lambda: ticks, read_bars=lambda: bars
    ) == result.issues


@pytest.mark.parametrize("short_count", [5, 6])
def test_source_diff_systemic_share_boundary(short_count) -> None:
    from datetime import date

    from src.tools import daily_audit

    symbols = [f"S{i:04d}" for i in range(100)]
    bars, ticks = _regular_tick_frames(
        [(s, 10_000, 90100) for s in symbols] + [("ZERO", 0, 90100), ("AUCTION", 500, 153000)],
        [(s, 9_800 if i < short_count else 10_000) for i, s in enumerate(symbols)] + [("TICK_ONLY", 500)],
    )
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), certified=frozenset(symbols), read_ticks=lambda: ticks, read_bars=lambda: bars
    )
    assert result.compared == 100
    assert len(result.source_diffs) == short_count
    assert result.issues == (() if short_count == 5 else ("intraday:regular_ticks:6:source_diff_systemic",))


def test_source_diffs_are_deterministic_with_unequal_shortfalls_and_ties() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames(
        [("B", 10_000, 90100), ("C", 10_000, 90100), ("A", 10_000, 90100)],
        [("B", 9_800), ("C", 9_600), ("A", 9_800)],
    )
    first = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), certified=frozenset({"A", "B", "C"}), read_ticks=lambda: ticks, read_bars=lambda: bars
    )
    second = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), certified=frozenset({"A", "B", "C"}),
        read_ticks=lambda: ticks.iloc[::-1], read_bars=lambda: bars.iloc[::-1],
    )
    assert first == second
    assert [d.symbol for d in first.source_diffs] == ["C", "A", "B"]
    assert [d.relative_shortfall for d in first.source_diffs] == pytest.approx([0.04, 0.02, 0.02])


def test_run_daily_audit_source_diff_is_info_only(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    from src.data.capture_store import CaptureStore, resolve_capture_root

    from src.data.capture_contracts import CaptureDataset

    store = CaptureStore(resolve_capture_root(profile))
    _publish_cohort_decision(store, "2026-09-30", ["005930"])
    _publish_chart_manifest(
        store, "2026-09-30", "run-tape", CaptureDataset.TRADE_TICKS, ["005930"],
        reason="tape_complete:regular=1879:vendor_total=1982",
    )
    bars, ticks = _regular_tick_frames(
        [("005930", 163185, 90100), *[(f"C{i:04d}", 10000, 90100) for i in range(19)]],
        [("005930", 159553), *[(f"C{i:04d}", 10000) for i in range(19)]],
    )
    bars_path, ticks_path = tmp_path / "bars.parquet", tmp_path / "ticks.parquet"
    bars.to_parquet(bars_path)
    ticks.to_parquet(ticks_path)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *a: bars_path)
    monkeypatch.setattr(daily_audit, "tick_partition_path", lambda *a: ticks_path)
    recorded: list = []
    monkeypatch.setattr(
        daily_audit, "record_run_outcome", lambda job, outcome, **k: recorded.append((job, outcome, k)) or {}
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-30",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert subject is not None and "🟢" in subject
    assert "regular_ticks_source_diff=1 max=2.2% symbols=005930" in _archived()[0][1]
    assert recorded and recorded[0][0] == "tick_source_diff" and recorded[0][1] == "OK"
    assert recorded[0][2]["metrics"]["n"] == 1
    assert len(recorded) == 1
    assert recorded[0][2]["run_date"] == "2026-09-30"
    assert recorded[0][2]["metrics"]["max_relative_shortfall"] == pytest.approx((163185 - 159553) / 163185)
    assert recorded[0][2]["metrics"]["symbols"] == ["005930"]
    assert "intraday_complete=OK" in _archived()[0][1]
    assert "intraday_issues=none" in _archived()[0][1]


def test_run_daily_audit_survives_source_diff_record_failure(monkeypatch, tmp_path, caplog) -> None:
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    from src.data.capture_store import CaptureStore, resolve_capture_root

    _publish_cohort_decision(CaptureStore(resolve_capture_root(profile)), "2026-09-30", ["005930"])
    diff = daily_audit.TickSourceDiff(
        symbol="005930", bar_volume=163185.0, tick_volume=159553.0, relative_shortfall=0.022
    )
    monkeypatch.setattr(daily_audit, "certified_tick_symbols", lambda *a, **k: frozenset({"005930"}))
    monkeypatch.setattr(
        daily_audit,
        "classify_regular_ticks",
        lambda *a, **k: daily_audit.TickAuditResult(issues=(), source_diffs=(diff,), compared=31),
    )

    def _boom(*args, **kwargs):
        raise OSError("event log locked")

    monkeypatch.setattr(daily_audit, "record_run_outcome", _boom)
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-30",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert subject is not None and "🟢" in subject
    assert sent == [] and "regular_ticks_source_diff=1" in _archived()[0][1]
    assert "tick_source_diff_record=FAILED reason=OSError" in caplog.text


@pytest.mark.parametrize(
    ("heartbeat_day", "issues", "corrupt", "expected"),
    [
        ("2026-09-30", [], False, "PASS"),
        ("2026-09-30", ["intraday:regular_ticks:6:source_diff_systemic"], False, "WARN"),
        ("2026-09-30", ["intraday:regular_ticks:1:certified_gap"], False, "WARN"),
        ("2026-10-01", ["intraday:regular_ticks:1:certified_gap"], False, "WARN"),
        ("2026-10-01", [], False, "WARN"),
        ("2026-09-30", [], True, "WARN"),
        (None, [], False, "WARN"),
    ],
)
def test_source_diff_checklist_probe_uses_date_scoped_evidence(tmp_path, heartbeat_day, issues, corrupt, expected) -> None:
    import json
    from datetime import date
    from pathlib import Path

    day = "2026-09-30"
    event_path = tmp_path / "logs" / "events" / day[:7] / f"{day}.jsonl"
    event_path.parent.mkdir(parents=True)
    event_path.write_text(json.dumps({
        "job": "tick_source_diff", "run_date": day,
        "metrics": {"n": 2, "max_relative_shortfall": 0.025, "symbols": ["A", "B"]},
    }) + "\n" + json.dumps({
        "job": "tick_source_diff", "run_date": "2026-10-01",
        "metrics": {"n": 99, "max_relative_shortfall": 0.04, "symbols": ["OTHER"]},
    }))
    if heartbeat_day is not None:
        heartbeat_path = tmp_path / "logs" / "heartbeat" / "daily_audit.json"
        heartbeat_path.parent.mkdir(parents=True)
        heartbeat_path.write_text("invalid JSON" if corrupt else json.dumps({
            "snapshot_date": heartbeat_day, "open_issues": [{"key": issue} for issue in issues],
        }))
    text = Path("ops/probes/kca_probe.py").read_text()
    probe = '@check("Q10")\n' + textwrap.dedent(text.split('\n    @check("Q10")\n', 1)[1].split("\n    b_prune()", 1)[0])

    def _heartbeat():
        path = tmp_path / "logs" / "heartbeat" / "daily_audit.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    emitted = []
    namespace = {
        "ROOT": tmp_path, "D": date.fromisoformat(day), "json": json, "heartbeat": _heartbeat,
        "check": lambda cid: lambda fn: fn(),
        "out": lambda cid, status, **detail: emitted.append((cid, status, detail)),
        "lv": lambda fail, warn=False: "FAIL" if fail else "WARN" if warn else "PASS",
    }
    exec(compile(probe, "Q10", "exec"), namespace)  # noqa: S102 - execute the trusted repository probe
    assert len(emitted) == 1
    cid, status, detail = emitted[0]
    assert cid == "Q10"
    assert status == expected
    assert (detail["n"], detail["max_shortfall"], detail["symbols"]) == (2, 0.025, ["A", "B"])
    if heartbeat_day != day or corrupt:
        assert detail["heartbeat_for_D"] is False
        assert detail["gap_warning"] is False


def _all_ok_result():
    from src.tools import daily_audit

    return dict.fromkeys(daily_audit.AUDIT_STEPS, True)


def test_digest_treats_draining_as_info() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        backup_issues=["offsite_backup:draining"],
    )
    assert digest.severity is daily_audit.DigestSeverity.OK
    assert "경고" not in digest.subject
    assert "backup backlog draining" in digest.body
    assert digest.provisional_reasons == ()


def test_digest_draining_with_warning_keeps_warning_but_no_provisional() -> None:
    from src.tools import daily_audit

    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(),
        ["kca-backup.service"], [],
        backup_issues=["offsite_backup:draining"],
    )
    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "kca-backup.service" in digest.subject
    assert "offsite_backup:draining" not in digest.subject
    assert digest.provisional_reasons == ()
    assert "backup backlog draining" in digest.body


def test_tape_residual_line_is_informational() -> None:
    from datetime import date

    from src.tools import daily_audit

    report = {
        "run_date": "2026-10-06",
        "unresolved": [f"SYM{i}/2026-09-20/regular" for i in range(30)],
        "expiring_needs": 0,
        "disk_guard": False,
    }
    line = daily_audit.tape_sweep_residual_line(date(2026, 10, 6), report=report)
    assert line is not None and "tape_sweep_residual=30" in line and "expiring=0" in line
    assert daily_audit.audit_tape_sweep(date(2026, 10, 6), report=report) == ()

    expiring_report = dict(report, expiring_needs=2)
    assert daily_audit.audit_tape_sweep(date(2026, 10, 6), report=expiring_report) == (
        "intraday:tape_expiring:2:expiring_need",
    )


def test_stale_sweep_report_yields_no_residual_line() -> None:
    from datetime import date

    from src.tools import daily_audit

    report = {"run_date": "2026-10-01", "unresolved": ["S/2026-09-20/regular"], "expiring_needs": 0}
    assert daily_audit.tape_sweep_residual_line(date(2026, 10, 6), report=report) is None
    assert daily_audit.audit_tape_sweep(date(2026, 10, 6), report=report) == ()


def test_heartbeat_carries_info_notes(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools.daily_audit import write_audit_heartbeat

    target = tmp_path / "hb.json"
    write_audit_heartbeat(
        "2026-10-06",
        day_kind="trading",
        subject="[kca] test",
        undelivered_alerts=0,
        finished_at=datetime(2026, 10, 6, 21, 20, tzinfo=ZoneInfo("Asia/Seoul")),
        path=target,
        info_notes=["tape_sweep_residual=30 expiring=0 oldest=2026-09-20"],
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["info_notes"] == ["tape_sweep_residual=30 expiring=0 oldest=2026-09-20"]


def test_tape_residual_line_edge_branches() -> None:
    from datetime import date

    from src.tools import daily_audit

    day = date(2026, 10, 6)
    int_report = {"run_date": "2026-10-06", "unresolved": 30, "expiring_needs": 0}
    line = daily_audit.tape_sweep_residual_line(day, report=int_report)
    assert line is not None and "tape_sweep_residual=30" in line and "oldest=2026-10-06" in line

    garbage_report = {"run_date": "2026-10-06", "unresolved": {"bad": "type"}, "expiring_needs": "many"}
    line = daily_audit.tape_sweep_residual_line(day, report=garbage_report)
    assert line is not None and "tape_sweep_residual=0" in line

    bad_key_report = {"run_date": "2026-10-06", "unresolved": ["SYM/2026-13-99/regular"], "expiring_needs": 0}
    line = daily_audit.tape_sweep_residual_line(day, report=bad_key_report)
    assert line is not None and "oldest=2026-10-06" in line

    nodate_report = {"unresolved": []}
    line = daily_audit.tape_sweep_residual_line(day, report=nodate_report)
    assert line is None


def test_digest_holiday_with_draining_lines() -> None:
    from src.tools import daily_audit

    warned = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_HOLIDAY, None, ["kca-backup.service"], [],
        backup_issues=["offsite_backup:draining"],
    )
    assert warned.severity is daily_audit.DigestSeverity.WARNING
    assert warned.provisional_reasons == ()
    assert "backup backlog draining" in warned.body

    skipped = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_HOLIDAY, None, [], [],
        backup_issues=["offsite_backup:draining"],
    )
    assert skipped.severity is daily_audit.DigestSeverity.HOLIDAY_SKIP
    assert skipped.provisional_reasons == ()
    assert "backup backlog draining" in skipped.body


def test_tape_oldest_key_date_falls_back_to_empty() -> None:
    from src.tools import daily_audit

    assert daily_audit._tape_oldest_key_date({"unresolved": []}) == ""
    assert daily_audit._tape_oldest_key_date({"unresolved": ["S/2026-09-20/regular"]}) == "2026-09-20"


def test_run_daily_audit_persists_info_lines(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind
    from src.tools import daily_audit
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())

    def _standard(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    monkeypatch.setattr(daily_audit, "resolve_session_day", _standard)
    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    )
    monkeypatch.setattr(
        daily_audit, "tape_sweep_residual_line", lambda *args, **kwargs: "tape_sweep_residual=30 expiring=0 oldest=2026-09-20"
    )
    monkeypatch.setattr(
        daily_audit, "_backup_backlog_info", lambda *args, **kwargs: "backup backlog draining: 653 -> 400 dates"
    )
    sent: list[tuple[str, str]] = []
    subject = daily_audit.run_daily_audit(
        "2026-10-06",
        trading_day_fn=lambda _d: True,
        failed_units_fn=lambda: [],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=lambda s, b: sent.append((s, b)) or {"email": True},
        backup_issues_fn=lambda _at: ["offsite_backup:draining"],
    )
    assert subject is not None and "경고" not in subject
    assert any("tape_sweep_residual=30" in body for _, body in _archived())
    assert any("backup backlog draining: 653 -> 400 dates" in body for _, body in _archived())
    import json as _json

    heartbeat = _json.loads((tmp_path / "logs" / "heartbeat" / "daily_audit.json").read_text(encoding="utf-8"))
    assert "tape_sweep_residual=30 expiring=0 oldest=2026-09-20" in heartbeat["info_notes"]
    assert "backup backlog draining: 653 -> 400 dates" in heartbeat["info_notes"]


def test_run_daily_audit_survives_info_line_failures(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionDay, SessionKind
    from src.tools import daily_audit

    def _standard(trading_day, **_kwargs):
        return SessionDay(
            trading_date=trading_day,
            kind=SessionKind.STANDARD,
            clock=SessionClock.standard(trading_day),
            provenance="standard",
        )

    def _boom(*args, **kwargs):
        raise OSError("store down")

    monkeypatch.setattr(daily_audit, "resolve_session_day", _standard)
    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(
        daily_audit.CaptureStore,
        "read_cohort",
        lambda self, *args, **kwargs: SimpleNamespace(eligible_symbols=()),
    )
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True)
    )
    monkeypatch.setattr(daily_audit, "tape_sweep_residual_line", _boom)
    monkeypatch.setattr(daily_audit, "_backup_backlog_info", _boom)
    subject = daily_audit.run_daily_audit(
        "2026-10-06",
        trading_day_fn=lambda _d: True,
        failed_units_fn=lambda: [],
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=lambda s, b: {"email": True},
        backup_issues_fn=lambda _at: [],
    )
    assert subject is not None


def test_unverifiable_shortfall_is_informational() -> None:
    from datetime import date

    from src.tools import daily_audit

    steady_bars = [(f"C{i:04d}", 10_000, 90100) for i in range(30)]
    steady_ticks = [(f"C{i:04d}", 10_000) for i in range(30)]
    bars, ticks = _regular_tick_frames(
        [("005930", 10_000, 90100), *steady_bars],
        [("005930", 5_000), *steady_ticks],
    )
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30),
        certified=frozenset(),
        uncertifiable=frozenset({"005930"}),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert result.issues == ()
    assert [d.symbol for d in result.unverifiable] == ["005930"]


def test_not_attempted_stays_lost() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames([("005930", 10_000, 90100)], [("005930", 5_000)])
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30), read_ticks=lambda: ticks, read_bars=lambda: bars
    )
    assert result.issues == ("intraday:regular_ticks:1:volume_gap",)
    assert result.unverifiable == ()


def test_certified_wins_over_uncertifiable() -> None:
    from datetime import date

    from src.tools import daily_audit

    bars, ticks = _regular_tick_frames([("005930", 10_000, 90100)], [("005930", 9_800)])
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30),
        certified=frozenset({"005930"}),
        uncertifiable=frozenset({"005930"}),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert len(result.source_diffs) == 1
    assert result.unverifiable == ()


def test_systemic_unverifiable_escalates() -> None:
    from datetime import date

    from src.tools import daily_audit

    symbols = [f"U{i:04d}" for i in range(100)]
    bars, ticks = _regular_tick_frames(
        [(s, 10_000, 90100) for s in symbols],
        [(s, 5_000) for s in symbols],
    )
    result = daily_audit.classify_regular_ticks(
        date(2026, 9, 30),
        uncertifiable=frozenset(symbols),
        read_ticks=lambda: ticks,
        read_bars=lambda: bars,
    )
    assert result.issues == ("intraday:regular_ticks:100:unverifiable_systemic",)


def test_residual_line_shows_unrecoverable() -> None:
    from datetime import date

    from src.tools import daily_audit

    report = {
        "run_date": "2026-10-06",
        "unresolved": ["S/2026-09-20/regular"],
        "unrecoverable": [f"SYM{i}/2026-09-20/regular" for i in range(4)],
        "expiring_needs": 0,
    }
    line = daily_audit.tape_sweep_residual_line(date(2026, 10, 6), report=report)
    assert line is not None and "unrecoverable=4" in line
    absent = {"run_date": "2026-10-06", "unresolved": [], "expiring_needs": 0}
    line = daily_audit.tape_sweep_residual_line(date(2026, 10, 6), report=absent)
    assert line is not None and "unrecoverable=0" in line


def test_manifest_latest_wins_for_uncertifiable(tmp_path) -> None:
    from datetime import date

    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-30"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    _publish_chart_manifest(
        store, day, "run-tape", CaptureDataset.TRADE_TICKS, ["005930"], reason="day_not_on_tape"
    )
    assert daily_audit.uncertifiable_tick_symbols(store, date.fromisoformat(day)) == frozenset({"005930"})
    _publish_chart_manifest(
        store,
        day,
        "run-zzz-live",
        CaptureDataset.TRADE_TICKS,
        ["005930"],
        reason="tape_complete:regular=100:vendor_total=100",
        completed_time="20:00:00",
    )
    assert daily_audit.uncertifiable_tick_symbols(store, date.fromisoformat(day)) == frozenset()


def test_uncertifiable_tick_symbols_store_failure_fails_closed(tmp_path) -> None:
    from datetime import date

    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    class _Boom:
        def read_manifests(self, _day):
            raise OSError("locked")

    assert daily_audit.uncertifiable_tick_symbols(_Boom(), date(2026, 9, 30)) == frozenset()
    assert (
        daily_audit.uncertifiable_tick_symbols(CaptureStore(tmp_path / "absent"), date(2026, 9, 30))
        == frozenset()
    )


def test_uncertifiable_tick_symbols_skips_pending_and_symbol_none(tmp_path) -> None:
    from datetime import date

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry
    from src.data.capture_store import CaptureStore
    from src.tools import daily_audit

    day = "2026-09-30"
    store = CaptureStore(tmp_path / "capture")
    _publish_cohort_decision(store, day, ["005930"])
    pending = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-zzz-pending", CaptureDataset.TRADE_TICKS, "intraday-trade_ticks"),
        cohort=None,
        completed_at=_audit_moment(day, "19:00:00"),
        entries=(
            CoverageEntry(
                symbol="005930",
                dataset=CaptureDataset.TRADE_TICKS,
                venue="KRX",
                session="regular",
                scheduled_at=None,
                status=CaptureStatus.UNKNOWN,
                rows=0,
                first_event_time=None,
                last_event_time=None,
                reason="day_not_on_tape",
                raw_refs=(),
            ),
        ),
        artifacts=(),
        status=CaptureStatus.PENDING,
    )
    store.publish_manifest(pending)
    nameless = CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-zzz-nameless", CaptureDataset.TRADE_TICKS, "intraday-trade_ticks"),
        cohort=None,
        completed_at=_audit_moment(day, "20:00:00"),
        entries=(
            CoverageEntry(
                symbol=None,
                dataset=CaptureDataset.TRADE_TICKS,
                venue="KRX",
                session="regular",
                scheduled_at=None,
                status=CaptureStatus.UNKNOWN,
                rows=0,
                first_event_time=None,
                last_event_time=None,
                reason="day_not_on_tape",
                raw_refs=(),
            ),
        ),
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )
    store.publish_manifest(nameless)

    assert daily_audit.uncertifiable_tick_symbols(store, date.fromisoformat(day)) == frozenset()


def test_residual_line_garbage_unrecoverable_reads_zero() -> None:
    from datetime import date

    from src.tools import daily_audit

    report = {"run_date": "2026-10-06", "unresolved": [], "expiring_needs": 0, "unrecoverable": {"bad": "type"}}
    line = daily_audit.tape_sweep_residual_line(date(2026, 10, 6), report=report)
    assert line is not None and "unrecoverable=0" in line


def test_run_daily_audit_unverifiable_is_info_only(monkeypatch, tmp_path) -> None:
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore, resolve_capture_root
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())

    store = CaptureStore(resolve_capture_root(profile))
    _publish_cohort_decision(store, "2026-09-30", ["005930"])
    _publish_chart_manifest(
        store, "2026-09-30", "run-tape", CaptureDataset.TRADE_TICKS, ["005930"],
        reason="day_not_on_tape",
    )
    bars, ticks = _regular_tick_frames(
        [("005930", 10000, 90100), *[(f"C{i:04d}", 10000, 90100) for i in range(30)]],
        [("005930", 5000), *[(f"C{i:04d}", 10000) for i in range(30)]],
    )
    bars_path, ticks_path = tmp_path / "bars.parquet", tmp_path / "ticks.parquet"
    bars.to_parquet(bars_path)
    ticks.to_parquet(ticks_path)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *a: bars_path)
    monkeypatch.setattr(daily_audit, "tick_partition_path", lambda *a: ticks_path)
    recorded: list = []
    monkeypatch.setattr(
        daily_audit, "record_run_outcome", lambda job, outcome, **k: recorded.append((job, outcome, k)) or {}
    )
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    subject = daily_audit.run_daily_audit(
        "2026-09-30",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )

    assert subject is not None and "🟢" in subject
    assert "regular_ticks_unverifiable=1 max=50.0% symbols=005930" in _archived()[0][1]
    assert recorded and recorded[0][0] == "tick_unverifiable" and recorded[0][1] == "OK"


def test_run_daily_audit_survives_unverifiable_record_failure(monkeypatch, tmp_path, caplog) -> None:
    from src.data.capture_contracts import CaptureDataset
    from src.data.capture_store import CaptureStore, resolve_capture_root
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())

    store = CaptureStore(resolve_capture_root(profile))
    _publish_cohort_decision(store, "2026-09-30", ["005930"])
    _publish_chart_manifest(
        store, "2026-09-30", "run-tape", CaptureDataset.TRADE_TICKS, ["005930"],
        reason="day_not_on_tape",
    )
    bars, ticks = _regular_tick_frames(
        [("005930", 10000, 90100), *[(f"C{i:04d}", 10000, 90100) for i in range(30)]],
        [("005930", 5000), *[(f"C{i:04d}", 10000) for i in range(30)]],
    )
    bars_path, ticks_path = tmp_path / "bars.parquet", tmp_path / "ticks.parquet"
    bars.to_parquet(bars_path)
    ticks.to_parquet(ticks_path)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *a: bars_path)
    monkeypatch.setattr(daily_audit, "tick_partition_path", lambda *a: ticks_path)

    def _boom(*args, **kwargs):
        raise OSError("event log locked")

    monkeypatch.setattr(daily_audit, "record_run_outcome", _boom)
    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    with caplog.at_level("WARNING", logger="src.tools.daily_audit"):
        subject = daily_audit.run_daily_audit(
            "2026-09-30",
            trading_day_fn=lambda _d: True,
            failed_units_fn=list,
            stale_tokens_fn=lambda _d: [],
            dispatch_fn=_dispatch,
            backup_issues_fn=lambda _at: [],
        )

    assert subject is not None and "🟢" in subject
    assert "regular_ticks_unverifiable=1" in _archived()[0][1]
    assert "tick_unverifiable_record=FAILED reason=OSError" in caplog.text


def _run_audit_isolated(
    monkeypatch,
    tmp_path,
    day,
    *,
    intraday,
    streaks=None,
    write_boom=False,
    load_override=None,
    update_override=None,
    explain_override=None,
    ops_override: object = None,
):
    from src.tools import daily_audit
    from src.tools.daily_audit import TickAuditResult

    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    from types import SimpleNamespace as _NS

    monkeypatch.setattr(
        daily_audit.CaptureStore, "read_cohort", lambda self, *a, **k: _NS(eligible_symbols=("005930",))
    )
    monkeypatch.setattr(daily_audit.CaptureStore, "read_manifests", lambda self, *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: tuple(intraday))
    monkeypatch.setattr(daily_audit, "audit_bar_value_consistency", lambda *a, **k: ())
    monkeypatch.setattr(
        daily_audit, "classify_regular_ticks", lambda *a, **k: TickAuditResult(issues=(), source_diffs=(), compared=0)
    )
    monkeypatch.setattr(daily_audit, "audit_aftermarket_ticks", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_extended_exhausted", lambda **k: ())
    monkeypatch.setattr(daily_audit, "tape_sweep_residual_line", lambda *a, **k: None)
    monkeypatch.setattr(daily_audit, "_backup_backlog_info", lambda *a, **k: None)
    monkeypatch.setattr(daily_audit, "drain_alert_outbox", lambda **k: (None, 0))
    monkeypatch.setattr(
        daily_audit,
        "explain_incomplete_entries",
        explain_override if explain_override is not None else (lambda *a, **k: ()),
    )
    from types import SimpleNamespace

    monkeypatch.setattr(daily_audit, "evaluate_expiries", lambda *a, **k: SimpleNamespace(notices=(), warnings=()))
    if streaks is not None:
        monkeypatch.setattr(
            daily_audit,
            "load_advisory_streaks",
            load_override if load_override is not None else (lambda path=None: dict(streaks)),
        )
        captured = {}

        def _write(new, path=None):
            if write_boom:
                raise OSError("locked")
            captured["streaks"] = dict(new)

        monkeypatch.setattr(daily_audit, "write_advisory_streaks", _write)
    if update_override is not None:
        monkeypatch.setattr(daily_audit, "update_advisory_streaks", update_override)
    sent = []

    def _dispatch(subject, body):
        sent.append((subject, body))
        return {"mail": True}

    subject = daily_audit.run_daily_audit(
        day,
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
        ops_issues_fn=ops_override if ops_override is not None else (lambda _at: []),  # type: ignore[arg-type]
    )
    import json

    hb_path = tmp_path / "logs" / "heartbeat" / "daily_audit.json"
    hb = json.loads(hb_path.read_text(encoding="utf-8")) if hb_path.exists() else {}
    return subject, sent, hb


def test_advisory_only_day_is_ok(monkeypatch, tmp_path) -> None:
    subject, sent, hb = _run_audit_isolated(
        monkeypatch, tmp_path, "2026-10-06", intraday=("intraday:regular_ticks:2:volume_gap",), streaks={}
    )
    assert "일일점검 완료 (정상)" in subject and "(참고 1건)" in subject
    assert "missing:intraday_complete" not in subject
    assert any(str(n).startswith("degraded:") for n in hb.get("info_notes", []))
    assert "경고" not in _archived()[0][0]


def test_blocking_intraday_issue_still_warns(monkeypatch, tmp_path) -> None:
    subject, sent, hb = _run_audit_isolated(
        monkeypatch, tmp_path, "2026-10-06", intraday=("intraday:regular:3:missing_stamps",), streaks={}
    )
    assert "경고" in subject
    assert "intraday_complete" in subject


def test_mixed_day(monkeypatch, tmp_path) -> None:
    subject, sent, hb = _run_audit_isolated(
        monkeypatch,
        tmp_path,
        "2026-10-06",
        intraday=("intraday:regular_ticks:2:volume_gap", "intraday:regular:3:missing_stamps"),
        streaks={},
    )
    assert "경고" in subject
    notes = [str(n) for n in hb.get("info_notes", [])]
    assert any("volume_gap" in n and n.startswith("degraded:") for n in notes)
    assert "missing_stamps" in sent[0][1]


def test_third_consecutive_advisory_day_escalates(monkeypatch, tmp_path) -> None:
    from src.tools.issue_registry import AdvisoryStreak, issue_class

    cls = issue_class("intraday:regular_ticks:2:volume_gap")
    streaks = {cls: AdvisoryStreak(first_date="2026-10-02", last_date="2026-10-03", consecutive_audits=2)}
    subject, sent, hb = _run_audit_isolated(
        monkeypatch, tmp_path, "2026-10-06", intraday=("intraday:regular_ticks:2:volume_gap",), streaks=streaks
    )
    assert "경고" in subject
    assert "(연속 3회)" in subject or "(연속 3회)" in sent[0][1]


def test_unwritable_streak_state_is_loud(monkeypatch, tmp_path) -> None:
    subject, sent, hb = _run_audit_isolated(
        monkeypatch,
        tmp_path,
        "2026-10-06",
        intraday=("intraday:regular_ticks:2:volume_gap",),
        streaks={},
        write_boom=True,
    )
    assert "audit:advisory_state" in subject


def test_incomplete_entries_explained(monkeypatch) -> None:
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry
    from src.tools import daily_audit

    stamp = datetime.fromisoformat("2026-10-06T09:05:00+09:00")

    def _ctx(reason):
        from datetime import date

        from src.data.capture_contracts import CaptureContext

        return CaptureContext(
            trading_date=date.fromisoformat("2026-10-06"),
            run_id="run-open",
            dataset=CaptureDataset.PRICE,
            vendor="kis",
            endpoint="e",
            symbol=None,
            venue="KRX",
            session="regular",
            capture_reason=reason,
            cohort_id=None,
            scheduled_at=None,
        )

    entries = tuple(
        CoverageEntry(
            symbol=symbol,
            dataset=CaptureDataset.PRICE,
            venue="KRX",
            session="regular",
            scheduled_at=stamp,
            status=CaptureStatus.PARTIAL,
            rows=1,
            first_event_time=stamp,
            last_event_time=stamp,
            reason="open_unresolved",
            raw_refs=(),
        )
        for symbol in ("005930", "000660")
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_ctx("auction-open"),
        cohort=None,
        completed_at=stamp,
        entries=entries,
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )
    lines = daily_audit.explain_incomplete_entries((manifest,), "auction-open")
    assert len(lines) == 1
    assert "collection_note=" in lines[0]
    assert "PRICE/PARTIAL/open_unresolved n=2 symbols=" in lines[0]
    assert "005930" in lines[0] and "000660" in lines[0]


def test_holiday_bypass(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit

    monkeypatch.setattr(daily_audit.settings, "DATA_DIR", tmp_path, raising=False)
    touched = []
    monkeypatch.setattr(daily_audit, "load_advisory_streaks", lambda path=None: touched.append("read") or {})
    monkeypatch.setattr(daily_audit, "write_advisory_streaks", lambda *a, **k: touched.append("write"))
    sent = []
    subject = daily_audit.run_daily_audit(
        "2026-10-06",
        trading_day_fn=lambda _d: False,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=lambda s, b: sent.append((s, b)) or {"mail": True},
        backup_issues_fn=lambda _at: [],
    )
    assert touched == []
    assert subject is not None


def test_explain_incomplete_entries_all_complete_is_empty() -> None:
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry
    from src.tools import daily_audit

    stamp = datetime.fromisoformat("2026-10-06T09:05:00+09:00")

    def _ctx(reason):
        from datetime import date

        from src.data.capture_contracts import CaptureContext

        return CaptureContext(
            trading_date=date.fromisoformat("2026-10-06"),
            run_id="run-open",
            dataset=CaptureDataset.PRICE,
            vendor="kis",
            endpoint="e",
            symbol=None,
            venue="KRX",
            session="regular",
            capture_reason=reason,
            cohort_id=None,
            scheduled_at=None,
        )

    entry = CoverageEntry(
        symbol="005930",
        dataset=CaptureDataset.PRICE,
        venue="KRX",
        session="regular",
        scheduled_at=stamp,
        status=CaptureStatus.COMPLETE,
        rows=1,
        first_event_time=stamp,
        last_event_time=stamp,
        reason="auction-open",
        raw_refs=(),
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=_ctx("auction-open"),
        cohort=None,
        completed_at=stamp,
        entries=(entry,),
        artifacts=(),
        status=CaptureStatus.COMPLETE,
    )
    assert daily_audit.explain_incomplete_entries((manifest,), "auction-open") == ()
    assert daily_audit.explain_incomplete_entries((manifest,), "auction-close") == ()


def test_streak_load_failure_degrades_gracefully(monkeypatch, tmp_path) -> None:
    def _boom(path=None):
        raise OSError("locked")

    subject, sent, hb = _run_audit_isolated(
        monkeypatch,
        tmp_path,
        "2026-10-06",
        intraday=("intraday:regular_ticks:2:volume_gap",),
        streaks={},
        load_override=_boom,
    )
    assert "일일점검 완료 (정상)" in subject
    assert any(str(n).startswith("degraded:") for n in hb.get("info_notes", []))


def test_streak_update_failure_degrades_gracefully(monkeypatch, tmp_path) -> None:
    def _boom(*a, **k):
        raise RuntimeError("bad state")

    subject, sent, hb = _run_audit_isolated(
        monkeypatch,
        tmp_path,
        "2026-10-06",
        intraday=("intraday:regular_ticks:2:volume_gap",),
        streaks={},
        update_override=_boom,
    )
    assert "일일점검 완료 (정상)" in subject


def test_explain_failure_never_fails_audit(monkeypatch, tmp_path) -> None:
    def _boom(*a, **k):
        raise RuntimeError("bad manifest")

    subject, sent, hb = _run_audit_isolated(
        monkeypatch,
        tmp_path,
        "2026-10-06",
        intraday=("intraday:regular:3:missing_stamps",),
        streaks={},
        explain_override=_boom,
    )
    assert "경고" in subject


def test_clean_audit_day_breaks_advisory_streak(monkeypatch, tmp_path) -> None:
    from src.tools.issue_registry import AdvisoryStreak, issue_class, load_advisory_streaks, write_advisory_streaks

    key = "intraday:regular_ticks:2:volume_gap"
    path = tmp_path / "logs" / "heartbeat" / "advisory_streaks.json"
    write_advisory_streaks(
        {issue_class(key): AdvisoryStreak(first_date="2026-10-01", last_date="2026-10-02", consecutive_audits=2)}, path
    )
    _run_audit_isolated(monkeypatch, tmp_path, "2026-10-05", intraday=())
    assert load_advisory_streaks(path) == {}
    subject, _sent, hb = _run_audit_isolated(monkeypatch, tmp_path, "2026-10-06", intraday=(key,))
    assert "경고" not in subject
    assert load_advisory_streaks(path)[issue_class(key)].consecutive_audits == 1


def test_escalated_issue_key_stays_stable(monkeypatch, tmp_path) -> None:
    from src.tools.issue_registry import AdvisoryStreak, issue_class

    key = "intraday:regular_ticks:2:volume_gap"
    streaks = {issue_class(key): AdvisoryStreak(first_date="2026-10-01", last_date="2026-10-05", consecutive_audits=3)}
    _subject, _sent, hb = _run_audit_isolated(monkeypatch, tmp_path, "2026-10-06", intraday=(key,), streaks=streaks)
    issues = {item["key"]: item["text"] for item in hb["open_issues"]}
    assert key in issues
    assert issues[key].endswith("(연속 4회)")


def test_p5_transient_classification_for_ops_prefixes() -> None:
    from src.tools import daily_audit

    for key in (
        "job_late:kca-tape-sweep.service",
        "job_overrun:kca-backup.service",
        "timer_inactive:kca-backup.timer",
        "host_disk_low:8",
        "ops_measure_unavailable:audit",
    ):
        assert daily_audit.is_transient_issue_key(key), key
    assert not daily_audit.is_transient_issue_key("intraday:regular:1:missing_partition")
    assert not daily_audit.is_transient_issue_key("missing:archive")


def test_p5_ops_issue_after_failed_units_in_headline() -> None:
    from src.tools import daily_audit
    from src.tools.ops_sentinel import MeasuredIssue

    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), ["kca-x.service"], [],
        ops_issues=(MeasuredIssue(key="job_late:kca-tape-sweep.service", text="missed"),),
    )
    keys = [issue.key for issue in digest.issues]
    assert keys.index("job_late:kca-tape-sweep.service") > keys.index("failed_unit:kca-x.service")
    assert digest.severity is daily_audit.DigestSeverity.WARNING


def test_p5_ops_issue_survives_audit_state_sync(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools import daily_audit
    from src.tools.audit_reconcile import run_audit_reconcile
    from src.tools.ops_sentinel import MeasuredIssue

    now = datetime(2026, 10, 6, 21, 20, tzinfo=ZoneInfo("Asia/Seoul"))
    state_path = tmp_path / "alert_state.json"
    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        ops_issues=(MeasuredIssue(key="job_late:kca-tape-sweep.service", text="missed"),),
    )
    daily_audit.sync_audit_alert_state_from_digest(digest, "2026-10-06", now=now, path=state_path)
    first_seen = json.loads(state_path.read_text(encoding="utf-8"))["open"]["job_late:kca-tape-sweep.service"]["first_seen"]
    later = datetime(2026, 10, 6, 21, 30, tzinfo=ZoneInfo("Asia/Seoul"))
    digest2 = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        ops_issues=(MeasuredIssue(key="job_late:kca-tape-sweep.service", text="missed"),),
    )
    daily_audit.sync_audit_alert_state_from_digest(digest2, "2026-10-06", now=later, path=state_path)
    kept = json.loads(state_path.read_text(encoding="utf-8"))["open"]["job_late:kca-tape-sweep.service"]
    assert kept["first_seen"] == first_seen

    hb_path = tmp_path / "heartbeat.json"
    hb_path.write_text(
        json.dumps({"snapshot_date": "2026-10-06", "day_kind": "trading", "subject": digest.subject,
                    "undelivered_alerts": 0, "finished_at": now.isoformat(), "schema_version": 2,
                    "severity": "WARNING", "open_issues": [], "provisional_reasons": [],
                    "audit_kind": "scheduled", "reconciled_at": None}),
        encoding="utf-8",
    )
    sent: list = []
    result = run_audit_reconcile(
        now=datetime(2026, 10, 6, 21, 40, tzinfo=ZoneInfo("Asia/Seoul")),
        failed_units_fn=lambda: [], stale_tokens_fn=lambda _s: [],
        backup_issues_fn=lambda _n: [], outbox_fn=lambda: 0,
        dispatch_fn=lambda s, b: sent.append((s, b)) or {"mail": True},
        state_path=state_path, heartbeat_path=hb_path,
    )
    assert result.opened == ()
    assert not any("경고" in subject for subject, _body in sent)


def test_p5_ops_issue_cleared_by_audit_measurement(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools import daily_audit

    now = datetime(2026, 10, 6, 21, 20, tzinfo=ZoneInfo("Asia/Seoul"))
    state_path = tmp_path / "alert_state.json"
    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        ops_issues=(__import__("src.tools.ops_sentinel", fromlist=["MeasuredIssue"]).MeasuredIssue(
            key="job_late:kca-tape-sweep.service", text="missed"),),
    )
    daily_audit.sync_audit_alert_state_from_digest(digest, "2026-10-06", now=now, path=state_path)
    clean = daily_audit.build_digest("2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [])
    daily_audit.sync_audit_alert_state_from_digest(clean, "2026-10-06", now=now, path=state_path)
    assert "job_late:kca-tape-sweep.service" not in json.loads(state_path.read_text(encoding="utf-8"))["open"]
    assert clean.issues == ()


@pytest.mark.parametrize("mode", ["info", "warning", "unreadable", "holiday"])
def test_extended_exhausted_detail_dispatch_contract(monkeypatch, tmp_path, mode) -> None:
    from src.tools import daily_audit
    from src.data.session_calendar import SessionDay, SessionKind

    issue = "collection:extended_exhausted:1:nondeterministic_reason"
    info = "intraday:extended_exhausted_new:1"

    def _detail(*args, **kwargs):
        if mode == "unreadable":
            raise OSError("unreadable")
        return daily_audit.ExtendedExhaustedAudit((info,), (issue,) if mode in ("warning", "holiday") else ())

    monkeypatch.setattr(daily_audit, "audit_extended_exhausted_detail", _detail)
    if mode == "holiday":
        monkeypatch.setattr(daily_audit, "classify_day", lambda *args: daily_audit.DAY_HOLIDAY)
        monkeypatch.setattr(daily_audit, "resolve_session_day", lambda day: SessionDay(day, SessionKind.CLOSED, None, "krx_calendar"))
    subject, sent, heartbeat = _run_audit_isolated(monkeypatch, tmp_path, "2026-09-14", intraday=())
    body = _archived()[0][1]
    if mode in ("warning", "holiday"):
        assert heartbeat["severity"] == "WARNING"
        assert len(sent) == 1 and sent[0][1] == body
        assert issue in body
    else:
        assert heartbeat["severity"] == "OK"
        assert sent == []
        assert issue not in body
    if mode == "unreadable":
        assert info not in body
    else:
        assert info in body
    if mode != "holiday":
        assert "intraday_complete=OK" in body


def test_p5_audit_measurement_failure_is_loud() -> None:
    from src.tools import daily_audit

    seen: list = []

    def _boom(_at):
        raise OSError("gone")

    import inspect
    sig = inspect.signature(daily_audit.run_daily_audit)
    assert "ops_issues_fn" in sig.parameters
    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        ops_issues=(daily_audit.AuditIssue(key="ops_measure_unavailable:audit", transient=True, text="x"),),
    )
    assert any(i.key == "ops_measure_unavailable:audit" for i in digest.issues)


def test_p5_holiday_reports_ops_issues(monkeypatch, tmp_path) -> None:
    from src.tools import daily_audit
    from src.tools.ops_sentinel import MeasuredIssue

    digest = daily_audit.build_digest(
        "2026-09-24", daily_audit.DAY_HOLIDAY, None, ["kca-x.service"], [],
        ops_issues=(MeasuredIssue(key="job_late:kca-tape-sweep.service", text="missed"),),
    )
    assert digest.severity is daily_audit.DigestSeverity.WARNING
    assert "운영감시" in digest.subject
    assert "• 운영감시: job_late:kca-tape-sweep.service" in digest.body


def test_p5_audit_ops_measurement_failure_is_loud(monkeypatch, tmp_path, caplog) -> None:
    import logging

    def _boom(_at):
        raise OSError("gone")

    with caplog.at_level(logging.WARNING):
        subject, sent, _hb = _run_audit_isolated(
            monkeypatch, tmp_path, "2026-10-06", intraday=(), streaks={}, ops_override=_boom,
        )
    assert "ops_measure_unavailable:audit" in subject
    assert any("ops_measure=FAILED" in rec.message for rec in caplog.records)


def test_p5_dispatched_digest_stamps_held_key(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools import daily_audit
    from src.tools.ops_sentinel import MeasuredIssue

    key = "job_late:kca-tape-sweep.service"
    state_path = tmp_path / "alert_state.json"
    daily_audit.write_audit_alert_state(
        snapshot_date="2026-10-05",
        updated_at=datetime(2026, 10, 6, 21, 10, tzinfo=ZoneInfo("Asia/Seoul")),
        open_entries={key: {"transient": True, "text": "missed", "first_seen": "2026-10-06T21:10:00+09:00"}},
        path=state_path,
    )
    now = datetime(2026, 10, 6, 21, 20, tzinfo=ZoneInfo("Asia/Seoul"))
    digest = daily_audit.build_digest(
        "2026-10-06", daily_audit.DAY_TRADING, _all_ok_result(), [], [],
        ops_issues=(MeasuredIssue(key=key, text="missed"),),
    )
    daily_audit.sync_audit_alert_state_from_digest(digest, "2026-10-06", now=now, path=state_path)
    entry = json.loads(state_path.read_text(encoding="utf-8"))["open"][key]
    assert entry["first_seen"] == "2026-10-06T21:10:00+09:00"
    assert entry["last_notified"] == now.isoformat()


def test_audit_sync_keeps_last_notified_when_holiday_digest_is_not_dispatched(tmp_path) -> None:
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.tools import daily_audit

    state_path = tmp_path / "alert_state.json"
    first = datetime(2026, 10, 7, 21, 20, tzinfo=ZoneInfo("Asia/Seoul"))
    holiday = datetime(2026, 10, 9, 21, 20, tzinfo=ZoneInfo("Asia/Seoul"))
    issue = daily_audit.AuditIssue(key="failed_unit:kca-x", transient=True, text="x")
    warning = daily_audit.AuditDigest(
        subject="s", body="b", severity=daily_audit.DigestSeverity.WARNING, issues=(issue,)
    )
    skipped = daily_audit.AuditDigest(
        subject="s", body="b", severity=daily_audit.DigestSeverity.HOLIDAY_SKIP, issues=(issue,)
    )
    daily_audit.sync_audit_alert_state_from_digest(warning, "2026-10-07", now=first, path=state_path)
    daily_audit.sync_audit_alert_state_from_digest(skipped, "2026-10-09", now=holiday, path=state_path)
    entry = json.loads(state_path.read_text(encoding="utf-8"))["open"]["failed_unit:kca-x"]
    assert entry["last_notified"] == first.isoformat()


def test_audit_bar_price_positivity_priceless_aftermarket_symbol_flagged(caplog) -> None:
    from datetime import date
    import pandas as pd
    from src.tools.daily_audit import audit_bar_price_positivity

    rows_005110 = [{"symbol": "005110", "open": 0, "high": 0, "low": 0, "close": 0}] * 241
    rows_005930 = [{"symbol": "005930", "open": 50000, "high": 50500, "low": 49800, "close": 50200}] * 241
    frame = pd.DataFrame(rows_005110 + rows_005930)
    frames = {"krx_aftermarket": frame}

    with caplog.at_level("DEBUG", logger="src.tools.daily_audit"):
        issues = audit_bar_price_positivity(date(2026, 10, 15), sessions=["krx_aftermarket"], read_partition=frames.get)

    assert issues == ("intraday:krx_aftermarket:241:nonpositive_price",)
    assert "[DATA] stage=daily_audit step=price_positivity session=krx_aftermarket status=FAIL rows=241 symbols=1 samples=['005110']" in caplog.text


def test_audit_bar_price_positivity_halted_forward_fill_clean() -> None:
    from datetime import date
    import pandas as pd
    from src.tools.daily_audit import audit_bar_price_positivity

    frame = pd.DataFrame([
        {"symbol": "005930", "open": 50000, "high": 50000, "low": 50000, "close": 50000, "volume": 0},
    ])
    assert audit_bar_price_positivity(date(2026, 10, 15), sessions=["regular"], read_partition=lambda s: frame) == ()


def test_audit_bar_price_positivity_sessions_audited_independently() -> None:
    from datetime import date
    import pandas as pd
    from src.tools.daily_audit import audit_bar_price_positivity

    regular = pd.DataFrame([{"symbol": "005930", "open": 1000, "high": 1000, "low": 1000, "close": 1000}])
    nxt = pd.DataFrame([{"symbol": "005930", "open": 1000, "high": 0, "low": 1000, "close": 1000}])
    frames = {"regular": regular, "nxt_aftermarket": nxt}
    issues = audit_bar_price_positivity(date(2026, 10, 15), sessions=["regular", "nxt_aftermarket"], read_partition=frames.get)
    assert issues == ("intraday:nxt_aftermarket:1:nonpositive_price",)


def test_audit_bar_price_positivity_each_price_column_and_null_counted() -> None:
    from datetime import date
    import pandas as pd
    from src.tools.daily_audit import audit_bar_price_positivity

    frame = pd.DataFrame([
        {"symbol": "S1", "open": 0, "high": 100, "low": 100, "close": 100},
        {"symbol": "S2", "open": 100, "high": 100, "low": -1, "close": 100},
        {"symbol": "S3", "open": 100, "high": 100, "low": 100, "close": float("nan")},
        {"symbol": "S4", "open": 100, "high": 100, "low": 100, "close": 100},
    ])
    issues = audit_bar_price_positivity(date(2026, 10, 15), sessions=["regular"], read_partition=lambda s: frame)
    assert issues == ("intraday:regular:3:nonpositive_price",)


def test_audit_bar_price_positivity_absent_or_empty_partition_skipped() -> None:
    from datetime import date
    import pandas as pd
    from src.tools.daily_audit import audit_bar_price_positivity

    frames = {"regular": None, "nxt_aftermarket": pd.DataFrame(columns=["symbol", "open", "high", "low", "close"])}
    issues = audit_bar_price_positivity(date(2026, 10, 15), sessions=["regular", "nxt_aftermarket"], read_partition=frames.get)
    assert issues == ()


def test_audit_bar_price_positivity_default_reader_uses_stored_partition(tmp_path, monkeypatch) -> None:
    from datetime import date
    import pandas as pd
    from src.data import intraday_store
    from src.tools.daily_audit import audit_bar_price_positivity

    monkeypatch.setattr(intraday_store.settings, "HISTORY_DIR", tmp_path, raising=False)
    frame = pd.DataFrame([{"symbol": "005110", "open": 0, "high": 0, "low": 0, "close": 0}])
    target = intraday_store.intraday_partition_path(1, "2026-10-15", "krx_aftermarket")
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    issues = audit_bar_price_positivity(date(2026, 10, 15), sessions=["krx_aftermarket", "regular"])
    assert issues == ("intraday:krx_aftermarket:1:nonpositive_price",)


def test_nonpositive_price_is_blocking_tier() -> None:
    from src.tools.issue_registry import IssueTier, classify_issue_tier

    assert classify_issue_tier("intraday:krx_aftermarket:241:nonpositive_price") is IssueTier.DATA_INTEGRITY


def test_certified_zero_row_bar_symbols_latest_wins(tmp_path) -> None:
    from datetime import date, datetime
    from src.data.capture_contracts import (
        ArtifactRef,
        CaptureContext,
        CaptureDataset,
        CaptureManifest,
        CaptureStatus,
        CoverageEntry,
    )
    from src.data.capture_store import CaptureStore
    from src.tools.daily_audit import certified_zero_row_bar_symbols

    store = CaptureStore(tmp_path / "capture")
    day = "2026-10-15"
    trading_day = date.fromisoformat(day)
    ref = store._publish_bytes("evidence/test.json", b"{}", rows=None)

    def _make_manifest(run_id, status, session, entries_data):
        entries = [
            CoverageEntry(
                symbol=sym,
                dataset=CaptureDataset.MINUTE_BARS,
                venue="KRX",
                session=session,
                scheduled_at=None,
                status=st,
                rows=0,
                first_event_time=datetime.fromisoformat(f"{day}T16:00:00+09:00"),
                last_event_time=datetime.fromisoformat(f"{day}T20:00:00+09:00"),
                reason=reason,
                raw_refs=(
                    (ref,)
                    if st in (CaptureStatus.NO_TRADES, CaptureStatus.NOT_APPLICABLE)
                    else ()
                ),
            )
            for sym, st, reason in entries_data
        ]
        return CaptureManifest(
            schema_version=1,
            context=CaptureContext(
                trading_date=trading_day,
                run_id=run_id,
                dataset=CaptureDataset.MINUTE_BARS,
                vendor="kis",
                endpoint="test",
                symbol=None,
                venue="KRX",
                session=session,
                capture_reason="test",
                cohort_id=None,
                scheduled_at=None,
            ),
            cohort=None,
            completed_at=datetime.fromisoformat(f"{day}T20:10:00+09:00"),
            status=status,
            entries=tuple(entries),
            artifacts=(),
        )

    m1 = _make_manifest("run-1", CaptureStatus.COMPLETE, "krx_aftermarket", [
        ("A", CaptureStatus.NOT_APPLICABLE, "krx_no_price"),
        ("B", CaptureStatus.COMPLETE, "ok"),
        (None, CaptureStatus.NOT_APPLICABLE, "krx_no_price"),
    ])
    store.publish_manifest(m1)

    m2 = _make_manifest("run-2", CaptureStatus.COMPLETE, "krx_aftermarket", [
        ("A", CaptureStatus.COMPLETE, "ok"),
        ("B", CaptureStatus.NO_TRADES, "krx_no_trades"),
    ])
    store.publish_manifest(m2)

    m_pending = _make_manifest("run-p", CaptureStatus.PENDING, "krx_aftermarket", [
        ("C", CaptureStatus.NOT_APPLICABLE, "krx_no_price"),
    ])
    store.publish_manifest(m_pending)

    m_reg = _make_manifest("run-reg", CaptureStatus.COMPLETE, "regular", [
        ("D", CaptureStatus.NOT_APPLICABLE, "krx_no_price"),
    ])
    store.publish_manifest(m_reg)

    res = certified_zero_row_bar_symbols(store, trading_day, session="krx_aftermarket")
    assert res == frozenset({"B"})


def test_certified_zero_row_bar_symbols_unreadable_store_fails_toward_reporting() -> None:
    from datetime import date
    from src.tools.daily_audit import certified_zero_row_bar_symbols

    class _UnreadableStore:
        def read_manifests(self, date_str):
            raise OSError("disk corrupted")

    assert certified_zero_row_bar_symbols(_UnreadableStore(), date(2026, 10, 15), session="krx_aftermarket") == frozenset()


def test_certified_zero_row_bar_symbols_diverted_failed_not_excused(tmp_path) -> None:
    from datetime import date, datetime
    from src.data.capture_contracts import (
        CaptureContext,
        CaptureDataset,
        CaptureManifest,
        CaptureStatus,
        CoverageEntry,
    )
    from src.data.capture_store import CaptureStore
    from src.tools.daily_audit import certified_zero_row_bar_symbols

    store = CaptureStore(tmp_path / "capture")
    day = "2026-10-15"
    trading_day = date.fromisoformat(day)

    entry = CoverageEntry(
        symbol="B",
        dataset=CaptureDataset.MINUTE_BARS,
        venue="KRX",
        session="krx_aftermarket",
        scheduled_at=None,
        status=CaptureStatus.FAILED,
        rows=0,
        first_event_time=datetime.fromisoformat(f"{day}T16:00:00+09:00"),
        last_event_time=datetime.fromisoformat(f"{day}T20:00:00+09:00"),
        reason="nonpositive_price",
        raw_refs=(),
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=CaptureContext(
            trading_date=trading_day,
            run_id="run-f",
            dataset=CaptureDataset.MINUTE_BARS,
            vendor="kis",
            endpoint="test",
            symbol=None,
            venue="KRX",
            session="krx_aftermarket",
            capture_reason="test",
            cohort_id=None,
            scheduled_at=None,
        ),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T20:10:00+09:00"),
        status=CaptureStatus.PARTIAL,
        entries=(entry,),
        artifacts=(),
    )
    store.publish_manifest(manifest)

    res = certified_zero_row_bar_symbols(store, trading_day, session="krx_aftermarket")
    assert "B" not in res


def test_dense_audit_excuses_certified_zero_row_symbol() -> None:
    from datetime import date
    import pandas as pd
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools.daily_audit import (
        audit_intraday_partitions,
        expected_krx_aftermarket_stamps,
        expected_regular_stamps,
    )

    day = date(2026, 10, 15)
    clock = SessionClock.standard(day)
    reg_stamps = expected_regular_stamps(clock)
    krx_stamps = expected_krx_aftermarket_stamps()

    reg_frame = pd.DataFrame([
        {"symbol": sym, "ts_hms": stamp}
        for sym in ("A", "B")
        for stamp in reg_stamps
    ])
    krx_frame = pd.DataFrame([
        {"symbol": "A", "ts_hms": stamp}
        for stamp in krx_stamps
    ])
    nxt_frame = pd.DataFrame(columns=["symbol", "ts_hms"])

    frames = {
        "regular": reg_frame,
        "krx_aftermarket": krx_frame,
        "nxt_premarket": nxt_frame,
        "nxt_aftermarket": nxt_frame,
    }

    issues = audit_intraday_partitions(
        day,
        clock=clock,
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("A", "B"),
        read_partition=frames.get,
        krx_aftermarket_zero_row_symbols=frozenset({"B"}),
    )
    assert not any(i.startswith("intraday:krx_aftermarket:") and i.endswith(":missing_symbols") for i in issues)


def test_dense_audit_uncertified_zero_row_symbol_still_missing() -> None:
    from datetime import date
    import pandas as pd
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools.daily_audit import (
        audit_intraday_partitions,
        expected_krx_aftermarket_stamps,
        expected_regular_stamps,
    )

    day = date(2026, 10, 15)
    clock = SessionClock.standard(day)
    reg_stamps = expected_regular_stamps(clock)
    krx_stamps = expected_krx_aftermarket_stamps()

    reg_frame = pd.DataFrame([
        {"symbol": sym, "ts_hms": stamp}
        for sym in ("A", "B")
        for stamp in reg_stamps
    ])
    krx_frame = pd.DataFrame([
        {"symbol": "A", "ts_hms": stamp}
        for stamp in krx_stamps
    ])
    nxt_frame = pd.DataFrame(columns=["symbol", "ts_hms"])

    frames = {
        "regular": reg_frame,
        "krx_aftermarket": krx_frame,
        "nxt_premarket": nxt_frame,
        "nxt_aftermarket": nxt_frame,
    }

    issues = audit_intraday_partitions(
        day,
        clock=clock,
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("A", "B"),
        read_partition=frames.get,
        krx_aftermarket_zero_row_symbols=frozenset(),
    )
    assert "intraday:krx_aftermarket:1:missing_symbols" in issues


def test_dense_audit_excused_symbol_with_rows_still_grid_checked() -> None:
    from datetime import date
    import pandas as pd
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools.daily_audit import (
        audit_intraday_partitions,
        expected_krx_aftermarket_stamps,
        expected_regular_stamps,
    )

    day = date(2026, 10, 15)
    clock = SessionClock.standard(day)
    reg_stamps = expected_regular_stamps(clock)
    krx_stamps = expected_krx_aftermarket_stamps()

    reg_frame = pd.DataFrame([
        {"symbol": sym, "ts_hms": stamp}
        for sym in ("A", "B")
        for stamp in reg_stamps
    ])
    krx_rows = [{"symbol": "A", "ts_hms": stamp} for stamp in krx_stamps]
    krx_rows += [{"symbol": "B", "ts_hms": stamp} for stamp in krx_stamps[:10]]
    krx_frame = pd.DataFrame(krx_rows)
    nxt_frame = pd.DataFrame(columns=["symbol", "ts_hms"])

    frames = {
        "regular": reg_frame,
        "krx_aftermarket": krx_frame,
        "nxt_premarket": nxt_frame,
        "nxt_aftermarket": nxt_frame,
    }

    issues = audit_intraday_partitions(
        day,
        clock=clock,
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("A", "B"),
        read_partition=frames.get,
        krx_aftermarket_zero_row_symbols=frozenset({"B"}),
    )
    assert "intraday:krx_aftermarket:1:missing_bars" in issues


def test_dense_audit_excuse_never_applies_to_regular() -> None:
    from datetime import date
    import pandas as pd
    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools.daily_audit import (
        audit_intraday_partitions,
        expected_regular_stamps,
    )

    day = date(2026, 10, 15)
    clock = SessionClock.standard(day)
    reg_stamps = expected_regular_stamps(clock)

    reg_frame = pd.DataFrame([
        {"symbol": "A", "ts_hms": stamp}
        for stamp in reg_stamps
    ])
    nxt_frame = pd.DataFrame(columns=["symbol", "ts_hms"])

    frames = {
        "regular": reg_frame,
        "krx_aftermarket": pd.DataFrame(columns=["symbol", "ts_hms"]),
        "nxt_premarket": nxt_frame,
        "nxt_aftermarket": nxt_frame,
    }

    issues = audit_intraday_partitions(
        day,
        clock=clock,
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("A", "B"),
        read_partition=frames.get,
        krx_aftermarket_zero_row_symbols=frozenset({"B"}),
    )
    assert "intraday:regular:1:missing_symbols" in issues


def _aftermarket_audit_issues(krx_rows: list[dict]) -> tuple[str, ...]:
    from datetime import date

    import pandas as pd

    from src.data.capture_contracts import SessionClock
    from src.data.session_calendar import SessionKind
    from src.tools.daily_audit import (
        audit_intraday_partitions,
        expected_krx_aftermarket_stamps,
        expected_regular_stamps,
    )

    day = date(2026, 10, 15)
    clock = SessionClock.standard(day)
    reg_frame = pd.DataFrame([{"symbol": "A", "ts_hms": stamp} for stamp in expected_regular_stamps(clock)])
    dense = [
        {"symbol": "A", "ts_hms": stamp, "vendor": "kis", "has_trade": stamp % 200 == 0}
        for stamp in expected_krx_aftermarket_stamps()
    ]
    empty = pd.DataFrame(columns=["symbol", "ts_hms"])
    frames = {
        "regular": reg_frame,
        "krx_aftermarket": pd.DataFrame([*dense, *krx_rows]),
        "nxt_premarket": empty,
        "nxt_aftermarket": empty,
    }
    return audit_intraday_partitions(
        day,
        clock=clock,
        session_kind=SessionKind.STANDARD,
        cohort_symbols=("A",),
        read_partition=frames.get,
    )


def test_dense_audit_accepts_dbsec_trade_only_symbol() -> None:
    sparse = [
        {"symbol": "B", "ts_hms": stamp, "vendor": "dbsec", "has_trade": True} for stamp in (160500, 195800)
    ]

    issues = _aftermarket_audit_issues(sparse)

    assert not any(issue.endswith(":missing_bars") for issue in issues)


def test_dense_audit_flags_sparse_kis_symbol() -> None:
    sparse = [{"symbol": "B", "ts_hms": stamp, "vendor": "kis", "has_trade": True} for stamp in (160500, 195800)]

    issues = _aftermarket_audit_issues(sparse)

    assert "intraday:krx_aftermarket:1:missing_bars" in issues


def test_dense_audit_flags_dbsec_symbol_with_no_trade_rows_but_gaps() -> None:
    sparse = [
        {"symbol": "B", "ts_hms": 160500, "vendor": "dbsec", "has_trade": True},
        {"symbol": "B", "ts_hms": 160600, "vendor": "dbsec", "has_trade": False},
    ]

    issues = _aftermarket_audit_issues(sparse)

    assert "intraday:krx_aftermarket:1:missing_bars" in issues


def test_read_stored_partition_keeps_vendor_and_has_trade_when_stored(monkeypatch, tmp_path) -> None:
    import pandas as pd

    from src.data.intraday_store import intraday_partition_path
    from src.tools import daily_audit

    monkeypatch.setattr(daily_audit.settings, "HISTORY_DIR", tmp_path, raising=False)
    path = intraday_partition_path(1, "2026-09-23", "regular")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"symbol": ["005930"], "ts_hms": [90100], "close": [70000], "vendor": ["kis"], "has_trade": [True]}
    ).to_parquet(path, index=False)

    frame = daily_audit._read_stored_partition("2026-09-23", "regular")

    assert frame is not None
    assert list(frame.columns) == ["symbol", "ts_hms", "vendor", "has_trade"]


def test_run_daily_audit_archive_failure_does_not_block_ok_day(monkeypatch, tmp_path, caplog) -> None:
    from src.tools import daily_audit
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    def _broken_archive(_date: str, _subject: str, _body: str) -> Path:
        raise OSError("disk full")

    stubs = _stub_weekday_audit(monkeypatch, tmp_path, _dispatch)
    subject = daily_audit.run_daily_audit("2026-09-29", trading_day_fn=lambda _d: True, archive_fn=_broken_archive, **stubs)

    assert subject is not None and "정상" in subject
    assert sent == []
    assert "digest_archive=FAILED reason=OSError" in caplog.text
    assert _read_heartbeat(tmp_path)["severity"] == "OK"


def _market_context_manifest(entry_statuses):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    day = "2026-09-18"
    entries = tuple(
        CoverageEntry(
            symbol="001",
            dataset=CaptureDataset.EXPECTED_INDEX_PATH,
            venue="KRX",
            session="regular",
            scheduled_at=None,
            status=item[0] if isinstance(item, tuple) else item,
            rows=0,
            first_event_time=None,
            last_event_time=None,
            reason=item[1] if isinstance(item, tuple) else "test",
            raw_refs=(),
        )
        for item in entry_statuses
    )
    return CaptureManifest(
        schema_version=1,
        context=_capture_context(day, "run-market-context", CaptureDataset.EXPECTED_INDEX_PATH, "market-context"),
        cohort=None,
        completed_at=datetime.fromisoformat(f"{day}T15:40:00+09:00").replace(tzinfo=ZoneInfo("Asia/Seoul")),
        entries=entries,
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )


def test_market_context_missing_is_issue() -> None:
    """A standard day without a market-context manifest is reported as missing."""
    from src.tools import daily_audit

    assert daily_audit._audit_market_context(()) == ["collection:market_context:0:missing"]


def test_market_context_failed_is_issue() -> None:
    """FAILED market-context entries are reported with their count."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _market_context_manifest([CaptureStatus.COMPLETE, CaptureStatus.FAILED])

    assert daily_audit._audit_market_context([manifest]) == ["collection:market_context:1:failed"]


def test_market_context_partial_deadline_is_issue() -> None:
    """PARTIAL market-context entries with reason='deadline' surface as partial_deadline."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _market_context_manifest(
        [
            CaptureStatus.COMPLETE,
            (CaptureStatus.PARTIAL, "deadline"),
            (CaptureStatus.PARTIAL, "deadline"),
        ]
    )

    issues = daily_audit._audit_market_context([manifest])
    assert issues == ["collection:market_context:2:partial_deadline"]
    assert daily_audit._critical_collection_issues(issues) == ["collection:market_context:2:partial_deadline"]


def test_market_context_failed_and_partial_deadline_both_reported() -> None:
    """FAILED and deadline PARTIAL entries are both reported in deterministic order."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _market_context_manifest(
        [
            CaptureStatus.FAILED,
            (CaptureStatus.PARTIAL, "deadline"),
        ]
    )

    assert daily_audit._audit_market_context([manifest]) == [
        "collection:market_context:1:failed",
        "collection:market_context:1:partial_deadline",
    ]


def test_market_context_complete_returns_empty() -> None:
    """All-COMPLETE market-context entries emit no issues."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    manifest = _market_context_manifest([CaptureStatus.COMPLETE, CaptureStatus.COMPLETE])

    assert daily_audit._audit_market_context([manifest]) == []


@pytest.mark.parametrize(("predict_outcome", "decided"), [("DEGRADED", True), ("NO_DECISION", False), ("SKIPPED", False)])
def test_audit_decision_counts_predict_degraded(monkeypatch, tmp_path, predict_outcome, decided) -> None:
    import pandas as pd

    from src.tools import daily_audit

    parquet_dir = tmp_path / "parquet"
    paper_dir = tmp_path / "paper"
    parquet_dir.mkdir()
    paper_dir.mkdir()
    monkeypatch.setattr(daily_audit.settings, "PARQUET_DIR", parquet_dir, raising=False)
    monkeypatch.setattr(daily_audit.settings, "PAPER_DIR", paper_dir, raising=False)
    monkeypatch.setattr(daily_audit, "fetch_archive_snapshot", lambda snapshot_date=None, **kw: pd.DataFrame())
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: None)
    monkeypatch.setattr(daily_audit, "intraday_partition_path", lambda *_a: tmp_path / "missing.parquet")
    monkeypatch.setattr(daily_audit, "load_run_outcomes", lambda _d: {"predict": predict_outcome})

    result = daily_audit.audit_daily_completeness("2026-09-14")

    assert result["decision"] is decided



def _aftermarket_manifest_with_entries(symbol_statuses):
    from datetime import datetime

    from src.data.capture_contracts import CaptureDataset, CaptureManifest, CaptureStatus, CoverageEntry

    moment = datetime.fromisoformat("2026-12-04T20:00:00+09:00")
    entries = tuple(
        CoverageEntry(
            symbol=symbol,
            dataset=CaptureDataset.ORDERBOOK,
            venue="KRX",
            session="regular",
            scheduled_at=None,
            status=status,
            rows=1,
            first_event_time=moment,
            last_event_time=moment,
            reason="aftermarket-book",
            raw_refs=(),
        )
        for symbol, status in symbol_statuses
    )
    return CaptureManifest(
        schema_version=1,
        context=_capture_context("2026-12-04", "run-1", CaptureDataset.ORDERBOOK, "aftermarket-book"),
        cohort=None,
        completed_at=moment,
        entries=entries,
        artifacts=(),
        status=CaptureStatus.PARTIAL,
    )


def test_aftermarket_gap_supplemented_not_alerting() -> None:
    """Gaps fully covered by the L1 supplement stay visible but never alert."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    partial = CaptureStatus.PARTIAL
    manifest = _aftermarket_manifest_with_entries([("000001", partial), ("000002", partial), ("000003", partial)])
    issues = daily_audit._audit_aftermarket_book(
        [manifest], frozenset({"000001", "000002", "000003"})
    )
    assert issues == ["collection:aftermarket_book:3:supplemented"]
    assert daily_audit._critical_collection_issues(issues) == []


def test_aftermarket_gap_partially_supplemented() -> None:
    """Uncovered gaps keep alerting while covered gaps are reported as supplemented."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    partial = CaptureStatus.PARTIAL
    manifest = _aftermarket_manifest_with_entries([("000001", partial), ("000002", partial), ("000003", partial)])
    issues = daily_audit._audit_aftermarket_book([manifest], frozenset({"000001", "000002"}))
    assert set(issues) == {"collection:aftermarket_book:1:incomplete", "collection:aftermarket_book:2:supplemented"}
    assert daily_audit._critical_collection_issues(issues) == ["collection:aftermarket_book:1:incomplete"]


def test_aftermarket_gap_without_supplement_unchanged() -> None:
    """With no supplemented symbols the gap reports as incomplete exactly as before."""
    from src.data.capture_contracts import CaptureStatus
    from src.tools import daily_audit

    partial = CaptureStatus.PARTIAL
    manifest = _aftermarket_manifest_with_entries([("000001", partial), ("000002", partial), ("000003", partial)])
    assert daily_audit._audit_aftermarket_book([manifest]) == ["collection:aftermarket_book:3:incomplete"]


def test_audit_sector_minute_ok_with_partition() -> None:
    """OK outcome with existing previous research partition returns no issues."""
    from src.daily.sector_minute import SECTOR_MINUTE_DATASET
    from src.data.research_store import research_partition_path
    from src.tools import daily_audit

    path = research_partition_path(SECTOR_MINUTE_DATASET, "2026-09-17")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"parquet")

    assert (
        daily_audit.audit_sector_minute(
            "2026-09-18",
            previous_trading_date="2026-09-17",
            outcomes={"sector_minute": "OK"},
        )
        == ()
    )


def test_audit_sector_minute_degraded_and_missing_partition() -> None:
    """DEGRADED outcome and missing previous partition are both surfaced."""
    from src.tools import daily_audit

    assert daily_audit.audit_sector_minute(
        "2026-09-18",
        previous_trading_date="2026-09-17",
        outcomes={"sector_minute": "DEGRADED"},
    ) == (
        "collection:sector_minute:1:degraded",
        "collection:sector_minute:0:missing_partition",
    )


def test_audit_sector_minute_evicted_partition_is_not_missing(monkeypatch) -> None:
    """Missing partition that is evicted returns no missing_partition issue."""
    from src.daily.sector_minute import SECTOR_MINUTE_DATASET
    from src.data.research_store import research_partition_path
    from src.tools import daily_audit

    expected = research_partition_path(SECTOR_MINUTE_DATASET, "2026-09-17")
    monkeypatch.setattr(daily_audit, "is_evicted", lambda p: p == expected)

    assert (
        daily_audit.audit_sector_minute(
            "2026-09-18",
            previous_trading_date="2026-09-17",
            outcomes={"sector_minute": "OK"},
        )
        == ()
    )


def test_audit_sector_minute_uses_d2_target_date(monkeypatch) -> None:
    """Default target date resolves to D-2 (skipping D-1) because sector_minute runs before price_ingest."""
    from src.daily.sector_minute import SECTOR_MINUTE_DATASET
    from src.data.research_store import research_partition_path
    from src.tools import daily_audit

    prev_map = {"2026-09-18": "2026-09-17", "2026-09-17": "2026-09-16"}
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda d: prev_map.get(d))

    # D-2 missing -> missing_partition; D-1 presence does not satisfy D-2
    d1_path = research_partition_path(SECTOR_MINUTE_DATASET, "2026-09-17")
    d1_path.parent.mkdir(parents=True, exist_ok=True)
    d1_path.write_bytes(b"parquet")
    assert daily_audit.audit_sector_minute("2026-09-18", outcomes={"sector_minute": "OK"}) == (
        "collection:sector_minute:0:missing_partition",
    )

    # D-2 present -> OK
    d2_path = research_partition_path(SECTOR_MINUTE_DATASET, "2026-09-16")
    d2_path.parent.mkdir(parents=True, exist_ok=True)
    d2_path.write_bytes(b"parquet")
    assert daily_audit.audit_sector_minute("2026-09-18", outcomes={"sector_minute": "OK"}) == ()

    # Empty archive history -> no false alarm
    monkeypatch.setattr(daily_audit, "resolve_previous_archive_date", lambda _d: None)
    assert daily_audit.audit_sector_minute("2026-09-18", outcomes={}) == ()


def test_run_daily_audit_surfaces_sector_minute_issue_and_error(monkeypatch, tmp_path) -> None:
    """run_daily_audit surfaces both sector_minute issues and audit errors into the warning digest."""
    from src.data.capture_store import CaptureStore, resolve_capture_root
    from src.tools import daily_audit

    profile = _collection_profile(tmp_path)
    monkeypatch.setattr(daily_audit, "CollectionSettings", lambda *a, **k: profile)
    monkeypatch.setattr(daily_audit, "audit_daily_completeness", lambda d: dict.fromkeys(daily_audit.AUDIT_STEPS, True))
    monkeypatch.setattr(daily_audit, "audit_collection_manifests", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_intraday_partitions", lambda *a, **k: ())
    monkeypatch.setattr(daily_audit, "audit_tape_sweep", lambda *a, **k: ())
    _publish_cohort_decision(CaptureStore(resolve_capture_root(profile)), "2026-09-14", ["005930"])

    sent: list[tuple[str, str]] = []

    def _dispatch(subject: str, body: str) -> dict[str, bool]:
        sent.append((subject, body))
        return {"webhook": False, "email": True}

    monkeypatch.setattr(daily_audit, "audit_sector_minute", lambda _d: ("collection:sector_minute:1:degraded",))
    subject_degraded = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert subject_degraded is not None and "경고" in subject_degraded and "🟢" not in subject_degraded
    assert "collection:sector_minute:1:degraded" in subject_degraded
    assert len(sent) == 1 and "collection:sector_minute:1:degraded" in sent[0][1]

    sent.clear()
    monkeypatch.setattr(daily_audit, "audit_sector_minute", lambda _d: (_ for _ in ()).throw(OSError("db locked")))
    subject_err = daily_audit.run_daily_audit(
        "2026-09-14",
        trading_day_fn=lambda _d: True,
        failed_units_fn=list,
        stale_tokens_fn=lambda _d: [],
        dispatch_fn=_dispatch,
        backup_issues_fn=lambda _at: [],
    )
    assert subject_err is not None and "경고" in subject_err and "🟢" not in subject_err
    assert "collection:sector_minute:1:audit_error" in subject_err
    assert len(sent) == 1 and "collection:sector_minute:1:audit_error" in sent[0][1]
