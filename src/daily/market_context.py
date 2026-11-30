"""Post-close capture of same-day expected-index paths and program-trading minute series (research only, no orders)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Literal

import aiohttp
import pandas as pd

from src.config.collection import CollectionSettings
from src.data.capture_contracts import (
    GOOD_ENTRY_STATES,
    SEOUL,
    ArtifactRef,
    CaptureContext,
    CaptureDataset,
    CapturedResponse,
    CaptureManifest,
    CaptureStatus,
    CoverageEntry,
)
from src.data.capture_store import CaptureStore, resolve_capture_root
from src.data.research_store import research_partition_path, write_research_partition
from src.data.session_calendar import SessionKind, resolve_session_day
from src.tools.alerts import redact_for_egress
from src.tools.run_outcome import (
    RUN_OUTCOME_DEGRADED,
    RUN_OUTCOME_OK,
    RUN_OUTCOME_SKIPPED,
    record_run_outcome,
)
from src.utils.cli_logging import configure_cli_logging

if TYPE_CHECKING:
    from src.data.capture_contracts import BrokerPayload

logger = logging.getLogger(__name__)

MARKET_CONTEXT_REASON: str = "market-context"
EXPECTED_INDEX_DATASET: str = "expected_index_path"
PROGRAM_DATASET: str = "market_program_intraday"

_JOB = "market_context"
_MANIFEST_ENDPOINT = "market-context"
_LS_ENDPOINT = "t1485"
_KIWOOM_ENDPOINT = "ka90005"
_KIWOOM_EXCHANGE = "1"
_LS_OK_RSP_CD = "00000"
# Phases share one symbol and run, so the page index keeps their raw artifact paths distinct.
_PHASE_SEQUENCE: dict[str, int] = {"close": 0, "open": 1}
_PHASES: tuple[Literal["close", "open"], ...] = ("close", "open")
_HHMMSS_RE = re.compile(r"^\d{6}$")
_PROGRAM_NUMERIC_FIELDS: tuple[str, ...] = (
    "dfrt_trde_sel",
    "dfrt_trde_buy",
    "dfrt_trde_netprps",
    "ndiffpro_trde_sel",
    "ndiffpro_trde_buy",
    "ndiffpro_trde_netprps",
    "dfrt_trde_sell_qty",
    "dfrt_trde_buy_qty",
    "dfrt_trde_netprps_qty",
    "ndiffpro_trde_sell_qty",
    "ndiffpro_trde_buy_qty",
    "ndiffpro_trde_netprps_qty",
    "all_sel",
    "all_buy",
    "all_netprps",
    "kospi200",
    "basis",
)
_EXPECTED_INDEX_COLUMNS: tuple[str, ...] = (
    "upcode",
    "phase",
    "chetime",
    "is_final",
    "jisu",
    "change",
    "sign",
    "volume",
    "volcha",
    "diff",
    "observed_at",
    "run_id",
)
_PROGRAM_COLUMNS: tuple[str, ...] = (
    "market_code",
    "exchange",
    "cntr_tm",
    *_PROGRAM_NUMERIC_FIELDS,
    "observed_at",
    "run_id",
)


def _now() -> datetime:
    return datetime.now(SEOUL)


def _at_hhmmss(trading_day: date, hhmmss: str) -> datetime:
    return datetime(
        trading_day.year,
        trading_day.month,
        trading_day.day,
        int(hhmmss[0:2]),
        int(hhmmss[2:4]),
        int(hhmmss[4:6]),
        tzinfo=SEOUL,
    )


def _redacted_reason(exc: BaseException) -> str:
    return redact_for_egress(type(exc).__name__) or "vendor_failure"


def _skip(snapshot_date: str, reason: str) -> None:
    record_run_outcome(_JOB, RUN_OUTCOME_SKIPPED, run_date=snapshot_date, reason=reason)
    logger.info("[DATA] stage=market_context status=SKIP reason=%s date=%s", reason, snapshot_date)


def parse_signed(raw: Any) -> float | None:
    """Parse a Kiwoom signed numeric, where ``--`` marks a negative value.

    Args:
        raw: Vendor string such as ``"--177294"``, ``"+2288373"`` or ``"1,234"``; None is accepted.

    Returns:
        The signed float, or None for empty, non-numeric or non-finite input.
    """
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "")
    negative = False
    if text.startswith("--"):
        negative, text = True, text[2:]
    elif text[:1] in ("+", "-"):
        negative, text = text[0] == "-", text[1:]
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return -value if negative else value


def expected_index_rows(
    upcode: str,
    phase: Literal["open", "close"],
    body: Mapping[str, Any],
    *,
    observed_at: datetime,
    run_id: str,
) -> list[dict[str, Any]]:
    """Return one row per expected-index tick, marking the phase's closing row as final.

    Args:
        upcode: Index code of the request.
        phase: Phase requested from the vendor.
        body: Vendor t1485 body; ``t1485OutBlock1`` holds the path.
        observed_at: Aware time the response was received.
        run_id: Capture run identifier.

    Returns:
        One dict per vendor row; numeric fields that fail to parse are None.
    """
    rows: list[dict[str, Any]] = []
    for item in body.get("t1485OutBlock1") or []:
        raw_time = str(item.get("chetime", "") or "").strip()
        is_time = _HHMMSS_RE.fullmatch(raw_time) is not None
        rows.append(
            {
                "upcode": upcode,
                "phase": phase,
                "chetime": raw_time if is_time else None,
                "is_final": not is_time,
                "jisu": parse_signed(item.get("jisu")),
                "change": parse_signed(item.get("change")),
                "sign": str(item.get("sign", "") or "") or None,
                "volume": parse_signed(item.get("volume")),
                "volcha": parse_signed(item.get("volcha")),
                "diff": parse_signed(item.get("diff")),
                "observed_at": observed_at,
                "run_id": run_id,
            }
        )
    return rows


def program_rows(
    market_code: str,
    exchange: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    observed_at: datetime,
    run_id: str,
) -> list[dict[str, Any]]:
    """Return deduplicated program-trading minute rows in ascending ``cntr_tm`` order.

    Args:
        market_code: Program market code (mrkt_tp).
        exchange: Venue selector (stex_tp).
        rows: Concatenated ``prm_trde_trnsn`` rows; pages may overlap.
        observed_at: Aware time the series was observed.
        run_id: Capture run identifier.

    Returns:
        One dict per distinct ``cntr_tm``, numeric fields parsed with ``parse_signed``.
    """
    by_time: dict[str, dict[str, Any]] = {}
    for item in rows:
        cntr_tm = str(item.get("cntr_tm", "") or "").strip()
        if not _HHMMSS_RE.fullmatch(cntr_tm) or cntr_tm in by_time:
            continue
        by_time[cntr_tm] = {
            "market_code": market_code,
            "exchange": exchange,
            "cntr_tm": cntr_tm,
            **{field: parse_signed(item.get(field)) for field in _PROGRAM_NUMERIC_FIELDS},
            "observed_at": observed_at,
            "run_id": run_id,
        }
    return [by_time[key] for key in sorted(by_time)]


def _ls_context(trading_day: date, run_id: str, upcode: str) -> CaptureContext:
    return CaptureContext(
        trading_date=trading_day,
        run_id=run_id,
        dataset=CaptureDataset.EXPECTED_INDEX_PATH,
        vendor="ls",
        endpoint=_LS_ENDPOINT,
        symbol=upcode,
        venue="KRX",
        session="regular",
        capture_reason=MARKET_CONTEXT_REASON,
        cohort_id=None,
        scheduled_at=None,
    )


def _kiwoom_context(trading_day: date, run_id: str, market_code: str) -> CaptureContext:
    return CaptureContext(
        trading_date=trading_day,
        run_id=run_id,
        dataset=CaptureDataset.MARKET_PROGRAM,
        vendor="kiwoom",
        endpoint=_KIWOOM_ENDPOINT,
        symbol=market_code,
        venue="KRX",
        session="regular",
        capture_reason=MARKET_CONTEXT_REASON,
        cohort_id=None,
        scheduled_at=None,
    )


def _entry(
    symbol: str,
    dataset: CaptureDataset,
    status: CaptureStatus,
    reason: str,
    rows: int,
    refs: Sequence[ArtifactRef],
    started: datetime | None,
    finished: datetime | None,
) -> CoverageEntry:
    return CoverageEntry(
        symbol=symbol,
        dataset=dataset,
        venue="KRX",
        session="regular",
        scheduled_at=None,
        status=status,
        rows=rows,
        first_event_time=started,
        last_event_time=finished,
        reason=reason,
        raw_refs=tuple(refs),
    )


async def run_market_context(
    snapshot_date: str,
    *,
    profile: CollectionSettings,
    store: CaptureStore,
    ls: Any,
    kiwoom: Any,
    now_fn: Callable[[], datetime] | None = None,
) -> CaptureManifest:
    """Capture the same-day expected-index paths and program-trading series after the close.

    Args:
        snapshot_date: ISO trading date of the capture.
        profile: Index codes, program markets, page budget and the request deadline.
        store: Owner-local capture store receiving raw responses, partitions and the manifest.
        ls: LS client exposing get_expected_index_path.
        kiwoom: Kiwoom client exposing get_program_trend_intraday.
        now_fn: Aware clock; None selects the KST wall clock.

    Returns:
        The published coverage manifest; COMPLETE only when every entry is complete.

    Raises:
        FileExistsError: A market-context partition for this date already exists.
        ValueError: snapshot_date is not an ISO date.
        OSError: Raw or partition persistence failed.
    """
    trading_day = date.fromisoformat(snapshot_date)
    for dataset in (EXPECTED_INDEX_DATASET, PROGRAM_DATASET):
        if research_partition_path(dataset, snapshot_date).exists():
            raise FileExistsError(f"market context already captured: {snapshot_date}")
    clock = now_fn or _now
    deadline = _at_hhmmss(trading_day, profile.COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS)
    run_id = f"market-context-{snapshot_date}-{uuid.uuid4().hex[:8]}"
    entries: list[CoverageEntry] = []
    index_frames: list[dict[str, Any]] = []
    program_frames: list[dict[str, Any]] = []

    index_legs = [(upcode, phase) for upcode in profile.COLLECTION_MARKET_CONTEXT_INDEX_CODES for phase in _PHASES]
    async with aiohttp.ClientSession() as session:
        for upcode, phase in index_legs:
            entry = await _index_leg(
                session,
                ls,
                store,
                trading_day=trading_day,
                run_id=run_id,
                upcode=upcode,
                phase=phase,
                deadline=deadline,
                clock=clock,
                out_rows=index_frames,
            )
            entries.append(entry)
        for market_code in profile.COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS:
            entry = await _program_leg(
                session,
                kiwoom,
                store,
                trading_day=trading_day,
                run_id=run_id,
                snapshot_date=snapshot_date,
                market_code=market_code,
                max_pages=profile.COLLECTION_MARKET_CONTEXT_PROGRAM_MAX_PAGES,
                deadline=deadline,
                clock=clock,
                out_rows=program_frames,
            )
            entries.append(entry)

    write_research_partition(
        pd.DataFrame(index_frames, columns=list(_EXPECTED_INDEX_COLUMNS)),
        EXPECTED_INDEX_DATASET,
        snapshot_date,
        overwrite=False,
    )
    write_research_partition(
        pd.DataFrame(program_frames, columns=list(_PROGRAM_COLUMNS)),
        PROGRAM_DATASET,
        snapshot_date,
        overwrite=False,
    )

    status = (
        CaptureStatus.COMPLETE if all(entry.status in GOOD_ENTRY_STATES for entry in entries) else CaptureStatus.PARTIAL
    )
    manifest = CaptureManifest(
        schema_version=1,
        context=CaptureContext(
            trading_date=trading_day,
            run_id=run_id,
            dataset=CaptureDataset.EXPECTED_INDEX_PATH,
            vendor="owner",
            endpoint=_MANIFEST_ENDPOINT,
            symbol=None,
            venue="owner-local",
            session="regular",
            capture_reason=MARKET_CONTEXT_REASON,
            cohort_id=None,
            scheduled_at=None,
        ),
        cohort=None,
        completed_at=clock(),
        entries=tuple(entries),
        artifacts=tuple(ref for entry in entries for ref in entry.raw_refs),
        status=status,
    )
    store.publish_manifest(manifest)
    logger.info(
        "[DATA] stage=market_context status=%s date=%s entries=%d",
        status.value,
        snapshot_date,
        len(entries),
    )
    return manifest


async def _index_leg(
    session: aiohttp.ClientSession,
    ls: Any,
    store: CaptureStore,
    *,
    trading_day: date,
    run_id: str,
    upcode: str,
    phase: Literal["open", "close"],
    deadline: datetime,
    clock: Callable[[], datetime],
    out_rows: list[dict[str, Any]],
) -> CoverageEntry:
    dataset = CaptureDataset.EXPECTED_INDEX_PATH
    if clock() >= deadline:
        return _entry(upcode, dataset, CaptureStatus.PARTIAL, "deadline", 0, (), None, None)
    started = clock()
    try:
        body = await ls.get_expected_index_path(session, upcode, phase)
    except Exception as exc:
        return _entry(upcode, dataset, CaptureStatus.FAILED, _redacted_reason(exc), 0, (), started, clock())
    received = clock()
    succeeded = str(body.get("rsp_cd", "")) == _LS_OK_RSP_CD
    ref = store.append_response(
        CapturedResponse(
            context=_ls_context(trading_day, run_id, upcode),
            request_started_at=started,
            received_at=received,
            payload=dict(body),
            status=CaptureStatus.COMPLETE if succeeded else CaptureStatus.FAILED,
            source_timestamp=None,
            source_published_at=None,
            page_index=_PHASE_SEQUENCE[phase],
            attempt_index=0,
            continuation={},
            error_type=None,
        )
    )
    rows = expected_index_rows(upcode, phase, body, observed_at=received, run_id=run_id) if succeeded else []
    if not succeeded or not rows:
        reason = "vendor_failure" if not succeeded else "no_rows"
        return _entry(upcode, dataset, CaptureStatus.FAILED, reason, 0, (ref,), started, received)
    out_rows.extend(rows)
    return _entry(upcode, dataset, CaptureStatus.COMPLETE, MARKET_CONTEXT_REASON, len(rows), (ref,), started, received)


async def _program_leg(
    session: aiohttp.ClientSession,
    kiwoom: Any,
    store: CaptureStore,
    *,
    trading_day: date,
    run_id: str,
    snapshot_date: str,
    market_code: str,
    max_pages: int,
    deadline: datetime,
    clock: Callable[[], datetime],
    out_rows: list[dict[str, Any]],
) -> CoverageEntry:
    dataset = CaptureDataset.MARKET_PROGRAM
    if clock() >= deadline:
        return _entry(market_code, dataset, CaptureStatus.PARTIAL, "deadline", 0, (), None, None)
    refs: list[ArtifactRef] = []

    def _persist_page(
        payload: BrokerPayload | None,
        metadata: Mapping[str, str],
        started: datetime,
        received: datetime,
        page_index: int,
        attempt_index: int,
    ) -> None:
        succeeded = isinstance(payload, dict) and payload.get("return_code") == 0
        refs.append(
            store.append_response(
                CapturedResponse(
                    context=_kiwoom_context(trading_day, run_id, market_code),
                    request_started_at=started,
                    received_at=received,
                    payload=payload,
                    status=CaptureStatus.COMPLETE if succeeded else CaptureStatus.FAILED,
                    source_timestamp=None,
                    source_published_at=None,
                    page_index=page_index,
                    attempt_index=attempt_index,
                    continuation=dict(metadata),
                    error_type=None,
                )
            )
        )

    started = clock()
    try:
        rows = await kiwoom.get_program_trend_intraday(
            session,
            trading_date=snapshot_date,
            market_code=market_code,
            exchange=_KIWOOM_EXCHANGE,
            max_pages=max_pages,
            on_page=_persist_page,
        )
    except Exception as exc:
        return _entry(market_code, dataset, CaptureStatus.FAILED, _redacted_reason(exc), 0, refs, started, clock())
    finished = clock()
    parsed = program_rows(market_code, _KIWOOM_EXCHANGE, rows, observed_at=finished, run_id=run_id)
    if not parsed:
        return _entry(market_code, dataset, CaptureStatus.FAILED, "no_rows", 0, refs, started, finished)
    out_rows.extend(parsed)
    return _entry(market_code, dataset, CaptureStatus.COMPLETE, MARKET_CONTEXT_REASON, len(parsed), refs, started, finished)


async def _execute(snapshot_date: str, profile: CollectionSettings) -> CaptureManifest:
    from src.api.kiwoom.client import KiwoomApiClient
    from src.api.ls.client import LsApiClient

    return await run_market_context(
        snapshot_date,
        profile=profile,
        store=CaptureStore(resolve_capture_root(profile)),
        ls=LsApiClient(),
        kiwoom=KiwoomApiClient(),
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry: ``python -m src.daily.market_context [--date YYYY-MM-DD]``."""
    parser = argparse.ArgumentParser(description="KCA same-day market context capture (research, no orders)")
    parser.add_argument("--date", default=None)
    args = parser.parse_args(argv)
    profile = CollectionSettings()
    snapshot_date = args.date or _now().date().isoformat()
    session_day = resolve_session_day(date.fromisoformat(snapshot_date), overrides=profile.COLLECTION_SESSION_OVERRIDES)
    if session_day.kind is SessionKind.CLOSED:
        _skip(snapshot_date, "non_trading_day")
        return
    if session_day.kind is SessionKind.SHIFTED:
        _skip(snapshot_date, "session_shifted")
        return
    if session_day.kind is SessionKind.UNKNOWN or session_day.clock is None:
        _skip(snapshot_date, "session_unknown")
        return
    if any(research_partition_path(dataset, snapshot_date).exists() for dataset in (EXPECTED_INDEX_DATASET, PROGRAM_DATASET)):
        _skip(snapshot_date, "already_captured")
        return
    try:
        manifest = asyncio.run(_execute(snapshot_date, profile))
    except FileExistsError:
        _skip(snapshot_date, "already_captured")
        return
    except (RuntimeError, ValueError, OSError) as exc:
        reason = redact_for_egress(str(exc)) or type(exc).__name__
        logger.warning("[DATA] stage=market_context status=FAILED reason=%s date=%s", reason, snapshot_date)
        record_run_outcome(_JOB, RUN_OUTCOME_DEGRADED, run_date=snapshot_date, reason=reason)
        return
    metrics = {
        "entries": len(manifest.entries),
        "complete": sum(1 for entry in manifest.entries if entry.status == CaptureStatus.COMPLETE),
        "partial": sum(1 for entry in manifest.entries if entry.status == CaptureStatus.PARTIAL),
        "failed": sum(1 for entry in manifest.entries if entry.status == CaptureStatus.FAILED),
    }
    if manifest.status == CaptureStatus.COMPLETE:
        record_run_outcome(_JOB, RUN_OUTCOME_OK, run_date=snapshot_date, metrics=metrics)
    else:
        record_run_outcome(_JOB, RUN_OUTCOME_DEGRADED, run_date=snapshot_date, reason="partial", metrics=metrics)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
