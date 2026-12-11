"""Broker security classification captured in shadow mode and compared with the KRX classification (no orders, no panel writes)."""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, datetime
from functools import partial
from typing import Any, Final

import aiohttp
import pandas as pd

from src.api.ls.client import LsApiClient
from src.data.capture_contracts import (
    SEOUL,
    CaptureContext,
    CaptureDataset,
    CapturedResponse,
    CaptureStatus,
)
from src.data.capture_store import CaptureStore
from src.data.capture_store import resolve_capture_root as _capture_root
from src.data.research_store import (
    read_research_partition,
    research_partition_path,
    write_research_partition,
)
from src.data.session_calendar import SessionKind, resolve_session_day
from src.tools.run_outcome import RUN_OUTCOME_DEGRADED, RUN_OUTCOME_OK, RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

BROKER_CLASSIFICATION_DATASET: Final = "broker_classification"
BROKER_CLASSIFICATION_COMPARE_DATASET: Final = "broker_classification_compare"
T1404_MAX_PAGES: Final = 10
COMMON_SHARE_CODE_SUFFIX: Final = "0"

_JOB: Final = "broker_classification"
_LS_VENDOR: Final = "ls"
_MASTER_ENDPOINT: Final = "t8436"
_DESIGNATION_ENDPOINT: Final = "t1404"
_CAPTURE_REASON: Final = "broker-classification"
_MARKETS: Final[Mapping[str, str]] = {"1": "KOSPI", "2": "KOSDAQ"}
_KOSDAQ_GUBUN: Final = "2"
_ADMIN_CHECK: Final = "1"
_CAUTION_CHECK: Final = "4"
_COMPARE_LIST_LIMIT: Final = 20
_VENDOR_FAILURES = (RuntimeError, ValueError, aiohttp.ClientError, TimeoutError)

BROKER_CLASSIFICATION_COLUMNS: Final[tuple[str, ...]] = (
    "date",
    "symbol",
    "market",
    "security_group_code",
    "spac",
    "etf_code",
    "is_common_code",
    "designated_admin",
    "designated_caution",
    "is_screenable",
    "run_id",
    "received_at",
)


def _now() -> datetime:
    return datetime.now(SEOUL)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def derive_broker_classification(
    trading_day: date,
    master: Sequence[Mapping[str, Any]],
    admin: Collection[str],
    caution: Collection[str],
    *,
    run_id: str,
    received_at: datetime,
) -> pd.DataFrame:
    """Derive the broker-side screenability verdict for every KOSPI and KOSDAQ issue in the master.

    Args:
        trading_day: Trading date stamped on every row.
        master: t8436 rows; rows whose gubun is not 1 or 2 are ignored.
        admin: KOSDAQ symbols designated administrative (t1404 check 1).
        caution: KOSDAQ symbols under investment-caution alert (t1404 check 4).
        run_id: Capture run identifier.
        received_at: Wall-clock time the vendor responses were received, captured by the caller.

    Returns:
        Frame with BROKER_CLASSIFICATION_COLUMNS, one row per kept master row. ETFs and other non-common
        codes are kept with is_screenable False.

    Raises:
        ValueError: A symbol repeats among the kept master rows.
    """
    admin_set = frozenset(_text(s) for s in admin)
    caution_set = frozenset(_text(s) for s in caution)
    day = pd.Timestamp(trading_day).normalize()
    records: list[dict[str, Any]] = []
    for row in master:
        gubun = _text(row.get("gubun"))
        if gubun not in _MARKETS:
            continue
        symbol = _text(row.get("shcode"))
        is_kosdaq = gubun == _KOSDAQ_GUBUN
        group = _text(row.get("bu12gubun"))
        spac = _text(row.get("spac_gubun")) == "Y"
        etf = _text(row.get("etfgubun"))
        is_common = symbol.endswith(COMMON_SHARE_CODE_SUFFIX)
        designated_admin = is_kosdaq and symbol in admin_set
        designated_caution = is_kosdaq and symbol in caution_set
        screenable = (
            group == "01"
            and not spac
            and etf == "0"
            and is_common
            and not (designated_admin or designated_caution)
        )
        records.append(
            {
                "date": day,
                "symbol": symbol,
                "market": _MARKETS[gubun],
                "security_group_code": group,
                "spac": spac,
                "etf_code": etf,
                "is_common_code": is_common,
                "designated_admin": designated_admin,
                "designated_caution": designated_caution,
                "is_screenable": screenable,
                "run_id": run_id,
                "received_at": received_at,
            }
        )
    duplicates = len(records) - len({r["symbol"] for r in records})
    if duplicates:
        raise ValueError(f"broker classification repeats {duplicates} symbols on {day.date()}")
    frame = pd.DataFrame.from_records(records, columns=list(BROKER_CLASSIFICATION_COLUMNS))
    for column in ("spac", "is_common_code", "designated_admin", "designated_caution", "is_screenable"):
        frame[column] = frame[column].astype(bool)
    return frame


def compare_classification(trading_day: date, krx_rows: pd.DataFrame) -> dict[str, Any] | None:
    """Compare one KRX-normalized day with the stored broker partition and publish the comparison once.

    Args:
        trading_day: Trading date of krx_rows.
        krx_rows: Output of normalize_security_classification for that day (symbol, is_screenable).

    Returns:
        Summary dict, or None when the broker partition is absent or the compare partition already exists.
        Disagreement never raises; it is evidence.
    """
    iso = trading_day.isoformat()
    if not research_partition_path(BROKER_CLASSIFICATION_DATASET, iso).exists():
        return None
    if research_partition_path(BROKER_CLASSIFICATION_COMPARE_DATASET, iso).exists():
        return None
    broker = read_research_partition(BROKER_CLASSIFICATION_DATASET, iso)
    broker_flags = {
        str(symbol): bool(flag)
        for symbol, flag in zip(broker["symbol"], broker["is_screenable"], strict=True)
    }
    krx_flags = {
        str(symbol): bool(flag)
        for symbol, flag in zip(krx_rows["symbol"], krx_rows["is_screenable"], strict=True)
    }
    union = sorted(set(krx_flags) | set(broker_flags))
    records: list[dict[str, Any]] = []
    for symbol in union:
        in_krx = symbol in krx_flags
        in_broker = symbol in broker_flags
        krx_screenable = in_krx and krx_flags[symbol]
        broker_screenable = in_broker and broker_flags[symbol]
        records.append(
            {
                "date": pd.Timestamp(trading_day),
                "symbol": symbol,
                "in_krx": in_krx,
                "in_broker": in_broker,
                "krx_screenable": krx_screenable,
                "broker_screenable": broker_screenable,
                "agree": krx_screenable == broker_screenable,
            }
        )
    frame = pd.DataFrame.from_records(
        records,
        columns=["date", "symbol", "in_krx", "in_broker", "krx_screenable", "broker_screenable", "agree"],
    )
    krx_only = [r["symbol"] for r in records if r["krx_screenable"] and not r["broker_screenable"]]
    broker_only = [r["symbol"] for r in records if r["broker_screenable"] and not r["krx_screenable"]]
    summary: dict[str, Any] = {
        "n_krx": len(krx_flags),
        "n_broker": len(broker_flags),
        "screenable_krx": sum(1 for v in krx_flags.values() if v),
        "screenable_broker": sum(1 for v in broker_flags.values() if v),
        "agree_rate": (sum(r["agree"] for r in records) / len(records)) if records else None,
        "krx_only_screenable": krx_only[:_COMPARE_LIST_LIMIT],
        "broker_only_screenable": broker_only[:_COMPARE_LIST_LIMIT],
    }
    write_research_partition(frame, BROKER_CLASSIFICATION_COMPARE_DATASET, iso, overwrite=False)
    logger.info(
        "[DATA] stage=broker_classification_compare date=%s agree=%s krx_only=%d broker_only=%d",
        iso,
        summary["agree_rate"],
        len(krx_only),
        len(broker_only),
    )
    return summary


def _persist(
    store: CaptureStore,
    *,
    trading_day: date,
    run_id: str,
    endpoint: str,
    started: datetime,
    received: datetime,
    payload: dict[str, Any],
) -> None:
    store.append_response(
        CapturedResponse(
            context=CaptureContext(
                trading_date=trading_day,
                run_id=run_id,
                dataset=CaptureDataset.PRICE,
                vendor=_LS_VENDOR,
                endpoint=endpoint,
                symbol=None,
                venue="KRX",
                session="regular",
                capture_reason=_CAPTURE_REASON,
                cohort_id=None,
                scheduled_at=None,
            ),
            request_started_at=started,
            received_at=received,
            payload=payload,
            status=CaptureStatus.COMPLETE,
            source_timestamp=None,
            source_published_at=None,
            page_index=0,
            attempt_index=0,
            continuation={},
            error_type=None,
        )
    )


async def run_broker_classification(
    *,
    now: datetime | None = None,
    ls: Any | None = None,
    on_outcome: Callable[..., Any] | None = None,
) -> int:
    """Capture the broker security classification for one session day and publish it atomically.

    Args:
        now: Aware instant of the run; None selects the KST wall clock.
        ls: LS client; None builds one.
        on_outcome: Run outcome recorder.

    Returns:
        0 when published or skipped on a non-trading day, 1 when any vendor call failed (nothing is written).

    Raises:
        OSError: Raw capture or partition persistence failed.
    """
    moment = _now() if now is None else (now if now.tzinfo is not None else now.replace(tzinfo=SEOUL))
    moment = moment.astimezone(SEOUL)
    today = moment.date()
    run_date = today.isoformat()
    day = resolve_session_day(today)

    if day.kind not in (SessionKind.STANDARD, SessionKind.SHIFTED):
        logger.info("[DATA] stage=broker_classification status=SKIPPED reason=non_trading_day date=%s", run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_SKIPPED, run_date=run_date, reason="non_trading_day")
        return 0

    run_id = f"broker-classification-{run_date}-{uuid.uuid4().hex[:8]}"
    store = CaptureStore(_capture_root())
    ls_client = LsApiClient() if ls is None else ls
    try:
        async with aiohttp.ClientSession() as session:
            started = _now()
            master = await ls_client.get_stock_master(session)
            received = _now()
            _persist(
                store,
                trading_day=day.trading_date,
                run_id=run_id,
                endpoint=_MASTER_ENDPOINT,
                started=started,
                received=received,
                payload={"t8436OutBlock": master},
            )
            if not any(_text(r.get("gubun")) in _MARKETS for r in master):
                raise RuntimeError("LS t8436 returned no KOSPI or KOSDAQ rows")
            designations: dict[str, list[str]] = {}
            for check in (_ADMIN_CHECK, _CAUTION_CHECK):
                started = _now()
                rows = await ls_client.get_designated_issues(
                    session,
                    market=_KOSDAQ_GUBUN,
                    check=check,
                    max_pages=T1404_MAX_PAGES,
                )
                received = _now()
                _persist(
                    store,
                    trading_day=day.trading_date,
                    run_id=run_id,
                    # One artifact per jongchk: both lists share run_id and page 0, so the endpoint must differ.
                    endpoint=f"{_DESIGNATION_ENDPOINT}-jongchk{check}",
                    started=started,
                    received=received,
                    payload={"t1404OutBlock1": rows, "jongchk": check},
                )
                designations[check] = [_text(r.get("shcode")) for r in rows]
    except _VENDOR_FAILURES as exc:
        reason = f"vendor_error:{type(exc).__name__}"
        logger.error("[DATA] stage=broker_classification status=FAILED reason=%s date=%s", reason, run_date)
        if on_outcome is not None:
            on_outcome(RUN_OUTCOME_DEGRADED, run_date=run_date, reason=reason)
        return 1

    frame = derive_broker_classification(
        day.trading_date,
        master,
        designations[_ADMIN_CHECK],
        designations[_CAUTION_CHECK],
        run_id=run_id,
        received_at=_now(),
    )
    write_research_partition(frame, BROKER_CLASSIFICATION_DATASET, run_date, overwrite=True)

    screenable = int(frame["is_screenable"].sum())
    admin_rows = int(frame["designated_admin"].sum())
    caution_rows = int(frame["designated_caution"].sum())
    metrics: dict[str, Any] = {
        "rows": len(frame),
        "screenable": screenable,
        "admin_rows": admin_rows,
        "caution_rows": caution_rows,
    }
    logger.info(
        "[DATA] stage=broker_classification status=OK date=%s rows=%d screenable=%d admin=%d caution=%d",
        run_date,
        len(frame),
        screenable,
        admin_rows,
        caution_rows,
    )
    if on_outcome is not None:
        on_outcome(RUN_OUTCOME_OK, run_date=run_date, reason="", metrics=metrics)
    return 0


def main() -> None:
    """CLI entry: ``python -m src.daily.broker_classification``; exits 1 when a vendor call failed."""
    rc = asyncio.run(run_broker_classification(on_outcome=partial(record_run_outcome, _JOB)))
    if rc:
        sys.exit(rc)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
