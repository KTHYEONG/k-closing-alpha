"""Acquisition limits for optional research work (CollectionSettings)."""

from __future__ import annotations

import json
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import NoDecode

from src.backfill.intraday.blackout import parse_blackout_windows
from src.config._env import EnvSettings
from src.config.market_session import (
    KIWOOM_TAPE_DEPTH_DAYS,
    NXT_AFTERMARKET_HOUR_CEIL,
    NXT_AFTERMARKET_HOUR_FLOOR,
    NXT_PREMARKET_HOUR_CEIL,
    NXT_PREMARKET_HOUR_FLOOR,
    VERIFIED_CHART_ROUTES,
)
from src.data.capture_contracts import SessionClock


def _hhmmss_plus_seconds(hhmmss: str, seconds: int) -> str:
    total = int(hhmmss[0:2]) * 3600 + int(hhmmss[2:4]) * 60 + int(hhmmss[4:6]) + seconds
    return f"{total // 3600:02d}{total % 3600 // 60:02d}{total % 60:02d}"


class CollectionSettings(EnvSettings):
    """Define acquisition limits independently of trading selection thresholds.

    These settings bound optional research work; they must never silently reduce
    the all-candidate baseline or change a deployed model's mandatory inputs.

    Attributes:
        COLLECTION_ROOT: Optional owner-local override, default None; resolved beneath HISTORY_DIR/capture.
        COLLECTION_RESEARCH_SLOTS: Explicit research key slots, default empty.
        COLLECTION_AUCTION_HANDOFF_SLOTS: Non-leading decision-shard slots lent to auction research after
            the decision manifest exists, default empty (off).
        COLLECTION_ALTDATA_EXTRA_SLOTS: Extra KIS data slots for alt-data fan-out, default empty.
        COLLECTION_COHORT_DECLARATION_RETAIN_DAYS: Calendar days of early cohort declarations kept, default 40.
        COLLECTION_AUCTION_INPUT_WAIT_SECONDS: Longest wait for the closing cohort and research roster before the
            closing capture starts, default 35; the wait never extends past the round-0 start minus 5 seconds.
        COLLECTION_AUCTION_INTERVAL_SECONDS: Closing sweep interval, default 60.
        COLLECTION_AUCTION_CAPACITY_UTILIZATION: Share of the per-key request budget a closing round plans for,
            default 0.85 (headroom against the measured ~33 of 36 req/s).
        COLLECTION_REQUEST_TIMEOUT_SECONDS: Total call timeout, default 5.0.
        COLLECTION_CONCURRENCY_PER_KEY: In-flight limit, default 8.
        COLLECTION_ARCHIVE_PUBLISH_ROWS: Buffered rows per archive publisher before a partition flush,
            default 2000000.
        COLLECTION_CHART_MAX_PAGES: Normal page budget, default 30.
        COLLECTION_TICK_REPAIR_MAX_PAGES: Explicit total repair budget, default 1000.
            Measured worst case is ~390 pages (a ~350k-tick symbol on 2026-09-30) and
            the tail is unbounded, so this is a runaway guard with ~2.5x headroom; an
            exhausted budget is recorded as PARTIAL and surfaced by the tick audit.
        COLLECTION_ARROW_BATCH_ROWS: Bounded rewrite batch size, default 65536.
        COLLECTION_MAX_RSS_MIB: Measured batch-worker acceptance ceiling, default 1024.
        COLLECTION_ALTDATA_LOOKBACK_DAYS: Rolling re-observation window, default 30.
        COLLECTION_VERIFIED_CHART_ROUTES: Vendor chart-to-venue mapping,
            default market_session.VERIFIED_CHART_ROUTES; an env value replaces it wholesale.
        COLLECTION_BACKFILL_SLOTS: Explicit backfill key slots, default empty.
        COLLECTION_BACKFILL_MIN_CHANGE_RATIO: Entry-day reconstruction threshold; unset resolves to the
            private strategy store's universe chg_min at the backfill call site, so collection services never load the store.
        COLLECTION_KIS_MINUTE_RETENTION_DAYS: KIS minute history window, default 365.
        HISTORY_EVICTION_ENABLED: Evict offsite-verified history partitions behind tombstones, default True.
        HISTORY_EVICTION_BARS_RETENTION_DAYS: Local retention of intraday/1m and 1m_kis_adjusted partitions, default 400.
        HISTORY_EVICTION_TICKS_RETENTION_DAYS: Local retention of intraday/ticks partitions, default 40.
        HISTORY_EVICTION_SAMEDAY_RETENTION_DAYS: Local retention of orderbook, auction_path and research partitions, default 40.
        HISTORY_EVICTION_MAX_FILES_PER_RUN: Eviction cap per prune run, default 400.
        COLLECTION_BACKFILL_STOP_HHMMSS: KST wall time after which no new task starts, default 065000.
        COLLECTION_EXTENDED_EXHAUSTED_DAILY_MAX: Audit WARN threshold on newly EXHAUSTED keys, default 100.
        COLLECTION_EXTENDED_EXHAUSTED_AUDIT_CUTOFF_HHMMSS: KST wall time bounding the audit window, default 230000.
        COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO: Lower EOD chg bound of the fetch superset, default -1.0
            (direction-free: research reconstructs 15:20 state for every liquid name; still contains training chg_min).
        COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO: Exclusive upper EOD chg bound of the fetch superset, default 1.0
            (above the +-30% daily limit, so no listed name is excluded; still contains training chg_max).
        COLLECTION_PIT_BACKFILL_MIN_TRADE_VALUE_100M: EOD trade-value floor in 100M KRW, default 100.0; cumulative
            value is monotone to the close, so EOD >= floor is necessary for 15:20 >= floor (no margin).
        COLLECTION_PIT_BACKFILL_MIN_MARKET_CAP_100M: EOD market-cap floor in 100M KRW, default 495.0 (a 1% band below
            the training screen's market-cap floor).
        COLLECTION_PIT_BACKFILL_COMMON_STOCK_ONLY: Restrict the fetch superset to common-stock codes (last char '0',
            not starting '9'), default False because the training screens admit other classes (~2% of U0 rows).
        COLLECTION_OPEN_CONFIRM_SECONDS: Opening confirmation budget, default 180.
        COLLECTION_SESSION_OVERRIDES: Operator emergency session clocks resolved by src.data.session_calendar.resolve_session_day; not a second calendar.
        COLLECTION_AFTERMARKET_BOOK_SLOTS: Explicit aftermarket book key slots, default empty.
        COLLECTION_AFTERMARKET_BOOK_DENSE_SECONDS: Dense aftermarket book spacing, default 60.
        COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES: Full-cohort sweep instants, default eleven evening times.
        COLLECTION_AFTERMARKET_BOOK_FLUSH_ROUNDS: Rounds buffered before a normalized flush, default 15.
        COLLECTION_AFTERMARKET_L1_SUPPLEMENT_BUDGET_SECONDS: LS L1 supplement fetch budget after the NXT ceil, default 900.
        COLLECTION_PREMARKET_BOOK_SLOTS: Explicit premarket book key slots, default ("4").
        COLLECTION_PREMARKET_BOOK_DENSE_SECONDS: Dense premarket book spacing, default 60.
        COLLECTION_PREMARKET_BOOK_SPARSE_TIMES: HHMMSS full-cohort sweep instants inside the NXT premarket window,
            default 080100, 082000, 083500, 084500.
        COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS: Duration of one sparse sweep, default 150.
        COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS: HHMMSS-HHMMSS windows with no premarket book request, default 083930-084130.
        COLLECTION_TRANSPORT_RETRIES: Extra tries after a transient transport error, default 2.
        COLLECTION_TRANSPORT_BACKOFF_SECONDS: Delay before the first retry, doubled per retry, default 3.0.
        COLLECTION_TICK_VENDOR_RETRIES: Extra passes after a transient Kiwoom tick body or transport failure, default 3; 0 disables;
            also the per-walk page retry budget of the Kiwoom tape walk.
        COLLECTION_KIWOOM_TRANSIENT_RETURN_CODES: Kiwoom body return codes treated as transient, default (6, 7)
            (6 = [3003] -995 internal getConnection, 7 = [1631] server error); empty disables the retry.
        COLLECTION_TAPE_FLUSH_ROWS: Tape publisher row bound before a partition flush, default 2000000.
        COLLECTION_TAPE_MIN_FREE_GIB: Free-disk floor (GiB) below which tape jobs stop starting walks, default 25.
        COLLECTION_TAPE_LOOKBACK_DAYS: Daily sweep re-check window in days, default 25 (below KIWOOM_TAPE_DEPTH_DAYS).
        COLLECTION_TAPE_MAX_PAGES: Page guard for one tape walk (history backfill/sweep), default 12000. A walk cannot
            seek, so reaching the oldest tape day of a heavy symbol needs ~22 days x its daily pages; same-day repair keeps
            COLLECTION_TICK_REPAIR_MAX_PAGES.
        COLLECTION_TOSS_BACKFILL_CONCURRENCY: In-flight Toss symbol-days per date, default 8.
        COLLECTION_TOSS_BASIS_VOLUME_RATIO_MIN: Lower gate bound on cumulative/EOD volume, default 0.90.
        COLLECTION_TOSS_BASIS_VOLUME_TOLERANCE: Upper gate slack above 1.0, default 1e-9.
        COLLECTION_TOSS_RETENTION_REFERENCE_SYMBOL: Liquid symbol used by the retention-floor probe, default 005930.
        COLLECTION_TOSS_OUTAGE_FAILURE_SHARE: Per-date share of transport/vendor/empty-page failures treated as an outage, default 0.5.
        COLLECTION_TOSS_OUTAGE_MIN_SAMPLE: Minimum attempted symbols of a date before the outage share applies, default 5
            (a tiny resumed date must not wedge the run on one deterministic per-symbol failure).
        COLLECTION_TOSS_USABLE_FROM_DATE: First trading date whose Toss volumes are trusted, default 2023-01-02. Measured
            2026-10-04: before 2022-12 Toss 1m volumes are unrelated to EOD (005930 cumulative/EOD 0.005-0.03, 035420
            0.6-6.5); from 2022-12-14 on they match (0.94-1.00). The volume gate rejects most such days but an accidental
            ratio inside the gate window would be accepted, so the era is excluded by date.
        COLLECTION_TOSS_BACKFILL_BLACKOUT_WINDOWS: HHMM-HHMM KST weekday windows in which no new date starts,
            default 0850-0940 and 1510-1550.
        COLLECTION_TAPE_UNRECOVERABLE_MIN_ATTEMPTS: Consecutive uncertifiable tape outcomes on distinct run dates
            before a need is terminal, default 3.
        COLLECTION_TAPE_TERMINALIZE_MAX_SHARE: Max share of one sweep's attempted needs that may become terminal
            in a run, default 0.10.
        COLLECTION_RESEARCH_ROSTER_MIN_TRADE_VALUE_100M: Roster trade-value floor in 100M KRW, default 100.0.
        COLLECTION_RESEARCH_ROSTER_MIN_MARKET_CAP_100M: Roster estimated market-cap floor in 100M KRW, default 500.0.
        COLLECTION_RESEARCH_ROSTER_MAX_PAGES: Ranking page budget (100 rows per page), default 6.
        COLLECTION_RESEARCH_ROSTER_MAX_MEMBERS: Roster capacity cap, default 400.
        COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS: No new snapshot request starts at or after this
            KST wall time, default 153900; must precede the 15:40 aftermarket start.
        COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY: In-flight symbol limit for the snapshot, default 4.

    Raises:
        ValueError: Invalid limits, duplicate slots, or handoff slots overlapping research slots.
    """

    COLLECTION_ROOT: Path | None = Field(default=None)
    COLLECTION_RESEARCH_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=())
    COLLECTION_AUCTION_HANDOFF_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=())
    COLLECTION_ALTDATA_EXTRA_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=())
    COLLECTION_COHORT_DECLARATION_RETAIN_DAYS: int = Field(default=40, gt=0)
    COLLECTION_AUCTION_INPUT_WAIT_SECONDS: int = Field(default=35, ge=0)
    COLLECTION_AUCTION_INTERVAL_SECONDS: int = Field(default=60, gt=0)
    COLLECTION_AUCTION_CAPACITY_UTILIZATION: float = Field(default=0.85, gt=0, le=1, allow_inf_nan=False)
    COLLECTION_REQUEST_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    COLLECTION_CONCURRENCY_PER_KEY: int = Field(default=8, gt=0)
    COLLECTION_ARCHIVE_PUBLISH_ROWS: int = Field(default=2_000_000, gt=0)
    """Buffered rows per archive publisher before a partition flush.

    Each flush streams and rewrites the whole day partition, so flushing by symbol count
    made rewrites grow with symbols squared. A row bound keeps the rewrite count about
    total_rows / bound and the buffered memory bounded.
    """
    COLLECTION_CHART_MAX_PAGES: int = Field(default=30, gt=0)
    COLLECTION_TICK_REPAIR_MAX_PAGES: int = Field(default=1000, gt=0)
    COLLECTION_TICK_ROWS_PER_PAGE: int = Field(default=900, gt=0)
    COLLECTION_TICK_RESUME_MARGIN_PAGES: int = Field(default=5, ge=0)
    COLLECTION_TAPE_FLUSH_ROWS: int = Field(default=2_000_000, gt=0)
    COLLECTION_TAPE_MIN_FREE_GIB: int = Field(default=25, gt=0)
    COLLECTION_TAPE_LOOKBACK_DAYS: int = Field(default=25, gt=0, le=KIWOOM_TAPE_DEPTH_DAYS)
    COLLECTION_TAPE_UNRECOVERABLE_MIN_ATTEMPTS: int = Field(default=3, ge=2)
    COLLECTION_TAPE_TERMINALIZE_MAX_SHARE: float = Field(default=0.10, gt=0, le=1, allow_inf_nan=False)
    COLLECTION_TAPE_MAX_PAGES: int = Field(default=12000, ge=1000, le=30000)
    COLLECTION_ARROW_BATCH_ROWS: int = Field(default=65536, gt=0)
    COLLECTION_MAX_RSS_MIB: int = Field(default=1024, gt=0)
    COLLECTION_ALTDATA_LOOKBACK_DAYS: int = Field(default=30, gt=0)
    COLLECTION_VERIFIED_CHART_ROUTES: dict[str, str] = Field(default_factory=lambda: dict(VERIFIED_CHART_ROUTES))
    COLLECTION_BACKFILL_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=())
    COLLECTION_BACKFILL_MIN_CHANGE_RATIO: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    COLLECTION_KIS_MINUTE_RETENTION_DAYS: int = Field(default=365, gt=0)
    HISTORY_EVICTION_ENABLED: bool = Field(default=True)
    HISTORY_EVICTION_BARS_RETENTION_DAYS: int = Field(default=400, gt=0)
    HISTORY_EVICTION_TICKS_RETENTION_DAYS: int = Field(default=40, gt=0)
    HISTORY_EVICTION_SAMEDAY_RETENTION_DAYS: int = Field(default=40, gt=0)
    HISTORY_EVICTION_MAX_FILES_PER_RUN: int = Field(default=400, gt=0)
    COLLECTION_BACKFILL_STOP_HHMMSS: str = Field(default="065000", pattern=r"^\d{6}$")
    COLLECTION_EXTENDED_EXHAUSTED_DAILY_MAX: int = Field(default=100, ge=0)
    COLLECTION_EXTENDED_EXHAUSTED_AUDIT_CUTOFF_HHMMSS: str = Field(default="230000", pattern=r"^\d{6}$")
    COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO: float = Field(default=-1.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO: float = Field(default=1.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    COLLECTION_PIT_BACKFILL_MIN_TRADE_VALUE_100M: float = Field(default=100.0, ge=0.0, allow_inf_nan=False)
    COLLECTION_PIT_BACKFILL_MIN_MARKET_CAP_100M: float = Field(default=495.0, ge=0.0, allow_inf_nan=False)
    COLLECTION_PIT_BACKFILL_COMMON_STOCK_ONLY: bool = Field(default=False)
    COLLECTION_OPEN_CONFIRM_SECONDS: int = Field(default=180, gt=30)
    COLLECTION_SESSION_OVERRIDES: dict[str, SessionClock] = Field(default_factory=dict)
    COLLECTION_AFTERMARKET_BOOK_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=())
    COLLECTION_AFTERMARKET_BOOK_DENSE_SECONDS: int = Field(default=60, gt=0)
    COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES: tuple[str, ...] = Field(
        default=("154500", "160500", "163000", "170000", "173000", "180000", "183000", "190000", "193000", "195000", "195800")
    )
    COLLECTION_AFTERMARKET_BOOK_FLUSH_ROUNDS: int = Field(default=15, gt=0)
    COLLECTION_AFTERMARKET_L1_SUPPLEMENT_BUDGET_SECONDS: int = Field(default=900, gt=0)
    COLLECTION_PREMARKET_BOOK_SLOTS: Annotated[tuple[str, ...], NoDecode] = Field(default=("4",))
    COLLECTION_PREMARKET_BOOK_DENSE_SECONDS: int = Field(default=60, gt=0)
    COLLECTION_PREMARKET_BOOK_SPARSE_TIMES: tuple[str, ...] = Field(default=("080100", "082000", "083500", "084500"))
    COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS: int = Field(default=150, gt=0)
    COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS: Annotated[tuple[str, ...], NoDecode] = Field(default=("083930-084130",))
    COLLECTION_TRANSPORT_RETRIES: int = Field(default=2, ge=0)
    COLLECTION_TRANSPORT_BACKOFF_SECONDS: float = Field(default=3.0, ge=0, allow_inf_nan=False)
    COLLECTION_TICK_VENDOR_RETRIES: int = Field(default=3, ge=0)
    COLLECTION_KIWOOM_TRANSIENT_RETURN_CODES: Annotated[tuple[int, ...], NoDecode] = Field(default=(6, 7))
    COLLECTION_TOSS_BACKFILL_CONCURRENCY: int = Field(default=8, gt=0)
    COLLECTION_TOSS_BASIS_VOLUME_RATIO_MIN: float = Field(default=0.90, gt=0, lt=1, allow_inf_nan=False)
    COLLECTION_TOSS_BASIS_VOLUME_TOLERANCE: float = Field(default=1e-9, ge=0, allow_inf_nan=False)
    COLLECTION_TOSS_RETENTION_REFERENCE_SYMBOL: str = Field(default="005930", min_length=1)
    COLLECTION_TOSS_OUTAGE_FAILURE_SHARE: float = Field(default=0.5, gt=0, le=1, allow_inf_nan=False)
    COLLECTION_TOSS_OUTAGE_MIN_SAMPLE: int = Field(default=5, gt=0)
    COLLECTION_TOSS_USABLE_FROM_DATE: str = Field(default="2023-01-02", pattern=r"^\d{4}-\d{2}-\d{2}$")
    COLLECTION_TOSS_BACKFILL_BLACKOUT_WINDOWS: Annotated[tuple[str, ...], NoDecode] = Field(
        default=("0850-0940", "1510-1550")
    )
    COLLECTION_RESEARCH_ROSTER_MIN_TRADE_VALUE_100M: float = Field(default=100.0, ge=0.0, allow_inf_nan=False)
    COLLECTION_RESEARCH_ROSTER_MIN_MARKET_CAP_100M: float = Field(default=500.0, ge=0.0, allow_inf_nan=False)
    COLLECTION_RESEARCH_ROSTER_MAX_PAGES: int = Field(default=6, gt=0, le=20)
    COLLECTION_RESEARCH_ROSTER_MAX_MEMBERS: int = Field(default=400, gt=0)
    COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS: str = Field(default="153900", pattern=r"^\d{6}$")
    COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY: int = Field(default=4, gt=0, le=16)
    COLLECTION_MARKET_CONTEXT_INDEX_CODES: Annotated[tuple[str, ...], NoDecode] = Field(
        default=("001", "301", "101")
    )
    COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS: Annotated[tuple[str, ...], NoDecode] = Field(
        default=("P00101", "P10102")
    )
    COLLECTION_MARKET_CONTEXT_PROGRAM_MAX_PAGES: int = Field(default=8, gt=0, le=20)
    COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS: str = Field(default="153930", pattern=r"^\d{6}$")
    COLLECTION_SECTOR_MINUTE_LOOKBACK_DAYS: int = Field(default=75, gt=0, le=150)  # LS t8409 keeps ~78 days (2026-12-03: 09-16 OK, 09-15 empty)
    COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS: str = Field(default="075500", pattern=r"^\d{6}$")

    @field_validator("COLLECTION_RESEARCH_SLOTS", "COLLECTION_AUCTION_HANDOFF_SLOTS", "COLLECTION_ALTDATA_EXTRA_SLOTS", "COLLECTION_BACKFILL_SLOTS", "COLLECTION_AFTERMARKET_BOOK_SLOTS", "COLLECTION_PREMARKET_BOOK_SLOTS", mode="before")
    @classmethod
    def _parse_slot_env(cls, v: Any) -> Any:
        """Accept the slot-list spelling every env loader agrees on.

        docker ``--env-file`` keeps quotes literally while systemd
        ``EnvironmentFile`` strips them, so a JSON list such as ``["3"]`` reads
        as ``[3]`` under systemd. The comma spelling (``2,3``, the same as
        ``KIS_DATA_SLOTS``) is identical under both loaders; JSON lists remain
        accepted for existing deployments.
        """
        if not isinstance(v, str):
            return v
        text = v.strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
        return tuple(str(item).strip() for item in items if str(item).strip())

    @field_validator("COLLECTION_RESEARCH_SLOTS", "COLLECTION_AUCTION_HANDOFF_SLOTS", "COLLECTION_ALTDATA_EXTRA_SLOTS", "COLLECTION_BACKFILL_SLOTS", "COLLECTION_AFTERMARKET_BOOK_SLOTS", "COLLECTION_PREMARKET_BOOK_SLOTS", mode="after")
    @classmethod
    def _check_slots(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for slot in v:
            if not isinstance(slot, str) or not slot or not slot.isascii() or not slot.isdecimal():
                raise ValueError("research slots must be nonempty decimal pool identifiers")
        if len(set(v)) != len(v):
            raise ValueError("research slots must be unique")
        return v

    @field_validator("COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES", mode="after")
    @classmethod
    def _check_sparse_times(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        prev = ""
        for item in v:
            if not isinstance(item, str) or len(item) != 6 or not item.isdecimal():
                raise ValueError("sparse times must be HHMMSS strings")
            if item <= prev:
                raise ValueError("sparse times must be strictly increasing")
            if not (NXT_AFTERMARKET_HOUR_FLOOR <= item < NXT_AFTERMARKET_HOUR_CEIL):
                raise ValueError("sparse times must lie inside the NXT aftermarket window")
            prev = item
        return v

    @field_validator("COLLECTION_PREMARKET_BOOK_SPARSE_TIMES", mode="after")
    @classmethod
    def _check_premarket_sparse_times(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        prev = ""
        for item in v:
            if not isinstance(item, str) or len(item) != 6 or not item.isdecimal():
                raise ValueError("premarket sparse times must be HHMMSS strings")
            if item <= prev:
                raise ValueError("premarket sparse times must be strictly increasing")
            if not (NXT_PREMARKET_HOUR_FLOOR <= item < NXT_PREMARKET_HOUR_CEIL):
                raise ValueError("premarket sparse times must lie inside the NXT premarket window")
            prev = item
        return v

    @field_validator("COLLECTION_MARKET_CONTEXT_INDEX_CODES", "COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS", mode="before")
    @classmethod
    def _parse_market_context_env(cls, v: Any) -> Any:
        """Accept the comma spelling shared by every env loader, like the slot lists."""
        if not isinstance(v, str):
            return v
        text = v.strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
        return tuple(str(item).strip() for item in items if str(item).strip())

    @field_validator("COLLECTION_MARKET_CONTEXT_INDEX_CODES", mode="after")
    @classmethod
    def _check_market_context_index_codes(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v or len(set(v)) != len(v):
            raise ValueError("market context index codes must be nonempty and unique")
        for code in v:
            if len(code) != 3 or not code.isascii() or not code.isdecimal():
                raise ValueError("market context index codes must be three ASCII digits")
        return v

    @field_validator("COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS", mode="after")
    @classmethod
    def _check_market_context_program_markets(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v or len(set(v)) != len(v):
            raise ValueError("market context program markets must be nonempty and unique")
        for code in v:
            if not code.isascii() or not code.isalnum():
                raise ValueError("market context program markets must be ASCII alphanumeric")
        return v

    @field_validator("COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS", mode="before")
    @classmethod
    def _parse_premarket_skip_env(cls, v: Any) -> Any:
        """Accept the comma spelling shared by every env loader, like the blackout windows."""
        if not isinstance(v, str):
            return v
        text = v.strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
        return tuple(str(item).strip() for item in items if str(item).strip())

    @field_validator("COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS", mode="after")
    @classmethod
    def _check_premarket_skip_windows(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for item in v:
            parts = item.split("-")
            if len(parts) != 2 or any(len(part) != 6 or not part.isdecimal() for part in parts):
                raise ValueError("premarket skip windows must be HHMMSS-HHMMSS")
            if not parts[0] < parts[1]:
                raise ValueError("premarket skip window start must precede its end")
        return v

    @field_validator("COLLECTION_TOSS_BACKFILL_BLACKOUT_WINDOWS", mode="before")
    @classmethod
    def _parse_blackout_env(cls, v: Any) -> Any:
        """Accept the comma spelling shared by every env loader, like the slot lists."""
        if not isinstance(v, str):
            return v
        text = v.strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
        return tuple(str(item).strip() for item in items if str(item).strip())

    @field_validator("COLLECTION_TOSS_BACKFILL_BLACKOUT_WINDOWS", mode="after")
    @classmethod
    def _check_blackout_windows(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        parse_blackout_windows(v)
        return v

    @field_validator("COLLECTION_KIWOOM_TRANSIENT_RETURN_CODES", mode="before")
    @classmethod
    def _parse_transient_codes_env(cls, v: Any) -> Any:
        """Accept the comma spelling shared by every env loader, like the slot lists."""
        if not isinstance(v, str):
            return v
        text = v.strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
        return tuple(int(str(item).strip()) for item in items if str(item).strip())

    @field_validator("COLLECTION_KIWOOM_TRANSIENT_RETURN_CODES", mode="after")
    @classmethod
    def _check_transient_codes(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(code <= 0 for code in v):
            raise ValueError("kiwoom transient return codes must be positive")
        return v

    @field_validator("COLLECTION_EXTENDED_EXHAUSTED_AUDIT_CUTOFF_HHMMSS", mode="after")
    @classmethod
    def _check_exhausted_audit_cutoff(cls, v: str) -> str:
        hour, minute, second = int(v[0:2]), int(v[2:4]), int(v[4:6])
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError("exhausted audit cutoff must be a valid HHMMSS time")
        if v >= "230500":
            raise ValueError("exhausted audit cutoff must precede the 23:05 nightly start")
        return v

    @field_validator("COLLECTION_VERIFIED_CHART_ROUTES", mode="after")
    @classmethod
    def _check_routes(cls, v: dict[str, str]) -> dict[str, str]:
        for key, item in v.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(item, str) or not item.strip():
                raise ValueError("chart routes must map vendor:endpoint to declared venue")
        return v

    @field_validator("COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS", mode="after")
    @classmethod
    def _check_postclose_deadline(cls, v: str) -> str:
        hour, minute, second = int(v[0:2]), int(v[2:4]), int(v[4:6])
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError("postclose snapshot deadline must be a valid HHMMSS time")
        if v >= "154000":
            raise ValueError("postclose snapshot deadline must precede the 15:40 aftermarket start")
        return v

    @field_validator("COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS", mode="after")
    @classmethod
    def _check_market_context_deadline(cls, v: str) -> str:
        if not ("153000" <= v < "154000") or int(v[2:4]) > 59 or int(v[4:6]) > 59:
            raise ValueError("market context deadline must be a valid HHMMSS time in [153000, 154000)")
        return v

    @field_validator("COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS", mode="after")
    @classmethod
    def _check_sector_minute_deadline(cls, v: str) -> str:
        if int(v[0:2]) > 23 or int(v[2:4]) > 59 or int(v[4:6]) > 59:
            raise ValueError("sector minute deadline must be a valid HHMMSS time")
        if v >= NXT_PREMARKET_HOUR_FLOOR:
            raise ValueError("sector minute deadline must precede the NXT premarket window")
        return v

    @model_validator(mode="after")
    def _check_profile(self) -> Self:
        spans = self.COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS
        sparse = self.COLLECTION_PREMARKET_BOOK_SPARSE_TIMES
        for start, end in pairwise(sparse):
            if _hhmmss_plus_seconds(start, spans) > end:
                raise ValueError("premarket sparse sweeps must not overlap")
        if self.COLLECTION_PREMARKET_BOOK_SPARSE_TIMES and (
            _hhmmss_plus_seconds(self.COLLECTION_PREMARKET_BOOK_SPARSE_TIMES[-1], spans) > NXT_PREMARKET_HOUR_CEIL
        ):
            raise ValueError("last premarket sparse sweep must finish before the NXT premarket close")
        if self.COLLECTION_TICK_REPAIR_MAX_PAGES < self.COLLECTION_CHART_MAX_PAGES:
            raise ValueError("repair budget must be at least the normal page budget")
        if not self.COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO < self.COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO:
            raise ValueError("pit backfill change band must be non-empty")
        if set(self.COLLECTION_AUCTION_HANDOFF_SLOTS) & set(self.COLLECTION_RESEARCH_SLOTS):
            raise ValueError("auction handoff slots must be disjoint from research slots")
        for key, clock in self.COLLECTION_SESSION_OVERRIDES.items():
            try:
                parsed = date.fromisoformat(key)
            except ValueError:
                raise ValueError("session override keys must be ISO dates") from None
            if parsed != clock.trading_date:
                raise ValueError("session override key must equal its trading_date")
        return self
