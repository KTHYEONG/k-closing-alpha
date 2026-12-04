"""KCA-owned NXT premarket order-book observation (sparse full cohort, dense rank pool)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta

import pandas as pd

from src import settings
from src.api.kis.key_pool import prewarm_healthy_clients, resolve_research_credentials, token_cache_path
from src.config.collection import CollectionSettings
from src.config.market_session import (
    INTRADAY_SESSION_NXT_PREMARKET,
    NXT_PREMARKET_HOUR_CEIL,
    NXT_PREMARKET_HOUR_FLOOR,
)
from src.daily.aftermarket_book import (
    BookRound,
    BookSessionPlan,
    resolve_book_universes,
    run_book_capture,
)
from src.data.capture_contracts import SEOUL, CaptureManifest
from src.data.capture_store import CaptureStore
from src.data.capture_store import resolve_capture_root as _capture_root
from src.data.research_roster import research_extras
from src.data.session_calendar import SessionKind, resolve_session_day
from src.data.trading_calendar import is_kis_trading_day, resolve_prev_trading_day_kis, trading_day_or_calendar
from src.execution.paper_broker import load_held_roster
from src.tools.run_outcome import RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)


def _instant(trading_date: date, hhmmss: str) -> datetime:
    return datetime.combine(trading_date, time(int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6])), tzinfo=SEOUL)


def premarket_book_rounds(
    trading_date: date,
    *,
    dense_seconds: int,
    sparse_times: Sequence[str],
    sparse_span_seconds: int,
    skip_windows: Sequence[str],
) -> tuple[BookRound, ...]:
    """Build the NXT premarket observation schedule.

    Dense rounds run every dense_seconds from the premarket floor (exclusive) to its ceiling (exclusive),
    skipping any instant inside a sparse sweep span or a skip window.

    Args:
        trading_date: KST trading date (STANDARD session).
        dense_seconds: Dense spacing in seconds; must be positive.
        sparse_times: HHMMSS instants of full-cohort sweeps.
        sparse_span_seconds: Duration of one sparse sweep in seconds.
        skip_windows: HHMMSS-HHMMSS windows with no dense round; start inclusive, end exclusive.

    Returns:
        Rounds sorted by scheduled_at and unique.

    Raises:
        ValueError: dense_seconds is not positive.
    """
    if int(dense_seconds) <= 0:
        raise ValueError("dense_seconds must be positive")
    floor = _instant(trading_date, NXT_PREMARKET_HOUR_FLOOR)
    ceil = _instant(trading_date, NXT_PREMARKET_HOUR_CEIL)
    span = timedelta(seconds=int(sparse_span_seconds))
    sparse_insts = sorted({_instant(trading_date, str(item)) for item in sparse_times})
    windows = [
        (_instant(trading_date, item.split("-")[0]), _instant(trading_date, item.split("-")[1])) for item in skip_windows
    ]

    def _blocked(moment: datetime) -> bool:
        if any(start <= moment < start + span for start in sparse_insts):
            return True
        return any(start <= moment < end for start, end in windows)

    rounds: list[BookRound] = [BookRound(scheduled_at=item, kind="sparse") for item in sparse_insts]
    step = timedelta(seconds=int(dense_seconds))
    moment = floor + step
    while moment < ceil:
        if not _blocked(moment):
            rounds.append(BookRound(scheduled_at=moment, kind="dense"))
        moment += step
    rounds.sort(key=lambda item: item.scheduled_at)
    return tuple(rounds)


def build_premarket_plan(trading_date: date, profile: CollectionSettings) -> BookSessionPlan:
    """Build the NXT premarket session from the collection profile."""
    return BookSessionPlan(
        stage="premarket_book",
        reason="premarket-book",
        dense_reason="premarket-dense",
        sparse_reason="premarket-sparse",
        run_prefix="premarket-book",
        rounds=premarket_book_rounds(
            trading_date,
            dense_seconds=int(profile.COLLECTION_PREMARKET_BOOK_DENSE_SECONDS),
            sparse_times=tuple(profile.COLLECTION_PREMARKET_BOOK_SPARSE_TIMES),
            sparse_span_seconds=int(profile.COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS),
            skip_windows=tuple(profile.COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS),
        ),
        ceil=_instant(trading_date, NXT_PREMARKET_HOUR_CEIL),
        venues_for=lambda _: ("NXT",),
        venue_session={"NXT": INTRADAY_SESSION_NXT_PREMARKET},
        orderbook_session="premarket",
        flush_rounds=int(profile.COLLECTION_AFTERMARKET_BOOK_FLUSH_ROUNDS),
    )


async def _run_async(snapshot_date: str, profile: CollectionSettings) -> tuple[CaptureManifest, ...] | None:
    """Run the premarket capture; ``None`` when KIS reports ``snapshot_date`` as a market holiday."""
    from src.api.kis.client import KisApiClient

    trading_day = date.fromisoformat(snapshot_date)
    session_day = resolve_session_day(trading_day, overrides=profile.COLLECTION_SESSION_OVERRIDES)
    if session_day.kind is SessionKind.CLOSED:
        record_run_outcome(
            "premarket_book",
            RUN_OUTCOME_SKIPPED,
            run_date=snapshot_date,
            reason="non_trading_day",
            metrics={"session": "CLOSED"},
        )
        logger.info("[DATA] stage=premarket_book status=SKIP reason=non_trading_day date=%s", snapshot_date)
        return None
    env = dict(os.environ)
    creds = resolve_research_credentials(env, slots=tuple(profile.COLLECTION_PREMARKET_BOOK_SLOTS))
    clients = [
        KisApiClient(
            cred.app_key,
            cred.app_secret,
            "",
            cred.hts_id,
            token_file=str(token_cache_path(cred.app_key, settings.KIS_TOKEN_CACHE_DIR)),
        )
        for cred in creds
    ]
    store = CaptureStore(_capture_root(profile))
    async with clients[0].create_session() as broker_session:
        clients, degraded_slots = await prewarm_healthy_clients(clients, creds, broker_session)
        if not await trading_day_or_calendar(
            is_kis_trading_day(clients[0], broker_session, snapshot_date),
            session_day.kind,
            stage="premarket_book",
            snapshot_date=snapshot_date,
        ):
            return None
        basis_day = (
            await resolve_prev_trading_day_kis(clients[0], broker_session, pd.Timestamp(snapshot_date))
        ).strftime("%Y-%m-%d")
    held = load_held_roster()
    now = datetime.now(SEOUL)
    dense_symbols, sparse_symbols = resolve_book_universes(
        basis_day, store=store, now=now, held=held, stage="premarket_book"
    )
    research_symbols = research_extras(
        store,
        basis_day,
        available_by=now,
        exclude=set(sparse_symbols),
    )
    return await run_book_capture(
        snapshot_date,
        plan=build_premarket_plan(trading_day, profile),
        store=store,
        clients=clients,
        dense_symbols=dense_symbols,
        sparse_symbols=sparse_symbols,
        concurrency_per_key=int(profile.COLLECTION_CONCURRENCY_PER_KEY),
        roster_incomplete=not held.ok,
        degraded_slots=degraded_slots,
        research_symbols=research_symbols,
    )


def main(argv: list[str] | None = None) -> None:
    """Observe NXT premarket order books without transmitting orders.

    Args:
        argv: Optional --date ISO-date argument.

    Raises:
        ValueError: Invalid date or uncertified configuration.
        OSError: Required evidence persistence fails.
    """
    parser = argparse.ArgumentParser(description="KCA NXT premarket order-book capture (research, no orders)")
    parser.add_argument("--date", default=None)
    args = parser.parse_args(argv)
    profile = CollectionSettings()
    snapshot_date = args.date or datetime.now(SEOUL).date().isoformat()
    try:
        trading_day = date.fromisoformat(snapshot_date)
    except ValueError:
        raise ValueError(f"Invalid snapshot_date: {snapshot_date!r}") from None
    if trading_day.weekday() >= 5:
        logger.info("[DATA] stage=premarket_book status=SKIP reason=holiday date=%s", snapshot_date)
        return
    session_day = resolve_session_day(trading_day, overrides=profile.COLLECTION_SESSION_OVERRIDES)
    if session_day.kind is SessionKind.CLOSED:
        record_run_outcome(
            "premarket_book",
            RUN_OUTCOME_SKIPPED,
            run_date=snapshot_date,
            reason="non_trading_day",
            metrics={"session": "CLOSED"},
        )
        logger.info("[DATA] stage=premarket_book status=SKIP reason=non_trading_day date=%s", snapshot_date)
        return
    if session_day.kind is not SessionKind.STANDARD:
        logger.info("[DATA] stage=premarket_book status=SKIP reason=non_standard_session date=%s", snapshot_date)
        return
    manifests = asyncio.run(_run_async(snapshot_date, profile))
    if manifests is None:
        record_run_outcome(
            "premarket_book",
            RUN_OUTCOME_SKIPPED,
            run_date=snapshot_date,
            reason="non_trading_day",
            metrics={"session": "CLOSED"},
        )
        logger.info("[DATA] stage=premarket_book status=SKIP reason=non_trading_day date=%s", snapshot_date)
        return
    logger.info(
        "[DATA] stage=premarket_book status=COMPLETE date=%s manifests=%d",
        snapshot_date,
        len(manifests),
    )


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
