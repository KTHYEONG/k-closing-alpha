"""Rolling slow-data refresh without trade-based coverage."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src import settings
from src.api.kis.key_pool import resolve_research_credentials
from src.backfill.altdata.config import AltDataFetchConfig, is_krx_short_code
from src.backfill.altdata.dart_keys import resolve_dart_key_pool
from src.backfill.altdata.runner import run_altdata_backfill
from src.config.collection import CollectionSettings
from src.daily.broker_classification import BROKER_CLASSIFICATION_DATASET
from src.daily.broker_panel import BROKER_PANEL_DATASET
from src.data.altdata_health import AltdataVerdict, altdata_verdict
from src.data.capture_contracts import SEOUL, CaptureManifest, CaptureStatus
from src.data.capture_store import CaptureStore
from src.data.capture_store import resolve_capture_root as _capture_root
from src.data.research_store import read_research_partition, research_partition_path
from src.data.session_calendar import SessionKind, resolve_session_day
from src.data.trading_calendar import is_kis_trading_day_sync
from src.tools.run_outcome import RUN_OUTCOME_SKIPPED, record_run_outcome
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)


def _rolling_bounds(trading_day: date, lookback_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(trading_day).normalize()
    start = end - pd.Timedelta(days=int(lookback_days) - 1)
    return start, end


def _extra_altdata_client_kwargs(profile: CollectionSettings, env: Mapping[str, str]) -> tuple[tuple[str, str, str], ...]:
    """추가 alt-data 슬롯의 자격증명을 수집 설정 형식으로 변환한다.

    Args:
        profile: 추가 슬롯 선언을 담은 수집 설정.
        env: 자격증명 소스.

    Returns:
        수집 설정에 대입 가능한 자격증명 튜플.
    """
    if len(profile.COLLECTION_ALTDATA_EXTRA_SLOTS) == 0:
        return ()
    creds = resolve_research_credentials(env, slots=tuple(profile.COLLECTION_ALTDATA_EXTRA_SLOTS))
    return tuple((cred.app_key, cred.app_secret, cred.hts_id) for cred in creds)


_UNIVERSE_LOOKBACK_DAYS: int = 7


def _read_broker_partition_symbols(dataset: str, day_iso: str) -> list[str] | None:
    """Return raw symbol strings from one local broker research partition, or None when absent/empty."""
    path = research_partition_path(dataset, day_iso)
    if not path.exists():
        return None
    frame = read_research_partition(dataset, day_iso)
    if frame.empty or "symbol" not in frame.columns:
        return None
    return [str(s).strip() for s in frame["symbol"].astype(str).tolist()]


def _read_price_history_symbols(window_end: pd.Timestamp) -> list[str] | None:
    """Return raw symbol strings from the latest local price_history date <= window_end, or None."""
    panel_path = Path(settings.PRICE_HISTORY_PARQUET_PATH)
    if not panel_path.exists():
        return None
    end_ts = pd.Timestamp(window_end).normalize()
    frame = pd.read_parquet(panel_path, columns=["date", "symbol"], filters=[("date", "<=", end_ts)])
    if frame.empty:
        return None
    latest = pd.to_datetime(frame["date"]).max()
    sub = frame[pd.to_datetime(frame["date"]) == latest]
    return [str(s).strip() for s in sub["symbol"].astype(str).tolist()]


def _filter_short_codes(raw_symbols: Sequence[str]) -> tuple[frozenset[str], int]:
    """Filter raw symbols to KRX 6-character short codes and count dropped entries."""
    symbols = {s for s in raw_symbols if is_krx_short_code(s)}
    dropped = sum(1 for s in raw_symbols if s not in symbols)
    return frozenset(symbols), dropped


def _krx_listed_universe(window_end: pd.Timestamp, cfg: AltDataFetchConfig) -> frozenset[str] | None:
    """Resolve the most recently captured full listed symbol set from local broker stores.

    Checks local ``broker_classification`` then ``broker_panel`` partitions walking back up to
    ``_UNIVERSE_LOOKBACK_DAYS`` days from ``window_end``; falls back to the latest date in local
    ``price_history`` only when no broker partition exists in that window. Makes zero network or
    KRX Open API calls.

    ETN/ELW/non-short-code forms are dropped: only KRX 6-character short
    codes (numeric "005930" and alphanumeric new listings "0013V0" alike)
    pass AltDataFetchConfig.universe_symbols validation.
    """
    _ = cfg
    dropped_total = 0
    for offset in range(_UNIVERSE_LOOKBACK_DAYS):
        candidate = (pd.Timestamp(window_end).normalize() - pd.Timedelta(days=offset)).date().isoformat()
        for dataset in (BROKER_CLASSIFICATION_DATASET, BROKER_PANEL_DATASET):
            raw_symbols = _read_broker_partition_symbols(dataset, candidate)
            if raw_symbols is None:
                continue
            symbols, dropped = _filter_short_codes(raw_symbols)
            dropped_total += dropped
            if symbols:
                logger.debug(
                    "[DATA] stage=altdata_universe source=%s date=%s dropped=%d",
                    dataset,
                    candidate,
                    dropped_total,
                )
                return symbols
    fallback = _read_price_history_symbols(window_end)
    if fallback is not None:
        symbols, dropped = _filter_short_codes(fallback)
        dropped_total += dropped
        if symbols:
            logger.debug("[DATA] stage=altdata_universe source=price_history dropped=%d", dropped_total)
            return symbols
    logger.debug("[DATA] stage=altdata_universe source=none dropped=%d", dropped_total)
    return None


def run_altdata_capture(trading_date: date, *, profile: CollectionSettings, store: CaptureStore, cfg: AltDataFetchConfig) -> CaptureManifest:
    """Refresh the declared rolling window without using selected trades as coverage.

    Args:
        trading_date: Run anchor date in Asia/Seoul.
        profile: Explicit slow-data enablement and lookback limits.
        store: Owner-local durable observation store.
        cfg: Existing source credentials, rates and inclusive date bounds.
    Returns:
        Aggregate manifest reconciling each configured source.
    Raises:
        ValueError: Mismatched rolling bounds.
        RawCaptureError: Durable output failed.
    """
    lookback = int(profile.COLLECTION_ALTDATA_LOOKBACK_DAYS)
    window_start, window_end = _rolling_bounds(trading_date, lookback)
    if pd.Timestamp(cfg.start).normalize() != window_start or pd.Timestamp(cfg.end).normalize() != window_end:
        raise ValueError("cfg rolling bounds must equal the declared inclusive window")
    if cfg.universe_symbols is None:
        universe = _krx_listed_universe(window_end, cfg)
        if universe is not None:
            cfg = dataclasses.replace(cfg, universe_symbols=universe)
    if not cfg.extra_client_kwargs:
        extra = _extra_altdata_client_kwargs(profile, dict(os.environ))
        if extra:
            cfg = dataclasses.replace(cfg, extra_client_kwargs=extra)
    run_id = f"altdata-{window_end.strftime('%Y-%m-%d')}-{uuid.uuid4().hex[:8]}"
    started = datetime.now(SEOUL)
    report = run_altdata_backfill(cfg, capture_store=store, run_id=run_id, reobserve=True)
    elapsed = (datetime.now(SEOUL) - started).total_seconds()
    logger.info(
        "[DATA] stage=altdata_capture date=%s window=%s..%s elapsed=%.1fs capture=%s",
        window_end.date().isoformat(),
        window_start.date().isoformat(),
        window_end.date().isoformat(),
        elapsed,
        report.get("capture"),
    )
    for manifest in reversed(store.read_manifests(window_end.date().isoformat())):
        if manifest.context.run_id == run_id:
            return manifest
    raise ValueError(f"altdata capture manifest missing for run {run_id!r}")


def main(argv: Sequence[str] | None = None, *, trading_day_fn: Callable[[str], bool] | None = None) -> int:
    """Run the optional scheduled slow-data refresh.

    Args:
        argv: Optional --date ISO run date; omission selects today's Korean date.
        trading_day_fn: Trading-day oracle; defaults to the synchronous KIS lookup.
    Returns:
        Zero for a COMPLETE or DEGRADED run, nonzero for a FAILED run.
        A skipped-by-disabled run returns zero unchanged.
    Raises:
        ValueError: Invalid date or configured profile.
    """
    import aiohttp

    parser = argparse.ArgumentParser(description="Rolling slow-data refresh (research, no trading)")
    parser.add_argument("--date", default=None)
    args = parser.parse_args(argv)
    try:
        trading_day = date.fromisoformat(args.date) if args.date else datetime.now(SEOUL).date()
    except ValueError:
        raise ValueError(f"Invalid date: {args.date!r}") from None
    profile = CollectionSettings()
    if trading_day.weekday() >= 5:
        logger.info("[DATA] stage=altdata_capture status=SKIP reason=weekend date=%s", trading_day.isoformat())
        return 0
    if resolve_session_day(trading_day).kind is SessionKind.CLOSED:
        record_run_outcome(
            "altdata_capture",
            RUN_OUTCOME_SKIPPED,
            run_date=trading_day.isoformat(),
            reason="non_trading_day",
            metrics={"session": "CLOSED"},
        )
        logger.info("[DATA] stage=altdata_capture status=SKIP reason=non_trading_day date=%s", trading_day.isoformat())
        return 0
    oracle = trading_day_fn if trading_day_fn is not None else is_kis_trading_day_sync
    try:
        is_trading = oracle(trading_day.isoformat())
    except (RuntimeError, OSError, aiohttp.ClientError) as exc:
        logger.warning("[DATA] stage=altdata_capture calendar_lookup=FAIL reason=%s proceed=true", type(exc).__name__)
    else:
        if not is_trading:
            record_run_outcome(
                "altdata_capture",
                RUN_OUTCOME_SKIPPED,
                run_date=trading_day.isoformat(),
                reason="non_trading_day",
                metrics={"session": "CLOSED"},
            )
            logger.info(
                "[DATA] stage=altdata_capture status=SKIP reason=non_trading_day date=%s",
                trading_day.isoformat(),
            )
            return 0
    window_start, window_end = _rolling_bounds(trading_day, int(profile.COLLECTION_ALTDATA_LOOKBACK_DAYS))
    end_ts = window_end if window_end > window_start else window_start + pd.Timedelta(hours=12)
    dart_pool = resolve_dart_key_pool(
        primary=settings.OPENDART_API_KEY,
        secondary=settings.OPENDART_API_KEY_2,
        legacy=settings.DART_API_KEY,
    )
    cfg = AltDataFetchConfig(
        start=window_start,
        end=end_ts,
        out_dir=Path(settings.ALTDATA_DIR),
        dart_key_pool=dart_pool,
        krx_api_key=settings.KRX_OPENAPI_KEY,
    )
    logger.info("[DATA] stage=dart_key_pool labels=%s n=%d", ",".join(dart_pool.labels), len(dart_pool.labels))
    store = CaptureStore(_capture_root(profile))
    manifest = run_altdata_capture(trading_day, profile=profile, store=store, cfg=cfg)
    verdict = altdata_verdict(manifest)
    if verdict == AltdataVerdict.COMPLETE:
        return 0
    if verdict == AltdataVerdict.DEGRADED:
        degraded = ",".join(
            f"{e.dataset.value}:{e.reason}" for e in manifest.entries if e.status != CaptureStatus.COMPLETE
        )
        logger.warning("[DATA] stage=altdata_capture status=DEGRADED sources=%s", degraded)
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    # 설정이 없으면 INFO(SKIP·키 풀 구성)가 저널에 남지 않아 게이트 동작을 확인할 수 없다.
    configure_cli_logging()
    raise SystemExit(main())
