"""Decision-session 1m bars for the 15:20 PIT-CORE path features, gated by KRX volume basis."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd

from src import settings
from src.config.market_session import DECISION_BARS_FETCH_DEADLINE_HHMMSS, DECISION_WINDOW_START_HHMMSS
from src.data.capture_contracts import SEOUL
from src.data.intraday_schema import normalize_bar_frame
from src.data.io_utils import atomic_write_parquet
from src.ml.pit_core_features import DECISION_MIN, SESSION_OPEN_MIN, bar_end_minutes

logger = logging.getLogger(__name__)

DECISION_BARS_DIRNAME: str = "decision_bars"
DECISION_BARS_COLUMNS: tuple[str, ...] = (
    "symbol", "end_min", "open", "high", "low", "close", "volume", "vendor", "fetched_at", "volume_ratio", "accepted",
)  # fmt: skip

_WINDOW_COLUMNS: tuple[str, ...] = ("symbol", "end_min", "open", "high", "low", "close", "volume", "vendor")
_CHAIN_VENDORS: frozenset[str] = frozenset({"kiwoom", "dbsec"})
_CANCEL_UNWIND_SECONDS: float = 1.0
_TRANSIENT_VERDICTS: frozenset[str] = frozenset({"no_bars", "short", "stale_tail"})


@dataclass(frozen=True)
class DecisionBarsConfig:
    vendor_chain: tuple[str, ...] = ("kiwoom", "dbsec")
    volume_ratio_min: float = 0.99
    volume_ratio_max: float = 1.005
    volume_ratio_complete: float = 0.999
    fallback_reserve_seconds: float = 90.0
    max_retry_rounds: int = 6
    retry_pause_seconds: float = 5.0
    stage_timeout_seconds: float = 75.0
    acceptance_alert_min: float = 0.98

    def __post_init__(self) -> None:
        if (
            not self.vendor_chain
            or len(set(self.vendor_chain)) != len(self.vendor_chain)
            or not set(self.vendor_chain) <= _CHAIN_VENDORS
        ):
            raise ValueError(f"vendor_chain must be a non-empty duplicate-free subset of {sorted(_CHAIN_VENDORS)}")
        if not 0 < self.volume_ratio_min <= self.volume_ratio_complete <= 1 <= self.volume_ratio_max:
            raise ValueError("volume ratio bounds must satisfy 0 < min <= complete <= 1 <= max")
        if not math.isfinite(self.fallback_reserve_seconds) or self.fallback_reserve_seconds <= 0:
            raise ValueError("fallback_reserve_seconds must be finite and positive")
        if (
            isinstance(self.max_retry_rounds, bool)
            or not isinstance(self.max_retry_rounds, int)
            or self.max_retry_rounds < 0
        ):
            raise ValueError("max_retry_rounds must be a non-negative int")
        if (
            isinstance(self.retry_pause_seconds, bool)
            or not math.isfinite(self.retry_pause_seconds)
            or self.retry_pause_seconds <= 0
        ):
            raise ValueError("retry_pause_seconds must be finite and positive")
        if (
            isinstance(self.stage_timeout_seconds, bool)
            or not math.isfinite(self.stage_timeout_seconds)
            or self.stage_timeout_seconds <= 0
        ):
            raise ValueError("stage_timeout_seconds must be finite and positive")
        if (
            isinstance(self.acceptance_alert_min, bool)
            or not math.isfinite(self.acceptance_alert_min)
            or not 0 < self.acceptance_alert_min <= 1
        ):
            raise ValueError("acceptance_alert_min must be finite and in (0, 1]")


DEFAULT_DECISION_BARS_CONFIG: DecisionBarsConfig = DecisionBarsConfig()


@dataclass(frozen=True)
class _Attempt:
    vendor: str
    verdict: str
    ratio: float
    window: pd.DataFrame
    fetched_at: datetime


@dataclass
class _Ledger:
    accepted: dict[str, _Attempt] = field(default_factory=dict)
    rejected: dict[str, _Attempt] = field(default_factory=dict)
    last_attempt: dict[str, _Attempt] = field(default_factory=dict)
    latest_verdict: dict[tuple[str, str], str] = field(default_factory=dict)
    deadline_hit: bool = False
    rounds: int = 0


def _is_retryable(ledger: _Ledger, code: str, vendor: str, reference_volume: Mapping[str, float]) -> bool:
    reference = reference_volume.get(code)
    if reference is None or not math.isfinite(reference) or reference <= 0:
        return False
    verdict = ledger.latest_verdict.get((code, vendor))
    return verdict is None or verdict in _TRANSIENT_VERDICTS


def _seoul_now() -> datetime:
    return datetime.now(SEOUL)


def _empty_window() -> pd.DataFrame:
    return pd.DataFrame(columns=list(_WINDOW_COLUMNS)).astype(
        {
            "symbol": str,
            "end_min": "int64",
            "open": float,
            "high": float,
            "low": float,
            "close": float,
            "volume": float,
            "vendor": str,
        }
    )


def _empty_frame() -> pd.DataFrame:
    return _empty_window().assign(
        fetched_at=pd.Series(dtype=object),
        volume_ratio=pd.Series(dtype=float),
        accepted=pd.Series(dtype=bool),
    )[list(DECISION_BARS_COLUMNS)]


def evaluate_bar_basis(
    bars: pd.DataFrame, reference_volume: float | None, *, config: DecisionBarsConfig
) -> tuple[str, float]:
    """Return the basis verdict and volume ratio for one symbol's traded decision-window bars."""
    if bars.empty:
        return "no_bars", math.nan
    if not (bars[["open", "high", "low", "close"]] > 0).to_numpy().all():
        return "invalid_price", math.nan
    if reference_volume is None or not math.isfinite(reference_volume) or reference_volume <= 0:
        return "reference_unavailable", math.nan
    ratio = float(bars["volume"].sum()) / float(reference_volume)
    if ratio > config.volume_ratio_max:
        return "over_reference", ratio
    if ratio < config.volume_ratio_min:
        return "short", ratio
    if int(bars["end_min"].max()) < DECISION_MIN and ratio < config.volume_ratio_complete:
        return "stale_tail", ratio
    return "ok", ratio


def _window_bars(payload: Mapping[str, Any], vendor: str, decision_date: pd.Timestamp, code: str) -> pd.DataFrame:
    if payload.get("rt_cd") != "0":
        return _empty_window()
    rows = payload.get("output2") or []
    if not rows:
        return _empty_window()
    canon = normalize_bar_frame(pd.DataFrame(rows), vendor, decision_date.strftime("%Y-%m-%d"), code)
    if canon.empty:
        return _empty_window()
    end_min = bar_end_minutes(canon["ts_hms"], canon["vendor"])
    keep = (canon["volume"].to_numpy(dtype=float) > 0) & (end_min > SESSION_OPEN_MIN) & (end_min <= DECISION_MIN)
    if not keep.any():
        return _empty_window()
    window = pd.DataFrame(
        {
            "symbol": code,
            "end_min": end_min[keep].astype("int64"),
            "open": canon["open"].to_numpy(dtype=float)[keep],
            "high": canon["high"].to_numpy(dtype=float)[keep],
            "low": canon["low"].to_numpy(dtype=float)[keep],
            "close": canon["close"].to_numpy(dtype=float)[keep],
            "volume": canon["volume"].to_numpy(dtype=float)[keep],
            "vendor": vendor,
        }
    )
    return window.sort_values("end_min", kind="stable").drop_duplicates("end_min", keep="first").reset_index(drop=True)


async def _request(client: Any, vendor: str, session: aiohttp.ClientSession, code: str, ymd: str) -> Mapping[str, Any]:
    payload: Mapping[str, Any]
    if vendor == "kiwoom":
        payload = await client.get_krx_minute_chart(session, code, ymd)
    else:
        payload = await client.get_minute_chart(session, code, ymd)
    return payload


async def _stage_symbol(
    client: Any,
    vendor: str,
    session: aiohttp.ClientSession,
    code: str,
    decision_date: pd.Timestamp,
    reference: float | None,
    config: DecisionBarsConfig,
    clock: Callable[[], datetime],
) -> _Attempt:
    try:
        payload = await _request(client, vendor, session, code, decision_date.strftime("%Y%m%d"))
        window = _window_bars(payload, vendor, decision_date, code)
    except Exception as exc:
        logger.warning(
            "[DATA] stage=decision_bars symbol=%s vendor=%s status=FAILED reason=%s",
            code,
            vendor,
            type(exc).__name__,
        )
        window = _empty_window()
    verdict, ratio = evaluate_bar_basis(window, reference, config=config)
    return _Attempt(vendor=vendor, verdict=verdict, ratio=ratio, window=window, fetched_at=clock())


def _stamp(window: pd.DataFrame, fetched_at: datetime, ratio: float, accepted: bool) -> pd.DataFrame:
    return window.assign(fetched_at=fetched_at, volume_ratio=ratio, accepted=accepted)[list(DECISION_BARS_COLUMNS)]


async def _run_stages(
    ledger: _Ledger,
    clients: Mapping[str, Any],
    session: aiohttp.ClientSession,
    day: pd.Timestamp,
    present: Sequence[str],
    candidates: Mapping[str, Sequence[str]],
    reference_volume: Mapping[str, float],
    config: DecisionBarsConfig,
    clock: Callable[[], datetime],
    deadline: datetime,
) -> int:
    launched = 0
    for index, vendor in enumerate(present):
        pending = [code for code in candidates[vendor] if code not in ledger.accepted]
        if not pending:
            continue
        remaining = (deadline - clock()).total_seconds()
        if remaining <= 0:
            ledger.deadline_hit = True
            break
        later = sum(
            1 for other in present[index + 1 :] if any(code not in ledger.accepted for code in candidates[other])
        )
        stage_wait = (
            remaining
            if later == 0
            else max(remaining - config.fallback_reserve_seconds * later, remaining / (later + 1))
        )
        capped = config.max_retry_rounds > 0 and config.stage_timeout_seconds < stage_wait
        tasks = {
            code: asyncio.ensure_future(
                _stage_symbol(clients[vendor], vendor, session, code, day, reference_volume.get(code), config, clock)
            )
            for code in pending
        }
        launched += len(tasks)
        done, not_done = await asyncio.wait(
            tasks.values(), timeout=config.stage_timeout_seconds if capped else stage_wait
        )
        for task in not_done:
            task.cancel()
        if not_done:
            if not capped:
                ledger.deadline_hit = True
            await asyncio.wait(not_done, timeout=_CANCEL_UNWIND_SECONDS)
        for code, task in tasks.items():
            if task not in done:
                continue
            attempt = task.result()
            ledger.last_attempt[code] = attempt
            ledger.latest_verdict[(code, vendor)] = attempt.verdict
            if attempt.verdict == "ok":
                ledger.accepted[code] = attempt
            elif not attempt.window.empty:
                ledger.rejected[code] = attempt
    return launched


async def fetch_decision_bars(
    clients: Mapping[str, Any],
    session: aiohttp.ClientSession,
    symbols: Sequence[str],
    decision_date: pd.Timestamp,
    *,
    reference_volume: Mapping[str, float],
    config: DecisionBarsConfig = DEFAULT_DECISION_BARS_CONFIG,
    now_fn: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
) -> pd.DataFrame:
    """Return decision-date bars ending at or before 15:20, one vendor per symbol, each stamped with its basis gate.

    Transiently rejected names are retried in bounded rounds until the fetch deadline; non-transient verdicts stay final.

    Raises:
        ValueError: When the clock is not on decision_date or before 15:20:00 (the 15:20 bar is not final).
    """
    clock = now_fn or _seoul_now
    pause = sleep_fn or asyncio.sleep
    now = clock()
    if now.date() != pd.Timestamp(decision_date).date():
        raise ValueError(f"clock {now.date()} is not on decision date {pd.Timestamp(decision_date).date()}")
    if now.strftime("%H%M%S") < DECISION_WINDOW_START_HHMMSS:
        raise ValueError("15:20 bar is not final yet")

    deadline_hms = datetime.strptime(DECISION_BARS_FETCH_DEADLINE_HHMMSS, "%H%M%S").time()
    deadline = now.replace(
        hour=deadline_hms.hour, minute=deadline_hms.minute, second=deadline_hms.second, microsecond=0
    )
    day = pd.Timestamp(decision_date)
    codes = list(dict.fromkeys(str(s).zfill(6) for s in symbols))

    ledger = _Ledger()
    present = [vendor for vendor in config.vendor_chain if vendor in clients]
    await _run_stages(
        ledger, clients, session, day, present, dict.fromkeys(present, codes), reference_volume, config, clock, deadline
    )
    for round_no in range(1, config.max_retry_rounds + 1):
        candidates = {
            vendor: [
                code
                for code in codes
                if code not in ledger.accepted and _is_retryable(ledger, code, vendor, reference_volume)
            ]
            for vendor in present
        }
        if not any(candidates.values()):
            break
        if (deadline - clock()).total_seconds() <= config.retry_pause_seconds:
            break
        await pause(config.retry_pause_seconds)
        retried = await _run_stages(
            ledger, clients, session, day, present, candidates, reference_volume, config, clock, deadline
        )
        if retried == 0:
            break
        ledger.rounds = round_no
        logger.info(
            "[DATA] stage=decision_bars_round date=%s round=%d retried=%d accepted=%d remaining_s=%.1f",
            day.strftime("%Y-%m-%d"),
            round_no,
            retried,
            len(ledger.accepted),
            (deadline - clock()).total_seconds(),
        )

    frames: list[pd.DataFrame] = []
    for code in codes:
        if code in ledger.accepted:
            attempt = ledger.accepted[code]
            frames.append(_stamp(attempt.window, attempt.fetched_at, attempt.ratio, True))
        elif code in ledger.rejected:
            attempt = ledger.rejected[code]
            frames.append(_stamp(attempt.window, attempt.fetched_at, attempt.ratio, False))
        if code not in ledger.accepted:
            verdict, ratio = (
                (ledger.last_attempt[code].verdict, ledger.last_attempt[code].ratio)
                if code in ledger.last_attempt
                else ("not_fetched", math.nan)
            )
            logger.warning(
                "[DATA] stage=decision_bars symbol=%s status=UNVERIFIED verdict=%s volume_ratio=%r",
                code,
                verdict,
                float(ratio),
            )

    accepted = ledger.accepted
    by_vendor = ",".join(
        f"{vendor}:{sum(1 for a in accepted.values() if a.vendor == vendor)}" for vendor in config.vendor_chain
    )
    logger.info(
        "[DATA] stage=decision_bars_gate date=%s requested=%d accepted=%d by_vendor=%s rejected=%d deadline_hit=%s rounds=%d",
        day.strftime("%Y-%m-%d"),
        len(codes),
        len(accepted),
        by_vendor,
        sum(1 for code in ledger.rejected if code not in accepted),
        ledger.deadline_hit,
        ledger.rounds,
    )
    if not frames:
        return _empty_frame()
    return pd.concat(frames, ignore_index=True)


def persist_decision_bars(decision_date: pd.Timestamp, bars: pd.DataFrame, *, root: Path | None = None) -> Path:
    """Write the decision-day bars as an audit parquet, replacing any earlier fetch of the same day."""
    directory = root or settings.HISTORY_DIR / DECISION_BARS_DIRNAME
    path = Path(directory) / f"{pd.Timestamp(decision_date).strftime('%Y-%m-%d')}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(bars, path)
    return path


def build_decision_bars_clients(config: DecisionBarsConfig = DEFAULT_DECISION_BARS_CONFIG) -> dict[str, Any]:
    """Return a client per chain vendor that has an app key; raises ValueError when none is configured."""
    from src.api.dbsec.client import DbsecApiClient
    from src.api.kiwoom.client import KiwoomApiClient

    factories = {"kiwoom": KiwoomApiClient, "dbsec": DbsecApiClient}
    clients: dict[str, Any] = {}
    for vendor in config.vendor_chain:
        client = factories[vendor]()
        if client.app_key:
            clients[vendor] = client
    if not clients:
        raise ValueError("no decision-bar vendor app key is configured")
    return clients
