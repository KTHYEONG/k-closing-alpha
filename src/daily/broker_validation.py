"""Time-boxed KRX validation of broker-sourced daily rows and classification (no orders, no price_history writes)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from datetime import date, datetime
from functools import partial
from typing import Any, Final

import pandas as pd

from src.backfill.altdata.config import AltDataFetchConfig
from src.config.broker_source import (
    BROKER_KRX_VALIDATION_DATASET,
    BROKER_KRX_VALIDATION_UNTIL,
    BROKER_PRICE_SOURCE_FIRST_DATE,
    BROKER_VALIDATION_LAST_SLOT,
    BROKER_VALIDATION_SPEC,
    BrokerValidationSpec,
)
from src.daily.broker_classification import compare_classification
from src.daily.broker_panel import BROKER_PANEL_DATASET, BROKER_VOLUME_DATASET, compare_with_krx
from src.daily.broker_rows import load_broker_rows
from src.daily.price_ingest import KRW_PER_100M, fetch_krx_daily, price_ingest_krx_config
from src.daily.security_classification import classification_from_broker, fetch_security_classification
from src.data.capture_contracts import SEOUL
from src.data.research_store import (
    list_research_partition_dates,
    research_partition_path,
    write_research_partition,
)
from src.data.session_calendar import SessionKind, resolve_session_day
from src.tools.run_outcome import (
    RUN_OUTCOME_DEGRADED,
    RUN_OUTCOME_OK,
    RUN_OUTCOME_SKIPPED,
    record_run_outcome,
)
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

_JOB: Final = "broker_validation"
_MAX_DATES_PER_RUN: Final = 5
_SAMPLE_LIMIT: Final = 5
_RATE_CHECKS: Final = (
    ("close_eq", "close_eq_min"),
    ("base_eq", "base_eq_min"),
    ("ohl_eq", "ohl_eq_min"),
    ("volume_eq", "volume_eq_min"),
    ("value_within", "value_within_min"),
)


def _now() -> datetime:
    return datetime.now(SEOUL)


def judge_broker_rows(
    broker: pd.DataFrame,
    krx: pd.DataFrame,
    counts: Mapping[str, int],
    spec: BrokerValidationSpec,
) -> tuple[str, list[str], dict[str, Any]]:
    """Judge one day's broker-eligible rows against the KRX rows of the same day.

    Args:
        broker: load_broker_rows output (KRX_ROW_COLUMNS, eligible rows only).
        krx: normalize_krx_daily output for the same day.
        counts: Exclusion counts of load_broker_rows; unused by the thresholds, kept for the caller's evidence.
        spec: Pass thresholds.

    Returns:
        (verdict "PASS" or "FAIL", reasons "<metric>=<value><op><limit>", metrics with scalar values and per-check
        "samples" of up to 5 symbols).
    """
    del counts
    b = broker.assign(symbol=broker["symbol"].astype(str)).set_index("symbol")
    k = krx.assign(symbol=krx["symbol"].astype(str)).set_index("symbol")
    inter = b.index.intersection(k.index)
    broker_only = b.index.difference(k.index)
    coverage = len(inter) / len(k) if len(k) else 0.0
    bi = b.loc[inter]
    ki = k.loc[inter]
    eq: dict[str, pd.Series] = {
        "close": bi["close"] == ki["close"],
        "base": bi["prev_close"] == ki["prev_close"],
        "open": bi["open"] == ki["open"],
        "high": bi["high"] == ki["high"],
        "low": bi["low"] == ki["low"],
        "volume": bi["volume"] == ki["volume"],
    }
    value_diff = (bi["trade_value_100m"].astype(float) - ki["trade_value_100m"].astype(float)).abs() * KRW_PER_100M
    value_ok = value_diff <= spec.value_abs_tol_krw
    mcap_rel = (bi["market_cap_100m"].astype(float) - ki["market_cap_100m"].astype(float)).abs() / ki[
        "market_cap_100m"
    ].astype(float).clip(lower=1)
    metrics: dict[str, Any] = {
        "coverage": coverage,
        "broker_only": len(broker_only),
        "close_eq": float(eq["close"].mean()) if len(inter) else float("nan"),
        "base_eq": float(eq["base"].mean()) if len(inter) else float("nan"),
        "ohl_eq": min(float(eq[c].mean()) for c in ("open", "high", "low")) if len(inter) else float("nan"),
        "volume_eq": float(eq["volume"].mean()) if len(inter) else float("nan"),
        "value_within": float(value_ok.mean()) if len(inter) else float("nan"),
        "mcap_rel_p99": float(mcap_rel.quantile(0.99)) if len(inter) else float("nan"),
    }
    reasons: list[str] = []
    if not metrics["coverage"] >= spec.coverage_min:
        reasons.append(f"coverage={metrics['coverage']:.6g}<{spec.coverage_min}")
    if not metrics["broker_only"] <= spec.broker_only_max:
        reasons.append(f"broker_only={metrics['broker_only']}>{spec.broker_only_max}")
    for name, limit_attr in _RATE_CHECKS:
        limit = getattr(spec, limit_attr)
        if not metrics[name] >= limit:
            reasons.append(f"{name}={metrics[name]:.6g}<{limit}")
    if not metrics["mcap_rel_p99"] <= spec.mcap_rel_p99_max:
        reasons.append(f"mcap_rel_p99={metrics['mcap_rel_p99']:.6g}>{spec.mcap_rel_p99_max}")
    samples: dict[str, list[str]] = {}
    for key in ("close", "base", "open", "high", "low", "volume"):
        mismatch = bi.index[~eq[key].to_numpy(dtype=bool)]
        samples[key] = [str(s) for s in mismatch[:_SAMPLE_LIMIT]]
    samples["value_within"] = [str(s) for s in bi.index[~value_ok.to_numpy(dtype=bool)][:_SAMPLE_LIMIT]]
    samples["broker_only"] = [str(s) for s in broker_only[:_SAMPLE_LIMIT]]
    metrics["samples"] = samples
    verdict = "PASS" if not reasons else "FAIL"
    return verdict, reasons, metrics


def _validation_candidates(today: date) -> list[date]:
    """Broker dates before today that have both captures, no validation partition yet, and fall in the period."""
    out: list[date] = []
    for iso in list_research_partition_dates(BROKER_PANEL_DATASET):
        day = date.fromisoformat(iso)
        if not (BROKER_PRICE_SOURCE_FIRST_DATE <= day < today and day <= BROKER_KRX_VALIDATION_UNTIL):
            continue
        if not research_partition_path(BROKER_VOLUME_DATASET, iso).exists():
            continue
        if research_partition_path(BROKER_KRX_VALIDATION_DATASET, iso).exists():
            continue
        out.append(day)
    return sorted(out)[:_MAX_DATES_PER_RUN]


def _classification_agreement(day: date, krx_class: pd.DataFrame) -> float:
    broker = classification_from_broker(pd.Timestamp(day))
    if broker.empty or krx_class.empty:
        return 0.0
    left = broker.assign(symbol=broker["symbol"].astype(str)).set_index("symbol")["is_screenable"].astype(bool)
    right = krx_class.assign(symbol=krx_class["symbol"].astype(str)).set_index("symbol")["is_screenable"].astype(bool)
    common = left.index.intersection(right.index)
    if common.empty:
        return 0.0
    return float((left.loc[common].to_numpy() == right.loc[common].to_numpy()).mean())


def _write_verdict(day: date, verdict: str, reasons: list[str], metrics: Mapping[str, Any]) -> None:
    row: dict[str, Any] = {
        "date": pd.Timestamp(day),
        "verdict": verdict,
        "reasons": ";".join(reasons),
    }
    row.update({k: v for k, v in metrics.items() if k != "samples"})
    write_research_partition(
        pd.DataFrame([row]), BROKER_KRX_VALIDATION_DATASET, day.isoformat(), overwrite=False
    )


async def run_broker_validation(
    *,
    now: datetime | None = None,
    krx_cfg: AltDataFetchConfig | None = None,
    on_outcome: Callable[..., Any] | None = None,
) -> str:
    """Validate up to five unvalidated broker days against KRX and publish one verdict partition per day.

    Args:
        now: Aware instant of the run; None selects the KST wall clock.
        krx_cfg: KRX config; None builds one with the ingest retry budget.
        on_outcome: Run outcome recorder.

    Returns:
        The run outcome: OK when every validated day passed, DEGRADED on a mismatch or on a KRX outage at or after
        BROKER_VALIDATION_LAST_SLOT, SKIPPED for a non-trading day, a finished period, nothing to validate, or a
        KRX outage before the last slot.

    Raises:
        OSError: Partition persistence failed.
    """
    moment = _now() if now is None else (now if now.tzinfo is not None else now.replace(tzinfo=SEOUL))
    moment = moment.astimezone(SEOUL)
    today = moment.date()
    run_date = today.isoformat()

    def _finish(outcome: str, reason: str, metrics: Mapping[str, Any] | None = None) -> str:
        logger.info("[DATA] stage=broker_validation status=%s reason=%s date=%s", outcome, reason or "-", run_date)
        if on_outcome is not None:
            on_outcome(outcome, run_date=run_date, reason=reason, metrics=dict(metrics or {}))
        return outcome

    if today > BROKER_KRX_VALIDATION_UNTIL:
        return _finish(RUN_OUTCOME_SKIPPED, "validation_period_over")
    if resolve_session_day(today).kind not in (SessionKind.STANDARD, SessionKind.SHIFTED):
        return _finish(RUN_OUTCOME_SKIPPED, "non_trading_day")
    candidates = _validation_candidates(today)
    if not candidates:
        return _finish(RUN_OUTCOME_SKIPPED, "nothing_to_validate")

    cfg = krx_cfg or price_ingest_krx_config(pd.Timestamp(today))
    fails: list[tuple[date, list[str], dict[str, Any]]] = []
    unavailable = False
    for day in candidates:
        try:
            krx_rows = fetch_krx_daily(pd.Timestamp(day), cfg)
            krx_class = fetch_security_classification(pd.Timestamp(day), cfg) if not krx_rows.empty else krx_rows
        except RuntimeError:
            unavailable = True
            break
        if krx_rows.empty or krx_class.empty:
            unavailable = True
            break
        broker_rows, counts = load_broker_rows(day)
        verdict, reasons, metrics = judge_broker_rows(broker_rows, krx_rows, counts, BROKER_VALIDATION_SPEC)
        agree = _classification_agreement(day, krx_class)
        metrics["classification_agree"] = agree
        if not agree >= BROKER_VALIDATION_SPEC.classification_agree_min:
            reasons.append(f"classification_agree={agree:.6g}<{BROKER_VALIDATION_SPEC.classification_agree_min}")
            verdict = "FAIL"
        _write_verdict(day, verdict, reasons, metrics)
        try:
            compare_with_krx(day, krx_rows)
            compare_classification(day, krx_class)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            logger.warning("[DATA] stage=broker_validation_compare status=FAILED date=%s error=%s", day.isoformat(), type(exc).__name__)
        logger.info(
            "[DATA] stage=broker_validation date=%s verdict=%s reasons=%s", day.isoformat(), verdict, ";".join(reasons)
        )
        if verdict == "FAIL":
            fails.append((day, reasons, metrics))

    if fails:
        day, reasons, metrics = fails[0]
        return _finish(
            RUN_OUTCOME_DEGRADED,
            "broker_krx_mismatch",
            {"date": day.isoformat(), "reasons": reasons, "samples": metrics["samples"]},
        )
    if unavailable:
        if moment.time() < BROKER_VALIDATION_LAST_SLOT:
            return _finish(RUN_OUTCOME_SKIPPED, "krx_unavailable")
        return _finish(RUN_OUTCOME_DEGRADED, "krx_unavailable")
    return _finish(RUN_OUTCOME_OK, "", {"validated": [d.isoformat() for d in candidates]})


def main() -> None:
    """CLI entry: ``python -m src.daily.broker_validation``; a KRX outage is evidence, not a failure exit."""
    asyncio.run(run_broker_validation(on_outcome=partial(record_run_outcome, _JOB)))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
