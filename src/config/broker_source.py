"""Broker-sourced daily price and classification switch: effective dates, KRX validation period and pass thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from typing import Final

from src.data.price_rows import MIN_DAILY_ROW_RATIO

BROKER_PRICE_SOURCE_FIRST_DATE: Final[date] = date(2026, 12, 14)
# Time-boxed: after this run day no KRX call remains on the daily path except the fallback until a cleanup
# spec removes it (the KRX key expires 2027-01-18).
BROKER_KRX_VALIDATION_UNTIL: Final[date] = date(2026, 12, 31)
BROKER_KRX_VALIDATION_DATASET: Final[str] = "broker_krx_validation"
BROKER_VALIDATION_LAST_SLOT: Final[time] = time(13, 10)


@dataclass(frozen=True)
class BrokerValidationSpec:
    """Pass thresholds of one broker-vs-KRX day; rates are over broker-eligible rows that KRX also has."""

    close_eq_min: float = 1.0
    base_eq_min: float = 1.0
    ohl_eq_min: float = 0.999
    volume_eq_min: float = 0.999
    # Kiwoom/LS trade value is whole million KRW.
    value_abs_tol_krw: float = 1_000_000.0
    value_within_min: float = 0.999
    # Kiwoom stkcnt is in 1,000-share units.
    mcap_rel_p99_max: float = 0.002
    coverage_min: float = MIN_DAILY_ROW_RATIO
    broker_only_max: int = 0
    classification_agree_min: float = 0.998


BROKER_VALIDATION_SPEC: Final[BrokerValidationSpec] = BrokerValidationSpec()
