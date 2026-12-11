"""Broker-sourced price_history rows for one trading day, and the rule that selects them over KRX."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from src.config.broker_source import (
    BROKER_KRX_VALIDATION_DATASET,
    BROKER_KRX_VALIDATION_UNTIL,
    BROKER_PRICE_SOURCE_FIRST_DATE,
)
from src.daily.broker_panel import BROKER_PANEL_DATASET, BROKER_VOLUME_DATASET, PanelStatus
from src.data.price_rows import KRX_ROW_COLUMNS
from src.data.research_store import (
    list_research_partition_dates,
    read_research_partition,
    research_partition_path,
)

_COUNT_KEYS: tuple[str, ...] = (
    "eligible",
    "not_confirmed",
    "base_unverified",
    "no_volume",
    "invalid_price",
    "ohlc_inconsistent",
)


def _positive(value: Any) -> bool:
    return pd.notna(value) and float(value) > 0


def _empty_rows() -> pd.DataFrame:
    return pd.DataFrame(columns=list(KRX_ROW_COLUMNS))


def load_broker_rows(trade_date: date) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the price_history rows a broker-sourced ingest may append for one trading day.

    Args:
        trade_date: Trading date of the panel and volume partitions.

    Returns:
        KRX_ROW_COLUMNS rows of every eligible symbol, and exclusion counts keyed by _COUNT_KEYS.
        An absent partition yields an empty frame and {"absent": 1}.

    Raises:
        ValueError: A symbol repeats within the panel or the volume partition.
    """
    iso = trade_date.isoformat()
    panel_path = research_partition_path(BROKER_PANEL_DATASET, iso)
    volume_path = research_partition_path(BROKER_VOLUME_DATASET, iso)
    if not (panel_path.exists() and volume_path.exists()):
        return _empty_rows(), {"absent": 1}
    panel = read_research_partition(BROKER_PANEL_DATASET, iso)
    volume = read_research_partition(BROKER_VOLUME_DATASET, iso)
    for frame, name in ((panel, "panel"), (volume, "volume")):
        dup = int(frame["symbol"].astype(str).duplicated().sum())
        if dup:
            raise ValueError(f"broker {name} repeats {dup} symbols on {iso}")
    volumes = volume.assign(symbol=volume["symbol"].astype(str)).set_index("symbol")
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    records: list[dict[str, Any]] = []
    for row in panel.assign(symbol=panel["symbol"].astype(str)).itertuples(index=False):
        if row.panel_status != PanelStatus.CONFIRMED.value:
            counts["not_confirmed"] += 1
            continue
        if not (pd.notna(row.base_agree) and bool(row.base_agree)):
            counts["base_unverified"] += 1
            continue
        if row.symbol not in volumes.index or pd.isna(volumes.loc[row.symbol, "volume"]):
            counts["no_volume"] += 1
            continue
        vol = volumes.loc[row.symbol]
        traded = _positive(vol["volume"])
        if not (_positive(row.close) and _positive(row.prev_close)):
            counts["invalid_price"] += 1
            continue
        if traded:
            if not all(_positive(v) for v in (row.open, row.high, row.low)):
                counts["invalid_price"] += 1
                continue
            if not (row.low <= min(row.open, row.close) and max(row.open, row.close) <= row.high):
                counts["ohlc_inconsistent"] += 1
                continue
        counts["eligible"] += 1
        records.append(
            {
                "date": pd.Timestamp(trade_date).normalize(),
                "symbol": row.symbol,
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "prev_close": row.prev_close,
                "volume": vol["volume"],
                "trade_value_100m": vol["trade_value_100m"],
                "market_cap_100m": row.market_cap_100m,
                "market": row.market,
            }
        )
    if not records:
        return _empty_rows(), counts
    return pd.DataFrame.from_records(records, columns=list(KRX_ROW_COLUMNS)), counts


def broker_source_active(trade_date: date, run_day: date) -> bool:
    """Return True when the broker-sourced rows replace KRX for one trading date on one run day.

    Before the first broker date the answer is always False. After the validation period the answer is True
    (the KRX call is no longer part of the daily path). In between, the latest validation verdict decides:
    a PASS keeps the broker source and any FAIL, or no verdict yet, falls back to KRX.
    """
    if trade_date < BROKER_PRICE_SOURCE_FIRST_DATE:
        return False
    if run_day > BROKER_KRX_VALIDATION_UNTIL:
        return True
    dates = list_research_partition_dates(BROKER_KRX_VALIDATION_DATASET)
    if not dates:
        return False
    latest = read_research_partition(BROKER_KRX_VALIDATION_DATASET, dates[-1])
    return bool(len(latest) and latest["verdict"].iloc[-1] == "PASS")
