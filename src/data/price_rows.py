"""Row schema and daily row-count floor shared by the KRX and broker price sources (leaf module, no daily imports)."""

from __future__ import annotations

KRX_ROW_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "trade_value_100m",
    "market_cap_100m",
    "market",
)
# 일자별 행수 비율 하한: 2020년 이후 최소 0.9973 (2026-09-22 or-vps 실측)
MIN_DAILY_ROW_RATIO: float = 0.97
