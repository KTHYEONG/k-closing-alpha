"""Research validation package for k-closing-alpha."""

from __future__ import annotations

from src.ml.research.eval_api import (
    ComparisonVerdict,
    PeriodMetrics,
    PitCoreBacktestConfig,
    PitCoreEvalContext,
    PitCoreEvalReport,
    compare_against_baseline,
    compute_period_metrics,
    evaluate_production_pit_core,
    format_comparison_report,
    load_pit_core_eval_context,
)
from src.ml.research.pit_walkforward import deflated_sharpe, newey_west_t, series_metrics

__all__ = [
    "ComparisonVerdict",
    "PeriodMetrics",
    "PitCoreBacktestConfig",
    "PitCoreEvalContext",
    "PitCoreEvalReport",
    "compare_against_baseline",
    "compute_period_metrics",
    "deflated_sharpe",
    "evaluate_production_pit_core",
    "format_comparison_report",
    "load_pit_core_eval_context",
    "newey_west_t",
    "series_metrics",
]
