"""Research validation package for k-closing-alpha.

Exports resolve lazily (PEP 562): importing eval_api at package import time closes the cycle
costaware_topk -> research.v3_engine -> research/__init__ -> eval_api -> ... -> costaware_topk.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "ComparisonVerdict": "src.ml.research.eval_api",
    "PeriodMetrics": "src.ml.research.eval_api",
    "PitCoreBacktestConfig": "src.ml.research.eval_api",
    "PitCoreEvalContext": "src.ml.research.eval_api",
    "PitCoreEvalReport": "src.ml.research.eval_api",
    "compare_against_baseline": "src.ml.research.eval_api",
    "compute_period_metrics": "src.ml.research.eval_api",
    "evaluate_production_pit_core": "src.ml.research.eval_api",
    "format_comparison_report": "src.ml.research.eval_api",
    "load_pit_core_eval_context": "src.ml.research.eval_api",
    "deflated_sharpe": "src.ml.research.pit_walkforward",
    "newey_west_t": "src.ml.research.pit_walkforward",
    "series_metrics": "src.ml.research.pit_walkforward",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
