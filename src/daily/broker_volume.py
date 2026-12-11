"""CLI for the broker aftermarket-inclusive daily volume capture (runs after the KRX aftermarket closes)."""

from __future__ import annotations

import sys
from functools import partial

from src.daily.broker_panel import run_broker_volume
from src.tools.run_outcome import record_run_outcome
from src.utils.cli_logging import configure_cli_logging

_JOB = "broker_volume"
_FAILED = "FAILED"


def main() -> None:
    """CLI entry: ``python -m src.daily.broker_volume``; exits 1 when both vendors returned no rows."""
    outcome = run_broker_volume(on_outcome=partial(record_run_outcome, _JOB))
    if outcome == _FAILED:
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
