"""Single entry point for CLI root-logging configuration."""

from __future__ import annotations

import logging
import os

CLI_LOG_FORMAT_PLAIN: str = "%(message)s"
CLI_LOG_FORMAT_TIMESTAMPED: str = "%(asctime)s [%(levelname)s] %(message)s"
_ASCTIME_PREFIX: str = "%(asctime)s "


def configure_cli_logging(fmt: str = CLI_LOG_FORMAT_PLAIN, *, level: int = logging.INFO) -> None:
    """Configure root logging for a CLI entry point.

    Must be called only from `main()` / `__main__` paths, never at import time, so importing a job
    module (tests, other jobs) never mutates global logging.
    Under journald (`JOURNAL_STREAM` set) the leading asctime is dropped; journald timestamps each entry.

    Args:
        fmt: `logging` format string; callers pass their existing format to keep output identical.
        level: Root level.
    """
    if os.environ.get("JOURNAL_STREAM") and fmt.startswith(_ASCTIME_PREFIX):
        fmt = fmt[len(_ASCTIME_PREFIX) :]
    logging.basicConfig(level=level, format=fmt)
