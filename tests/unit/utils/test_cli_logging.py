"""CLI logging single-entry-point invariant guards."""

from __future__ import annotations

import ast
import logging
from pathlib import Path


def test_format_applied_to_fresh_root(monkeypatch) -> None:
    from src.utils.cli_logging import CLI_LOG_FORMAT_TIMESTAMPED, configure_cli_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])

    configure_cli_logging(CLI_LOG_FORMAT_TIMESTAMPED)
    handler = root.handlers[-1]
    try:
        record = logging.LogRecord("probe", logging.INFO, __file__, 1, "x", None, None)
        assert handler.format(record).endswith("[INFO] x")
    finally:
        root.removeHandler(handler)


def test_existing_handlers_respected(monkeypatch) -> None:
    from src.utils.cli_logging import configure_cli_logging

    root = logging.getLogger()
    sentinel = logging.NullHandler()
    monkeypatch.setattr(root, "handlers", [sentinel])

    configure_cli_logging()

    assert root.handlers == [sentinel]


def _formatted_under(monkeypatch, env_value: str | None, fmt: str) -> str:
    from src.utils.cli_logging import configure_cli_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    if env_value is None:
        monkeypatch.delenv("JOURNAL_STREAM", raising=False)
    else:
        monkeypatch.setenv("JOURNAL_STREAM", env_value)

    configure_cli_logging(fmt)
    handler = root.handlers[-1]
    try:
        record = logging.LogRecord("probe", logging.INFO, __file__, 1, "x", None, None)
        return handler.format(record)
    finally:
        root.removeHandler(handler)


def test_journal_drops_asctime(monkeypatch) -> None:
    from src.utils.cli_logging import CLI_LOG_FORMAT_TIMESTAMPED

    assert _formatted_under(monkeypatch, "8:123", CLI_LOG_FORMAT_TIMESTAMPED) == "[INFO] x"


def test_no_journal_keeps_asctime(monkeypatch) -> None:
    from src.utils.cli_logging import CLI_LOG_FORMAT_TIMESTAMPED

    out = _formatted_under(monkeypatch, None, CLI_LOG_FORMAT_TIMESTAMPED)
    assert out.endswith("[INFO] x")
    assert out[:4].isdigit()


def test_journal_custom_format(monkeypatch) -> None:
    assert _formatted_under(monkeypatch, "8:123", "%(asctime)s %(levelname)s %(message)s") == "INFO x"


def test_plain_format_untouched(monkeypatch) -> None:
    from src.utils.cli_logging import CLI_LOG_FORMAT_PLAIN

    assert _formatted_under(monkeypatch, "8:123", CLI_LOG_FORMAT_PLAIN) == "x"


def _is_logging_config_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id == "logging" and func.attr == "basicConfig"
    return isinstance(func, ast.Name) and func.id == "configure_cli_logging"


def test_no_import_time_logging_configuration() -> None:
    offenders: list[str] = []
    for path in sorted(Path("src").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        offenders.extend(
            f"{path}:{node.lineno}"
            for node in tree.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and _is_logging_config_call(node.value)
        )
    assert offenders == []


def test_single_configuration_entry_point() -> None:
    hits: list[str] = []
    for path in sorted(Path("src").rglob("*.py")):
        if path == Path("src/utils/cli_logging.py"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if "logging.basicConfig(" in text:
            hits.append(str(path))
    assert hits == []
