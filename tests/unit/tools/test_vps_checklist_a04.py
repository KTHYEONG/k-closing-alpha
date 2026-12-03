"""A04 (dashboard kca card) probe in the checklist's M window, executed against status.json fixtures."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

DOC = Path(__file__).resolve().parents[3] / "ops" / "probes" / "kca_probe.py"


def _source() -> str:
    return DOC.read_text()


def _a04_block() -> str:
    tail = _source().split('\n    @check("A04")\n', 1)[1]
    return '@check("A04")\n' + textwrap.dedent(tail.split('\n\nif W == "O":', 1)[0])


def _probe_re() -> re.Pattern[str]:
    (line,) = [ln for ln in _source().splitlines() if ln.startswith("PROBE_CHECK_RE = ")]
    namespace: dict[str, Any] = {"re": re}
    exec(compile(line, "PROBE_CHECK_RE", "exec"), namespace)  # noqa: S102 - repository constant
    return namespace["PROBE_CHECK_RE"]


class _FakePath:
    def __init__(self, text: str) -> None:
        self._text = text

    def read_text(self) -> str:
        return self._text


def _card(name: str, checks: list[tuple[str, str]]) -> dict[str, Any]:
    return {"name": name, "checks": [{"id": cid, "level": lvl} for cid, lvl in checks]}


def _run(projects: list[dict[str, Any]] | None) -> dict[str, Any]:
    status = {"generated_at": "2026-12-03T07:30:00+09:00", "projects": projects or []}
    emitted: list[tuple[str, str, dict[str, Any]]] = []
    namespace: dict[str, Any] = {
        "re": re,
        "json": json,
        "Path": lambda _p: _FakePath(json.dumps(status)),
        "PROBE_CHECK_RE": _probe_re(),
        "check": lambda cid: lambda fn: fn(),
        "out": lambda cid, st, **detail: emitted.append((cid, st, detail)),
        "lv": lambda fail, warn=False: "FAIL" if fail else "WARN" if warn else "PASS",
    }
    exec(compile(_a04_block(), "A04", "exec"), namespace)  # noqa: S102 - execute the trusted repository probe
    ((cid, status_out, detail),) = emitted
    assert cid == "A04"
    return {"status": status_out, **detail}


def test_a04_ignores_own_probe_verdicts() -> None:
    result = _run([_card("kca", [("kca.probe_morning", "WARN"), ("kca.probe_open", "FAIL"), ("kca.daily_audit", "OK")])])
    assert result["status"] == "PASS"
    assert result["excluded"] == 2
    assert result["non_ok"] == "-"


def test_a04_warns_on_non_probe_check() -> None:
    result = _run([_card("kca", [("kca.daily_audit", "WARN"), ("kca.probe_morning", "WARN")])])
    assert result["status"] == "WARN"
    assert result["non_ok"] == [("kca.daily_audit", "WARN")]


def test_a04_warns_when_card_missing() -> None:
    result = _run([_card("other", [("other.daily_audit", "OK")])])
    assert result["status"] == "WARN"


def test_a04_all_ok_passes() -> None:
    result = _run([_card("kca", [("kca.daily_audit", "OK"), ("kca.probe_morning", "OK")])])
    assert result["status"] == "PASS"
    assert result["excluded"] == 1
