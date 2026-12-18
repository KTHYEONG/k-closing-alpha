"""C17 (tape sweep runtime) probe in the checklist's N window, executed against journal fixtures."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any
import re
import textwrap
from datetime import datetime
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")
DOC = Path(__file__).resolve().parents[3] / "ops" / "probes" / "kca_probe.py"
D = date(2026, 11, 30)


def _c17_block() -> str:
    text = DOC.read_text()
    tail = text.split('\n    @check("C17")\n', 1)[1]
    return '@check("C17")\n' + textwrap.dedent(tail.split("\n    if not shifted(D):", 1)[0])


def _at(hms: str) -> datetime:
    return datetime.combine(D, datetime.strptime(hms, "%H:%M:%S").time(), KST)


def _run(start: str | None, lines: list[str]) -> dict[str, Any]:
    starting = [f"2026-11-30T{start}+0900 host kca-tape-sweep[1]: Starting kca-tape-sweep.service..."] if start else []
    emitted: list[tuple[str, str, dict[str, Any]]] = []

    def fake_jr(units: Any, since: Any, until: Any = None, pat: str | None = None, fmt: str = "cat") -> list[str]:
        source = starting + lines if fmt == "short-iso" else lines
        return [line for line in source if pat is None or re.search(pat, line)]

    namespace: dict[str, Any] = {
        "D": D,
        "at": lambda d, hms: datetime.combine(d, datetime.strptime(hms, "%H:%M:%S").time(), KST),
        "datetime": datetime,
        "re": re,
        "KST": KST,
        "jr": fake_jr,
        "check": lambda cid: lambda fn: fn(),
        "out": lambda cid, st, **detail: emitted.append((cid, st, detail)),
        "lv": lambda fail, warn=False: "FAIL" if fail else "WARN" if warn else "PASS",
        "shifted": lambda d: False,
    }
    exec(compile(_c17_block(), "C17", "exec"), namespace)  # noqa: S102 - execute the trusted repository probe
    ((cid, status, detail),) = emitted
    assert cid == "C17"
    return {"status": status, **detail}


def _uni(hms: str) -> str:
    return f"2026-11-30T{hms}+0900 host kca-run[1]: stage=tape_universe n=1800"


def _rep(hms: str, body: str) -> str:
    return f"2026-11-30T{hms}+0900 host kca-run[1]: stage=tape_sweep_report {body}"


def test_c17_passes_on_fast_run() -> None:
    got = _run("20:35:04", [_uni("20:53:45"), _rep("20:58:00", "needs=1408 pages=1234")])
    assert got["status"] == "PASS"
    assert got["scan_min"] == 18.7 and got["wait_min"] == 0.1


def test_c17_scan_excludes_archive_wait() -> None:
    got = _run("20:55:22", [_uni("21:05:00"), _rep("21:08:00", "needs=900 pages=610")])
    assert got["status"] == "PASS"
    assert got["scan_min"] == 9.6 and got["wait_min"] == 20.4


def test_c17_fails_on_zero_walk_deadline() -> None:
    got = _run(
        "20:55:22",
        [_uni("21:22:31"), "2026-11-30T21:22:31+0900 host kca-run[1]: sweep status=DEADLINE", _rep("21:23:00", "needs=2466 pages=0")],
    )
    assert got["status"] == "FAIL"
    assert got["deadline"] == 1


def test_c17_warns_on_partial_deadline() -> None:
    got = _run(
        "20:35:00",
        [_uni("20:50:00"), "2026-11-30T21:12:00+0900 host kca-run[1]: sweep status=DEADLINE", _rep("21:13:00", "needs=1598 pages=1038")],
    )
    assert got["status"] == "WARN"


def test_c17_noop_passes() -> None:
    got = _run("20:35:00", [_uni("20:39:00"), "2026-11-30T20:40:00+0900 host kca-run[1]: sweep stage=tape_sweep status=NOOP"])
    assert got["status"] == "PASS"
    assert got["needs"] == 0 and got["pages"] == 0


def test_c17_fails_without_report() -> None:
    got = _run("20:35:00", [_uni("20:50:00")])
    assert got["status"] == "FAIL"


def test_c17_warns_when_start_missing() -> None:
    got = _run(None, [_uni("20:50:00"), _rep("21:00:00", "needs=100 pages=50")])
    assert got["status"] == "WARN"
    assert got["scan_min"] is None
