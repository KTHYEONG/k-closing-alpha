from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[3]
PROBE = REPO / "ops" / "probes" / "kca_probe.py"
WINDOWS = ("M", "O", "E", "N", "W")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed interpreter and repo script path
        [sys.executable, str(PROBE), *args],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=REPO,
    )


@pytest.mark.parametrize("args", [(), ("X",), ("m",), ("M-extra",)])
def test_unknown_window_exits_2(args: tuple[str, ...]) -> None:
    proc = _run(*args)
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert proc.stderr.strip() == "usage: kca_probe.py <M|O|E|N|W> [YYYY-MM-DD]"


def test_dispatch_table_has_all_windows() -> None:
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    branches = set()
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left, comp = node.test.left, node.test.comparators[0]
            if isinstance(left, ast.Name) and left.id == "W" and isinstance(comp, ast.Constant):
                branches.add(comp.value)
    assert branches == set(WINDOWS)


def test_probe_compiles() -> None:
    compile(PROBE.read_text(encoding="utf-8"), str(PROBE), "exec")


def test_deploy_ships_probe_as_runtime_change() -> None:
    # deploy.yml resets the VPS checkout to the commit; a commit touching this path
    # must not be classified non-runtime by runtime_changed.sh, or it never reaches the host.
    script = (REPO / ".github" / "scripts" / "runtime_changed.sh").read_text(encoding="utf-8")
    match = re.search(r"^NON_RUNTIME='(.+)'$", script, re.MULTILINE)
    assert match is not None
    assert re.search(match.group(1), "ops/probes/kca_probe.py") is None


def test_a04_retired_from_probe_and_checklist() -> None:
    checklist = (REPO / "docs" / "vps-checklist.md").read_text(encoding="utf-8")
    retired = next(ln for ln in checklist.splitlines() if ln.startswith("- Retired IDs"))
    assert '@check("A04")' not in PROBE.read_text(encoding="utf-8")
    assert "`A04` → dropped 2026-12-04" in retired
    assert not any(ln.startswith("| A04 |") for ln in checklist.splitlines())


def test_p03_o_window_judges_p_when_nothing_to_exit() -> None:
    # 2026-12-07: P (12-04) had no entry, paper_exit SKIPped, and P03 FAILed on the absent D nav row.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    p_ledger = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "p_ledger")
    p03 = next(
        n for n in ast.walk(p_ledger)
        if isinstance(n, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and getattr(d.args[0], "value", None) == "P03" for d in n.decorator_list
        )
    )
    body = ast.unparse(p03)
    assert "if morning and (not len(row))" in body
    assert "basis = str(p)" in body
    assert "basis=basis" in body


def test_r02_e_window_accepts_only_unfilled_entry_reconcile() -> None:
    # 2026-12-09: mock entry 468670 stayed unfilled at close; R02 FAILed although P06 already WARNs it.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    e_block = next(
        n for n in tree.body
        if isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "W" and getattr(n.test.comparators[0], "value", None) == "E"
    )
    assigns = [
        n for n in ast.walk(e_block)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "reconcile_ok" for t in n.targets)
    ]
    assert len(assigns) == 1
    degraded = {
        c.value for c in ast.walk(assigns[0].value)
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value.startswith("DEGRADED")
    }
    assert degraded == {"DEGRADED:partial_or_unfilled"}
    p06 = [
        n for n in ast.walk(e_block)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "out"
        and len(n.args) > 1 and isinstance(n.args[1], ast.Call) and getattr(n.args[1].func, "id", "") == "lv"
        and getattr(n.args[0], "value", None) == "P06"
    ]
    assert len(p06) == 1
    warn_arg = p06[0].args[1].args[1]
    assert ast.unparse(warn_arg) == "rc.get('n_filled') != rc.get('n_intents')"


def test_c15_share_uses_scan_present_rows() -> None:
    # 2026-12-09: cohort names outside the Kiwoom ranking scan are NaN by design; the share is judged over scanned rows.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    c15 = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and getattr(d.args[0], "value", None) == "C15" for d in n.decorator_list
        )
    )
    body = ast.unparse(c15)
    assert "'kiwoom_received_at' in x" in body
    assert "x['kiwoom_received_at'].notna()" in body
    assert "scanned['kiwoom_cntr_str'].notna().mean()" in body
    assert "scan_rows == 0" in body
    assert "scan_rows=scan_rows" in body


def test_prune_time_matches_timer_unit() -> None:
    # 2026-12-14: the timer moved to 22:45 but the probe still judged prune at 21:00 and FAILed R01/B05 before it ran.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    assign = next(
        n for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PRUNE_HMS" for t in n.targets)
    )
    timer = (REPO / "deploy" / "systemd" / "kca-backup-prune.timer").read_text(encoding="utf-8")
    match = re.search(r"^OnCalendar=Mon\.\.Fri (\d{2}:\d{2}:\d{2}) Asia/Seoul$", timer, re.MULTILINE)
    assert match is not None
    assert assign.value.value == match.group(1)
    assert '"backup-prune", D, "21:00:00"' not in PROBE.read_text(encoding="utf-8")


def test_a03_recovered_unit_does_not_warn() -> None:
    # 2026-12-21 M: kca-retrain failed 12-20 17:40, rerun succeeded 17:43, yet A03 WARNed on the stale journal line.
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    a_alerts = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "a_alerts")
    body = ast.unparse(a_alerts)
    assert "'Result', '--value'" in body
    assert "lv(bool(unalerted), bool(open_failed))" in body
    assert "recovered=recovered or '-'" in body


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        # 2026-12-24: krx issued the shared PRIMARY token at 07:00, so the 07:05 warmup reused it.
        (["issued=False"], (["DATA_1", "PRIMARY"], ["PRIMARY"], [])),
        # The cache-date check fails after the issued= line was already logged.
        (["issued=True", "status=FAILED reason=x"], (["DATA_1"], [], ["PRIMARY"])),
        (["status=FAILED reason=x", "issued=True"], (["DATA_1", "PRIMARY"], [], [])),
    ],
)
def test_r05_counts_reused_tokens_and_last_slot_state(
    states: list[str], expected: tuple[list[str], list[str], list[str]]
) -> None:
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "warmup_slots")
    namespace: dict[str, Any] = {"re": re}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(PROBE), "exec"), namespace)  # noqa: S102 - repo code
    lines = ["stage=kis_token_warmup slot=DATA_1 key_id=c996 issued=True"]
    lines += [f"stage=kis_token_warmup slot=PRIMARY key_id=e0dc {state}" for state in states]
    assert namespace["warmup_slots"](" ".join(lines)) == expected
