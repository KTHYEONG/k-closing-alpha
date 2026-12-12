from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import pytest


def _write_parquet(path: Path, rows: int, max_date: str) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"date": [max_date] * rows, "value": range(rows)})
    frame.to_parquet(path, index=False)


def _stat(relpath: str, rows: int, max_date: str, sha: str = "a" * 64) -> object:
    from src.tools.core_snapshot import CorePanelStat

    return CorePanelStat(relpath=relpath, sha256=sha, bytes=10, rows=rows, max_date=max_date)


def _manifest_json(entries: list) -> str:
    import dataclasses

    return json.dumps([dataclasses.asdict(e) for e in entries])


def test_core_snapshot_blocks_shrunk_panel() -> None:
    import tempfile

    from src.tools.core_snapshot import collect_core_stats, validate_core_panels

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(root / "data/history/price_history.parquet", 900, "2026-09-23")
        current = [s for s in collect_core_stats(root) if s.relpath == "data/history/price_history.parquet"]
        assert len(current) == 1
        previous = [_stat("data/history/price_history.parquet", 1000, "2026-09-23")]  # type: ignore[list-item]
        issues = validate_core_panels(current, previous)  # type: ignore[arg-type]
        assert any("rows_shrank" in issue and "price_history" in issue for issue in issues)


def test_core_snapshot_shrunk_blocks_upload_without_copy(tmp_path: Path, monkeypatch) -> None:
    from src.tools.core_snapshot import run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 900, "2026-09-23")
    prev = _stat("data/history/price_history.parquet", 1000, "2026-09-23")
    calls: list[list[str]] = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="2026-09-01/\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout=_manifest_json([prev]), stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    import pytest

    with pytest.raises(RuntimeError, match="rows_shrank"):
        run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)
    assert not any(c[1] == "copy" for c in calls)


def test_core_snapshot_blocks_regressed_max_date(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from src.tools.core_snapshot import run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 100, "2026-09-18")
    prev = _stat("data/history/price_history.parquet", 100, "2026-09-23")

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="2026-09-01/\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout=_manifest_json([prev]), stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    with pytest.raises(RuntimeError, match="max_date_regressed"):
        run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)


def test_core_snapshot_blocks_unreadable_parquet(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from src.tools.core_snapshot import collect_core_stats, run_core_snapshot, validate_core_panels

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    target = tmp_path / "data/history/price_history.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"truncated-parquet-bytes")
    current = collect_core_stats(tmp_path)
    matched = [s for s in current if s.relpath == "data/history/price_history.parquet"]
    assert len(matched) == 1
    assert validate_core_panels(matched, []) == ["core_panel:data/history/price_history.parquet:unreadable"]

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    with pytest.raises(RuntimeError, match="unreadable"):
        run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)


def test_core_snapshot_uploads_immutably_with_manifest(tmp_path: Path, monkeypatch) -> None:
    from src.tools.core_snapshot import CORE_SNAPSHOT_REMOTE_ROOT, run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 10, "2026-09-23")
    captured: dict[str, object] = {}
    calls: list[list[str]] = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "copy":
            assert "--immutable" in cmd
            assert "snapshots/2026-09-28/" in cmd[3]
            staging = Path(cmd[2])
            manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
            captured["manifest"] = manifest
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "purge":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    pruned = run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)
    assert pruned == []
    copy_calls = [c for c in calls if c[1] == "copy"]
    assert len(copy_calls) == 1
    assert copy_calls[0][3] == f"{CORE_SNAPSHOT_REMOTE_ROOT}/2026-09-28/"
    manifest = captured["manifest"]
    assert isinstance(manifest, list)
    by_rel = {item["relpath"]: item for item in manifest}
    assert "data/history/price_history.parquet" in by_rel
    assert len(by_rel["data/history/price_history.parquet"]["sha256"]) == 64


def test_core_snapshot_retention_keeps_weekly_and_monthly_anchors() -> None:
    from datetime import timedelta

    from src.tools.core_snapshot import select_snapshots_to_prune

    start = date(2026, 5, 4)
    names = [(start + timedelta(weeks=i)).isoformat() for i in range(20)]
    pruned = select_snapshots_to_prune(names)
    newest_8 = set(names[-8:])
    months = sorted({name[:7] for name in names})
    firsts = {min(n for n in names if n.startswith(month)) for month in months}
    keep = newest_8 | firsts
    assert all(name not in pruned for name in keep)
    assert pruned
    assert set(pruned) == set(names) - keep


def test_core_snapshot_never_prunes_when_too_few() -> None:
    from src.tools.core_snapshot import select_snapshots_to_prune

    names = ["2026-09-01", "2026-09-08", "2026-09-15", "2026-09-22", "2026-09-28"]
    assert select_snapshots_to_prune(names) == []


def test_core_snapshot_collects_paper_and_bundle_panels(tmp_path: Path) -> None:
    from src.tools.core_snapshot import collect_core_stats, core_panel_paths

    _write_parquet(tmp_path / "data/paper/fills.parquet", 3, "2026-09-20")
    bundle_file = tmp_path / "artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib"
    bundle_file.parent.mkdir(parents=True, exist_ok=True)
    bundle_file.write_bytes(b"bundle-bytes")
    registry_file = tmp_path / "artifacts/models/topk_ranker/retrain_registry.jsonl"
    registry_file.write_text("{}\n", encoding="utf-8")
    paths = core_panel_paths(tmp_path)
    rels = [p.relative_to(tmp_path).as_posix() for p in paths]
    assert "data/paper/fills.parquet" in rels
    assert "artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib" in rels
    assert "artifacts/models/topk_ranker/retrain_registry.jsonl" in rels
    stats = {s.relpath: s for s in collect_core_stats(tmp_path)}
    assert stats["data/paper/fills.parquet"].rows == 3
    assert stats["artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib"].rows is None


def test_core_snapshot_reads_decision_date_and_empty_frame(tmp_path: Path) -> None:
    import pandas as pd

    from src.tools.core_snapshot import collect_core_stats

    frame = pd.DataFrame({"decision_date": ["2026-09-18", "2026-09-20"], "v": [1, 2]})
    target = tmp_path / "data/parquet/topk_decisions.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    stats = {s.relpath: s for s in collect_core_stats(tmp_path)}
    assert stats["data/parquet/topk_decisions.parquet"].max_date == "2026-09-20"
    empty = tmp_path / "data/parquet/rank_pool_predictions.parquet"
    pd.DataFrame({"date": pd.to_datetime([])}).to_parquet(empty, index=False)
    stats2 = {s.relpath: s for s in collect_core_stats(tmp_path)}
    assert stats2["data/parquet/rank_pool_predictions.parquet"].max_date == ""


def test_core_snapshot_missing_file_reports_missing() -> None:
    from src.tools.core_snapshot import CorePanelStat, validate_core_panels

    prev = [CorePanelStat(relpath="data/history/archive.parquet", sha256="a" * 64, bytes=1, rows=5, max_date="2026-09-20")]
    assert validate_core_panels([], prev) == ["core_panel:data/history/archive.parquet:missing"]


def test_core_snapshot_resolve_and_listing_branches(monkeypatch, tmp_path: Path) -> None:
    import subprocess

    import src.tools.core_snapshot as module

    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/rclone")
    assert module._resolve_rclone_bin() == "/usr/bin/rclone"
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    assert module._resolve_rclone_bin().endswith("rclone")

    def _missing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="directory not found")

    assert module._list_remote_snapshot_dirs("rclone", _missing) == []

    def _boom(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    import pytest

    with pytest.raises(subprocess.CalledProcessError):
        module._list_remote_snapshot_dirs("rclone", _boom)

    def _cat_bad(cmd, **kwargs):
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout="not-json", stderr="")
        raise AssertionError

    assert module._read_remote_manifest("rclone", "2026-09-01", _cat_bad) == []

    def _cat_dict(cmd, **kwargs):
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout='{"a": 1}', stderr="")
        raise AssertionError

    assert module._read_remote_manifest("rclone", "2026-09-01", _cat_dict) == []

    def _cat_mixed(cmd, **kwargs):
        if cmd[1] == "cat":
            import json as _json

            payload = _json.dumps([{"relpath": "a", "sha256": "x", "bytes": 1, "rows": 1}, "bad", {"relpath": "b"}])
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
        raise AssertionError

    got = module._read_remote_manifest("rclone", "2026-09-01", _cat_mixed)
    assert [e.relpath for e in got] == ["a"]

    def _cat_missing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")

    assert module._read_remote_manifest("rclone", "2026-09-01", _cat_missing) == []


def test_core_snapshot_upload_and_prune_failures(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from datetime import date

    import pytest

    import src.tools.core_snapshot as module

    monkeypatch.setattr(module, "_resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 2, "2026-09-23")

    def _fail_upload(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "copy":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="drive down")
        raise AssertionError

    with pytest.raises(RuntimeError, match="upload failed"):
        module.run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_fail_upload)

    names = ["2026-05-04", "2026-05-11", "2026-05-18", "2026-05-25", "2026-06-01", "2026-06-08", "2026-06-15", "2026-06-22", "2026-06-29", "2026-09-28"]

    def _fail_prune(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(n + "/" for n in names[:-1]) + "\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")
        if cmd[1] == "copy":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "purge":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")
        raise AssertionError

    with pytest.raises(RuntimeError, match="prune failed"):
        module.run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_fail_prune)


def test_core_snapshot_prunes_old_snapshots_after_upload(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from datetime import date, timedelta

    import src.tools.core_snapshot as module

    monkeypatch.setattr(module, "_resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 2, "2026-09-23")
    start = date(2026, 5, 4)
    old = [(start + timedelta(weeks=i)).isoformat() for i in range(12)]
    purges: list[str] = []

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(n + "/" for n in old) + "\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not found")
        if cmd[1] == "copy":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "purge":
            purges.append(cmd[2])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(cmd)

    pruned = module.run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)
    assert pruned
    assert all(p.startswith(module.CORE_SNAPSHOT_REMOTE_ROOT) for p in pruned)
    assert purges == sorted(purges)


def test_core_snapshot_skips_symlinked_members(tmp_path: Path) -> None:
    from src.tools.core_snapshot import core_panel_paths

    paper_dir = tmp_path / "data/paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    real = paper_dir / "real.parquet"
    _write_parquet(real, 1, "2026-09-20")
    (paper_dir / "link.parquet").symlink_to(real)
    bundle_dir = tmp_path / "artifacts/models/topk_ranker"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_real = bundle_dir / "sizing_pipeline_bundle.joblib"
    bundle_real.write_bytes(b"bundle-bytes")
    (bundle_dir / "sizing_pipeline_bundle.joblib.bak").write_bytes(b"scratch")
    (bundle_dir / "bundle_link.json").symlink_to(bundle_real)
    rels = [p.relative_to(tmp_path).as_posix() for p in core_panel_paths(tmp_path)]
    assert "data/paper/real.parquet" in rels
    assert "data/paper/link.parquet" not in rels
    assert "artifacts/models/topk_ranker/bundle_link.json" not in rels


def test_core_snapshot_bundle_scratch_files_are_untracked(tmp_path: Path) -> None:
    from src.tools.core_snapshot import collect_core_stats, core_panel_paths, is_tracked_core_relpath

    bundle_dir = tmp_path / "artifacts/models/topk_ranker"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "sizing_pipeline_bundle.joblib").write_bytes(b"bundle-bytes")
    (bundle_dir / "retrain_registry.jsonl").write_text("{}\n", encoding="utf-8")
    (bundle_dir / "sizing_pipeline_bundle.joblib.bak").write_bytes(b"scratch")
    rels = [p.relative_to(tmp_path).as_posix() for p in core_panel_paths(tmp_path)]
    assert "artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib" in rels
    assert "artifacts/models/topk_ranker/retrain_registry.jsonl" in rels
    assert "artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib.bak" not in rels
    assert is_tracked_core_relpath("artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib.bak") is False
    assert is_tracked_core_relpath("artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib") is True
    assert is_tracked_core_relpath("data/history/other.parquet") is False


def test_core_snapshot_atomic_temp_is_not_a_core_path(tmp_path: Path) -> None:
    import uuid

    from src.tools.core_snapshot import core_panel_paths, is_tracked_core_relpath

    staged = tmp_path / f"data/paper/stage-ledger.parquet.{uuid.uuid4().hex}.tmp"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(b"in-flight")

    rels = [p.relative_to(tmp_path).as_posix() for p in core_panel_paths(tmp_path)]
    assert staged.relative_to(tmp_path).as_posix() not in rels
    assert is_tracked_core_relpath(staged.relative_to(tmp_path).as_posix()) is False


def test_core_snapshot_untracked_previous_entry_reports_no_missing() -> None:
    from src.tools.core_snapshot import validate_core_panels

    prev = [_stat("artifacts/models/topk_ranker/sizing_pipeline_bundle.joblib.bak", 0, "")]  # type: ignore[list-item]
    assert validate_core_panels([], prev) == []  # type: ignore[arg-type]


def test_core_snapshot_deleted_paper_ledger_reports_missing() -> None:
    from src.tools.core_snapshot import validate_core_panels

    prev = [_stat("data/paper/x.parquet", 5, "2026-09-20")]  # type: ignore[list-item]
    assert validate_core_panels([], prev) == ["core_panel:data/paper/x.parquet:missing"]  # type: ignore[arg-type]


def test_core_snapshot_accepted_missing_suppresses_only_missing(caplog) -> None:
    import logging

    from src.tools.core_snapshot import validate_core_panels

    prev = [
        _stat("data/paper/x.parquet", 5, "2026-09-20"),  # type: ignore[list-item]
        _stat("data/history/price_history.parquet", 1000, "2026-09-23"),  # type: ignore[list-item]
    ]
    current = [_stat("data/history/price_history.parquet", 900, "2026-09-23")]  # type: ignore[list-item]
    with caplog.at_level(logging.WARNING, logger="src.tools.core_snapshot"):
        issues = validate_core_panels(current, prev, accepted_missing=frozenset({"data/paper/x.parquet"}))  # type: ignore[arg-type]
    assert issues == ["core_panel:data/history/price_history.parquet:rows_shrank"]


def test_core_snapshot_accepted_missing_present_is_noop_warning(caplog) -> None:
    import logging

    from src.tools.core_snapshot import validate_core_panels

    current = [_stat("data/paper/x.parquet", 5, "2026-09-20")]  # type: ignore[list-item]
    prev = [_stat("data/paper/x.parquet", 5, "2026-09-20")]  # type: ignore[list-item]
    with caplog.at_level(logging.WARNING, logger="src.tools.core_snapshot"):
        issues = validate_core_panels(current, prev, accepted_missing=frozenset({"data/paper/x.parquet"}))  # type: ignore[arg-type]
    assert issues == []
    assert any("accepted_missing_noop" in rec.message for rec in caplog.records)


def test_core_snapshot_accepted_missing_releases_latch(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from datetime import date

    from src.tools.core_snapshot import run_core_snapshot, validate_core_panels

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _write_parquet(tmp_path / "data/history/price_history.parquet", 10, "2026-09-23")
    prev = [
        _stat("data/history/price_history.parquet", 10, "2026-09-23"),
        _stat("data/paper/x.parquet", 5, "2026-09-20"),
    ]
    captured: dict[str, object] = {}

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="2026-09-01/\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout=_manifest_json(prev), stderr="")
        if cmd[1] == "copy":
            manifest = json.loads((Path(cmd[2]) / "manifest.json").read_text(encoding="utf-8"))
            captured["manifest"] = manifest
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "purge":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    pruned = run_core_snapshot(
        tmp_path, today=date(2026, 9, 28), run_fn=_run, accepted_missing=frozenset({"data/paper/x.parquet"})
    )
    assert pruned == []
    manifest = captured["manifest"]
    assert isinstance(manifest, list)
    by_rel = {item["relpath"]: item for item in manifest}
    assert "data/paper/x.parquet" not in by_rel
    import dataclasses

    from src.tools.core_snapshot import CorePanelStat

    uploaded = [CorePanelStat(**item) for item in manifest]  # type: ignore[arg-type]
    current = [e for e in uploaded if e.relpath == "data/history/price_history.parquet"]
    assert validate_core_panels(current, uploaded) == []
    assert dataclasses.is_dataclass(uploaded[0])


def _form_project(tmp_path: Path) -> Path:
    import pandas as pd

    from src.data.parquet_codec import write_price_history_parquet
    from src.strategy.contract import derive_chg_ratio
    from src.tools.price_history_offsite import export_offsite_form

    days = pd.bdate_range("2026-07-28", "2026-09-04")
    frame = pd.DataFrame([{"date": d, "symbol": s, "open": 100 + i, "high": 105 + i, "low": 95 + i, "close": 100 + i,
                           "prev_close": 99 + i, "close_raw": 100.0 + i, "volume": 10, "market": "KOSPI"}
                          for s in ("000020", "005930") for i, d in enumerate(days)])
    frame["daily_change_pct"] = derive_chg_ratio(frame["close"].to_numpy(float), frame["prev_close"].to_numpy(float))
    source = tmp_path / "data/history/price_history.parquet"
    source.parent.mkdir(parents=True)
    write_price_history_parquet(frame, source)
    export_offsite_form(source, tmp_path / "data/history/price_history_offsite")
    return source


def test_core_snapshot_carries_price_history_form_with_shared_blobs(tmp_path: Path, monkeypatch) -> None:
    import pandas as pd

    from src.tools.core_snapshot import CORE_SNAPSHOT_BLOB_ROOT, CORE_SNAPSHOT_REMOTE_ROOT, run_core_snapshot
    from src.tools.price_history_offsite import rebuild_frame

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    source = _form_project(tmp_path)
    restored = tmp_path / "restore"
    calls: list[list[str]] = []
    remote_blobs = {"base/year=2026/month=07-0000000000000000.parquet"}  # an orphan from an older base

    def _run(cmd, **kwargs):
        import shutil

        calls.append(list(cmd))
        if cmd[1] == "lsf" and cmd[2] == "--dirs-only":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "lsf" and cmd[-1] == CORE_SNAPSHOT_BLOB_ROOT:
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(sorted(remote_blobs)), stderr="")
        if cmd[1] == "lsf":
            files = sorted(p.relative_to(restored).as_posix() for p in restored.rglob("*") if p.is_file() and not p.name.startswith("base"))
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(f for f in files if "/" not in f), stderr="")
        if cmd[1] == "copy":
            # Stage both uploads into one restore directory, as the documented restore does.
            src = Path(cmd[2])
            for path in src.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(src)
                    if cmd[3] != CORE_SNAPSHOT_BLOB_ROOT:
                        rel = rel.relative_to("data/history/price_history_offsite") if rel.parts[:3] == ("data", "history", "price_history_offsite") else None
                    if rel is not None:
                        (restored / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, restored / rel)
            if cmd[3] == f"{CORE_SNAPSHOT_REMOTE_ROOT}/2026-09-28/":
                assert not (src / "data/history/price_history.parquet").exists()
                assert (src / "data/history/price_history_offsite/_manifest.json").exists()
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout=(restored / "_manifest.json").read_text(), stderr="")
        if cmd[1] == "delete":
            listing = Path(cmd[cmd.index("--files-from-raw") + 1]).read_text().split()
            assert listing == sorted(remote_blobs)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    # When the weekly snapshot runs with a fresh nightly form
    run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)

    # Then blobs upload before the snapshot, the snapshot carries no monolith, orphan blobs are swept,
    # and the uploaded pieces rebuild the monolith exactly
    copies = [c[3] for c in calls if c[1] == "copy"]
    assert copies == [CORE_SNAPSHOT_BLOB_ROOT, f"{CORE_SNAPSHOT_REMOTE_ROOT}/2026-09-28/"]
    assert any(c[1] == "delete" for c in calls)
    pd.testing.assert_frame_equal(rebuild_frame(restored), pd.read_parquet(source), check_exact=True)


def test_core_snapshot_falls_back_to_monolith_when_form_is_stale(tmp_path: Path, monkeypatch) -> None:
    from src.tools.core_snapshot import run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _form_project(tmp_path)
    import json as _json

    manifest = tmp_path / "data/history/price_history_offsite/_manifest.json"
    raw = _json.loads(manifest.read_text())
    raw["source_sha256"] = "0" * 64
    manifest.write_text(_json.dumps(raw))
    uploaded: list[Path] = []

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "copy":
            uploaded.append(Path(cmd[2]))
            assert (Path(cmd[2]) / "data/history/price_history.parquet").exists()
            assert not (Path(cmd[2]) / "data/history/price_history_offsite").exists()
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    # When the nightly form was built from another monolith / Then the snapshot carries the monolith itself
    run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)
    assert len(uploaded) == 1


def test_price_history_form_with_missing_file_is_not_usable(tmp_path: Path) -> None:
    from src.tools.core_snapshot import collect_core_stats, usable_price_history_form

    _form_project(tmp_path)
    stat = next(s for s in collect_core_stats(tmp_path) if s.relpath == "data/history/price_history.parquet")
    assert usable_price_history_form(tmp_path, stat) is not None
    next((tmp_path / "data/history/price_history_offsite").glob("patch-*.parquet")).unlink()
    assert usable_price_history_form(tmp_path, stat) is None


def test_core_snapshot_blob_listing_failure_aborts_before_upload(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from src.tools.core_snapshot import CORE_SNAPSHOT_BLOB_ROOT, run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _form_project(tmp_path)

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf" and cmd[-1] == CORE_SNAPSHOT_BLOB_ROOT:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="quota")
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    with pytest.raises(RuntimeError, match="blob listing failed"):
        run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)


def test_blob_gc_keeps_everything_when_a_snapshot_is_unreadable() -> None:
    from src.tools.core_snapshot import CORE_SNAPSHOT_REMOTE_ROOT, _gc_price_history_blobs

    blobs = {"base/year=2026/month=07-aaaa.parquet"}

    def _runner(lsf_rc: dict[str, int], cat_rc: int):
        def _run(cmd, **kwargs):
            if cmd[1] == "lsf":
                name = cmd[-1].removeprefix(CORE_SNAPSHOT_REMOTE_ROOT + "/").split("/")[0]
                rc = lsf_rc[name]
                return subprocess.CompletedProcess(cmd, rc, stdout="_manifest.json\n" if rc == 0 else "", stderr="")
            if cmd[1] == "cat":
                return subprocess.CompletedProcess(cmd, cat_rc, stdout="{}", stderr="")
            raise AssertionError(f"no delete may run: {cmd}")
        return _run

    # A pre-form snapshot (no form dir) references nothing, but an unlistable one aborts the sweep
    assert _gc_price_history_blobs("rclone", ["2026-08-30", "2026-09-06"], blobs, _runner({"2026-08-30": 3, "2026-09-06": 1}, 0)) == 0
    # A manifest that cannot be read also aborts the sweep
    assert _gc_price_history_blobs("rclone", ["2026-09-06"], blobs, _runner({"2026-09-06": 0}, 1)) == 0
    assert _gc_price_history_blobs("rclone", ["2026-09-06"], blobs, _runner({"2026-09-06": 0}, 0)) == 0


def test_blob_gc_noop_when_all_referenced_and_raises_on_delete_failure() -> None:
    import pytest

    from src.tools.core_snapshot import _gc_price_history_blobs

    manifest = json.dumps({"schema_version": 1, "source_sha256": "s", "rows": 0, "columns": [], "files": [
        {"relpath": "base/year=2026/month=07-aaaa.parquet", "kind": "base", "md5": "a", "bytes": 1, "rows": 0},
        {"relpath": "patch-b.parquet", "kind": "patch", "md5": "b", "bytes": 1, "rows": 0},
        {"relpath": "deletes-c.parquet", "kind": "deletes", "md5": "c", "bytes": 1, "rows": 0}]})

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, stdout="_manifest.json\n", stderr="")
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, stdout=manifest, stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="drive error")

    # All blobs referenced: nothing to delete
    assert _gc_price_history_blobs("rclone", ["2026-09-06"], {"base/year=2026/month=07-aaaa.parquet"}, _run) == 0
    # An orphan whose delete fails raises
    with pytest.raises(RuntimeError, match="blob gc failed"):
        _gc_price_history_blobs("rclone", ["2026-09-06"], {"base/year=2026/month=07-aaaa.parquet", "base/x.parquet"}, _run)


def test_core_snapshot_blob_upload_failure_blocks_snapshot(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from src.tools.core_snapshot import run_core_snapshot

    monkeypatch.setattr("src.tools.core_snapshot._resolve_rclone_bin", lambda: "rclone")
    _form_project(tmp_path)
    copies: list[str] = []

    def _run(cmd, **kwargs):
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 3 if "-R" in cmd else 0, stdout="", stderr="")
        if cmd[1] == "copy":
            copies.append(cmd[3])
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="quota")
        raise AssertionError(f"unexpected call: {cmd}")

    with pytest.raises(RuntimeError, match="blob upload failed"):
        run_core_snapshot(tmp_path, today=date(2026, 9, 28), run_fn=_run)
    assert len(copies) == 1  # the snapshot itself is never uploaded without its blobs


def _write_dated(path, dates: list[str], *, statistics: bool = True) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"date": pd.to_datetime(dates), "v": list(range(len(dates)))})
    pq.write_table(table, path, row_group_size=2, write_statistics=statistics)


def test_unchanged_file_reuses_previous_fingerprint_and_changed_file_is_rehashed(tmp_path) -> None:
    from dataclasses import replace

    from src.tools.core_snapshot import collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    _write_dated(path, ["2026-09-01", "2026-09-02", "2026-09-03"])
    fresh = {s.relpath: s for s in collect_core_stats(tmp_path)}["data/history/price_history.parquet"]
    assert fresh.mtime_ns is not None and fresh.rows == 3 and fresh.max_date == "2026-09-03"

    marker = replace(fresh, sha256="f" * 64)
    reused = {s.relpath: s for s in collect_core_stats(tmp_path, [marker])}["data/history/price_history.parquet"]
    assert reused == marker

    _write_dated(path, ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04"])
    import os

    os.utime(path, ns=(marker.mtime_ns + 1_000_000_000, marker.mtime_ns + 1_000_000_000))
    redone = {s.relpath: s for s in collect_core_stats(tmp_path, [marker])}["data/history/price_history.parquet"]
    assert redone.sha256 != marker.sha256 and redone.rows == 4 and redone.max_date == "2026-09-04"


def test_previous_entry_without_mtime_is_never_reused(tmp_path) -> None:
    from src.tools.core_snapshot import CorePanelStat, collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    _write_dated(path, ["2026-09-01"])
    size = path.stat().st_size
    legacy = CorePanelStat(relpath="data/history/price_history.parquet", sha256="f" * 64, bytes=size, rows=1, max_date="2026-09-01")
    got = {s.relpath: s for s in collect_core_stats(tmp_path, [legacy])}["data/history/price_history.parquet"]
    assert got.sha256 != "f" * 64


@pytest.mark.parametrize("statistics", [True, False])
def test_max_date_from_footer_matches_column_read(tmp_path, statistics) -> None:
    from src.tools.core_snapshot import collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    _write_dated(path, ["2026-09-03", "2026-09-01", "2026-09-05", "2026-09-02", "2026-09-04"], statistics=statistics)
    stat = {s.relpath: s for s in collect_core_stats(tmp_path)}["data/history/price_history.parquet"]
    assert stat.rows == 5 and stat.max_date == "2026-09-05"


def test_empty_dated_panel_has_no_max_date(tmp_path) -> None:
    from src.tools.core_snapshot import collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    _write_dated(path, [])
    stat = {s.relpath: s for s in collect_core_stats(tmp_path)}["data/history/price_history.parquet"]
    assert stat.rows == 0 and stat.max_date == ""


def test_unparseable_date_column_yields_no_max_date(tmp_path) -> None:
    from src.tools.core_snapshot import collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": ["not-a-date", "zzz"], "v": [1, 2]}).to_parquet(path, index=False)
    stat = {s.relpath: s for s in collect_core_stats(tmp_path)}["data/history/price_history.parquet"]
    assert stat.rows == 2 and stat.max_date == "" and stat.sha256


def test_undated_panel_has_rows_but_no_max_date(tmp_path) -> None:
    from src.tools.core_snapshot import collect_core_stats

    path = tmp_path / "data" / "history" / "price_history.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["A", "B", "C"]}).to_parquet(path, index=False)
    stat = {s.relpath: s for s in collect_core_stats(tmp_path)}["data/history/price_history.parquet"]
    assert stat.rows == 3 and stat.max_date == ""
