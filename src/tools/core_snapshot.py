"""Immutable weekly/monthly snapshots of rebuild-irreplaceable core panels."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.config.base import RANK_POOL_PARQUET_NAME, TOPK_DECISIONS_PARQUET_NAME
from src.ml.retrain_gate import BUNDLE_FILENAME
from src.ml.retrain_registry import RETRAIN_REGISTRY_FILENAME
from src.tools.offsite_common import (
    DATED_DIR_RE as _DATED_DIR_RE,
)
from src.tools.offsite_common import (
    OFFSITE_REMOTE_BASE,
)
from src.tools.offsite_common import (
    resolve_rclone_bin as _resolve_rclone_bin,
)
from src.tools.offsite_common import (
    sha256_file as _sha256_file,
)
from src.tools.price_history_offsite import (
    KIND_BASE,
    MANIFEST_NAME,
    OFFSITE_FORM_RELPATH,
    PRICE_HISTORY_RELPATH,
    OffsiteFile,
    parse_manifest,
    read_manifest,
)
from src.utils.cli_logging import configure_cli_logging

logger = logging.getLogger(__name__)

CORE_SNAPSHOT_REMOTE_ROOT: str = OFFSITE_REMOTE_BASE + "/snapshots"
# Content-named price_history base files shared by every snapshot (not a dated dir, so retention never lists it).
CORE_SNAPSHOT_BLOB_ROOT: str = CORE_SNAPSHOT_REMOTE_ROOT + "/_blobs/price_history"
RCLONE_EXIT_DIRECTORY_NOT_FOUND: int = 3
CORE_SNAPSHOT_KEEP_WEEKLY: int = 8
CORE_SNAPSHOT_KEEP_MONTHLY: int = 12
CORE_ROW_SHRINK_TOLERANCE: float = 0.0

RCLONE_TIMEOUT_SEC: int = 600

FIXED_CORE_REL_PATHS: tuple[str, ...] = (
    "data/history/price_history.parquet",
    "data/history/archive.parquet",
    "data/parquet/" + TOPK_DECISIONS_PARQUET_NAME,
    "data/parquet/" + RANK_POOL_PARQUET_NAME,
)
PAPER_GLOB_DIR: str = "data/paper"
BUNDLE_DIR: str = "artifacts/models/topk_ranker"
CORE_BUNDLE_TRACKED_FILENAMES: tuple[str, ...] = (BUNDLE_FILENAME, RETRAIN_REGISTRY_FILENAME)

_DATE_COLUMNS: tuple[str, ...] = ("date", "decision_date", "trading_date")


@dataclass(frozen=True)
class CorePanelStat:
    """Integrity fingerprint of one core file.

    Attributes:
        relpath: Path relative to the project root.
        sha256: Content hash.
        bytes: File size.
        rows: Parquet row count, or None for non-parquet files.
        max_date: Max of the date column for dated panels ("" otherwise).
        mtime_ns: Modification time the fingerprint was taken at; None when unknown (older reports).
    """

    relpath: str
    sha256: str
    bytes: int
    rows: int | None
    max_date: str
    mtime_ns: int | None = None


def is_tracked_core_relpath(relpath: str) -> bool:
    """Whether a relpath belongs to the core set the integrity baseline guards.

    Fixed core panels, paper ledgers (data/paper/*.parquet) and the declared
    live-bundle files are tracked; operator scratch copies inside the bundle
    directory (*.bak, temp files) are not, so housekeeping cannot trip the
    missing-file alarm.
    """
    if relpath in FIXED_CORE_REL_PATHS:
        return True
    paper_prefix = PAPER_GLOB_DIR + "/"
    if relpath.startswith(paper_prefix):
        rest = relpath[len(paper_prefix):]
        return "/" not in rest and rest.endswith(".parquet")
    bundle_prefix = BUNDLE_DIR + "/"
    if relpath.startswith(bundle_prefix):
        rest = relpath[len(bundle_prefix):]
        return "/" not in rest and rest in CORE_BUNDLE_TRACKED_FILENAMES
    return False


def core_panel_paths(project_root: Path) -> tuple[Path, ...]:
    """Files whose loss or corruption cannot be rebuilt from vendor APIs alone.

    price_history.parquet, the decision archive (HISTORY_PARQUET_PATH),
    paper ledgers (PAPER_DIR/*.parquet), topk_decisions and
    rank_pool_predictions (PARQUET_DIR), and the live bundle directory with its
    retrain registry.
    """
    root = Path(project_root)
    paths: list[Path] = [root / rel for rel in FIXED_CORE_REL_PATHS]
    paper_dir = root / PAPER_GLOB_DIR
    if paper_dir.is_dir() and not paper_dir.is_symlink():
        for child in sorted(paper_dir.glob("*.parquet")):
            if child.is_symlink() or not child.is_file():
                continue
            if child not in paths:
                paths.append(child)
    bundle_dir = root / BUNDLE_DIR
    if bundle_dir.is_dir() and not bundle_dir.is_symlink():
        for child in sorted(bundle_dir.rglob("*")):
            if child.is_symlink() or not child.is_file():
                continue
            if not is_tracked_core_relpath(child.relative_to(root).as_posix()):
                continue
            if child not in paths:
                paths.append(child)
    return tuple(paths)


def _footer_max_date(parquet: pq.ParquetFile) -> str | None:
    """Max of the first present date column from row-group statistics; None when statistics cannot answer."""
    metadata = parquet.metadata
    if metadata.num_rows == 0:
        return ""
    paths = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
    for column in _DATE_COLUMNS:
        if column not in paths:
            continue
        index = paths.index(column)
        peaks: list[Any] = []
        for group in range(metadata.num_row_groups):
            stats = metadata.row_group(group).column(index).statistics
            if stats is None or not stats.has_min_max:
                return None
            peaks.append(stats.max)
        try:
            return str(max(pd.Timestamp(peak) for peak in peaks).date().isoformat())
        except (TypeError, ValueError):
            return None
    return ""


def _read_max_date(abs_path: Path) -> str:
    for column in _DATE_COLUMNS:
        try:
            values = pd.read_parquet(abs_path, columns=[column])[column]
            return str(pd.Timestamp(values.max()).date().isoformat())
        except Exception as exc:  # noqa: BLE001 - try next candidate date column
            logger.debug("[SYS] stage=core_snapshot date_column=%s skipped: %s", column, exc)
            continue
    return ""


def _stat_one(abs_path: Path, rel: str, previous: CorePanelStat | None = None) -> CorePanelStat | None:
    if not abs_path.exists() or abs_path.is_symlink() or not abs_path.is_file():
        return None
    try:
        st = abs_path.stat()
        size, mtime_ns = st.st_size, st.st_mtime_ns
        if (
            previous is not None
            and previous.sha256
            and previous.bytes == size
            and previous.mtime_ns is not None
            and previous.mtime_ns == mtime_ns
        ):
            return previous
        sha = _sha256_file(abs_path)
    except OSError:  # pragma: no cover - transient stat race
        return CorePanelStat(relpath=rel, sha256="", bytes=0, rows=None, max_date="")
    if abs_path.suffix != ".parquet":
        return CorePanelStat(relpath=rel, sha256=sha, bytes=size, rows=None, max_date="", mtime_ns=mtime_ns)
    try:
        parquet = pq.ParquetFile(str(abs_path))
        rows = int(parquet.metadata.num_rows)
        footer_max = _footer_max_date(parquet)
    except Exception:
        return CorePanelStat(relpath=rel, sha256="", bytes=size, rows=None, max_date="")
    max_date = footer_max if footer_max is not None else _read_max_date(abs_path)
    return CorePanelStat(relpath=rel, sha256=sha, bytes=size, rows=rows, max_date=max_date, mtime_ns=mtime_ns)


def collect_core_stats(project_root: Path, previous: Sequence[CorePanelStat] = ()) -> list[CorePanelStat]:
    """Stat every core panel; missing files are omitted for missing detection.

    A previous fingerprint whose (bytes, mtime_ns) still match is reused without rehashing; pass no
    previous stats to force a full content hash (the weekly core snapshot does).
    """
    root = Path(project_root)
    prior = {entry.relpath: entry for entry in previous}
    stats: list[CorePanelStat] = []
    for abs_path in core_panel_paths(root):
        try:
            rel = abs_path.relative_to(root).as_posix()
        except ValueError:  # pragma: no cover - defensive absolute-path guard
            continue
        entry = _stat_one(abs_path, rel, prior.get(rel))
        if entry is None:
            continue
        stats.append(entry)
    return stats


def validate_core_panels(
    stats: Sequence[CorePanelStat],
    previous: Sequence[CorePanelStat],
    *,
    accepted_missing: frozenset[str] = frozenset(),
) -> list[str]:
    """Detect corruption signatures before a copy can overwrite a good remote version.

    Previous entries are first filtered through is_tracked_core_relpath so a
    tracking-policy change never reports the untracked files as missing.
    Relpaths in accepted_missing are an explicit operator acknowledgement that
    a tracked file was removed on purpose; they are not reported.

    Returns:
        Issue strings `core_panel:<relpath>:<reason>` (unreadable, rows_shrank,
        max_date_regressed, missing); empty when valid.
    """
    current = {entry.relpath: entry for entry in stats}
    prev = {entry.relpath: entry for entry in previous if is_tracked_core_relpath(entry.relpath)}
    for relpath in sorted(accepted_missing):
        if relpath in current:
            logger.warning("[SYS] stage=core_snapshot accepted_missing_noop relpath=%s", relpath)
    issues: list[str] = []
    for relpath in sorted(set(prev) - set(current)):
        if relpath in accepted_missing:
            continue
        issues.append(f"core_panel:{relpath}:missing")
    for relpath in sorted(set(current)):
        entry = current[relpath]
        if not entry.sha256:
            issues.append(f"core_panel:{relpath}:unreadable")
            continue
        old = prev.get(relpath)
        if old is None:
            continue
        if (
            entry.rows is not None
            and old.rows is not None
            and float(entry.rows) < float(old.rows) - CORE_ROW_SHRINK_TOLERANCE
        ):
            issues.append(f"core_panel:{relpath}:rows_shrank")
        if entry.max_date and old.max_date and entry.max_date < old.max_date:
            issues.append(f"core_panel:{relpath}:max_date_regressed")
    return sorted(issues)


def _list_remote_snapshot_dirs(rclone: str, run_fn: Callable[..., subprocess.CompletedProcess[str]]) -> list[str]:
    listing = run_fn(
        [rclone, "lsf", "--dirs-only", CORE_SNAPSHOT_REMOTE_ROOT],
        capture_output=True,
        text=True,
        timeout=RCLONE_TIMEOUT_SEC,
        check=False,
    )
    if listing.returncode != 0:
        if "directory not found" in (listing.stderr or "").lower() or listing.returncode == 3:
            return []
        raise subprocess.CalledProcessError(listing.returncode, listing.args, listing.stdout, listing.stderr)
    names = [line.strip().rstrip("/") for line in listing.stdout.splitlines() if line.strip()]
    return sorted(name for name in names if _DATED_DIR_RE.match(name))


def select_snapshots_to_prune(snapshot_names: Sequence[str]) -> list[str]:
    """Apply keep-last-N weekly plus first-of-month retention."""
    names = sorted({name for name in snapshot_names if _DATED_DIR_RE.match(name)})
    if len(names) < CORE_SNAPSHOT_KEEP_WEEKLY:
        return []
    keep: set[str] = set(names[-CORE_SNAPSHOT_KEEP_WEEKLY:])
    months = sorted({name[:7] for name in names}, reverse=True)[:CORE_SNAPSHOT_KEEP_MONTHLY]
    for month in months:
        first = min(name for name in names if name.startswith(month))
        keep.add(first)
    return sorted(name for name in names if name not in keep)


def _read_remote_manifest(
    rclone: str, snapshot: str, run_fn: Callable[..., subprocess.CompletedProcess[str]]
) -> list[CorePanelStat]:
    remote = f"{CORE_SNAPSHOT_REMOTE_ROOT}/{snapshot}/manifest.json"
    result = run_fn(
        [rclone, "cat", remote],
        capture_output=True,
        text=True,
        timeout=RCLONE_TIMEOUT_SEC,
        check=False,
    )
    if result.returncode != 0:
        return []
    try:
        raw: object = json.loads(result.stdout)
    except ValueError:
        return []
    if not isinstance(raw, list):
        return []
    previous: list[CorePanelStat] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            previous.append(
                CorePanelStat(
                    relpath=str(item["relpath"]),
                    sha256=str(item["sha256"]),
                    bytes=int(item["bytes"]),
                    rows=None if item.get("rows") is None else int(item["rows"]),
                    max_date=str(item.get("max_date", "")),
                )
            )
        except (KeyError, ValueError, TypeError):
            continue
    return previous


def usable_price_history_form(project_root: Path, stat: CorePanelStat) -> tuple[OffsiteFile, ...] | None:
    """The nightly base + patch form when it was built from exactly this monolith, else None.

    A form whose manifest names another source sha (stale) or whose files are
    missing makes the snapshot fall back to carrying the monolith itself.
    """
    form = Path(project_root) / OFFSITE_FORM_RELPATH
    try:
        manifest = read_manifest(form)
    except (OSError, ValueError):
        return None
    if manifest.source_sha256 != stat.sha256:
        return None
    for entry in manifest.files:
        path = form / entry.relpath
        if not path.is_file() or path.stat().st_size != entry.bytes:
            return None
    return manifest.files


def _rclone(run_fn: Callable[..., subprocess.CompletedProcess[str]], cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return run_fn(cmd, capture_output=True, text=True, timeout=RCLONE_TIMEOUT_SEC, check=False)


def _list_remote_files(rclone: str, root: str, run_fn: Callable[..., subprocess.CompletedProcess[str]]) -> set[str] | None:
    """Recursive file listing; empty set when the directory does not exist, None on any other failure."""
    listing = _rclone(run_fn, [rclone, "lsf", "-R", "--files-only", root])
    if listing.returncode == RCLONE_EXIT_DIRECTORY_NOT_FOUND:
        return set()
    if listing.returncode != 0:
        return None
    return {line.strip() for line in listing.stdout.splitlines() if line.strip()}


def _gc_price_history_blobs(
    rclone: str, kept_snapshots: Sequence[str], blobs: set[str], run_fn: Callable[..., subprocess.CompletedProcess[str]]
) -> int:
    """Delete blobs no kept snapshot references; any unreadable snapshot aborts the sweep (keeps everything)."""
    referenced: set[str] = set()
    for name in kept_snapshots:
        form_root = f"{CORE_SNAPSHOT_REMOTE_ROOT}/{name}/{OFFSITE_FORM_RELPATH}"
        listed = _list_remote_files(rclone, form_root, run_fn)
        if listed is None:
            logger.warning("[SYS] stage=core_snapshot blob_gc=ABORTED reason=unlistable snapshot=%s", name)
            return 0
        if MANIFEST_NAME not in listed:
            continue
        shown = _rclone(run_fn, [rclone, "cat", f"{form_root}/{MANIFEST_NAME}"])
        try:
            if shown.returncode != 0:
                raise ValueError(f"rclone cat exit {shown.returncode}")
            referenced |= {f.relpath for f in parse_manifest(shown.stdout).files if f.kind == KIND_BASE}
        except ValueError:
            logger.warning("[SYS] stage=core_snapshot blob_gc=ABORTED reason=unreadable_manifest snapshot=%s", name)
            return 0
    stale = sorted(blobs - referenced)
    if not stale:
        return 0
    with tempfile.TemporaryDirectory(prefix="core-snapshot-gc-") as scratch:
        listing = Path(scratch) / "stale.txt"
        listing.write_text("".join(f"{rel}\n" for rel in stale), encoding="utf-8")
        deleted = _rclone(run_fn, [rclone, "delete", CORE_SNAPSHOT_BLOB_ROOT, "--files-from-raw", str(listing)])
    if deleted.returncode != 0:
        raise RuntimeError(f"core snapshot blob gc failed: {(deleted.stderr or '').strip()}")
    return len(stale)


def run_core_snapshot(
    project_root: Path,
    *,
    today: date,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    accepted_missing: frozenset[str] = frozenset(),
) -> list[str]:
    """Copy validated core files to an immutable dated snapshot and apply retention.

    Snapshots live outside `_deleted`, are written with `rclone copy --immutable`
    under snapshots/<YYYY-MM-DD>/ with a manifest.json of CorePanelStat, and are
    pruned only by keep-last-N weekly + first-snapshot-of-month rules, never by age.

    Returns:
        Remote snapshot paths pruned by retention.

    Raises:
        RuntimeError: Validation issues (nothing is uploaded) or an rclone failure.
    """
    root = Path(project_root)
    rclone = _resolve_rclone_bin()
    stats = collect_core_stats(root)
    names = _list_remote_snapshot_dirs(rclone, run_fn)
    previous: list[CorePanelStat] = []
    if names:
        previous = _read_remote_manifest(rclone, names[-1], run_fn)
    issues = validate_core_panels(stats, previous, accepted_missing=accepted_missing)
    if issues:
        raise RuntimeError(f"core snapshot validation failed: {'; '.join(issues)}")
    day = today.isoformat()
    ph_stat = next((entry for entry in stats if entry.relpath == PRICE_HISTORY_RELPATH), None)
    form_files = usable_price_history_form(root, ph_stat) if ph_stat is not None else None
    blobs: set[str] = set()
    if form_files is not None:
        listed = _list_remote_files(rclone, CORE_SNAPSHOT_BLOB_ROOT, run_fn)
        if listed is None:
            raise RuntimeError("core snapshot blob listing failed")
        blobs = listed
    with tempfile.TemporaryDirectory(prefix="core-snapshot-") as staging_name:
        staging = Path(staging_name) / "snapshot"
        staging.mkdir()
        for entry in stats:
            if form_files is not None and entry.relpath == PRICE_HISTORY_RELPATH:
                continue
            src = root / entry.relpath
            dest = staging / entry.relpath
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        if form_files is not None:
            form = root / OFFSITE_FORM_RELPATH
            blob_stage = Path(staging_name) / "blobs"
            missing = [f for f in form_files if f.kind == KIND_BASE and f.relpath not in blobs]
            for item in form_files:
                dest = (blob_stage if item.kind == KIND_BASE else staging / OFFSITE_FORM_RELPATH) / item.relpath
                if item.kind != KIND_BASE or item in missing:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(form / item.relpath, dest)
            (staging / OFFSITE_FORM_RELPATH).mkdir(parents=True, exist_ok=True)
            shutil.copy2(form / MANIFEST_NAME, staging / OFFSITE_FORM_RELPATH / MANIFEST_NAME)
            if missing:
                # Blobs land before the snapshot that references them.
                sent = _rclone(run_fn, [rclone, "copy", str(blob_stage), CORE_SNAPSHOT_BLOB_ROOT, "--immutable"])
                if sent.returncode != 0:
                    raise RuntimeError(f"core snapshot blob upload failed: {(sent.stderr or '').strip()}")
                blobs |= {f.relpath for f in missing}
        manifest = staging / "manifest.json"
        manifest.write_text(
            json.dumps([asdict(entry) for entry in sorted(stats, key=lambda e: e.relpath)], sort_keys=True),
            encoding="utf-8",
        )
        dest_remote = f"{CORE_SNAPSHOT_REMOTE_ROOT}/{day}/"
        uploaded = run_fn(
            [rclone, "copy", str(staging), dest_remote, "--immutable"],
            capture_output=True,
            text=True,
            timeout=RCLONE_TIMEOUT_SEC,
            check=False,
        )
        if uploaded.returncode != 0:
            raise RuntimeError(f"core snapshot upload failed: {(uploaded.stderr or '').strip()}")
    all_names = sorted(set(names) | {day})
    pruned: list[str] = []
    for name in select_snapshots_to_prune(all_names):
        target = f"{CORE_SNAPSHOT_REMOTE_ROOT}/{name}"
        purged = run_fn(
            [rclone, "purge", target],
            capture_output=True,
            text=True,
            timeout=RCLONE_TIMEOUT_SEC,
            check=False,
        )
        if purged.returncode != 0:
            raise RuntimeError(f"core snapshot prune failed: {target}")
        pruned.append(target)
    blobs_removed = 0
    if form_files is not None:
        kept = sorted(set(all_names) - {target.rsplit("/", 1)[1] for target in pruned})
        blobs_removed = _gc_price_history_blobs(rclone, kept, blobs, run_fn)
    logger.info(
        "[SYS] stage=core_snapshot date=%s files=%d pruned=%d price_history_form=%s blobs=%d blobs_removed=%d",
        day, len(stats), len(pruned), form_files is not None, len(blobs), blobs_removed,
    )
    return pruned


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI entry; logic covered via run_core_snapshot scenarios
    """CLI entry for the weekly core snapshot systemd unit."""
    import argparse
    import time as _time
    from zoneinfo import ZoneInfo

    parser = argparse.ArgumentParser(description="Immutable snapshot of rebuild-irreplaceable core panels")
    parser.add_argument("--accept-missing", action="append", default=[], metavar="RELPATH")
    args = parser.parse_args(argv)
    project_root = Path.cwd()
    today = date.today().isoformat()
    import datetime as _dt

    kst = _dt.datetime.now(ZoneInfo("Asia/Seoul")).date()
    started = _time.monotonic()
    try:
        pruned = run_core_snapshot(project_root, today=kst, accepted_missing=frozenset(args.accept_missing))
    except RuntimeError as exc:
        logger.info("[SYS] stage=core_snapshot date=%s status=failed duration_s=%.0f error=%s", today, _time.monotonic() - started, exc)
        raise SystemExit(1) from exc
    logger.info("[SYS] stage=core_snapshot date=%s status=ok duration_s=%.0f pruned=%s", today, _time.monotonic() - started, pruned)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    configure_cli_logging()
    main()
