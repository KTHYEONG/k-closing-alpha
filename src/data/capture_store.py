"""Owner-local atomic raw capture and immutable decision storage."""

from __future__ import annotations

import functools
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator, Sequence
from datetime import date, datetime
from importlib import resources
from pathlib import Path
from typing import Any, Final

import pandas as pd
import zstandard as zstd

from src.config.collection import CollectionSettings
from src.data.capture_contracts import (
    GOOD_ENTRY_STATES,
    ArtifactRef,
    BrokerPayload,
    CaptureContext,
    CaptureDataset,
    CapturedResponse,
    CaptureManifest,
    CaptureStatus,
    Cohort,
    CoverageEntry,
    RawCaptureError,
    _require_path_safe,
    build_cohort,
)
from src.data.io_utils import atomic_write_bytes
from src.utils.file_lock import DEFAULT_LOCK_TIMEOUT_SECONDS, exclusive_file_lock, sidecar_lock_path

__all__ = ["CaptureStore", "resolve_capture_root"]

_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_LOCK_TIMEOUT_SECONDS = DEFAULT_LOCK_TIMEOUT_SECONDS
_DECLARED_DIR = "declared"
_DATE_DIR_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
RAW_ZSTD_DICT_ID: Final[str] = "raw-v1"
RAW_ZSTD_LEVEL: Final[int] = 9
RAW_SUFFIX_ZSTD: Final[str] = ".json.zst"
RAW_SUFFIX_GZIP: Final[str] = ".json.gz"


def resolve_capture_root(profile: CollectionSettings | None = None) -> Path:
    """Resolve the owner-local raw capture root.

    The collection root is an operator override (`COLLECTION_ROOT`); when unset, capture evidence
    lives under the history tree so backups and audits find it next to the canonical panels.
    Jobs that run with an explicit bounded `CollectionSettings` profile (auction, intraday archive,
    altdata, repair) take the override from that profile; jobs without a profile (collect, predict,
    price ingest, intraday store, backup tooling) take it from the application settings. The
    history fallback always comes from the application settings so a single `HISTORY_DIR` override
    relocates every job consistently.

    Args:
        profile: Explicit collection profile; None reads `COLLECTION_ROOT` from application settings.

    Returns:
        Absolute-or-relative `Path` exactly as configured (no resolution, no mkdir).
    """
    from src import settings as _settings

    if profile is not None:
        root = profile.COLLECTION_ROOT
        if root is not None:
            return Path(root)
        return Path(_settings.HISTORY_DIR) / "capture"
    root = _settings.COLLECTION_ROOT
    if root is not None:
        return Path(root)
    return Path(_settings.HISTORY_DIR) / "capture"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


@functools.cache
def _raw_zstd_dict() -> zstd.ZstdCompressionDict:
    data = (resources.files("src.data") / "capture_dicts" / f"{RAW_ZSTD_DICT_ID}.zdict").read_bytes()
    return zstd.ZstdCompressionDict(data)


def _decode_raw(rel: str, data: bytes) -> bytes:
    if rel.endswith(RAW_SUFFIX_GZIP):
        return gzip.decompress(data)
    if rel.endswith(RAW_SUFFIX_ZSTD):
        dictionary = _raw_zstd_dict()
        try:
            frame_dict_id = zstd.get_frame_parameters(data).dict_id
            if frame_dict_id != dictionary.dict_id():
                raise ValueError("unknown raw dictionary")
            return zstd.ZstdDecompressor(dict_data=dictionary).decompress(data)
        except zstd.ZstdError as exc:
            raise ValueError(f"corrupt raw evidence: {rel!r}") from exc
    raise ValueError(f"unsupported raw artifact suffix: {rel!r}")


class CaptureStore:
    """Preserve first-party acquisition evidence before lossy normalization.

    Raw responses and published snapshots are append-only artifacts. Manifests
    certify complete owner-local tasks without treating another collector's
    configuration or a filename as evidence of coverage.

    Args:
        root: Configured capture directory within project data storage.

    Raises:
        OSError: Storage or locking failure.
        ValueError: Unsafe artifact paths or inconsistent persisted evidence.
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._staging = self._root / "staging"
        self._staging.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        """Configured capture directory owning every artifact."""
        return self._root

    def _resolve(self, rel: str) -> Path:
        if os.path.isabs(rel) or ".." in Path(rel).parts:
            raise ValueError(f"unsafe artifact path: {rel!r}")
        full = self._root / rel
        base = os.path.realpath(self._root)
        target = os.path.realpath(full)
        if target != base and not target.startswith(base + os.sep):
            raise ValueError(f"artifact path escapes capture root: {rel!r}")
        return full

    def _publish_bytes(self, rel: str, data: bytes, rows: int | None) -> ArtifactRef:
        if len(data) > _MAX_ARTIFACT_BYTES:
            raise ValueError(f"artifact exceeds bounded size: {rel!r}")
        target = self._root / rel
        with exclusive_file_lock(sidecar_lock_path(target), timeout_seconds=_LOCK_TIMEOUT_SECONDS, purpose="publish"):
            if target.exists():
                existing = target.read_bytes()
                if existing == data:
                    return ArtifactRef(path=rel, sha256=_sha256(existing), bytes=len(existing), rows=rows)
                raise ValueError(f"conflicting immutable artifact identity: {rel!r}")
            atomic_write_bytes(target, data, mode=None)
            return ArtifactRef(path=rel, sha256=_sha256(data), bytes=len(data), rows=rows)

    def _check_ref(self, ref: ArtifactRef) -> bytes:
        full = self._resolve(ref.path)
        try:
            data = full.read_bytes()
        except FileNotFoundError:
            raise ValueError(f"missing referenced evidence: {ref.path!r}") from None
        if len(data) != ref.bytes or _sha256(data) != ref.sha256:
            raise ValueError(f"hash-inconsistent evidence: {ref.path!r}")
        return data

    @staticmethod
    def _envelope(response: CapturedResponse) -> dict[str, Any]:
        context = response.context
        scheduled = context.scheduled_at
        source_ts = response.source_timestamp
        source_pub = response.source_published_at
        return {
            "attempt_index": response.attempt_index,
            "context": {
                "capture_reason": context.capture_reason,
                "cohort_id": context.cohort_id,
                "dataset": context.dataset.value,
                "endpoint": context.endpoint,
                "run_id": context.run_id,
                "scheduled_at": scheduled.isoformat() if scheduled is not None else None,
                "session": context.session,
                "symbol": context.symbol,
                "trading_date": context.trading_date.isoformat(),
                "vendor": context.vendor,
                "venue": context.venue,
            },
            "continuation": dict(response.continuation),
            "error_type": response.error_type,
            "page_index": response.page_index,
            "payload": response.payload,
            "received_at": response.received_at.isoformat(),
            "request_started_at": response.request_started_at.isoformat(),
            "source_published_at": source_pub.isoformat() if source_pub is not None else None,
            "source_timestamp": source_ts.isoformat() if source_ts is not None else None,
            "status": response.status.value,
        }

    @staticmethod
    def _raw_rel(response: CapturedResponse) -> str:
        context = response.context
        symbol = context.symbol if context.symbol is not None else "nosymbol"
        name = f"{symbol}-p{response.page_index:04d}-a{response.attempt_index:02d}{RAW_SUFFIX_ZSTD}"
        # 동일 run이 여러 endpoint(예: PRICE의 KOSPI/KOSDAQ)를 순회할 때 심볼 없는
        # 첫 페이지 이름이 겹칠 수 있으므로 endpoint를 항상 경로에 반영한다.
        # 실측: 2026-09-20 price_ingest가 KOSPI/KOSDAQ 응답을 같은 경로로 써서
        # conflicting immutable artifact identity로 크래시.
        endpoint = re.sub(r"[^A-Za-z0-9_-]+", "-", str(context.endpoint)).strip("-") or "endpoint"
        return "/".join(
            [
                "raw",
                context.trading_date.isoformat(),
                context.vendor,
                context.dataset.value,
                endpoint,
                context.run_id,
                name,
            ]
        )

    def append_response(self, response: CapturedResponse) -> ArtifactRef:
        """Persist an unmodified market-response payload and its actual observation clocks.

        Args:
            response: Validated payload, route, cursor, and observation metadata.

        Returns:
            Content-verified reference to an immutable compressed artifact.

        Raises:
            OSError: Artifact publication failed.
            ValueError: Invalid JSON evidence or unsafe context.
        """
        compressor = zstd.ZstdCompressor(
            level=RAW_ZSTD_LEVEL, dict_data=_raw_zstd_dict(), write_checksum=True, write_content_size=True
        )
        data = compressor.compress(_canonical_json(self._envelope(response)))
        return self._publish_bytes(self._raw_rel(response), data, None)

    def _verify_manifest_refs(self, manifest: CaptureManifest) -> None:
        for ref in manifest.artifacts:
            self._check_ref(ref)
        for entry in manifest.entries:
            for ref in entry.raw_refs:
                self._check_ref(ref)

    def publish_manifest(self, manifest: CaptureManifest) -> ArtifactRef:
        """Publish coverage only after its referenced evidence has been verified.

        Args:
            manifest: Task result including every declared expected entry.

        Returns:
            Verified immutable manifest reference.

        Raises:
            ValueError: Missing references, inconsistent coverage, or identity conflict.
            OSError: Publication or lock failure.
        """
        if manifest.status == CaptureStatus.COMPLETE and any(
            entry.status not in GOOD_ENTRY_STATES for entry in manifest.entries
        ):
            raise ValueError("COMPLETE manifest cannot certify failed or pending entries")
        self._verify_manifest_refs(manifest)
        trading_date = manifest.context.trading_date.isoformat()
        rel = "/".join(
            ["manifests", trading_date, manifest.context.run_id, f"manifest-{manifest.status.value.lower()}.json"]
        )
        return self._publish_bytes(rel, _canonical_json(manifest.model_dump(mode="json")), None)

    @staticmethod
    def _decision_frame(frame: pd.DataFrame, cohort: Cohort) -> str:
        columns = list(frame.columns)
        symbol_col = "symbol" if "symbol" in columns else ("종목코드" if "종목코드" in columns else None)
        if symbol_col is None:
            raise ValueError("decision frame must carry a symbol column")
        if "admitted" not in columns:
            raise ValueError("decision frame must carry unchanged admission flags")
        if not {"snapshot_timestamp", "feature_available_timestamp"} <= set(columns):
            raise ValueError("decision frame must carry decision-time provenance columns")
        symbols = frame[symbol_col].astype(str).tolist()
        if set(symbols) != set(cohort.eligible_symbols) or len(symbols) != len(set(symbols)):
            raise ValueError("decision frame must retain every eligible cohort member exactly once")
        return symbol_col

    def publish_decision(
        self,
        frame: pd.DataFrame,
        *,
        cohort: Cohort,
        run_id: str,
        completed_at: datetime,
        entries: Sequence[CoverageEntry],
    ) -> ArtifactRef:
        """Freeze all decision-time values independently of later market outcomes.

        Args:
            frame: Enriched wide candidate input, including admission failures.
            cohort: Owner-local population and explicit eligibility rejections.
            run_id: Acquisition identity shared with raw response references.
            completed_at: Actual completion time of enrichment and persistence inputs.
            entries: Raw-response coverage for the declared acquisition task.

        Returns:
            Manifest reference to the immutable decision input and cohort.

        Raises:
            ValueError: Membership, timestamps, or evidence cannot be reconciled.
            OSError: Snapshot publication failed.
        """
        if completed_at.tzinfo is None or completed_at.utcoffset() is None:
            raise ValueError("completed_at must be timezone-aware")
        self._decision_frame(frame, cohort)
        stamps = pd.to_datetime(
            pd.concat([frame["snapshot_timestamp"], frame["feature_available_timestamp"]], ignore_index=True),
            errors="raise",
        )
        if stamps.dt.tz is None:
            stamps = stamps.dt.tz_localize("Asia/Seoul")
        floor = stamps.max().to_pydatetime()
        if completed_at < floor:
            raise ValueError("completed_at precedes decision-time evidence")
        stamped = frame.copy()
        stamped["capture_run_id"] = run_id
        stamped["cohort_id"] = cohort.cohort_id
        input_rel = "/".join(["decision", cohort.trading_date.isoformat(), run_id, "input.parquet"])
        input_ref = self._publish_bytes(input_rel, self._frame_bytes(stamped), len(stamped))
        listed = list(entries)
        status = (
            CaptureStatus.COMPLETE
            if all(entry.status in GOOD_ENTRY_STATES for entry in listed)
            else CaptureStatus.PARTIAL
        )
        first = listed[0] if listed else None
        manifest = CaptureManifest(
            schema_version=1,
            context=CaptureContext(
                trading_date=cohort.trading_date,
                run_id=run_id,
                dataset=first.dataset if first is not None else CaptureDataset.SCAN,
                vendor="owner-local",
                endpoint="decision-input",
                symbol=None,
                venue=first.venue if first is not None else "UNKNOWN",
                session=first.session if first is not None else "regular",
                capture_reason="decision-input",
                cohort_id=cohort.cohort_id,
                scheduled_at=None,
            ),
            cohort=cohort,
            completed_at=completed_at,
            entries=tuple(listed),
            artifacts=(input_ref,),
            status=status,
        )
        return self.publish_manifest(manifest)

    def _frame_bytes(self, frame: pd.DataFrame) -> bytes:
        tmp_path = self._staging / f"stage-{uuid.uuid4().hex}.parquet"
        try:
            frame.to_parquet(tmp_path, index=False)
            return tmp_path.read_bytes()
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    @staticmethod
    def _cutoff(available_by: datetime) -> datetime:
        if not isinstance(available_by, datetime) or available_by.tzinfo is None or available_by.utcoffset() is None:
            raise ValueError("available_by must be an aware cutoff")
        return available_by

    def _load_manifests(self, snapshot_date: str) -> tuple[CaptureManifest, ...]:
        day = date.fromisoformat(snapshot_date)
        day_dir = self._root / "manifests" / day.isoformat()
        if not day_dir.exists():
            return ()
        found: list[CaptureManifest] = []
        for path in sorted(day_dir.rglob("manifest-*.json")):
            try:
                raw = json.loads(path.read_bytes())
            except (OSError, ValueError) as exc:
                raise ValueError(f"unreadable manifest evidence: {path.name!r}") from exc
            try:
                manifest = CaptureManifest.model_validate(raw)
            except ValueError as exc:
                raise ValueError(f"invalid manifest evidence: {path.name!r}") from exc
            found.append(manifest)
        found.sort(key=lambda item: (item.completed_at, item.context.run_id))
        return tuple(found)

    def read_manifests(self, snapshot_date: str) -> tuple[CaptureManifest, ...]:
        """Expose verified owner-local task states for coverage auditing.

        Args:
            snapshot_date: Market date whose artifacts must be checked.

        Returns:
            Validated manifests ordered by completion time and run identity.

        Raises:
            ValueError: Existing evidence is unreadable or hash-inconsistent.
            OSError: The store cannot be read.
        """
        found = self._load_manifests(snapshot_date)
        for manifest in found:
            self._verify_manifest_refs(manifest)
        return found

    def _select_decision(
        self, snapshot_date: str, available_by: datetime, run_id: str | None
    ) -> CaptureManifest:
        cutoff = self._cutoff(available_by)
        qualifying = [
            item
            for item in self.read_manifests(snapshot_date)
            if item.status == CaptureStatus.COMPLETE
            and item.completed_at <= cutoff
            # Unnamed reads skip cohort-less task manifests (auction, roster) completing after the decision;
            # a named run stays selectable so its inconsistency is reported instead of hidden.
            and (item.cohort is not None if run_id is None else item.context.run_id == run_id)
        ]
        if not qualifying:
            raise FileNotFoundError(f"no qualifying verified decision capture: {snapshot_date!r}")
        return max(qualifying, key=lambda item: (item.completed_at, item.context.run_id))

    def read_decision(
        self, snapshot_date: str, *, available_by: datetime, run_id: str | None = None
    ) -> pd.DataFrame:
        """Load decision evidence observable before an explicit inference cutoff.

        Args:
            snapshot_date: Market date to replay.
            available_by: Aware cutoff of information available to the caller.
            run_id: Exact capture identity; None selects the latest qualifying run.

        Returns:
            A fresh frame retaining original decision values and provenance columns.

        Raises:
            FileNotFoundError: No qualifying verified decision capture exists.
            ValueError: Artifact hashes, clocks, or schema validation fail.
        """
        chosen = self._select_decision(snapshot_date, available_by, run_id)
        inputs = [ref for ref in chosen.artifacts if ref.path.endswith("/input.parquet")]
        if not inputs:
            raise ValueError("qualifying manifest carries no decision input")
        if chosen.cohort is None:
            raise ValueError("qualifying manifest carries no cohort")
        data = self._check_ref(inputs[0])
        tmp_path = self._staging / f"stage-{uuid.uuid4().hex}.parquet"
        try:
            tmp_path.write_bytes(data)
            frame = pd.read_parquet(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        cohort = chosen.cohort
        symbol_col = "symbol" if "symbol" in frame.columns else ("종목코드" if "종목코드" in frame.columns else None)
        if symbol_col is None:
            raise ValueError("persisted decision input carries no symbol column")
        symbols = frame[symbol_col].astype(str).tolist()
        if set(symbols) != set(cohort.eligible_symbols) or len(symbols) != len(set(symbols)):
            raise ValueError("persisted decision input cannot be reconciled with its cohort")
        return frame.copy()

    def read_frame(self, ref: ArtifactRef) -> pd.DataFrame:
        """Load a hash-verified normalized Parquet artifact as a fresh frame.

        Args:
            ref: Reference previously returned by publish_frame or carried by a manifest.

        Returns:
            Newly decoded frame; mutating it does not affect the stored evidence.

        Raises:
            ValueError: The artifact is missing or its bytes do not match the reference.
        """
        data = self._check_ref(ref)
        tmp_path = self._staging / f"stage-{uuid.uuid4().hex}.parquet"
        try:
            tmp_path.write_bytes(data)
            return pd.read_parquet(tmp_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def read_cohort(self, snapshot_date: str, *, available_by: datetime) -> Cohort:
        """Resolve a declared cohort without inferring it from trading picks or stale days.

        A PARTIAL decision manifest still declares the day's population; quote
        coverage does not change membership. Trading readers use read_decision,
        which accepts COMPLETE only.

        Args:
            snapshot_date: Exact actual trading date requested by the caller.
            available_by: Latest permitted capture publication time.

        Returns:
            Latest verified eligible and rejected cohort for that exact date.

        Raises:
            FileNotFoundError: The requested date has no qualifying cohort.
            ValueError: A manifest of the day is unreadable or invalid, or the chosen
                manifest's references are inconsistent.
        """
        cutoff = self._cutoff(available_by)
        qualifying = [
            item
            for item in self._load_manifests(snapshot_date)
            if item.status in (CaptureStatus.COMPLETE, CaptureStatus.PARTIAL)
            and item.completed_at <= cutoff
            and item.cohort is not None
        ]
        if not qualifying:
            raise FileNotFoundError(f"no qualifying cohort: {snapshot_date!r}")
        chosen = max(qualifying, key=lambda item: (item.completed_at, item.context.run_id))
        self._verify_manifest_refs(chosen)
        cohort = chosen.cohort
        assert cohort is not None
        return cohort

    def publish_cohort_declaration(self, cohort: Cohort, *, declared_at: datetime, retain_days: int) -> ArtifactRef:
        """Publish the day's population before its detail fetch, outside the decision manifests.

        A declaration is an availability record, not coverage evidence: it lives beside `manifests/`
        so no manifest reader can mistake it for a decision. The first declaration of a cohort keeps its
        `declared_at`, because that instant is when the population became observable. Declarations
        older than `retain_days` are pruned after each write; the removed content is derivable from the
        decision manifest.

        Args:
            cohort: Population identified before any detail fetch.
            declared_at: Aware instant at which the population became observable.
            retain_days: Calendar days of declarations kept, counted from `declared_at`.

        Returns:
            Immutable declaration reference.

        Raises:
            ValueError: Naive `declared_at`, or an existing declaration that fails validation.
            OSError: Publication fails.
        """
        if declared_at.tzinfo is None or declared_at.utcoffset() is None:
            raise ValueError("declared_at must be timezone-aware")
        rel = "/".join([_DECLARED_DIR, cohort.trading_date.isoformat(), f"{cohort.cohort_id}.json"])
        target = self._root / rel
        if target.exists():
            # The file is named by its cohort content hash, so a validated file already holds this cohort.
            self._load_declaration(target, cohort.trading_date)
            ref = self._publish_bytes(rel, target.read_bytes(), None)
        else:
            payload = _canonical_json(
                {"schema_version": 1, "declared_at": declared_at.isoformat(), "cohort": cohort.model_dump(mode="json")}
            )
            ref = self._publish_bytes(rel, payload, None)
        self._prune_declarations(declared_at.date(), retain_days)
        return ref

    def read_declared_cohort(self, snapshot_date: str, *, available_by: datetime) -> Cohort | None:
        """Resolve the latest population declared for an exact date and observable by the cutoff.

        Args:
            snapshot_date: Exact trading date requested by the caller.
            available_by: Latest permitted declaration time.

        Returns:
            The latest declaration with `declared_at <= available_by`, or None when none qualifies.

        Raises:
            ValueError: A declaration is malformed, hash-inconsistent, or belongs to another date.
        """
        cutoff = self._cutoff(available_by)
        day = date.fromisoformat(snapshot_date)
        day_dir = self._root / _DECLARED_DIR / day.isoformat()
        if not day_dir.is_dir():
            return None
        qualifying: list[tuple[datetime, str, Cohort]] = []
        for path in sorted(day_dir.glob("*.json")):
            declared_at, cohort = self._load_declaration(path, day)
            if declared_at <= cutoff:
                qualifying.append((declared_at, cohort.cohort_id, cohort))
        if not qualifying:
            return None
        return max(qualifying, key=lambda item: (item[0], item[1]))[2]

    @staticmethod
    def _load_declaration(path: Path, trading_date: date) -> tuple[datetime, Cohort]:
        try:
            raw_bytes = path.read_bytes()
            raw = json.loads(raw_bytes)
        except (OSError, ValueError) as exc:
            raise ValueError(f"unreadable cohort declaration: {path.name!r}") from exc
        if not isinstance(raw, dict) or set(raw) != {"schema_version", "declared_at", "cohort"} or raw["schema_version"] != 1:
            raise ValueError(f"malformed cohort declaration: {path.name!r}")
        try:
            declared_at = datetime.fromisoformat(raw["declared_at"])
            cohort = Cohort.model_validate(raw["cohort"])
            rebuilt = build_cohort(
                cohort.trading_date,
                cohort.scanned_symbols,
                cohort.eligible_symbols,
                cohort.rejections,
                eligibility_rule_version=cohort.eligibility_rule_version,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"malformed cohort declaration: {path.name!r}") from exc
        if declared_at.utcoffset() is None or cohort.trading_date != trading_date:
            raise ValueError(f"malformed cohort declaration: {path.name!r}")
        if rebuilt != cohort or path.stem != cohort.cohort_id:
            raise ValueError(f"hash-inconsistent cohort declaration: {path.name!r}")
        canonical = _canonical_json(
            {"schema_version": 1, "declared_at": raw["declared_at"], "cohort": cohort.model_dump(mode="json")}
        )
        if raw_bytes != canonical:
            raise ValueError(f"hash-inconsistent cohort declaration: {path.name!r}")
        return declared_at, cohort

    def _prune_declarations(self, today: date, retain_days: int) -> None:
        base = self._root / _DECLARED_DIR
        try:
            children = sorted(base.iterdir()) if base.is_dir() else []
        except OSError:
            return
        for child in children:
            if not _DATE_DIR_PATTERN.fullmatch(child.name) or child.is_symlink() or not child.is_dir():
                continue
            try:
                day = date.fromisoformat(child.name)
            except ValueError:
                continue
            if (today - day).days <= retain_days:
                continue
            try:
                shutil.rmtree(child)
            except OSError:
                continue

    def publish_frame(self, frame: pd.DataFrame, *, context: CaptureContext) -> ArtifactRef:
        """Retain an immutable normalized outcome independently of decision inputs.

        Args:
            frame: Normalized outcome rows with preserved nulls.
            context: Dated owner-local acquisition identity.
        Returns:
            Verified immutable Parquet reference.
        Raises:
            RawCaptureError: Durable publication fails.
            ValueError: Identity conflicts with an existing artifact.
        """
        symbol = context.symbol if context.symbol is not None else "nosymbol"
        rel = "/".join(
            [
                "normalized",
                context.trading_date.isoformat(),
                context.run_id,
                f"{context.dataset.value}-{symbol}.parquet",
            ]
        )
        try:
            return self._publish_bytes(rel, self._frame_bytes(frame), len(frame))
        except OSError as exc:
            raise RawCaptureError(str(exc)) from exc

    def read_artifact(self, ref: ArtifactRef) -> BrokerPayload:
        """Verify and read a serialized raw-response envelope without changing its clocks.

        Args:
            ref: Root-relative expected path, checksum and byte length.
        Returns:
            Decoded CapturedResponse envelope fields with unknown clocks unchanged.
        Raises:
            ValueError: Unsafe path, corrupt bytes or malformed serialized evidence.
            OSError: The artifact cannot be read.
        """
        full = self._resolve(ref.path)
        data = full.read_bytes()
        if len(data) != ref.bytes or _sha256(data) != ref.sha256:
            raise ValueError(f"hash-inconsistent evidence: {ref.path!r}")
        try:
            envelope: dict[str, Any] = json.loads(_decode_raw(ref.path, data).decode("utf-8"))
        except OSError as exc:
            raise ValueError(f"corrupt raw evidence: {ref.path!r}") from exc
        if not isinstance(envelope, dict) or "payload" not in envelope or "context" not in envelope:
            raise ValueError(f"malformed raw evidence: {ref.path!r}")
        return envelope

    def iter_run_envelopes(self, snapshot_date: str, run_id: str) -> Iterator[tuple[str, BrokerPayload]]:
        """Stream the raw envelopes of one run on one date, sorted by root-relative path.

        Args:
            snapshot_date: ISO trading date of the run.
            run_id: Path-safe capture identity; only artifacts of this run are yielded.

        Returns:
            Lazy iterator of (root-relative path, decoded envelope); empty when the run has no raw evidence.

        Raises:
            ValueError: Unsafe run identity, invalid date, or a raw artifact that is not gzip or dictionary-zstd JSON.
        """
        day = date.fromisoformat(snapshot_date)
        _require_path_safe(run_id, "run_id")
        rels = sorted(
            path.relative_to(self._root).as_posix()
            for suffix in (RAW_SUFFIX_ZSTD, RAW_SUFFIX_GZIP)
            for path in self._root.glob(f"raw/{day.isoformat()}/*/*/*/{glob.escape(run_id)}/*{suffix}")
        )
        return self._iter_envelopes(rels)

    def _iter_envelopes(self, rels: Sequence[str]) -> Iterator[tuple[str, BrokerPayload]]:
        for rel in rels:
            try:
                envelope = json.loads(_decode_raw(rel, self._resolve(rel).read_bytes()).decode("utf-8"))
            except (OSError, EOFError, ValueError) as exc:
                raise ValueError(f"corrupt raw evidence: {rel!r}") from exc
            if not isinstance(envelope, dict) or "payload" not in envelope or "context" not in envelope:
                raise ValueError(f"malformed raw evidence: {rel!r}")
            yield rel, envelope
