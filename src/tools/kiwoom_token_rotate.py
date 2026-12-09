"""Rotate the shared Kiwoom token phase so its expiry avoids the decision window."""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import aiohttp

from src.api.kiwoom.client import KiwoomApiClient
from src.config import settings
from src.utils.cli_logging import CLI_LOG_FORMAT_TIMESTAMPED, configure_cli_logging

logger = logging.getLogger(__name__)

_SEOUL = ZoneInfo("Asia/Seoul")

RotationStatus = Literal["UNCHANGED", "ROTATED", "DRY_RUN"]


@dataclass(frozen=True)
class RotationOutcome:
    """Result of one token-phase rotation run."""

    status: RotationStatus
    previous_expiry: datetime
    new_expiry: datetime


def _window_to_seconds(spec: str) -> tuple[int, int]:
    start_raw, end_raw = str(spec).split("-", 1)
    start_h, start_m = start_raw.split(":", 1)
    end_h, end_m = end_raw.split(":", 1)
    return (int(start_h) * 3600 + int(start_m) * 60, int(end_h) * 3600 + int(end_m) * 60)


def expiry_in_protected_window(expires_at: datetime, windows: Sequence[str]) -> bool:
    """True when expires_at (KST wall time) falls inside any protected HH:MM-HH:MM window."""
    local = expires_at.astimezone(_SEOUL) if expires_at.tzinfo is not None else expires_at.replace(tzinfo=_SEOUL)
    second = local.hour * 3600 + local.minute * 60 + local.second
    for spec in windows:
        start, end = _window_to_seconds(spec)
        if start <= second < end:
            return True
    return False


async def rotate_kiwoom_token(
    client: KiwoomApiClient,
    session: Any,
    *,
    windows: Sequence[str],
    dry_run: bool,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> RotationOutcome:
    """Move the host-shared Kiwoom token's expiry out of protected windows.

    Leaves a usable record whose expiry is outside every protected window untouched. Otherwise revokes a usable
    record and replaces it through the shared store, so the new token is published for every consumer on the host.

    Returns:
        RotationOutcome(status in {"UNCHANGED", "ROTATED", "DRY_RUN"}, previous_expiry, new_expiry).

    Raises:
        RuntimeError: Revocation or reissuance failed, or the reissued token's expiry is unknown or still inside a
            protected window. The CLI exits non-zero so OnFailure alerts.
    """
    store = client._token_store()
    record = store.read()
    now = clock()
    margin = timedelta(seconds=client._TOKEN_EXPIRY_MARGIN_SECONDS)
    known = record.expires_at if record is not None else None
    usable = known is not None and known - margin > now
    if known is not None and usable and not expiry_in_protected_window(known, windows):
        return _log_outcome("UNCHANGED", known, known)
    previous = known if known is not None else now
    if dry_run:
        return _log_outcome("DRY_RUN", previous, previous)
    if record is not None:
        if usable:
            await client.revoke_token(session, record.access_token)
        replaced = await store.replace_rejected(record.access_token, lambda: client._issue_token(session))
    else:
        replaced = await store.get_or_issue(lambda: client._issue_token(session))
    if replaced.expires_at is None:
        raise RuntimeError("Kiwoom reissued token expiry unknown")
    if expiry_in_protected_window(replaced.expires_at, windows):
        raise RuntimeError("Kiwoom reissued token expiry still inside a protected window")
    return _log_outcome("ROTATED", previous, replaced.expires_at)


def _log_outcome(status: RotationStatus, previous: datetime, new: datetime) -> RotationOutcome:
    outcome = RotationOutcome(status=status, previous_expiry=previous, new_expiry=new)
    logger.info(
        "[SYS] stage=kiwoom_token_rotate status=%s prev_expiry=%s new_expiry=%s",
        outcome.status,
        outcome.previous_expiry.isoformat(),
        outcome.new_expiry.isoformat(),
    )
    return outcome


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "y", "on"):
        return True
    if text in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the systemd rotation timer."""
    configure_cli_logging(CLI_LOG_FORMAT_TIMESTAMPED)
    parser = argparse.ArgumentParser(description="Rotate the shared Kiwoom token phase out of protected windows.")
    parser.add_argument("--dry-run", dest="dry_run", nargs="?", const=True, default=False, type=_parse_bool)
    args = parser.parse_args(list(argv) if argv is not None else None)

    async def _run() -> RotationOutcome:
        timeout = aiohttp.ClientTimeout(total=60, connect=10, sock_read=30)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            client = KiwoomApiClient()
            return await rotate_kiwoom_token(
                client, session, windows=tuple(settings.KIWOOM_TOKEN_PROTECTED_WINDOWS), dry_run=bool(args.dry_run)
            )

    try:
        asyncio.run(_run())
    except RuntimeError as exc:
        logger.error("[SYS] stage=kiwoom_token_rotate status=FAILED reason=%s", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
