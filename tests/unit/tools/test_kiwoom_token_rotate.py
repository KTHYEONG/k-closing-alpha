from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from src.api.shared_token import IssuedToken
from src.tools.kiwoom_token_rotate import expiry_in_protected_window, rotate_kiwoom_token

_SEOUL = ZoneInfo("Asia/Seoul")
_WINDOWS = ("15:10-15:40",)
_DAY = "2030-10-02"
_NEXT_DAY = "2030-10-03"
_NOW = datetime(2030, 10, 2, 7, 0, 0, tzinfo=_SEOUL)


def _at(hms: str, day: str = _DAY) -> datetime:
    return datetime.strptime(f"{day}{hms}", "%Y-%m-%d%H:%M:%S").replace(tzinfo=_SEOUL)


@dataclass(frozen=True)
class _Stored:
    access_token: str
    expires_at: datetime | None


class _FakeStore:
    def __init__(self, client: _FakeClient, record: _Stored | None) -> None:
        self._client = client
        self.record = record
        self.get_or_issue_calls = 0
        self.replace_calls: list[str] = []

    def read(self) -> _Stored | None:
        return self.record

    async def get_or_issue(self, issue: Any) -> _Stored:
        self.get_or_issue_calls += 1
        return await self._publish(issue)

    async def replace_rejected(self, rejected_token: str, issue: Any) -> _Stored:
        self.replace_calls.append(rejected_token)
        return await self._publish(issue)

    async def _publish(self, issue: Any) -> _Stored:
        issued = await issue()
        expires_at = None if issued.expires_in_seconds is None else _NOW + timedelta(seconds=issued.expires_in_seconds)
        self.record = _Stored(issued.access_token, expires_at)
        return self.record


class _FakeClient:
    _TOKEN_EXPIRY_MARGIN_SECONDS = 300.0

    def __init__(self, expiries: list[datetime | None], record: _Stored | None = None, revoke_code: int = 0) -> None:
        self._expiries = list(expiries)
        self.revoke_code = revoke_code
        self.issue_calls = 0
        self.revoked: list[str] = []
        self.store = _FakeStore(self, record)

    def _token_store(self) -> _FakeStore:
        return self.store

    async def _issue_token(self, session: Any) -> IssuedToken:
        idx = self.issue_calls
        self.issue_calls += 1
        expires_at = self._expiries[idx]
        seconds = None if expires_at is None else (expires_at - _NOW).total_seconds()
        return IssuedToken(f"tok-{idx + 1}", seconds)

    async def revoke_token(self, session: Any, token: str) -> None:
        self.revoked.append(token)
        if self.revoke_code != 0:
            raise RuntimeError(f"Kiwoom token revocation failed: {self.revoke_code}")


def _usable(expires_at: datetime | None) -> _Stored:
    return _Stored("old-tok", expires_at)


def _rotate(client: _FakeClient, *, dry_run: bool = False) -> Any:
    return asyncio.run(
        rotate_kiwoom_token(client, object(), windows=_WINDOWS, dry_run=dry_run, clock=lambda: _NOW)
    )


def test_fine_record_is_unchanged_without_vendor_call() -> None:
    client = _FakeClient([], record=_usable(_at("07:10:00", _NEXT_DAY)))
    outcome = _rotate(client)
    assert outcome.status == "UNCHANGED"
    assert outcome.previous_expiry == outcome.new_expiry == _at("07:10:00", _NEXT_DAY)
    assert client.issue_calls == 0
    assert client.revoked == []
    assert client.store.replace_calls == []
    assert client.store.get_or_issue_calls == 0


def test_record_in_window_rotates_through_store() -> None:
    client = _FakeClient([_at("07:10:01", _NEXT_DAY)], record=_usable(_at("15:20:06")))
    outcome = _rotate(client)
    assert outcome.status == "ROTATED"
    assert outcome.previous_expiry == _at("15:20:06")
    assert outcome.new_expiry == _at("07:10:01", _NEXT_DAY)
    assert client.revoked == ["old-tok"]
    assert client.store.replace_calls == ["old-tok"]
    assert client.issue_calls == 1
    assert client.store.record is not None and client.store.record.access_token == "tok-1"


def test_unknown_expiry_rotates() -> None:
    client = _FakeClient([_at("07:10:01", _NEXT_DAY)], record=_usable(None))
    outcome = _rotate(client)
    assert outcome.status == "ROTATED"
    assert outcome.previous_expiry == _NOW
    assert client.revoked == []
    assert client.store.replace_calls == ["old-tok"]
    assert client.store.record is not None and client.store.record.access_token == "tok-1"


def test_missing_record_issues_via_get_or_issue() -> None:
    client = _FakeClient([_at("07:10:01", _NEXT_DAY)], record=None)
    outcome = _rotate(client)
    assert outcome.status == "ROTATED"
    assert client.store.get_or_issue_calls == 1
    assert client.store.replace_calls == []
    assert client.revoked == []


def test_expired_record_is_replaced_without_revoke() -> None:
    client = _FakeClient([_at("07:10:01", _NEXT_DAY)], record=_usable(_at("06:00:00")))
    outcome = _rotate(client)
    assert outcome.status == "ROTATED"
    assert client.revoked == []
    assert client.store.replace_calls == ["old-tok"]


def test_reissued_still_in_window_raises() -> None:
    client = _FakeClient([_at("15:25:00")], record=_usable(_at("15:20:06")))
    with pytest.raises(RuntimeError, match="still inside"):
        _rotate(client)


def test_reissued_unknown_expiry_raises() -> None:
    client = _FakeClient([None], record=_usable(_at("15:20:06")))
    with pytest.raises(RuntimeError, match="expiry unknown"):
        _rotate(client)
    assert client.store.record is not None and client.store.record.expires_at is None


def test_dry_run_never_calls_vendor() -> None:
    client = _FakeClient([], record=_usable(_at("15:20:06")))
    outcome = _rotate(client, dry_run=True)
    assert outcome.status == "DRY_RUN"
    assert outcome.previous_expiry == outcome.new_expiry == _at("15:20:06")
    assert client.issue_calls == 0
    assert client.revoked == []
    assert client.store.replace_calls == []
    assert client.store.get_or_issue_calls == 0


def test_revoke_failure_surfaces_without_reissue() -> None:
    client = _FakeClient([_at("07:10:01", _NEXT_DAY)], record=_usable(_at("15:20:06")), revoke_code=1)
    with pytest.raises(RuntimeError, match="revocation failed"):
        _rotate(client)
    assert client.revoked == ["old-tok"]
    assert client.issue_calls == 0
    assert client.store.replace_calls == []


def test_window_boundaries_are_start_inclusive_end_exclusive() -> None:
    assert expiry_in_protected_window(_at("15:10:00"), _WINDOWS) is True
    assert expiry_in_protected_window(_at("15:40:00"), _WINDOWS) is False
    assert expiry_in_protected_window(_at("15:09:59"), _WINDOWS) is False


def test_every_outcome_logs_sys_stage_line(caplog) -> None:
    client = _FakeClient([], record=_usable(_at("07:10:00", _NEXT_DAY)))
    with caplog.at_level(logging.INFO):
        _rotate(client)
    assert "[SYS] stage=kiwoom_token_rotate status=UNCHANGED" in caplog.text


def test_cli_exits_nonzero_when_reissue_stays_in_window(monkeypatch) -> None:
    import src.tools.kiwoom_token_rotate as rotate_mod

    client = _patched_cli(monkeypatch, [_at("15:25:00")], record=_usable(_at("15:20:06")))
    assert rotate_mod.main([]) == 1
    assert client.issue_calls == 1


def _patched_cli(monkeypatch, expiries: list, record: _Stored | None = None) -> _FakeClient:
    import src.tools.kiwoom_token_rotate as rotate_mod

    client = _FakeClient(expiries, record=record)
    monkeypatch.setattr(rotate_mod, "KiwoomApiClient", lambda: client)
    monkeypatch.setattr(rotate_mod.settings, "KIWOOM_TOKEN_PROTECTED_WINDOWS", _WINDOWS)

    class _SessionFactory:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> object:
            return object()

        async def __aexit__(self, *exc: Any) -> bool:
            return False

    monkeypatch.setattr(rotate_mod.aiohttp, "ClientSession", _SessionFactory)
    return client


def test_cli_reports_unchanged_and_exits_zero(monkeypatch) -> None:
    import src.tools.kiwoom_token_rotate as rotate_mod

    client = _patched_cli(monkeypatch, [], record=_usable(_at("07:10:00", _NEXT_DAY)))
    assert rotate_mod.main([]) == 0
    assert client.revoked == []


def test_cli_dry_run_flag_never_revokes(monkeypatch) -> None:
    import src.tools.kiwoom_token_rotate as rotate_mod

    client = _patched_cli(monkeypatch, [], record=_usable(_at("15:20:06")))
    assert rotate_mod.main(["--dry-run"]) == 0
    assert client.revoked == []


def test_cli_explicit_dry_run_false_rotates(monkeypatch) -> None:
    import src.tools.kiwoom_token_rotate as rotate_mod

    client = _patched_cli(monkeypatch, [_at("07:10:01", _NEXT_DAY)], record=_usable(_at("15:20:06")))
    assert rotate_mod.main(["--dry-run=false"]) == 0
    assert client.revoked == ["old-tok"]


def test_parse_bool_accepts_flag_spellings() -> None:
    from src.tools.kiwoom_token_rotate import _parse_bool

    assert _parse_bool(True) is True
    assert _parse_bool("true") is True
    assert _parse_bool("false") is False
    assert _parse_bool("0") is False
    with pytest.raises(ValueError, match="invalid boolean value"):
        _parse_bool("maybe")
