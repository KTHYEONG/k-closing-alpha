"""Unit tests for KisApiClient — limiter sharing and retry slot behavior."""

from __future__ import annotations

import asyncio
import time

import pytest

from src.api.kis.client import KisApiClient, _now_kst


def test_kis_client_instances_share_process_global_rate_limiter() -> None:
    from src.api.kis.client import KisApiClient

    # Given: 동일 app_key 로 만든 두 클라이언트 (프로덕션 17개 생성 지점 재현)
    a = KisApiClient(app_key="SAME", app_secret="s")
    b = KisApiClient(app_key="SAME", app_secret="s")
    other = KisApiClient(app_key="OTHER", app_secret="s")

    # Then: 리미터는 프로세스 전역 공유 -> 합산 TPS 가 서버 한도를 넘지 않는다
    assert a.rate_limiter is b.rate_limiter
    assert a.rate_limiter is not other.rate_limiter
    assert a.rate_limiter.max_rate == 18.0

    # And: 사용되지 않던 세마포어 데드코드는 제거되었다
    assert not hasattr(a, "semaphore")


def test_admission_class_override_binds_bounded_limiter(monkeypatch) -> None:
    from src import settings
    from src.api.kis.rate_limit import AdmissionClass

    monkeypatch.setattr(settings, "BROKER_ADMISSION_CLASS", "critical")
    bulk = KisApiClient(app_key="ADMISSION_BULK", app_secret="s", admission_class=AdmissionClass.BULK)
    default = KisApiClient(app_key="ADMISSION_BULK", app_secret="s")

    assert bulk.rate_limiter is not default.rate_limiter
    assert bulk.rate_limiter._state_path == default.rate_limiter._state_path
    assert bulk.rate_limiter._max_lead_seconds == settings.BROKER_ADMISSION_BULK_MAX_LEAD_SECONDS


def test_admission_class_none_keeps_process_class_limiter(monkeypatch) -> None:
    from src import settings

    monkeypatch.setattr(settings, "BROKER_ADMISSION_CLASS", "critical")
    a = KisApiClient(app_key="ADMISSION_NONE", app_secret="s")
    b = KisApiClient(app_key="ADMISSION_NONE", app_secret="s", admission_class=None)

    assert a.rate_limiter is b.rate_limiter


def test_handle_request_reacquires_rate_limit_slot_on_every_retry(monkeypatch) -> None:
    import asyncio

    from src.api.kis.client import KisApiClient

    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"

    acquires = {"n": 0}

    async def _counting_acquire() -> None:
        acquires["n"] += 1

    monkeypatch.setattr(client.rate_limiter, "acquire", _counting_acquire)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    # Given: 429 -> "초당 거래건수" -> 정상 의 3회 응답 시퀀스
    responses = [
        {"status": 429, "body": {}},
        {"status": 200, "body": {"rt_cd": "1", "msg1": "초당 거래건수를 초과하였습니다"}},
        {"status": 200, "body": {"rt_cd": "0", "output": {"stck_prpr": "1000"}}},
    ]

    class _Resp:
        def __init__(self, spec):
            self.status = spec["status"]
            self._body = spec["body"]

        async def json(self):
            return self._body

    class _Ctx:
        def __init__(self, spec):
            self._spec = spec

        async def __aenter__(self):
            return _Resp(self._spec)

        async def __aexit__(self, *_a):
            return False

    calls = {"n": 0}

    def _session_get(_url, **_kw):
        spec = responses[calls["n"]]
        calls["n"] += 1
        return _Ctx(spec)

    # When
    out = asyncio.run(client._handle_request(_session_get, "http://x", headers={"authorization": "Bearer T"}))

    # Then: 3회 발사 = 3회 슬롯 획득 (재시도가 리미터를 우회하지 않는다)
    assert out["rt_cd"] == "0"
    assert calls["n"] == 3
    assert acquires["n"] == 3


def test_handle_request_retries_request_timeout_instead_of_raising(monkeypatch) -> None:
    import asyncio

    from src.api.kis.client import KisApiClient

    client = KisApiClient(app_key="k-timeout", app_secret="s")
    client.token = "T"

    async def _free_acquire() -> None:
        return None

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(client.rate_limiter, "acquire", _free_acquire)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    class _Ctx:
        def __init__(self, fail: bool):
            self._fail = fail

        async def __aenter__(self):
            if self._fail:
                raise TimeoutError
            resp = type("_Resp", (), {"status": 200})()

            async def _json():
                return {"rt_cd": "0"}

            resp.json = _json
            return resp

        async def __aexit__(self, *_a):
            return False

    # Given: 첫 요청은 세션 total 타임아웃, 재시도는 정상
    calls = {"n": 0}

    def _flaky_get(_url, **_kw):
        calls["n"] += 1
        return _Ctx(fail=calls["n"] == 1)

    # When / Then: 타임아웃은 재시도되어 정상 응답을 반환한다
    assert asyncio.run(client._handle_request(_flaky_get, "http://x", headers={}))["rt_cd"] == "0"
    assert calls["n"] == 2

    # Given: 모든 시도가 타임아웃
    def _always_timeout(_url, **_kw):
        return _Ctx(fail=True)

    # When / Then: 예외 대신 실패 envelope를 반환해 호출자의 degraded 판정 경로로 흐른다
    assert asyncio.run(client._handle_request(_always_timeout, "http://x", headers={}))["rt_cd"] == "9"


def test_get_current_price_without_fallback_queries_only_requested_market(monkeypatch) -> None:
    import asyncio

    import pytest

    from src.api.kis.client import KisApiClient

    client = KisApiClient(app_key="k-venue", app_secret="s")
    client.token = "T"
    calls = []

    async def _fake_handle(_session_method, _url, **kwargs):
        calls.append(dict(kwargs["params"]))
        return {"rt_cd": "1", "msg1": "fail"}

    monkeypatch.setattr(client, "_handle_request", _fake_handle)

    class _Session:
        get = object()

    # When: 폴백 금지
    res = asyncio.run(client.get_current_price(_Session(), "005930", market_div_code="J", allow_market_div_fallback=False))

    # Then: J 한 번만 조회
    assert res["rt_cd"] == "1"
    assert calls == [{"fid_cond_mrkt_div_code": "J", "fid_input_iscd": "005930"}]

    # And: 기본값은 기존 J->UN->NX 폴백 유지
    calls.clear()
    asyncio.run(client.get_current_price(_Session(), "005930", market_div_code="J"))
    assert [c["fid_cond_mrkt_div_code"] for c in calls] == ["J", "UN", "NX"]

    # And: 폴백 금지인데 시장 미지정이면 거부
    with pytest.raises(ValueError, match="market_div_code"):
        asyncio.run(client.get_current_price(_Session(), "005930", allow_market_div_fallback=False))


def test_kis_data_client_kwargs_reads_data_account_settings(monkeypatch) -> None:
    from src import settings
    from src.api.kis.client import kis_data_client_kwargs
    from src.api.kis.key_pool import token_cache_path

    # Given: 체결 계좌와 분리된 데이터 슬롯 풀
    monkeypatch.setattr(settings, "KIS_API_CONFIG", {
        "app_key": "exec-key", "app_secret": "exec-secret", "account_id": "exec-acct", "hts_id": "exec-hts",
    })
    env = {
        "KIS_DATA_SLOTS": "1", "KIS_HOST_DATA_SLOTS": "1",
        "KIS_DATA_1_APP_KEY": "data-key", "KIS_DATA_1_APP_SECRET": "data-secret", "KIS_DATA_1_HTS_ID": "data-hts",
    }

    # When
    out = kis_data_client_kwargs(env)

    # Then: 데이터 슬롯 값만 반영, 체결 계좌 값은 섞이지 않는다
    assert out == {
        "app_key": "data-key", "app_secret": "data-secret", "account_id": "", "hts_id": "data-hts",
        "token_file": str(token_cache_path("data-key", settings.KIS_TOKEN_CACHE_DIR)),
    }


def test_kis_data_client_gets_isolated_rate_limiter_from_execution_client(monkeypatch) -> None:
    from src import settings
    from src.api.kis.client import KisApiClient, kis_data_client_kwargs

    # Given: 서로 다른 앱키를 가진 데이터 슬롯/체결 계좌
    monkeypatch.setattr(settings, "KIS_API_CONFIG", {
        "app_key": "exec-key-iso", "app_secret": "s", "account_id": "a", "hts_id": "h",
    })
    env = {
        "KIS_DATA_SLOTS": "1", "KIS_HOST_DATA_SLOTS": "1",
        "KIS_DATA_1_APP_KEY": "data-key-iso", "KIS_DATA_1_APP_SECRET": "s", "KIS_DATA_1_HTS_ID": "h",
    }

    # When
    data_client = KisApiClient(**kis_data_client_kwargs(env))
    exec_client = KisApiClient()

    # Then: 프로세스 전역 공유 리미터가 앱키별로 분리된 버킷을 갖는다
    assert data_client.rate_limiter is not exec_client.rate_limiter
    assert data_client.app_key == "data-key-iso"
    assert exec_client.app_key == "exec-key-iso"


def test_kis_decision_shard_client_kwargs_returns_single_entry_when_unset() -> None:
    from src.api.kis.client import kis_decision_shard_client_kwargs

    env = {
        "KIS_DATA_SLOTS": "1,4",
        "KIS_HOST_DATA_SLOTS": "1,4",
        "KIS_DATA_1_APP_KEY": "key1", "KIS_DATA_1_APP_SECRET": "sec1", "KIS_DATA_1_HTS_ID": "hts1",
        "KIS_DATA_4_APP_KEY": "key4", "KIS_DATA_4_APP_SECRET": "sec4", "KIS_DATA_4_HTS_ID": "hts4",
    }
    result = kis_decision_shard_client_kwargs(env)
    assert len(result) == 1
    assert result[0]["app_key"] == "key1"
    assert result[0]["account_id"] == ""


def test_kis_decision_shard_client_kwargs_returns_two_entries_when_configured() -> None:
    from src.api.kis.client import kis_decision_shard_client_kwargs

    env = {
        "KIS_DATA_SLOTS": "1,2,3,4,5",
        "KIS_HOST_DATA_SLOTS": "1,2,3,4",
        "KIS_DECISION_SHARD_SLOTS": "1,5",
        "KIS_DATA_1_APP_KEY": "key1", "KIS_DATA_1_APP_SECRET": "sec1", "KIS_DATA_1_HTS_ID": "hts1",
        "KIS_DATA_2_APP_KEY": "key2", "KIS_DATA_2_APP_SECRET": "sec2", "KIS_DATA_2_HTS_ID": "hts2",
        "KIS_DATA_3_APP_KEY": "key3", "KIS_DATA_3_APP_SECRET": "sec3", "KIS_DATA_3_HTS_ID": "hts3",
        "KIS_DATA_4_APP_KEY": "key4", "KIS_DATA_4_APP_SECRET": "sec4", "KIS_DATA_4_HTS_ID": "hts4",
        "KIS_DATA_5_APP_KEY": "key5", "KIS_DATA_5_APP_SECRET": "sec5", "KIS_DATA_5_HTS_ID": "hts5",
    }
    result = kis_decision_shard_client_kwargs(env)
    assert [kw["app_key"] for kw in result] == ["key1", "key5"]
    assert result[1]["token_file"].endswith(".json")


def _skip_if_root() -> None:
    import os

    import pytest

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses file permission checks")


def _lock_client(tmp_path, app_key: str = "KEY123456"):
    from src.api.kis.client import KisApiClient

    return KisApiClient(app_key=app_key, app_secret="SECRET999", token_file=str(tmp_path / "token.json"))


class _TokenIssuedResponse:
    async def json(self):
        return {"access_token": "TOKEN-ABC", "expires_in": 86400}


class _TokenIssuedContext:
    async def __aenter__(self):
        return _TokenIssuedResponse()

    async def __aexit__(self, *_args):
        return False


class _TokenIssueSession:
    """Stub aiohttp session serving one successful token issuance."""

    def __init__(self) -> None:
        self.posts = 0

    def post(self, _url, **_kwargs):
        self.posts += 1
        return _TokenIssuedContext()


class _BoomSession:
    def post(self, _url, **_kwargs):
        raise AssertionError("no token request must be sent")


def test_host_token_lock_falls_back_to_readonly_descriptor(tmp_path, caplog) -> None:
    import asyncio
    import json
    import logging
    import os
    import stat

    _skip_if_root()
    lock_path = tmp_path / "token.json.lock"
    lock_path.write_bytes(b"")
    lock_path.chmod(0o444)
    client = _lock_client(tmp_path)
    session = _TokenIssueSession()

    with caplog.at_level(logging.INFO, logger="src.api.kis.client"):
        token = asyncio.run(client.ensure_token(session))  # type: ignore[arg-type]

    assert token == "TOKEN-ABC"
    assert session.posts == 1
    assert json.loads((tmp_path / "token.json").read_text(encoding="utf-8"))["access_token"] == "TOKEN-ABC"
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    assert any("READONLY_FALLBACK" in rec.getMessage() for rec in records)
    assert all("KEY123456" not in rec.getMessage() and "SECRET999" not in rec.getMessage() for rec in records)
    assert stat.S_IMODE(os.stat(lock_path).st_mode) == 0o444


def test_host_token_lock_readonly_descriptor_still_excludes(tmp_path) -> None:
    import asyncio
    import time

    _skip_if_root()
    lock_path = tmp_path / "token.json.lock"
    lock_path.write_bytes(b"")
    lock_path.chmod(0o444)
    first = _lock_client(tmp_path)
    second = _lock_client(tmp_path)
    spans: dict[str, list[float]] = {}

    async def _worker(client, tag: str) -> None:
        async with client._host_token_lock():
            spans[tag] = [time.monotonic()]
            await asyncio.sleep(0.05)
            spans[tag].append(time.monotonic())

    async def _main() -> None:
        await asyncio.gather(_worker(first, "a"), _worker(second, "b"))

    asyncio.run(_main())

    assert set(spans) == {"a", "b"}
    assert spans["a"][1] <= spans["b"][0] or spans["b"][1] <= spans["a"][0]


def test_host_token_lock_unopenable_directory_raises_with_log(tmp_path, caplog) -> None:
    import asyncio
    import logging

    import pytest

    (tmp_path / "token.json.lock").mkdir()
    client = _lock_client(tmp_path)

    with caplog.at_level(logging.INFO, logger="src.api.kis.client"), pytest.raises(IsADirectoryError):
        asyncio.run(client.ensure_token(_BoomSession()))  # type: ignore[arg-type]
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    assert any("UNOPENABLE" in rec.getMessage() for rec in records)


def test_host_token_lock_unopenable_mode_raises_with_log(tmp_path, caplog) -> None:
    import asyncio
    import logging

    import pytest

    _skip_if_root()
    lock_path = tmp_path / "token.json.lock"
    lock_path.write_bytes(b"")
    lock_path.chmod(0o000)
    client = _lock_client(tmp_path)

    with caplog.at_level(logging.INFO, logger="src.api.kis.client"), pytest.raises(PermissionError):
        asyncio.run(client.ensure_token(_BoomSession()))  # type: ignore[arg-type]
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    assert any("UNOPENABLE" in rec.getMessage() for rec in records)


def test_host_token_lock_uncreatable_lock_raises_with_log(tmp_path, caplog) -> None:
    import asyncio
    import logging
    import os

    import pytest

    _skip_if_root()
    from src.api.kis.client import KisApiClient

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    os.chmod(cache_dir, 0o555)  # noqa: S103 - fixture needs a directory where file creation fails
    try:
        client = KisApiClient(app_key="KEY123456", app_secret="SECRET999", token_file=str(cache_dir / "token.json"))
        with caplog.at_level(logging.INFO, logger="src.api.kis.client"), pytest.raises(PermissionError):
            asyncio.run(client.ensure_token(_BoomSession()))  # type: ignore[arg-type]
    finally:
        os.chmod(cache_dir, 0o755)  # noqa: S103 - restore test fixture permissions
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    assert any("UNOPENABLE" in rec.getMessage() for rec in records)


def test_host_token_lock_normal_path_unchanged(tmp_path, caplog) -> None:
    import asyncio
    import logging
    import os
    import stat

    client = _lock_client(tmp_path)
    session = _TokenIssueSession()

    with caplog.at_level(logging.INFO, logger="src.api.kis.client"):
        token = asyncio.run(client.ensure_token(session))  # type: ignore[arg-type]

    assert token == "TOKEN-ABC"
    assert stat.S_IMODE(os.stat(tmp_path / "token.json.lock").st_mode) == 0o600
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    assert not any("READONLY_FALLBACK" in rec.getMessage() or "UNOPENABLE" in rec.getMessage() for rec in records)


def _hold_host_lock_exclusively(lock_path):
    import fcntl
    import os

    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _release_host_lock(fd) -> None:
    import fcntl
    import os

    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def test_host_token_lock_times_out_on_stuck_holder(tmp_path, monkeypatch, caplog) -> None:
    import asyncio
    import logging
    import time

    import pytest

    from src.api.shared_token import TokenStoreLockTimeout

    monkeypatch.setattr("src.config.settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS", 0.2)
    client = _lock_client(tmp_path)
    holder = _hold_host_lock_exclusively(tmp_path / "token.json.lock")
    try:
        session = _TokenIssueSession()
        start = time.monotonic()
        with caplog.at_level(logging.WARNING, logger="src.api.kis.client"), pytest.raises(TokenStoreLockTimeout):
            asyncio.run(client.ensure_token(session))  # type: ignore[arg-type]
        elapsed = time.monotonic() - start
    finally:
        _release_host_lock(holder)

    assert elapsed >= 0.2
    assert elapsed < 1.0
    assert session.posts == 0
    records = [rec for rec in caplog.records if rec.name == "src.api.kis.client"]
    timeouts = [rec for rec in records if rec.levelno >= logging.ERROR and "stage=kis_token_lock status=TIMEOUT" in rec.getMessage()]
    assert len(timeouts) == 1
    assert all("KEY123456" not in rec.getMessage() and "SECRET999" not in rec.getMessage() and "TOKEN-ABC" not in rec.getMessage() for rec in records)


def test_host_token_lock_releases_resources_after_timeout(tmp_path, monkeypatch) -> None:
    import asyncio

    import pytest

    from src.api.shared_token import TokenStoreLockTimeout

    monkeypatch.setattr("src.config.settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS", 0.2)
    client = _lock_client(tmp_path)
    holder = _hold_host_lock_exclusively(tmp_path / "token.json.lock")
    try:
        with pytest.raises(TokenStoreLockTimeout):
            asyncio.run(client.ensure_token(_BoomSession()))  # type: ignore[arg-type]
    finally:
        _release_host_lock(holder)

    session = _TokenIssueSession()
    assert asyncio.run(client.ensure_token(session)) == "TOKEN-ABC"  # type: ignore[arg-type]
    assert session.posts == 1


def test_host_token_lock_wait_is_cancellable(tmp_path) -> None:
    import asyncio
    import os

    client = _lock_client(tmp_path)
    baseline = len(os.listdir("/proc/self/fd"))
    holder = _hold_host_lock_exclusively(tmp_path / "token.json.lock")

    async def _main() -> bool:
        waiter = asyncio.create_task(client.ensure_token(_BoomSession()))  # type: ignore[arg-type]
        await asyncio.sleep(0.2)
        waiter.cancel()
        try:
            await waiter
        except asyncio.CancelledError:
            return True
        return False

    try:
        assert asyncio.run(_main()) is True
    finally:
        _release_host_lock(holder)

    assert len(os.listdir("/proc/self/fd")) == baseline
    assert asyncio.run(client.ensure_token(_TokenIssueSession())) == "TOKEN-ABC"  # type: ignore[arg-type]


def test_ensure_token_waiters_share_one_lock_deadline(tmp_path, monkeypatch) -> None:
    import asyncio
    import time

    from src.api.shared_token import TokenStoreLockTimeout

    monkeypatch.setattr("src.config.settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS", 0.2)
    client = _lock_client(tmp_path)
    holder = _hold_host_lock_exclusively(tmp_path / "token.json.lock")

    async def _main():
        start = time.monotonic()
        results = await asyncio.gather(*[
            client.ensure_token(_BoomSession(), rejected_token="T")  # type: ignore[arg-type]
            for _ in range(5)
        ], return_exceptions=True)
        return time.monotonic() - start, results

    try:
        elapsed, results = asyncio.run(_main())
    finally:
        _release_host_lock(holder)

    assert all(isinstance(r, TokenStoreLockTimeout) for r in results)
    assert elapsed < 0.4


def test_issue_daily_token_times_out_on_stuck_host_lock(tmp_path, monkeypatch) -> None:
    import asyncio

    import pytest

    from src.api.shared_token import TokenStoreLockTimeout

    monkeypatch.setattr("src.config.settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS", 0.2)
    client = _lock_client(tmp_path)
    holder = _hold_host_lock_exclusively(tmp_path / "token.json.lock")
    try:
        session = _TokenIssueSession()
        with pytest.raises(TokenStoreLockTimeout):
            asyncio.run(client.issue_daily_token(session))
    finally:
        _release_host_lock(holder)

    assert session.posts == 0


def test_host_token_lock_propagates_non_contention_error(tmp_path, monkeypatch) -> None:
    import asyncio
    import errno
    import fcntl

    import pytest

    calls = {"n": 0}

    def _boom(fd, op):
        calls["n"] += 1
        raise OSError(errno.ENOLCK, "no record locks available")

    monkeypatch.setattr(fcntl, "flock", _boom)
    client = _lock_client(tmp_path)

    async def _main() -> None:
        async with client._host_token_lock():
            raise AssertionError("must not acquire")

    with pytest.raises(OSError, match="no record locks available"):
        asyncio.run(_main())
    assert calls["n"] == 1



def test_kis_token_lock_timeout_exceeds_healthy_holder_issuance_budget() -> None:
    from src.api.kis.client import KIS_TOKEN_ISSUE_ATTEMPTS, KIS_TOKEN_ISSUE_BACKOFF_SEC
    from src.config.kis import KisSettings

    # collect/auction sessions bound each issuance POST by a 60 s aiohttp total timeout.
    session_total_seconds = 60.0
    holder_budget = KIS_TOKEN_ISSUE_ATTEMPTS * session_total_seconds + sum(
        KIS_TOKEN_ISSUE_BACKOFF_SEC * attempt for attempt in range(1, KIS_TOKEN_ISSUE_ATTEMPTS)
    )
    assert holder_budget < KisSettings().KIS_TOKEN_LOCK_TIMEOUT_SECONDS


def _write_cache(path, *, app_key: str, expires_in_minutes: int, marker: str = "CACHED") -> None:
    import json
    from datetime import timedelta

    expired_at = (_now_kst() + timedelta(minutes=expires_in_minutes)).isoformat(timespec="seconds")
    path.write_text(json.dumps({"access_token": marker, "expired_at": expired_at, "app_key": app_key}), encoding="utf-8")


def test_adopt_cached_token_contract(tmp_path) -> None:
    """Adopt returns the usable cached token; a miss, a near-expiry entry or a foreign key leaves token unchanged."""
    token_file = tmp_path / "tok.json"

    hit = KisApiClient(app_key="k", app_secret="s", token_file=str(token_file))
    _write_cache(token_file, app_key="k", expires_in_minutes=600)
    assert hit.adopt_cached_token() == "CACHED"
    assert hit.token == "CACHED"

    for case in ("missing", "near_expiry", "foreign_key"):
        client = KisApiClient(app_key="k", app_secret="s", token_file=str(tmp_path / f"{case}.json"))
        client.token = "KEEP"
        if case == "near_expiry":
            _write_cache(tmp_path / f"{case}.json", app_key="k", expires_in_minutes=5)
        if case == "foreign_key":
            _write_cache(tmp_path / f"{case}.json", app_key="other", expires_in_minutes=600)
        assert client.adopt_cached_token() is None
        assert client.token == "KEEP"


def test_adopt_cached_token_never_posts(tmp_path, monkeypatch) -> None:
    """A cache miss must not reach the issuance path."""
    client = KisApiClient(app_key="k", app_secret="s", token_file=str(tmp_path / "none.json"))

    async def _forbidden(*args, **kwargs):
        raise AssertionError("issuance attempted")

    monkeypatch.setattr(client, "_issue_token", _forbidden)
    assert client.adopt_cached_token() is None
    assert client.token is None



_TPS_REJECT = {"status": 200, "body": {"rt_cd": "1", "msg1": "초당 거래건수를 초과하였습니다", "msg_cd": "EGW00201"}}
_HTTP_429 = {"status": 429, "body": {}}
_OK = {"status": 200, "body": {"rt_cd": "0", "output": {"stck_prpr": "1000"}}}


def _scripted_session(responses):
    class _Resp:
        def __init__(self, spec):
            self.status = spec["status"]
            self._body = spec["body"]

        async def json(self):
            return self._body

    class _Ctx:
        def __init__(self, spec):
            self._spec = spec

        async def __aenter__(self):
            return _Resp(self._spec)

        async def __aexit__(self, *_a):
            return False

    calls = {"n": 0}

    def _session_get(_url, **_kw):
        spec = responses[calls["n"]]
        calls["n"] += 1
        return _Ctx(spec)

    return _session_get, calls


def _patch_request_seams(monkeypatch):
    import asyncio

    from src.api.host_broker_contract import AsyncHostPacer
    from src.api.kis.client import KisApiClient

    async def _no_acquire() -> None:
        return None

    sleeps: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _record_sleep)
    monkeypatch.setattr(AsyncHostPacer, "penalize", lambda _self: 0.0)
    return KisApiClient, _no_acquire, sleeps


def test_default_tps_policy_keeps_latency_behavior(monkeypatch) -> None:
    import asyncio

    KisApiClient, no_acquire, sleeps = _patch_request_seams(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, calls = _scripted_session([_TPS_REJECT] * 5)

    out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "9"
    assert calls["n"] == 5
    assert sleeps == [0.5, 1.0, 1.5, 2.0, 2.5]


def test_batch_policy_rides_out_six_rejections(monkeypatch) -> None:
    import asyncio
    import random

    from src.api.kis.client import KIS_TPS_RETRY_BATCH, KisApiClient

    KisApiClient, no_acquire, sleeps = _patch_request_seams(monkeypatch)
    monkeypatch.setattr(random, "uniform", lambda _a, _b: 0.0)
    client = KisApiClient(app_key="k", app_secret="s", tps_retry=KIS_TPS_RETRY_BATCH)
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, calls = _scripted_session([_TPS_REJECT] * 6 + [_OK])

    out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    assert calls["n"] == 7
    assert sleeps == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]


def test_batch_policy_exhaustion_logs_seven_attempts(monkeypatch, caplog) -> None:
    import asyncio
    import logging
    import random

    from src.api.kis.client import KIS_TPS_RETRY_BATCH, KisApiClient

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    monkeypatch.setattr(random, "uniform", lambda _a, _b: 0.0)
    client = KisApiClient(app_key="k", app_secret="s", tps_retry=KIS_TPS_RETRY_BATCH)
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, calls = _scripted_session([_TPS_REJECT] * 7)

    with caplog.at_level(logging.INFO, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "9"
    assert calls["n"] == 7
    assert any("status=RETRY_EXHAUSTED" in r.getMessage() and "attempts=7" in r.getMessage() for r in caplog.records)


def test_batch_jitter_scales_each_wait_by_upper_bound(monkeypatch) -> None:
    import asyncio
    import random

    from src.api.kis.client import KIS_TPS_RETRY_BATCH, KisApiClient

    KisApiClient, no_acquire, sleeps = _patch_request_seams(monkeypatch)
    drawn: list[tuple[float, float]] = []

    def _upper_bound(a: float, b: float) -> float:
        drawn.append((a, b))
        return b

    monkeypatch.setattr(random, "uniform", _upper_bound)
    client = KisApiClient(app_key="k", app_secret="s", tps_retry=KIS_TPS_RETRY_BATCH)
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_TPS_REJECT] * 2 + [_OK])

    asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert drawn == [(0, 0.25), (0, 0.25)]
    assert sleeps == [pytest.approx(0.5 * 1.25), pytest.approx(1.0 * 1.25)]


def test_each_tps_retry_logs_one_record_with_kind(monkeypatch, caplog) -> None:
    import asyncio
    import logging

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_HTTP_429, _TPS_REJECT, _OK])

    with caplog.at_level(logging.DEBUG, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    retry_msgs = [r.getMessage() for r in caplog.records if "status=TPS_RETRY" in r.getMessage()]
    assert len(retry_msgs) == 2
    assert "kind=http_429" in retry_msgs[0]
    assert "kind=tps_limit" in retry_msgs[1]


def test_batch_network_failures_stop_at_five_attempts(monkeypatch) -> None:
    import asyncio

    from src.api.kis.client import KIS_TPS_RETRY_BATCH, KisApiClient

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s", tps_retry=KIS_TPS_RETRY_BATCH)
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    calls = {"n": 0}

    def _timeout_get(_url, **_kw):
        calls["n"] += 1
        raise TimeoutError

    out = asyncio.run(client._handle_request(_timeout_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "9"
    assert out["msg1"].startswith("네트워크 연결 실패")
    assert calls["n"] == 5


def test_tps_retry_policy_rejects_invalid_values() -> None:
    from src.api.kis.client import KisTpsRetryPolicy

    with pytest.raises(ValueError, match="must not be empty"):
        KisTpsRetryPolicy(waits=())
    with pytest.raises(ValueError, match="finite and non-negative"):
        KisTpsRetryPolicy(waits=(0.5, -1.0))
    with pytest.raises(ValueError, match="jitter_ratio must be in"):
        KisTpsRetryPolicy(waits=(0.5,), jitter_ratio=1.5)


def test_batch_callers_pass_batch_policy_and_decision_path_keeps_default() -> None:
    import importlib
    import inspect

    batch_modules = [
        "src.daily.archive_intraday",
        "src.backfill.altdata.client_pool",
        "src.backfill.intraday.backfill_minute_history",
        "src.backfill.kis_flow_backfill",
        "src.backfill.krx_panel_rebuild",
        "src.tools.repair_intraday_capture",
    ]
    for name in batch_modules:
        source = inspect.getsource(importlib.import_module(name))
        assert "tps_retry=KIS_TPS_RETRY_BATCH" in source, name

    decision = inspect.getsource(importlib.import_module("src.daily.finalize_close"))
    assert "tps_retry" not in decision


def _recording_penalize(monkeypatch, returned: float = 0.3, error: BaseException | None = None) -> list[int]:
    from src.api.host_broker_contract import AsyncHostPacer

    calls: list[int] = []

    def _penalize(_self) -> float:
        calls.append(1)
        if error is not None:
            raise error
        return returned

    monkeypatch.setattr(AsyncHostPacer, "penalize", _penalize)
    return calls


def test_penalize_on_tps_limit(monkeypatch, caplog) -> None:
    import logging

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    penalties = _recording_penalize(monkeypatch, returned=0.3)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_TPS_REJECT, _OK])

    with caplog.at_level(logging.DEBUG, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    assert len(penalties) == 1
    retry_msgs = [r.getMessage() for r in caplog.records if "status=TPS_RETRY" in r.getMessage()]
    assert len(retry_msgs) == 1
    assert "penalty_s=0.30" in retry_msgs[0]


def test_penalize_on_http_429(monkeypatch, caplog) -> None:
    import logging

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    penalties = _recording_penalize(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_HTTP_429, _OK])

    with caplog.at_level(logging.DEBUG, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    assert len(penalties) == 1
    retry_msgs = [r.getMessage() for r in caplog.records if "status=TPS_RETRY" in r.getMessage()]
    assert "kind=http_429" in retry_msgs[0]


def test_no_penalty_on_network_retry(monkeypatch) -> None:
    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    penalties = _recording_penalize(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    calls = {"n": 0}

    def _flaky_get(_url, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError
        return _scripted_session([_OK])[0](_url, **_kw)

    out = asyncio.run(client._handle_request(_flaky_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    assert penalties == []


def test_no_penalty_on_plain_vendor_error(monkeypatch) -> None:
    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    penalties = _recording_penalize(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    other = {"status": 200, "body": {"rt_cd": "1", "msg_cd": "OPSQ0001", "msg1": "other"}}
    session_get, calls = _scripted_session([other])

    out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["msg_cd"] == "OPSQ0001"
    assert calls["n"] == 1
    assert penalties == []


def test_penalty_failure_is_non_fatal(monkeypatch, caplog) -> None:
    import logging

    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    _recording_penalize(monkeypatch, error=OSError("read-only"))
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_TPS_REJECT, _OK])

    with caplog.at_level(logging.DEBUG, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    failed = [r for r in caplog.records if "status=PENALTY_FAILED" in r.getMessage()]
    assert len(failed) == 1
    assert failed[0].levelno == logging.WARNING
    retry_msgs = [r.getMessage() for r in caplog.records if "status=TPS_RETRY" in r.getMessage()]
    assert "penalty_s=0.00" in retry_msgs[0]


def test_latency_sleeps_unchanged_by_penalty(monkeypatch) -> None:
    KisApiClient, no_acquire, sleeps = _patch_request_seams(monkeypatch)
    _recording_penalize(monkeypatch, returned=0.3)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_TPS_REJECT] * 5)

    asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert sleeps == [0.5, 1.0, 1.5, 2.0, 2.5]


def test_penalty_reaches_real_shared_ledger(monkeypatch) -> None:
    from src.api.kis.key_pool import kis_key_id
    from src.api.kis.rate_limit import resolve_admission_dir

    sleeps: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def _no_acquire() -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _record_sleep)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", _no_acquire)
    state_file = resolve_admission_dir() / f"tps_{kis_key_id('k')}.state"
    session_get, _calls = _scripted_session([_TPS_REJECT, _OK])

    before = time.time()
    out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))

    assert out["rt_cd"] == "0"
    assert float(state_file.read_text()) >= before + 0.29



def test_tps_retries_summarized_at_info(monkeypatch, caplog) -> None:
    import asyncio
    import logging

    import src.api.kis.client as client_mod
    from src.utils.log_tally import LogTally

    class _Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    tally = LogTally(
        client_mod.logger,
        "[EXEC] stage=kis_request status=TPS_RETRY_SUMMARY",
        key_fields=("key_id", "kind"),
        value_fields=("attempt", "penalty_s", "wait_s"),
        window_s=client_mod._TPS_RETRY_SUMMARY_WINDOW_S,
        clock=_Clock(),
    )
    monkeypatch.setattr(client_mod, "_TPS_RETRY_TALLY", tally)
    KisApiClient, no_acquire, _sleeps = _patch_request_seams(monkeypatch)
    client = KisApiClient(app_key="k", app_secret="s")
    client.token = "T"
    monkeypatch.setattr(client.rate_limiter, "acquire", no_acquire)
    session_get, _calls = _scripted_session([_HTTP_429, _TPS_REJECT, _OK])

    with caplog.at_level(logging.DEBUG, logger="src.api.kis.client"):
        out = asyncio.run(client._handle_request(session_get, "http://x", headers={"authorization": "Bearer T"}))
        tally.flush()

    assert out["rt_cd"] == "0"
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert not [m for m in infos if "status=TPS_RETRY " in m]
    summaries = [m for m in infos if "status=TPS_RETRY_SUMMARY" in m]
    assert len(summaries) == 2
    assert any("kind=http_429 n=1 " in m for m in summaries)
    assert any("kind=tps_limit n=1 " in m for m in summaries)
