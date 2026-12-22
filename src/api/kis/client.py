"""한국투자증권 REST API 클라이언트 (HTTP/토큰/요청 동작)."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import json
import logging
import math
import os
import random
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Final, cast
from zoneinfo import ZoneInfo

import aiohttp

from src import settings
from src.api.auth_rejection import is_kis_data_auth_rejected
from src.api.kis.key_pool import (
    kis_key_id,
    load_kis_env,
    resolve_decision_shard_credentials,
    resolve_host_data_credentials,
    select_data_credential,
    token_cache_path,
)
from src.api.kis.rate_limit import AdmissionClass, get_host_rate_limiter, resolve_admission_dir
from src.api.shared_token import TokenStoreLockTimeout
from src.tools.alerts import redact_for_egress
from src.utils.log_tally import LogTally

if TYPE_CHECKING:
    from src.data.capture_contracts import BrokerPayload, PageObserver

logger = logging.getLogger(__name__)

_TPS_RETRY_SUMMARY_WINDOW_S: Final[float] = 60.0
_TPS_RETRY_TALLY = LogTally(
    logger,
    "[EXEC] stage=kis_request status=TPS_RETRY_SUMMARY",
    key_fields=("key_id", "kind"),
    value_fields=("attempt", "penalty_s", "wait_s"),
    window_s=_TPS_RETRY_SUMMARY_WINDOW_S,
)

KIS_REST_TPS_PER_APP_KEY: float = 18.0  # Vendor-documented per-account live limit (KIS).
_NETWORK_MAX_ATTEMPTS: int = 5


@dataclass(frozen=True)
class KisTpsRetryPolicy:
    """Waits (seconds) after each TPS/429 rejection; len(waits) == retries before giving up."""

    waits: tuple[float, ...]
    jitter_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not self.waits:
            raise ValueError("waits must not be empty")
        if any(not math.isfinite(w) or w < 0 for w in self.waits):
            raise ValueError(f"waits must be finite and non-negative, got {self.waits}")
        if not (0.0 <= self.jitter_ratio <= 1.0):
            raise ValueError(f"jitter_ratio must be in [0, 1], got {self.jitter_ratio}")


KIS_TPS_RETRY_LATENCY = KisTpsRetryPolicy(waits=(0.5, 1.0, 1.5, 2.0, 2.5))
# Covers a ~30 s vendor throttle window (EGW00201 seen 12-10/12-16).
KIS_TPS_RETRY_BATCH = KisTpsRetryPolicy(waits=(0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 8.0), jitter_ratio=0.25)
KIS_DECISION_WINDOW_START = time(15, 15)
KIS_DECISION_WINDOW_END = time(15, 35)
_KST = ZoneInfo("Asia/Seoul")

_SCOPED_MARKET_OBSERVER: ContextVar[PageObserver | None] = ContextVar("kis_market_observer", default=None)


def _now_kst() -> datetime:
    return datetime.now(_KST)

# 토큰 발급 단발 POST의 일시 전송 오류가 모든 KIS 잡을 중단시키지 않도록 전송 오류만 재시도한다(업무 오류 재시도는 EGW00133 1분 1회 발급 제한을 두드림).
KIS_TOKEN_ISSUE_ATTEMPTS: int = 3
KIS_TOKEN_ISSUE_BACKOFF_SEC: float = 1.0
KIS_TOKEN_LOCK_POLL_SECONDS: float = 0.05


def _format_rate(pct: float) -> str:
    return f"{pct:g}"


# 주의: 아래 7개 기본값은 UNVERIFIED 플레이스홀더로, 운영 필터로 가정 금지 — 1회 라이브 샌드박스 호출로 검증 필요.
_RANKING_PARAM_DEFAULTS_UNVERIFIED: dict[str, str] = {
    "FID_PRC_CLS_CODE": "0",
    "FID_INPUT_PRICE_1": "",
    "FID_INPUT_PRICE_2": "",
    "FID_VOL_CNT": "",
    "FID_TRGT_CLS_CODE": "0000000000",
    "FID_TRGT_EXLS_CLS_CODE": "0000000000",
    "FID_DIV_CLS_CODE": "0",
}


class KisApiClient:
    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        account_id: str | None = None,
        hts_id: str | None = None,
        base_url: str | None = None,
        token_file: str | os.PathLike[str] | None = None,
        rest_tps: float | None = None,
        tps_retry: KisTpsRetryPolicy = KIS_TPS_RETRY_LATENCY,
        admission_class: AdmissionClass | None = None,
    ) -> None:
        self.tps_retry = tps_retry
        self.app_key = app_key or settings.KIS_API_CONFIG.get("app_key")
        self.app_secret = app_secret or settings.KIS_API_CONFIG.get("app_secret")
        self.account_id = account_id or settings.KIS_API_CONFIG.get("account_id")
        self.hts_id = hts_id or settings.KIS_API_CONFIG.get("hts_id")
        self.base_url = base_url or settings.KIS_BASE_URL
        self.token: str | None = None
        self.token_file = str(token_file) if token_file else str(token_cache_path(self.app_key or "", settings.KIS_TOKEN_CACHE_DIR))
        self._market_div_cache: dict[str, str] = {}
        self._token_lock: asyncio.Lock | None = None
        if rest_tps is None:
            max_rate = KIS_REST_TPS_PER_APP_KEY
        elif not math.isfinite(rest_tps) or rest_tps <= 0:
            raise ValueError(f"rest_tps must be positive, got {rest_tps}")
        else:
            max_rate = float(rest_tps)
        self.rate_limiter = get_host_rate_limiter(
            resolve_admission_dir() / f"tps_{kis_key_id(self.app_key or '')}.state",
            max_rate,
            admission_class=admission_class,
        )

    def create_session(self, *, timeout: aiohttp.ClientTimeout | None = None) -> aiohttp.ClientSession:
        """최적화된 커넥터와 bounded request timeout을 가진 세션을 생성합니다."""
        from aiohttp.resolver import ThreadedResolver
        resolver = ThreadedResolver()
        request_timeout = timeout or aiohttp.ClientTimeout(total=60, connect=10, sock_read=30)
        connector = aiohttp.TCPConnector(
            limit=50,            # 동시 연결 수 제한
            ttl_dns_cache=300,  # DNS 캐시 유지 시간
            use_dns_cache=True,  # DNS 캐시 사용
            resolver=resolver   # DNS 해석기 추가
        )
        return aiohttp.ClientSession(timeout=request_timeout, connector=connector)

    @staticmethod
    def _normalize_market_div_code(market_div_code: object) -> str:
        if market_div_code is None:
            return ""
        code = str(market_div_code).strip().upper()
        return code if code in {"J", "NX", "UN"} else ""

    def _market_div_candidates(self, preferred_market_div_code: object = None) -> list[str]:
        preferred = self._normalize_market_div_code(preferred_market_div_code)
        candidates: list[str] = []
        if preferred:
            candidates.append(preferred)
        for code in ("UN", "J", "NX"):
            if code not in candidates:
                candidates.append(code)
        return candidates

    async def _request_with_market_div_fallback(
        self,
        session: aiohttp.ClientSession,
        url: str,
        tr_id: str,
        params: dict[str, str],
        market_div_param_key: str,
        preferred_market_div_code: object = None,
        require_non_empty_output2: bool = False,
    ) -> tuple[dict[str, Any], str | None]:
        last_res: dict[str, Any] = {"rt_cd": "9", "msg1": "market_div fallback failed"}
        for market_div_code in self._market_div_candidates(preferred_market_div_code):
            req_params = dict(params)
            req_params[market_div_param_key] = market_div_code
            res = await self._handle_request(
                session.get,
                url,
                headers=self._get_headers(tr_id),
                params=req_params,
            )
            if res.get("rt_cd") == "0":
                if require_non_empty_output2 and not res.get("output2"):
                    last_res = {
                        **res,
                        "msg1": f"{res.get('msg1', 'empty output2')} [market_div={market_div_code}]",
                    }
                    continue
                return res, market_div_code
            last_res = res
        return last_res, None

    @contextlib.asynccontextmanager
    async def _host_token_lock(self, deadline: float | None = None) -> AsyncIterator[None]:
        """Serialize token issuance across processes sharing the host token cache, with a bounded wait.

        The cache directory is shared with other projects' containers that may run
        as a different uid and pre-create the sidecar lock file. flock only needs an
        open descriptor, so a lock file that exists but is not writable is opened
        read-only instead of failing authentication. Acquisition polls a
        non-blocking flock on the event loop so a stuck foreign holder can neither
        block decision-window authentication indefinitely nor pin an uncancellable
        worker thread.

        Args:
            deadline: time.monotonic() instant after which waiting stops; None means
                now + settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS. Callers that also
                wait on the in-process token lock pass the deadline fixed at their
                entry so queued coroutines share one bound.

        Raises:
            OSError: The lock file can be neither opened read-write nor read-only;
                logged with `[SYS] stage=kis_token_lock status=UNOPENABLE` before raising.
                Also any flock error other than EWOULDBLOCK/EAGAIN.
            TokenStoreLockTimeout: The lock was not obtained by the deadline; logged at
                ERROR with `[SYS] stage=kis_token_lock status=TIMEOUT key_id=<id> timeout_s=<bound>`.
        """
        lock_path = self.token_file + ".lock"
        os.makedirs(os.path.dirname(os.path.abspath(self.token_file)), exist_ok=True)
        fd: int | None = None
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except PermissionError:
            if os.path.isfile(lock_path):
                with contextlib.suppress(OSError):
                    fd = os.open(lock_path, os.O_RDONLY)
            if fd is None:
                logger.warning("[SYS] stage=kis_token_lock status=UNOPENABLE key_id=%s", kis_key_id(self.app_key or ""))
                raise
            logger.warning(
                "[SYS] stage=kis_token_lock status=READONLY_FALLBACK key_id=%s", kis_key_id(self.app_key or "")
            )
        except OSError:
            logger.warning("[SYS] stage=kis_token_lock status=UNOPENABLE key_id=%s", kis_key_id(self.app_key or ""))
            raise
        key_id = kis_key_id(self.app_key or "")
        timeout_s = settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS
        if deadline is None:
            deadline = monotonic() + timeout_s
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                        raise
                    if monotonic() >= deadline:
                        logger.error(
                            "[SYS] stage=kis_token_lock status=TIMEOUT key_id=%s timeout_s=%s",
                            key_id,
                            timeout_s,
                        )
                        raise TokenStoreLockTimeout(f"token lock not acquired within {timeout_s}s: key_id={key_id}") from None
                    await asyncio.sleep(KIS_TOKEN_LOCK_POLL_SECONDS)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _write_token_file(self, access_token: str, expired_at: str, issued_at: str = "") -> None:
        """토큰 캐시를 동일 디렉터리 임시 파일 + os.replace 원자적 교체로 기록한다 (0600)."""
        from src.data.io_utils import atomic_write_text

        atomic_write_text(
            self.token_file,
            json.dumps(
                {
                    "access_token": access_token,
                    "expired_at": expired_at,
                    "app_key": self.app_key,
                    "issued_at": issued_at,
                }
            ),
            mode=0o600,
        )

    def _read_cache_payload(self) -> dict[str, Any] | None:
        if not os.path.exists(self.token_file):
            return None
        try:
            with open(self.token_file, encoding="utf-8") as f:
                saved_data = json.load(f)
            if not isinstance(saved_data, dict):
                return None
            if saved_data.get("app_key") != self.app_key:
                return None
            return cast(dict[str, Any], saved_data)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("[SYS] stage=kis_token_cache status=UNREADABLE reason=%s", type(exc).__name__)
            return None

    def _read_cached_token(self, *, min_remaining_minutes: int = 10) -> str | None:
        """디스크 캐시에서 아직 유효한 토큰을 읽는다. 없거나 만료 임박이면 None.

        캐시는 권위 소스가 아니라 재발급 회피용이므로, 판독 불가(구버전 비원자
        쓰기가 남긴 절단 파일, 스키마 누락, 권한 오류)는 None으로 낮춰 재발급
        경로로 흘린다. 여기서 예외를 올리면 결정창 인증이 통째로 죽는다.
        """
        saved_data = self._read_cache_payload()
        if saved_data is None:
            return None
        try:
            expired_at = datetime.fromisoformat(saved_data["expired_at"])
            access_token = str(saved_data["access_token"])
            is_valid = _now_kst() < expired_at - timedelta(minutes=min_remaining_minutes)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            # naive(구버전 %Y-%m-%d %H:%M:%S)와 aware(krx-alpha 등 외부 소비자가 쓰는
            # 타임존 포함 ISO8601)를 비교하면 TypeError가 나므로, 구버전 캐시는
            # 파싱은 성공해도 이 비교에서 걸려 여기로 떨어진다 -- 재발급으로 자연 전환.
            logger.warning("[SYS] stage=kis_token_cache status=UNREADABLE reason=%s", type(exc).__name__)
            return None
        return access_token if is_valid else None

    def adopt_cached_token(self) -> str | None:
        """Adopt the usable cached token without issuing one; None leaves ``self.token`` unchanged."""
        cached = self._read_cached_token()
        if cached is not None:
            self.token = cached
        return cached

    async def _issue_token(self, session: aiohttp.ClientSession) -> bool:
        """토큰을 발급한다. 호출자는 호스트 파일 락을 보유해야 한다."""
        url = f"{self.base_url}/oauth2/tokenP"
        headers = {"content-type": "application/json"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }

        data: dict[str, Any] = {}
        for attempt in range(1, KIS_TOKEN_ISSUE_ATTEMPTS + 1):
            try:
                async with session.post(url, headers=headers, json=body) as resp:
                    data = await resp.json()
                break
            except (aiohttp.ClientError, TimeoutError) as exc:
                if attempt == KIS_TOKEN_ISSUE_ATTEMPTS:
                    raise
                logger.warning("[SYS] stage=kis_token status=RETRY attempt=%d max_attempts=%d reason=%s", attempt, KIS_TOKEN_ISSUE_ATTEMPTS, type(exc).__name__)
                await asyncio.sleep(KIS_TOKEN_ISSUE_BACKOFF_SEC * attempt)
        if "access_token" not in data:
            if data.get("msg_cd") == "EGW00133" or data.get("error_code") == "EGW00133":
                fallback = self._read_cached_token(min_remaining_minutes=0)
                if fallback is not None:
                    logger.warning(
                        "[SYS] stage=kis_token status=ISSUE_THROTTLED_CACHE_FALLBACK key_id=%s",
                        kis_key_id(self.app_key or ""),
                    )
                    self.token = fallback
                    return False
            raise RuntimeError(f"토큰 발급 실패: {data}")

        issued: str = data["access_token"]
        self.token = issued
        expires_in = data.get("expires_in", 86400)
        now = _now_kst()
        # expired_at/issued_at 모두 동일한 aware KST 시각(now)에서 파생시킨다 --
        # 서로 다른 시계(naive datetime.now() vs aware _now_kst())를 섞어 쓰면
        # 공유 캐시(krx-alpha 등)의 aware-only 비교가 TypeError로 깨진다.
        expired_at_str = (now + timedelta(seconds=expires_in)).isoformat(timespec="seconds")

        previous = self._read_cache_payload()
        if previous is not None and str(previous.get("issued_at", ""))[:10] == now.date().isoformat():
            logger.error(
                "[SYS] stage=kis_token status=REPEAT_ISSUE key_id=%s previous_issued_at=%s",
                kis_key_id(self.app_key or ""),
                previous.get("issued_at", ""),
            )
        if KIS_DECISION_WINDOW_START <= now.time().replace(tzinfo=None) < KIS_DECISION_WINDOW_END:
            logger.error(
                "[SYS] stage=kis_token status=DECISION_WINDOW_ISSUE key_id=%s at=%s",
                kis_key_id(self.app_key or ""),
                now.isoformat(timespec="seconds"),
            )
        self._write_token_file(issued, expired_at_str, issued_at=now.isoformat(timespec="seconds"))
        logger.info(
            "[SYS] stage=kis_token status=ISSUED key_id=%s expired_at=%s",
            kis_key_id(self.app_key or ""),
            expired_at_str,
        )
        return True

    async def ensure_token(
        self,
        session: aiohttp.ClientSession,
        force_refresh: bool = False,
        *,
        rejected_token: str | None = None,
    ) -> str | None:
        """Return a usable access token, issuing at most once per rotation host-wide.

        Refresh after a vendor auth rejection is a compare-and-swap: a new token is
        issued only when the cache still holds the token that was rejected. Any other
        usable cached token means a sibling coroutine or another process already
        rotated it, so it is adopted without a POST (KIS allows one issuance per
        minute and every decision-window issuance is an operational incident).

        Args:
            session: aiohttp session used only if issuance is required.
            force_refresh: Legacy alias for a rejection refresh where the rejected
                token is this client's token as of the call (captured before any lock
                wait); "" when the client holds none.
            rejected_token: The exact token sent with the rejected request ("" when
                none was sent). Takes precedence over force_refresh.

        Returns:
            The token now held in self.token.

        Raises:
            TokenStoreLockTimeout: Host lock not obtained within the bound fixed at entry.
            OSError: Lock file unopenable.
            RuntimeError: Issuance failed without a usable fallback (from _issue_token).
            aiohttp.ClientError | TimeoutError: Transport failure after issuance retries.
        """
        if rejected_token is not None:
            refresh_token: str | None = rejected_token
        elif force_refresh:
            refresh_token = self.token if isinstance(self.token, str) else ""
        else:
            refresh_token = None
        if self._token_lock is None:
            self._token_lock = asyncio.Lock()
        deadline = monotonic() + settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS
        if refresh_token is None:
            cached = self._read_cached_token()
            if cached is not None:
                self.token = cached
                return self.token
            async with self._token_lock, self._host_token_lock(deadline):
                cached = self._read_cached_token()
                if cached is not None:
                    self.token = cached
                    return self.token
                await self._issue_token(session)
                return self.token
        async with self._token_lock, self._host_token_lock(deadline):
            cached = self._read_cached_token()
            if cached is not None and cached != refresh_token:
                self.token = cached
                logger.info("[SYS] stage=kis_token status=ADOPTED_ROTATED key_id=%s", kis_key_id(self.app_key or ""))
                return self.token
            await self._issue_token(session)
            return self.token

    async def issue_daily_token(self, session: aiohttp.ClientSession) -> bool:
        if self._token_lock is None:
            self._token_lock = asyncio.Lock()
        deadline = monotonic() + settings.KIS_TOKEN_LOCK_TIMEOUT_SECONDS
        async with self._token_lock, self._host_token_lock(deadline):
            payload = self._read_cache_payload()
            cached = self._read_cached_token()
            if (
                cached is not None
                and payload is not None
                and str(payload.get("issued_at", ""))[:10] == _now_kst().date().isoformat()
            ):
                self.token = cached
                return False
            return await self._issue_token(session)

    def _get_headers(self, tr_id: str) -> dict[str, Any]:
        """공통 헤더 생성"""
        return {
            "content-type": "application/json",
            "authorization": f"Bearer {self.token}",
            "appKey": self.app_key,
            "appSecret": self.app_secret,
            "tr_id": tr_id,
            "custtype": "P",
        }

    def _tps_wait(self, attempt: int) -> float:
        wait = self.tps_retry.waits[attempt]
        if self.tps_retry.jitter_ratio > 0:
            # Backoff jitter only; not a security-sensitive random value.
            wait *= 1 + random.uniform(0, self.tps_retry.jitter_ratio)  # noqa: S311
        return wait

    async def _sleep_tps_retry(self, attempt: int, tr_label: str, key_id: str, kind: str) -> None:
        try:
            penalty = self.rate_limiter.penalize()
        except OSError as exc:
            logger.warning(
                "[SYS] stage=kis_request status=PENALTY_FAILED key_id=%s error=%s",
                key_id,
                type(exc).__name__,
            )
            penalty = 0.0
        wait = self._tps_wait(attempt)
        logger.debug(
            "[EXEC] stage=kis_request status=TPS_RETRY tr_id=%s key_id=%s kind=%s attempt=%d/%d wait_s=%.1f penalty_s=%.2f",
            tr_label,
            key_id,
            kind,
            attempt + 1,
            len(self.tps_retry.waits),
            wait,
            penalty,
        )
        _TPS_RETRY_TALLY.add(
            (key_id, kind), item=tr_label, attempt=attempt + 1, penalty_s=penalty, wait_s=wait
        )
        await asyncio.sleep(wait)

    async def _handle_request(self, session_method: Callable[..., Any], url: str, **kwargs: Any) -> dict[str, Any]:
        """재시도 로직을 포함한 공통 요청 처리 (네트워크 및 토큰 재발급 에러 처리 강화)"""
        import aiohttp

        session = getattr(session_method, "__self__", None)
        headers_arg = kwargs.get("headers")
        tr_id = str(headers_arg.get("tr_id", "")) if isinstance(headers_arg, dict) else ""
        tr_label = tr_id or "-"
        key_id = kis_key_id(self.app_key or "")
        http_429 = tps_limit = auth_rejected = 0
        last_msg_cd = ""
        if not self.token and session is not None:
            # A fresh client holds no token; sending "Bearer None" earns a vendor EGW00121 and masks real rotations.
            await self.ensure_token(session)
        for attempt in range(len(self.tps_retry.waits)):
            await self.rate_limiter.acquire()
            try:
                # 최신 토큰으로 headers의 authorization 동기화
                sent = self.token
                sent_token = sent if isinstance(sent, str) else ""
                if "headers" in kwargs and isinstance(kwargs["headers"], dict):
                    kwargs["headers"]["authorization"] = f"Bearer {self.token}"

                started = _now_kst()
                async with session_method(url, **kwargs) as resp:
                    if resp.status == 429:  # Too Many Requests
                        try:
                            evidence = await resp.json()
                        except Exception:
                            evidence = None
                        received = _now_kst()
                        self._emit_page(evidence if isinstance(evidence, dict) else None, {"tr_id": tr_id, "error_type": "rate_limited", "http_status": "429"}, started, received, attempt)
                        http_429 += 1
                        await self._sleep_tps_retry(attempt, tr_label, key_id, "http_429")
                        continue

                    try:
                        data = await resp.json()
                    except Exception as exc:
                        received = _now_kst()
                        self._emit_page(None, {"tr_id": tr_id, "error_type": type(exc).__name__}, started, received, attempt)
                        raise
                    received = _now_kst()
                    self._emit_page(data, {"tr_id": tr_id, "rt_cd": str(data.get("rt_cd", "")), "msg_cd": str(data.get("msg_cd", ""))}, started, received, attempt)
                    # 토큰 만료/유효하지 않음 에러 자동 재발급 처리
                    msg_cd = data.get("msg_cd", "")
                    msg1 = data.get("msg1", "")
                    if (
                        is_kis_data_auth_rejected(data)
                        and session
                        and attempt < 2
                    ):
                        auth_rejected += 1
                        logger.warning(
                            "[SYS] stage=kis_token status=AUTH_REJECTED key_id=%s msg_cd=%s attempt=%d",
                            kis_key_id(self.app_key or ""),
                            msg_cd,
                            attempt,
                        )
                        await self.ensure_token(session, rejected_token=sent_token)
                        await asyncio.sleep(0.2)
                        continue

                    # KIS 특유의 TPS 초과 메시지 처리
                    if data.get("rt_cd") != "0" and "초당 거래건수" in msg1:
                        tps_limit += 1
                        last_msg_cd = str(msg_cd)
                        await self._sleep_tps_retry(attempt, tr_label, key_id, "tps_limit")
                        continue
                    return cast(dict[str, Any], data)
            # aiohttp 세션 total 타임아웃은 ClientError가 아닌 TimeoutError로 올라와, 잡지 않으면 단일 지연 요청이 배치 전체를 중단시킨다
            except (aiohttp.ClientError, TimeoutError) as e:
                received = _now_kst()
                self._emit_page(None, {"tr_id": tr_id, "error_type": type(e).__name__}, started, received, attempt)
                # 네트워크 연결 에러 시 지수 백오프로 재시도
                if attempt < _NETWORK_MAX_ATTEMPTS - 1:  # 마지막 시도가 아니면
                    wait_time = 0.5 * (2 ** attempt)  # 0.5초, 1초, 2초, 4초
                    logger.warning(
                        "[EXEC] stage=kis_request status=NETWORK_RETRY tr_id=%s key_id=%s error=%s wait_s=%.1f attempt=%d/%d",
                        tr_label,
                        key_id,
                        type(e).__name__,
                        wait_time,
                        attempt + 1,
                        _NETWORK_MAX_ATTEMPTS,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    # 마지막 시도에서도 실패하면 에러 반환
                    logger.warning(
                        "[EXEC] stage=kis_request status=NETWORK_FAILED tr_id=%s key_id=%s error=%s attempts=%d",
                        tr_label,
                        key_id,
                        type(e).__name__,
                        _NETWORK_MAX_ATTEMPTS,
                    )
                    return {"rt_cd": "9", "msg1": f"네트워크 연결 실패: {str(e)[:100]}"}
        logger.warning(
            "[EXEC] stage=kis_request status=RETRY_EXHAUSTED tr_id=%s key_id=%s attempts=%d http_429=%d tps_limit=%d auth_rejected=%d last_msg_cd=%s",
            tr_label,
            key_id,
            len(self.tps_retry.waits),
            http_429,
            tps_limit,
            auth_rejected,
            redact_for_egress(last_msg_cd or "-"),
        )
        return {"rt_cd": "9", "msg1": "최대 재시도 횟수 초과 (TPS 제한)"}

    def _emit_page(
        self,
        payload: BrokerPayload | None,
        metadata: Mapping[str, str],
        started: datetime,
        received: datetime,
        attempt: int,
    ) -> None:
        """바인딩된 작업-로컬 관측자에게 실제 응답 증거를 전달한다. 관측자 없으면 no-op."""
        observer = _SCOPED_MARKET_OBSERVER.get()
        if observer is None:
            return
        observer(payload, metadata, started, received, 0, attempt)

    @contextlib.contextmanager
    def observe_market_responses(self, on_page: PageObserver) -> Iterator[None]:
        """Scope a task-local observer to market REST calls without changing return values.

        Args:
            on_page: Durable observer receiving each actual response or transport failure.
        Returns:
            Synchronous context manager isolated between concurrent asyncio tasks.
        Raises:
            RawCaptureError: Observer could not preserve a decoded market response.
        """
        token = _SCOPED_MARKET_OBSERVER.set(on_page)
        try:
            yield
        finally:
            _SCOPED_MARKET_OBSERVER.reset(token)

    async def get_current_price(
        self, session: aiohttp.ClientSession, code: str, market_div_code: str | None = None, allow_market_div_fallback: bool = True
    ) -> dict[str, Any]:
        """주식 현재가 시세 조회 (FHKST01010100)"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
        if not allow_market_div_fallback:
            normalized = self._normalize_market_div_code(market_div_code)
            if not normalized:
                raise ValueError("market_div_code must be explicitly provided when allow_market_div_fallback is False")
            return await self._handle_request(
                session.get,
                url,
                headers=self._get_headers("FHKST01010100"),
                params={"fid_cond_mrkt_div_code": normalized, "fid_input_iscd": code},
            )
        params = {"fid_input_iscd": code}
        preferred_market_div = market_div_code or self._market_div_cache.get(code)
        res, used_market_div = await self._request_with_market_div_fallback(
            session=session,
            url=url,
            tr_id="FHKST01010100",
            params=params,
            market_div_param_key="fid_cond_mrkt_div_code",
            preferred_market_div_code=preferred_market_div,
        )
        if res.get("rt_cd") == "0" and used_market_div:
            self._market_div_cache[code] = used_market_div
        return res

    async def get_program_net_buy(
        self, session: aiohttp.ClientSession, code: str, market_div_code: str | None = None
    ) -> dict[str, Any]:
        """종목별 프로그램 매매 추이 (FHPPG04650101)"""
        url = (
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/program-trade-by-stock"
        )
        params = {"FID_INPUT_ISCD": code}
        preferred_market_div = market_div_code or self._market_div_cache.get(code)
        res, used_market_div = await self._request_with_market_div_fallback(
            session=session,
            url=url,
            tr_id="FHPPG04650101",
            params=params,
            market_div_param_key="FID_COND_MRKT_DIV_CODE",
            preferred_market_div_code=preferred_market_div,
        )
        if res.get("rt_cd") == "0" and used_market_div:
            self._market_div_cache[code] = used_market_div
        return res

    async def get_market_index_rate(
        self, session: aiohttp.ClientSession, market_code: str
    ) -> dict[str, Any]:
        """시장 지수 등락률 조회 (FHKUP03500100) - 최근 5일"""
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice"
        now = datetime.now()
        str_today = now.strftime("%Y%m%d")
        str_past = (now - timedelta(days=5)).strftime("%Y%m%d")
        params = {
            "fid_cond_mrkt_div_code": "U",
            "fid_input_iscd": market_code,
            "fid_input_date_1": str_past,
            "fid_input_date_2": str_today,
            "fid_period_div_code": "D",
            "fid_org_adj_prc": "0",
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHKUP03500100"), params=params
        )

    async def get_market_index_history(
        self, session: aiohttp.ClientSession, market_code: str, start_date: str, end_date: str, period_code: str = "D"
    ) -> dict[str, Any]:
        """시장 지수/업종 기간별 시세 조회 (FHKUP03500100) - 기간 지정 가능
        market_code: 업종/지수 코드 (KOSPI: 0001, KOSDAQ: 1001, V-KOSPI: 200 등)
        start_date: YYYYMMDD
        end_date: YYYYMMDD
        period_code: D(일), W(주), M(월), Y(년)
        """
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice"
        params = {
            "fid_cond_mrkt_div_code": "U",
            "fid_input_iscd": market_code,
            "fid_input_date_1": start_date,
            "fid_input_date_2": end_date,
            "fid_period_div_code": period_code,
            "fid_org_adj_prc": "0",
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHKUP03500100"), params=params
        )

    async def get_investor_trend_estimate(
        self, session: aiohttp.ClientSession, code: str
    ) -> dict[str, Any]:
        """외인/기관 추정가집계 (HHPTJ04160200)"""
        url = (
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/investor-trend-estimate"
        )
        params = {"MKSC_SHRN_ISCD": code}
        return await self._handle_request(
            session.get, url, headers=self._get_headers("HHPTJ04160200"), params=params
        )

    async def get_stock_ohlcv_history(
        self,
        session: aiohttp.ClientSession,
        stock_code: str,
        start_date: str,
        end_date: str,
        period_code: str = "D",
        adj_price: str = "0",
        market_div_code: str | None = None,
    ) -> dict[str, Any]:
        """국내주식 기간별 시세 조회 (FHKST03010100)
        
        Args:
            session: aiohttp ClientSession
            stock_code: 종목코드 (6자리)
            start_date: 시작일자 (YYYYMMDD)
            end_date: 종료일자 (YYYYMMDD)
            period_code: D(일), W(주), M(월), Y(년)
            adj_price: 수정주가 반영여부 (0: 수정주가, 1: 원주가)
        
        Returns:
            dict: API 응답 데이터
                - rt_cd: 성공여부 ("0": 성공)
                - output2: 시세 데이터 리스트
                    - stck_bsop_date: 주식영업일자
                    - stck_oprc: 시가
                    - stck_hgpr: 고가
                    - stck_lwpr: 저가
                    - stck_clpr: 종가
                    - acml_vol: 누적거래량

        """
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
        params = {
            "fid_input_iscd": stock_code,
            "fid_input_date_1": start_date,
            "fid_input_date_2": end_date,
            "fid_period_div_code": period_code,
            "fid_org_adj_prc": adj_price,
        }
        preferred_market_div = market_div_code or self._market_div_cache.get(stock_code)
        res, used_market_div = await self._request_with_market_div_fallback(
            session=session,
            url=url,
            tr_id="FHKST03010100",
            params=params,
            market_div_param_key="fid_cond_mrkt_div_code",
            preferred_market_div_code=preferred_market_div,
            require_non_empty_output2=True,
        )
        if res.get("rt_cd") == "0" and used_market_div:
            self._market_div_cache[stock_code] = used_market_div
        return res

    async def get_unadjusted_daily_bar(self, session: aiohttp.ClientSession, stock_code: str, day: str) -> dict[str, Any]:
        """원주가 일봉 1건 조회 (FHKST03010100, 시장 구분 J 고정).

        Fallback and the market-division cache are bypassed: another division returns NXT or combined volume.

        Args:
            session: aiohttp ClientSession.
            stock_code: 종목코드 (6자리).
            day: 조회일자 (YYYYMMDD), used as both period bounds.

        Returns:
            The vendor JSON body unchanged, including non-"0" rt_cd bodies.
        """
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
        params = {
            "fid_cond_mrkt_div_code": "J",
            "fid_input_iscd": stock_code,
            "fid_input_date_1": day,
            "fid_input_date_2": day,
            "fid_period_div_code": "D",
            "fid_org_adj_prc": "1",
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHKST03010100"), params=params
        )

    @staticmethod
    def _decrement_hour_one_second(hour_str: str) -> str:
        s = str(hour_str or "").strip()
        try:
            return (datetime.strptime(s, "%H%M%S") - timedelta(seconds=1)).strftime("%H%M%S")
        except ValueError:
            return s

    @staticmethod
    def _intraday_row_hour(row: dict[str, Any]) -> str:
        val = row.get("stck_cntg_hour")
        if val is None:
            for key in ("cntg_hour", "stck_cntg_hour_tm", "bsop_hour", "hour"):
                if row.get(key) is not None:
                    val = row.get(key)
                    break
        return str(val or "").strip()

    async def get_intraday_minute_chart(
        self,
        session: aiohttp.ClientSession,
        code: str,
        bar_interval_minutes: int = 1,
        end_hour: str = "153000",
        floor_hour: str = "090000",
        market_div_code: str | None = None,
    ) -> dict[str, Any]:
        """주식당일분봉조회(FHKST03010200)를 30건/호출 제한 하 [floor_hour, end_hour] 구간 역순 페이지네이션으로 취합.

        A page that fails after earlier pages succeeded returns that failure, not the rows collected so far:
        a head-truncated session must never be certified COMPLETE.
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice"
        collected: list[dict[str, Any]] = []
        seen_hours: set[str] = set()
        cursor_hour = end_hour
        for _ in range(20):
            params = {
                "FID_COND_MRKT_DIV_CODE": normalized,
                "FID_INPUT_ISCD": code,
                "FID_INPUT_HOUR_1": cursor_hour,
                "FID_PW_DATA_INCU_YN": "Y",
                # KIS 서버가 이 필드 키 자체의 부재를 에러(ERROR INPUT FIELD NOT FOUND)로 취급함 -- 빈 문자열이라도 반드시 포함해야 함.
                "FID_ETC_CLS_CODE": "",
            }
            res = await self._handle_request(
                session.get, url, headers=self._get_headers("FHKST03010200"), params=params
            )
            if res.get("rt_cd") != "0":
                if collected:
                    logger.warning(
                        "[DATA] stage=intraday_minute_chart status=PAGE_FAILED code=%s cursor=%s rows_discarded=%d msg_cd=%s",
                        code, cursor_hour, len(collected), res.get("msg_cd", ""),
                    )
                return res
            rows = res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                hour = self._intraday_row_hour(row)
                if hour and hour not in seen_hours:
                    seen_hours.add(hour)
                    new_rows.append(row)
            if not new_rows:
                break
            collected.extend(new_rows)
            earliest = min(self._intraday_row_hour(r) for r in new_rows)
            if earliest <= floor_hour:
                break
            cursor_hour = earliest
        in_range = [r for r in collected if floor_hour <= self._intraday_row_hour(r) <= end_hour]
        in_range.sort(key=lambda r: self._intraday_row_hour(r))
        return {"rt_cd": "0", "output2": in_range}

    async def get_intraday_trade_ticks(
        self,
        session: aiohttp.ClientSession,
        code: str,
        floor_hour: str = "090000",
        end_hour: str = "153000",
        market_div_code: str | None = None,
        max_pages: int = 2000,
    ) -> dict[str, Any]:
        """주식현재가 당일시간대별체결(FHPST01060000)을 [floor_hour, end_hour] 구간 역순 페이지네이션으로 취합.

        The payload carries `floor_reached`: True only when a fetched page contained
        a tick at or before `floor_hour`. An empty page, a mid-pagination vendor error or the page cap end pagination without
        proving the window was traversed, so those cases report False.
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-time-itemconclusion"
        collected: list[dict[str, Any]] = []
        seen_vols: set[str] = set()
        cursor_hour = "" if end_hour == "153000" else end_hour
        session_get = cast(Callable[..., Any], getattr(session, "get", None))
        floor_reached = False
        for _ in range(max_pages):
            params = {
                "FID_COND_MRKT_DIV_CODE": normalized,
                "FID_INPUT_ISCD": code,
                "FID_INPUT_HOUR_1": cursor_hour,
                "FID_PW_DATA_INCU_YN": "Y",
            }
            res = await self._handle_request(
                session_get, url, headers=self._get_headers("FHPST01060000"), params=params
            )
            if res.get("rt_cd") != "0":
                if not collected:
                    return res
                break
            rows = res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                vol_key = str(row.get("acml_vol") or "").strip()
                if vol_key and vol_key not in seen_vols:
                    seen_vols.add(vol_key)
                    new_rows.append(row)
            if not new_rows:
                base = cursor_hour if cursor_hour else end_hour
                if base <= floor_hour:
                    floor_reached = True
                    break
                cursor_hour = self._decrement_hour_one_second(base)
                continue
            collected.extend(new_rows)
            earliest = min(self._intraday_row_hour(r) for r in new_rows)
            if earliest <= floor_hour:
                floor_reached = True
                break
            cursor_hour = earliest
        effective_end = "153059" if end_hour == "153000" else end_hour
        in_range = [r for r in collected if floor_hour <= self._intraday_row_hour(r) <= effective_end]
        in_range.sort(key=lambda r: int(str(r.get("acml_vol") or "0").strip() or "0"))
        return {"rt_cd": "0", "output2": in_range, "floor_reached": floor_reached}

    async def get_orderbook_snapshot(
        self, session: aiohttp.ClientSession, code: str, market_div_code: str | None = None
    ) -> dict[str, Any]:
        """주식현재가 호가/예상체결(FHKST01010200) 조회."""
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-asking-price-exp-ccn"
        params = {
            "FID_COND_MRKT_DIV_CODE": normalized,
            "FID_INPUT_ISCD": code,
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHKST01010200"), params=params
        )

    async def get_daily_short_sale_history(
        self, session: aiohttp.ClientSession, code: str, start_date: str, end_date: str, market_div_code: str | None = None
    ) -> dict[str, Any]:
        """국내주식 공매도 일별추이(FHPST04830000)를 [start_date, end_date](YYYYMMDD) 구간 역순 페이지네이션으로 취합.

        KIS 자체 보관이며 2020-01-10까지 5년+ 정상 조회됨(2026-09-04 라이브 프로브, rt_cd=0).
        종목당 하루 1행이라 dedup은 stck_bsop_date 기준. 호출당 최대 100행이며
        len(rows)<100이면 더 이전 데이터 없음으로 간주해 종료한다.
        거래(체결) 측만 제공하므로 잔고 측 컬럼은 포함하지 않는다.
        market_div_code는 호출부가 항상 명시한다('J').
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/daily-short-sale"
        collected: list[dict[str, Any]] = []
        seen_dates: set[str] = set()
        cursor_end = end_date
        for _ in range(60):
            params = {
                "FID_COND_MRKT_DIV_CODE": normalized,
                "FID_INPUT_ISCD": code,
                "FID_INPUT_DATE_1": start_date,
                "FID_INPUT_DATE_2": cursor_end,
            }
            res = await self._handle_request(
                session.get, url, headers=self._get_headers("FHPST04830000"), params=params
            )
            if res.get("rt_cd") != "0":
                if not collected:
                    return res
                break
            rows = res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                day = str(row.get("stck_bsop_date") or "").strip()
                if day and day not in seen_dates:
                    seen_dates.add(day)
                    new_rows.append(row)
            if new_rows:
                collected.extend(new_rows)
            if len(rows) < 100:
                break
            dated = [str(r.get("stck_bsop_date") or "").strip() for r in new_rows]
            dated = [d for d in dated if d]
            if not dated:
                break
            earliest = min(dated)
            try:
                cursor_end = (datetime.strptime(earliest, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
            except ValueError:
                break
            if cursor_end < start_date:
                break
        in_range = [r for r in collected if start_date <= str(r.get("stck_bsop_date") or "") <= end_date]
        in_range.sort(key=lambda r: str(r.get("stck_bsop_date") or ""))
        return {"rt_cd": "0", "output2": in_range}

    async def get_historical_minute_chart(
        self,
        session: aiohttp.ClientSession,
        code: str,
        target_date: str,
        bar_interval_minutes: int = 1,
        end_hour: str = "153000",
        floor_hour: str = "090000",
        market_div_code: str | None = None,
    ) -> dict[str, Any]:
        """주식일별분봉조회(FHKST03010230)를 [floor_hour, end_hour] 구간 역순 페이지네이션으로 취합.

        target_date는 KIS 표준 YYYYMMDD 형식 문자열을 그대로 FID_INPUT_DATE_1에 전달한다.
        호출부가 YYYYMMDD 변환 책임을 진다. market_div_code는 호출부가 항상 명시한다.
        KIS 서버 보관 한도(~1년) 밖의 날짜는 rt_cd != '0' 응답이 정상이며 그대로 반환한다.
        A page that fails after earlier pages succeeded returns that failure, not the rows collected so far:
        a silently head-truncated session would otherwise be certified COMPLETE and never re-fetched before
        the rolling retention expires it.
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
        collected: list[dict[str, Any]] = []
        seen_hours: set[str] = set()
        cursor_hour = end_hour
        for _ in range(20):
            params = {
                "FID_COND_MRKT_DIV_CODE": normalized,
                "FID_INPUT_ISCD": code,
                "FID_INPUT_DATE_1": target_date,
                "FID_INPUT_HOUR_1": cursor_hour,
                "FID_PW_DATA_INCU_YN": "Y",
                # KIS 서버가 이 필드 키 자체의 부재를 에러(OPSQ2001)로 취급함 -- 빈 문자열이라도 반드시 포함해야 함.
                "FID_FAKE_TICK_INCU_YN": "",
            }
            res = await self._handle_request(
                session.get, url, headers=self._get_headers("FHKST03010230"), params=params
            )
            if res.get("rt_cd") != "0":
                if collected:
                    logger.warning(
                        "[DATA] stage=historical_minute_chart status=PAGE_FAILED code=%s date=%s cursor=%s rows_discarded=%d msg_cd=%s",
                        code, target_date, cursor_hour, len(collected), res.get("msg_cd", ""),
                    )
                return res
            rows = res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                hour = self._intraday_row_hour(row)
                if hour and hour not in seen_hours:
                    seen_hours.add(hour)
                    new_rows.append(row)
            if not new_rows:
                break
            collected.extend(new_rows)
            earliest = min(self._intraday_row_hour(r) for r in new_rows)
            if earliest <= floor_hour:
                break
            cursor_hour = earliest
        in_range = [r for r in collected if floor_hour <= self._intraday_row_hour(r) <= end_hour]
        in_range.sort(key=lambda r: self._intraday_row_hour(r))
        return {"rt_cd": "0", "output2": in_range}

    async def get_daily_credit_balance_history(
        self, session: aiohttp.ClientSession, code: str, start_date: str, end_date: str, market_div_code: str | None = None
    ) -> dict[str, Any]:
        """국내주식 신용잔고 일별추이(FHPST04760000)를 [start_date, end_date] 구간 역순 페이지네이션으로 취합."""
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/daily-credit-balance"
        collected: list[dict[str, Any]] = []
        seen_dates: set[str] = set()
        cursor = end_date
        for _ in range(120):
            params = {
                "FID_COND_MRKT_DIV_CODE": normalized,
                "FID_INPUT_ISCD": code,
                "FID_COND_SCR_DIV_CODE": "20476",
                "FID_INPUT_DATE_1": cursor,
            }
            res = await self._handle_request(
                session.get, url, headers=self._get_headers("FHPST04760000"), params=params
            )
            if res.get("rt_cd") != "0":
                if not collected:
                    return res
                break
            rows = res.get("output") or res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                day = str(row.get("deal_date") or "").strip()
                if day and day not in seen_dates:
                    seen_dates.add(day)
                    new_rows.append(row)
            if new_rows:
                collected.extend(new_rows)
            if len(rows) < 30:
                break
            dated = [str(r.get("deal_date") or "").strip() for r in new_rows]
            dated = [d for d in dated if d]
            if not dated:
                break
            earliest = min(dated)
            try:
                cursor = (datetime.strptime(earliest, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
            except ValueError:
                break
            if cursor < start_date:
                break
        in_range = [r for r in collected if start_date <= str(r.get("deal_date") or "") <= end_date]
        in_range.sort(key=lambda r: str(r.get("deal_date") or ""))
        return {"rt_cd": "0", "output": in_range}

    async def get_investor_trade_daily_page(
        self,
        session: aiohttp.ClientSession,
        code: str,
        cursor_ymd: str,
        *,
        market_div_code: str,
    ) -> dict[str, Any]:
        """Fetch one page of per-stock daily investor flow (TR FHPTJ04160001).

        GET /uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily. The vendor returns
        the trading days ending at cursor_ymd; older history is reached only by re-calling with an
        earlier cursor (no tr_cont continuation). One call is one _handle_request, so the host rate
        limiter is acquired once per HTTP attempt.

        Args:
            session: Open aiohttp session; its bound ``get`` is used so a token rejection can refresh.
            code: Stock code sent verbatim as FID_INPUT_ISCD (callers own zero-padding).
            cursor_ymd: Latest date to cover (YYYYMMDD), sent verbatim as FID_INPUT_DATE_1.
            market_div_code: Market division (J, NX or UN; case-insensitive).

        Returns:
            The vendor JSON body unchanged, including non-"0" rt_cd bodies and the synthetic
            rt_cd "9" dict returned after transport or TPS retry exhaustion.

        Raises:
            ValueError: market_div_code is not J, NX or UN.
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily"
        params = {
            "FID_COND_MRKT_DIV_CODE": normalized,
            "FID_INPUT_ISCD": code,
            "FID_INPUT_DATE_1": cursor_ymd,
            "FID_ORG_ADJ_PRC": "",
            "FID_ETC_CLS_CODE": "",
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHPTJ04160001"), params=params
        )

    async def get_program_trade_daily_page(
        self,
        session: aiohttp.ClientSession,
        code: str,
        cursor_ymd: str,
        *,
        market_div_code: str,
    ) -> dict[str, Any]:
        """Fetch one page of per-stock daily program-trading flow (TR FHPPG04650201).

        GET /uapi/domestic-stock/v1/quotations/program-trade-by-stock-daily. The vendor returns
        the trading days ending at cursor_ymd; older history is reached only by re-calling with an
        earlier cursor (no tr_cont continuation). One call is one _handle_request, so the host rate
        limiter is acquired once per HTTP attempt.

        Args:
            session: Open aiohttp session; its bound ``get`` is used so a token rejection can refresh.
            code: Stock code sent verbatim as FID_INPUT_ISCD (callers own zero-padding).
            cursor_ymd: Latest date to cover (YYYYMMDD), sent verbatim as FID_INPUT_DATE_1.
            market_div_code: Market division (J, NX or UN; case-insensitive).

        Returns:
            The vendor JSON body unchanged (rows under ``output``), including non-"0" rt_cd bodies
            and the synthetic rt_cd "9" dict returned after transport or TPS retry exhaustion.

        Raises:
            ValueError: market_div_code is not J, NX or UN.
        """
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/program-trade-by-stock-daily"
        params = {
            "FID_COND_MRKT_DIV_CODE": normalized,
            "FID_INPUT_ISCD": code,
            "FID_INPUT_DATE_1": cursor_ymd,
        }
        return await self._handle_request(
            session.get, url, headers=self._get_headers("FHPPG04650201"), params=params
        )

    async def get_program_trade_daily_history(
        self, session: aiohttp.ClientSession, code: str, start_date: str, end_date: str, market_div_code: str | None = None
    ) -> dict[str, Any]:
        """종목별 프로그램매매추이(일별)(FHPPG04650201)를 [start_date, end_date] 구간 역순 페이지네이션으로 취합."""
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        collected: list[dict[str, Any]] = []
        seen_dates: set[str] = set()
        cursor = end_date
        for _ in range(120):
            res = await self.get_program_trade_daily_page(session, code, cursor, market_div_code=normalized)
            if res.get("rt_cd") != "0":
                if not collected:
                    return res
                break
            rows = res.get("output") or res.get("output2") or []
            if not rows:
                break
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                day = str(row.get("stck_bsop_date") or "").strip()
                if day and day not in seen_dates:
                    seen_dates.add(day)
                    new_rows.append(row)
            if new_rows:
                collected.extend(new_rows)
            if len(rows) < 30:
                break
            dated = [str(r.get("stck_bsop_date") or "").strip() for r in new_rows]
            dated = [d for d in dated if d]
            if not dated:
                break
            earliest = min(dated)
            try:
                cursor = (datetime.strptime(earliest, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
            except ValueError:
                break
            if cursor < start_date:
                break
        in_range = [r for r in collected if start_date <= str(r.get("stck_bsop_date") or "") <= end_date]
        in_range.sort(key=lambda r: str(r.get("stck_bsop_date") or ""))
        return {"rt_cd": "0", "output": in_range}

    async def get_fluctuation_ranking(
        self,
        session: aiohttp.ClientSession,
        *,
        rate_min_pct: float,
        rate_max_pct: float,
        market_div_code: str | None = None,
        input_cnt: str = "100",
    ) -> dict[str, Any]:
        normalized = self._normalize_market_div_code(market_div_code)
        if not normalized:
            raise ValueError("market_div_code must be explicitly provided (e.g. 'J' or 'NX')")
        url = f"{self.base_url}/uapi/domestic-stock/v1/ranking/fluctuation"
        params = {
            "FID_COND_MRKT_DIV_CODE": normalized,
            "FID_COND_SCR_DIV_CODE": "20170",
            "FID_INPUT_ISCD": "0000",
            "FID_RANK_SORT_CLS_CODE": "0",
            "FID_INPUT_CNT_1": str(input_cnt),
            "FID_RSFL_RATE1": _format_rate(rate_min_pct),
            "FID_RSFL_RATE2": _format_rate(rate_max_pct),
            **_RANKING_PARAM_DEFAULTS_UNVERIFIED,
        }
        res = await self._handle_request(
            session.get, url, headers=self._get_headers("FHPST01700000"), params=params
        )
        if res.get("rt_cd") != "0":
            return res
        rows = res.get("output") or res.get("output2") or []
        return {"rt_cd": "0", "output": rows}


def kis_data_client_kwargs(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """데이터 조회용 KIS 자격증명을 역할에 따라 선택해 KisApiClient kwargs로 반환한다.

    KIS_DATA_ROLE(process env, decision/batch)에 따라 호스트에 배정된 슬롯을
    고르고, 토큰 캐시는 호스트 공유 캐시 디렉터리의 앱키 해시 경로를 쓴다.
    풀 정의와 호스트 배정이 어긋나면 ValueError로 시작 시점에 실패한다.
    """
    source = load_kis_env(Path(settings.BASE_DIR) / ".env") if env is None else env
    cred = select_data_credential(resolve_host_data_credentials(source), settings.KIS_DATA_ROLE)
    return {
        "app_key": cred.app_key,
        "app_secret": cred.app_secret,
        "account_id": "",
        "hts_id": cred.hts_id,
        "token_file": str(token_cache_path(cred.app_key, settings.KIS_TOKEN_CACHE_DIR)),
    }


def kis_decision_shard_client_kwargs(env: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """결정창 벌크 수집용 KIS 자격증명 목록(1개 또는 N개)을 KisApiClient kwargs 리스트로 반환한다.

    `kis_data_client_kwargs`와 동일한 5개 키 dict를 `resolve_decision_shard_credentials`
    순서대로 반환한다. `KIS_DECISION_SHARD_SLOTS` 미설정 시 리스트 길이는 항상 1이고,
    그 1개는 `kis_data_client_kwargs(source)` 값과 app_key가 동일하다.
    """
    # Research clients are explicitly constructed by auction_capture with the same
    # KisApiClient/token_cache_path/host pacing contracts used here.
    source = load_kis_env(Path(settings.BASE_DIR) / ".env") if env is None else env
    creds = resolve_decision_shard_credentials(source)
    return [
        {
            "app_key": cred.app_key,
            "app_secret": cred.app_secret,
            "account_id": "",
            "hts_id": cred.hts_id,
            "token_file": str(token_cache_path(cred.app_key, settings.KIS_TOKEN_CACHE_DIR)),
        }
        for cred in creds
    ]
