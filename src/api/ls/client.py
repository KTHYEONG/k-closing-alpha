"""LS증권 OpenAPI 클라이언트 (t8412 분봉 / t8411 틱 우선 라우팅)."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

from src.api._common import deadline_remaining, now_seoul, parse_expires_in, resolve_chart_budget, validate_target_ymd
from src.api._token_client import SharedTokenClientMixin
from src.api._transport import RetryPolicy, send_with_auth_retry
from src.api.auth_rejection import AUTH_REJECTION_CODES, RATE_LIMIT_RSP_CODES
from src.api.host_broker_contract import TokenIssueThrottled
from src.api.kis.rate_limit import HostPacedRateLimiter, vendor_limiter
from src.api.shared_token import IssuedToken
from src.config import settings
from src.tools.alerts import redact_for_egress

if TYPE_CHECKING:
    import aiohttp

    from src.data.capture_contracts import BrokerPayload, ChartBudget, PageObserver

logger = logging.getLogger(__name__)

_YMD_RE = re.compile(r"^\d{8}$")
_HHMMSS_RE = re.compile(r"^\d{6}$")
_UPCODE_RE = re.compile(r"^[0-9]{3}$")
_SHCODE_RE = re.compile(r"^[0-9A-Z]{6}$")
_LS_OK_RSP_CD = "00000"
# t8407 accepts at most 50 concatenated codes per call (spec nrec limit).
LS_MULTI_QUOTE_BATCH_MAX: Final[int] = 50

LS_AUTH_REJECTED_RSP_CODES: frozenset[str] = AUTH_REJECTION_CODES["ls"]
LS_THROTTLE_RSP_CODE: str = next(iter(RATE_LIMIT_RSP_CODES["ls"]))


class LsApiClient(SharedTokenClientMixin):
    _TOKEN_VENDOR = "ls"  # noqa: S105 - vendor id, not a secret
    _TOKEN_EXPIRY_MARGIN_SECONDS = 300.0
    _TOKEN_ISSUE_THROTTLE_POLICY = "raise"  # noqa: S105 - policy label, not a secret
    _TOKEN_THROTTLED_ERROR = TokenIssueThrottled

    def __init__(self, app_key: str | None = None, app_secret: str | None = None) -> None:
        """Bind credentials, origin and pacing from explicit arguments or the live Settings instance.

        Pacing is enforced host-wide through one file-backed bucket per app key
        (shared with every LS REST consumer on the host, including krx-alpha);
        per-instance spacing state was removed so the host bucket is the only
        spacing authority.

        Args:
            app_key: Explicit app key; falls back to ``settings.LS_APP_KEY``.
            app_secret: Explicit secret; falls back to ``settings.LS_APP_SECRET``.
        """
        self.app_key = app_key or settings.LS_APP_KEY
        self.app_secret = app_secret or settings.LS_APP_SECRET
        self.base_url = settings.LS_BASE_URL
        self.token: str | None = None
        self._rate_limit_max_retries: int = int(settings.LS_RATE_LIMIT_MAX_RETRIES)
        self._rate_limit_backoff: float = float(settings.LS_RATE_LIMIT_BACKOFF_SECONDS)

    def _limiter(self) -> HostPacedRateLimiter:
        return vendor_limiter("ls", self.app_key or "")

    async def _issue_token(self, session: aiohttp.ClientSession) -> IssuedToken:
        payload = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecretkey": self.app_secret,
            "scope": "oob",
        }
        async with session.post(f"{self.base_url}/oauth2/token", data=payload) as resp:
            body = await resp.json()
        token = str(body.get("access_token", ""))
        if not token:
            raise RuntimeError(f"LS token issuance failed: {body}")
        expires_in = parse_expires_in(body.get("expires_in"))
        return IssuedToken(access_token=token, expires_in_seconds=expires_in)

    async def _post_tr(
        self,
        session: aiohttp.ClientSession,
        tr_cd: str,
        tr_key: str,
        body: dict[str, Any],
        tr_cont: str = "N",
        tr_cont_key: str = "",
        max_retries: int | None = None,
        path: str = "/stock/chart",
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """POST one LS TR and return (json body, response headers).

        LS signals throttling in the body (``rsp_cd == "IGW00201"``), not with HTTP 429. HTTP 429 is therefore not
        retried here; it is returned to the caller. Throttled attempts back off exponentially
        (``LS_RATE_LIMIT_BACKOFF_SECONDS * 2**attempt``). An auth rejection (HTTP 401 or ``rsp_cd`` in
        ``LS_AUTH_REJECTED_RSP_CODES``) triggers one compare-and-swap refresh and an identical replay that does
        not consume an attempt. Every send takes a host admission slot first.

        Args:
            session: Open HTTP session.
            tr_cd: LS TR code (sent as header and injected into the JSON body).
            tr_key: Caller correlation key (symbol); used only for log context.
            body: TR input block.
            tr_cont: Continuation flag header.
            tr_cont_key: Continuation cursor header.
            max_retries: Rate-limit attempts; None means ``LS_RATE_LIMIT_MAX_RETRIES`` captured at construction.
            path: Endpoint path appended to ``base_url``.

        Returns:
            The body and headers of the last HTTP call. A second consecutive auth rejection, or an exhausted
            ``IGW00201``, is returned as-is.

        Raises:
            TokenStoreLockTimeout, RuntimeError: Refresh failed.
            aiohttp.ClientError: Transport or non-JSON reply.
            ValueError: ``max_retries < 1``.
        """
        if not self.token:
            await self.ensure_token(session)
        limit = int(max_retries) if max_retries is not None else self._rate_limit_max_retries
        backoff = self._rate_limit_backoff

        def open_request(token: str) -> Any:
            return session.post(
                f"{self.base_url}{path}",
                json={**body, "tr_cd": tr_cd},
                headers={
                    "content-type": "application/json; charset=utf-8",
                    "authorization": f"Bearer {token}",
                    "tr_cd": tr_cd,
                    "tr_cont": tr_cont,
                    "tr_cont_key": tr_cont_key,
                },
            )

        policy = RetryPolicy(
            max_attempts=limit,
            rate_limit_wait=lambda attempt, response: (
                backoff * (2**attempt) if str(response.body.get("rsp_cd", "")) == LS_THROTTLE_RSP_CODE else None
            ),
        )
        response = await send_with_auth_retry(
            open_request,
            acquire=lambda: self._limiter().acquire(),
            current_token=lambda: self.token or "",
            is_auth_rejected=self._auth_rejected,
            refresh=lambda sent: self._refresh_rejected_token(session, sent),
            policy=policy,
            log_stage="ls_tr",
            log_context=f"tr_cd={tr_cd} tr_key={tr_key}",
        )
        return response.body, response.headers

    async def get_minute_chart(
        self,
        session: aiohttp.ClientSession,
        code: str,
        target_date: str,
        *,
        budget: ChartBudget | None = None,
        on_page: PageObserver | None = None,
    ) -> BrokerPayload:
        """Read all required chart pages before claiming acquisition completion.

        LS can return late-day and extended-session records despite requested clock
        boundaries. Every raw page must be preserved; the caller classifies venue
        and session only after acquisition.

        Args:
            session: Existing authenticated HTTP session.
            code: Security identifier retained as a string.
            target_date: Requested market date.
            budget: Explicit page/deadline/timeout limits, or configured defaults.
            on_page: Optional synchronous observer of actual raw page evidence.

        Returns:
            Compatible rt_cd/output2/vendor payload plus truncated, termination_reason,
            pages_fetched, and the final permitted continuation state.

        Raises:
            ValueError: Invalid budget or target date.
            OSError: Mandatory raw-page persistence fails.
        """
        ymd = validate_target_ymd(target_date)
        max_pages, deadline = resolve_chart_budget(budget, int(settings.COLLECTION_CHART_MAX_PAGES))
        cts_date, cts_time = "", ""
        tr_cont, tr_cont_key = "N", ""
        all_rows: list[dict[str, Any]] = []
        metadata: dict[str, str] = {}
        termination = "exhausted"
        truncated = False
        pages_fetched = 0
        failure_msg = ""
        failure_code = ""
        prev_identity: tuple[Any, ...] | None = None
        stalls = 0
        in_observer = False
        try:
            for page_index in range(max_pages):
                remaining = deadline_remaining(deadline)
                if remaining is not None and remaining <= 0:
                    termination = "deadline"
                    truncated = True
                    break
                started = now_seoul()
                call = self._post_tr(
                    session,
                    "t8412",
                    str(code),
                    {
                        "t8412InBlock": {
                            "shcode": str(code),
                            "ncnt": 1,
                            "qrycnt": 500,
                            "nday": "0",
                            "sdate": ymd,
                            "stime": "090000",
                            "edate": ymd,
                            "etime": "153000",
                            "cts_date": cts_date,
                            "cts_time": cts_time,
                            "comp_yn": "N",
                            # Blank defaults to "all sessions" from 2026-10-22; pin regular session to keep ls:t8412 -> KRX.
                            "krx_mmk_gubun": "Y",
                        }
                    },
                    tr_cont=tr_cont,
                    tr_cont_key=tr_cont_key,
                )
                if remaining is None:
                    data, resp_headers = await call
                else:
                    data, resp_headers = await asyncio.wait_for(call, timeout=remaining)
                received = now_seoul()
                out_block = data.get("t8412OutBlock") or {}
                body_cts_date = str(out_block.get("cts_date", "") or "").strip()
                body_cts_time = str(out_block.get("cts_time", "") or "").strip()
                header_cont = str(resp_headers.get("tr_cont", "N") or "N")
                header_key = str(resp_headers.get("tr_cont_key", "") or "")
                metadata = {
                    "cts_date": body_cts_date,
                    "cts_time": body_cts_time,
                    "tr_cont": header_cont,
                    "tr_cont_key": header_key,
                }
                in_observer = True
                if on_page is not None:
                    on_page(dict(data), metadata, started, received, page_index, 0)
                in_observer = False
                pages_fetched += 1
                if str(data.get("rsp_cd", "")) not in ("00000", "0"):
                    termination = "vendor_failure"
                    truncated = True
                    failure_code = str(data.get("rsp_cd", ""))
                    failure_msg = str(data.get("rsp_msg", ""))
                    break
                rows = data.get("t8412OutBlock1") or []
                if rows:
                    all_rows = [dict(r) for r in rows if isinstance(r, dict)] + all_rows
                identity = (
                    body_cts_date,
                    body_cts_time,
                    header_cont,
                    header_key,
                    tuple((str(r.get("date", "")), str(r.get("time", ""))) for r in rows if isinstance(r, dict)),
                )
                if identity == prev_identity:
                    stalls += 1
                else:
                    stalls = 0
                    prev_identity = identity
                if stalls >= 2:
                    termination = "nonprogress"
                    truncated = True
                    break
                oldest_date = ""
                for r in rows:
                    day = str(r.get("date", "") or "").strip()
                    if _YMD_RE.fullmatch(day) and (not oldest_date or day < oldest_date):
                        oldest_date = day
                if oldest_date and oldest_date < ymd:
                    termination = "crossed_target_date"
                    break
                if not body_cts_date and not body_cts_time and header_cont != "Y":
                    termination = "exhausted"
                    break
                if not body_cts_date and not body_cts_time:
                    termination = "cursor_unknown"
                    truncated = True
                    break
                # 서버가 준 cts_time은 이번 페이지에서 가장 오래된 봉보다 1분 이르지만, 이를 그대로 되보내면 서버는 그 시각
                # "미만"만 돌려줘 경계 봉이 통째로 유실된다(실측 2026-09-29: 하루치가 한 페이지를 넘는 시점부터
                # 종목당 1봉 누락). 가장 오래된 봉 시각을 커서로 쓰면 그 미만(= 미수신 구간)만 정확히 이어 받는다.
                page_times = [
                    str(r.get("time", "") or "")
                    for r in rows
                    if isinstance(r, dict) and str(r.get("date", "") or "").strip() == body_cts_date
                ]
                oldest_time = min((t for t in page_times if t), default="")
                cts_date, cts_time = body_cts_date, oldest_time or body_cts_time
                tr_cont, tr_cont_key = header_cont, header_key
            else:
                termination = "page_budget"
                truncated = True
        except TimeoutError:
            termination = "deadline"
            truncated = True
        except Exception as e:
            if in_observer:
                raise
            logger.warning("LS t8412 failed code=%s: %s", code, e)
            return {
                "rt_cd": "1",
                "msg1": str(e),
                "output2": [],
                "vendor": "ls",
                "truncated": True,
                "termination_reason": "vendor_failure",
                "pages_fetched": pages_fetched,
                "continuation": metadata,
            }
        if termination == "vendor_failure":
            logger.warning(
                "[DATA] stage=ls_chart status=VENDOR_FAILURE endpoint=t8412 code=%s rsp_cd=%s pages=%d rsp_msg=%s",
                code, failure_code, pages_fetched, redact_for_egress(failure_msg)[:200],
            )
            return {
                "rt_cd": "1",
                "msg1": failure_msg,
                "vendor_error_code": failure_code,
                "output2": [],
                "vendor": "ls",
                "truncated": True,
                "termination_reason": termination,
                "pages_fetched": pages_fetched,
                "continuation": metadata,
            }
        filtered = [dict(r) for r in all_rows if str(r.get("date", ymd)) == ymd]
        return {
            "rt_cd": "0",
            "output2": filtered,
            "vendor": "ls",
            "truncated": truncated,
            "termination_reason": termination,
            "pages_fetched": pages_fetched,
            "continuation": metadata,
        }

    async def get_tick_chart(
        self,
        session: aiohttp.ClientSession,
        code: str,
        target_date: str,
        max_pages: int | None = None,
        *,
        budget: ChartBudget | None = None,
        on_page: PageObserver | None = None,
    ) -> BrokerPayload:
        """Keep tick multiplicity and termination evidence across bounded pagination.

        Args:
            session: Existing HTTP session.
            code: Security identifier.
            target_date: Requested market date.
            max_pages: Legacy explicit limit; conflicts with budget are rejected.
            budget: Typed page/deadline/timeout bound.
            on_page: Raw page observer called before filtering or normalization.

        Returns:
            Legacy payload and explicit task termination metadata.

        Raises:
            ValueError: Invalid or conflicting acquisition limits.
            OSError: Mandatory evidence persistence fails.
        """
        ymd = validate_target_ymd(target_date)
        if max_pages is not None and budget is not None and int(max_pages) != int(budget.max_pages):
            raise ValueError("conflicting tick acquisition limits")
        if max_pages is not None and int(max_pages) <= 0:
            raise ValueError("invalid tick acquisition limits")
        if budget is not None:
            page_budget, deadline = resolve_chart_budget(budget, int(settings.COLLECTION_CHART_MAX_PAGES))
        elif max_pages is not None:
            page_budget, deadline = max(1, int(max_pages)), None
        else:
            page_budget, deadline = resolve_chart_budget(None, int(settings.COLLECTION_CHART_MAX_PAGES))
        cts_date, cts_time = "", ""
        tr_cont, tr_cont_key = "N", ""
        all_rows: list[dict[str, Any]] = []
        metadata: dict[str, str] = {}
        termination = "exhausted"
        truncated = False
        pages_fetched = 0
        failure_msg = ""
        failure_code = ""
        prev_identity: tuple[Any, ...] | None = None
        stalls = 0
        in_observer = False
        try:
            for page_index in range(max(1, int(page_budget))):
                remaining = deadline_remaining(deadline)
                if remaining is not None and remaining <= 0:
                    termination = "deadline"
                    truncated = True
                    break
                started = now_seoul()
                call = self._post_tr(
                    session,
                    "t8411",
                    str(code),
                    {
                        "t8411InBlock": {
                            "shcode": str(code),
                            "ncnt": 1,
                            "qrycnt": 500,
                            "nday": "0",
                            "sdate": ymd,
                            "stime": "090000",
                            "edate": ymd,
                            "etime": "153000",
                            "cts_date": cts_date,
                            "cts_time": cts_time,
                            "comp_yn": "N",
                        }
                    },
                    tr_cont=tr_cont,
                    tr_cont_key=tr_cont_key,
                )
                if remaining is None:
                    data, resp_headers = await call
                else:
                    data, resp_headers = await asyncio.wait_for(call, timeout=remaining)
                received = now_seoul()
                out_block = data.get("t8411OutBlock") or {}
                body_cts_date = str(out_block.get("cts_date", "") or "").strip()
                body_cts_time = str(out_block.get("cts_time", "") or "").strip()
                header_cont = str(resp_headers.get("tr_cont", "N") or "N")
                header_key = str(resp_headers.get("tr_cont_key", "") or "")
                metadata = {
                    "cts_date": body_cts_date,
                    "cts_time": body_cts_time,
                    "tr_cont": header_cont,
                    "tr_cont_key": header_key,
                }
                in_observer = True
                if on_page is not None:
                    on_page(dict(data), metadata, started, received, page_index, 0)
                in_observer = False
                pages_fetched += 1
                if str(data.get("rsp_cd", "")) not in ("00000", "0"):
                    termination = "vendor_failure"
                    truncated = True
                    failure_code = str(data.get("rsp_cd", ""))
                    failure_msg = str(data.get("rsp_msg", ""))
                    break
                rows = data.get("t8411OutBlock1") or []
                if rows:
                    all_rows = [dict(r) for r in rows if isinstance(r, dict)] + all_rows
                identity = (
                    body_cts_date,
                    body_cts_time,
                    header_cont,
                    header_key,
                    tuple((str(r.get("date", "")), str(r.get("time", ""))) for r in rows if isinstance(r, dict)),
                )
                if identity == prev_identity:
                    stalls += 1
                else:
                    stalls = 0
                    prev_identity = identity
                if stalls >= 2:
                    termination = "nonprogress"
                    truncated = True
                    break
                head = rows[0] if rows else {}
                head_date = str(head.get("date", "") or "").strip()
                head_time = str(head.get("time", "") or "").strip()
                if _YMD_RE.fullmatch(head_date) and head_date < ymd:
                    termination = "crossed_target_date"
                    break
                if (
                    _YMD_RE.fullmatch(head_date)
                    and head_date == ymd
                    and _HHMMSS_RE.fullmatch(head_time)
                    and head_time <= "090000"
                ):
                    termination = "crossed_target_date"
                    break
                if header_cont != "Y" and not body_cts_date and not body_cts_time:
                    termination = "exhausted"
                    break
                if not body_cts_date and not body_cts_time:
                    termination = "cursor_unknown"
                    truncated = True
                    break
                cts_date, cts_time = body_cts_date, body_cts_time
                tr_cont, tr_cont_key = header_cont, header_key
            else:
                termination = "page_budget"
                truncated = True
        except TimeoutError:
            termination = "deadline"
            truncated = True
        except Exception as e:
            if in_observer:
                raise
            logger.warning("LS t8411 failed code=%s: %s", code, e)
            return {
                "rt_cd": "1",
                "msg1": str(e),
                "output2": [],
                "vendor": "ls",
                "truncated": True,
                "termination_reason": "vendor_failure",
                "pages_fetched": pages_fetched,
                "continuation": metadata,
            }
        if termination == "vendor_failure":
            logger.warning(
                "[DATA] stage=ls_chart status=VENDOR_FAILURE endpoint=t8411 code=%s rsp_cd=%s pages=%d rsp_msg=%s",
                code, failure_code, pages_fetched, redact_for_egress(failure_msg)[:200],
            )
            return {
                "rt_cd": "1",
                "msg1": failure_msg,
                "vendor_error_code": failure_code,
                "output2": [],
                "vendor": "ls",
                "truncated": True,
                "termination_reason": termination,
                "pages_fetched": pages_fetched,
                "continuation": metadata,
            }
        filtered = [
            dict(r)
            for r in all_rows
            if str(r.get("date", ymd)) == ymd
            and _HHMMSS_RE.fullmatch(str(r.get("time", "")))
            and "090000" <= str(r.get("time", "")) <= "153059"
        ]
        return {
            "rt_cd": "0",
            "output2": filtered,
            "vendor": "ls",
            "truncated": truncated,
            "termination_reason": termination,
            "pages_fetched": pages_fetched,
            "continuation": metadata,
        }

    async def get_expected_index_path(
        self, session: aiohttp.ClientSession, upcode: str, phase: Literal["open", "close"]
    ) -> dict[str, Any]:
        """Return the vendor t1485 expected-index body for one index code and phase.

        Args:
            session: Open HTTP session.
            upcode: Three-digit index code.
            phase: ``open`` for the 08:50-09:00 path, ``close`` for the 15:20-15:30 path.

        Returns:
            The vendor body, unchanged.

        Raises:
            ValueError: ``upcode`` is not three ASCII digits.
        """
        if not _UPCODE_RE.fullmatch(upcode):
            raise ValueError("upcode must be three ASCII digits")
        body, _ = await self._post_tr(
            session,
            "t1485",
            upcode,
            {"t1485InBlock": {"upcode": upcode, "gubun": "1" if phase == "open" else "2"}},
            path="/indtp/market-data",
        )
        return body

    async def get_orderbook_l1_series(self, session: aiohttp.ClientSession, symbol: str) -> dict[str, Any]:
        """Return the vendor t1471 level-1 order-book series body for one symbol.

        Args:
            session: Open HTTP session.
            symbol: Six-character KRX short code.

        Returns:
            The vendor body, unchanged; latest 500 one-minute slices on the unified venue.

        Raises:
            ValueError: ``symbol`` is not six ASCII letters or digits.
        """
        if not _SHCODE_RE.fullmatch(symbol):
            raise ValueError("symbol must be six ASCII letters or digits")
        body, _ = await self._post_tr(
            session,
            "t1471",
            symbol,
            {"t1471InBlock": {"shcode": symbol, "gubun": "01", "time": "", "cnt": "500", "exchgubun": "U"}},
            path="/stock/market-data",
        )
        return body

    async def get_sector_codes(self, session: aiohttp.ClientSession, market: Literal["1", "2"]) -> list[dict[str, str]]:
        """Return the sector index codes (``upcode``, ``hname``) listed for one market side.

        Args:
            session: Open HTTP session.
            market: ``1`` for the KOSPI side, ``2`` for the KOSDAQ side.

        Returns:
            One dict per sector; ``hname`` has its internal whitespace collapsed.

        Raises:
            RuntimeError: The vendor reply carries a non-``00000`` ``rsp_cd``.
        """
        body, _ = await self._post_tr(
            session,
            "t8424",
            market,
            {"t8424InBlock": {"gubun1": market}},
            path="/indtp/market-data",
        )
        if str(body.get("rsp_cd", "")) != _LS_OK_RSP_CD:
            raise RuntimeError(f"LS t8424 failed: rsp_cd={body.get('rsp_cd')}")
        return [
            {"upcode": str(item.get("upcode", "")), "hname": " ".join(str(item.get("hname", "")).split())}
            for item in body.get("t8424OutBlock") or []
        ]

    async def get_multi_quotes(self, session: aiohttp.ClientSession, codes: Sequence[str]) -> list[dict[str, Any]]:
        """Return the t8407 multi-quote rows for one batch of codes, in vendor order.

        Args:
            session: Open HTTP session.
            codes: Six-character stock codes, concatenated without separator as shcode.

        Returns:
            The ``t8407OutBlock1`` rows, unchanged.

        Raises:
            ValueError: The batch is empty or larger than LS_MULTI_QUOTE_BATCH_MAX, or a code is not six characters.
            RuntimeError: The vendor reply carries a non-``00000`` ``rsp_cd``.
        """
        if not 1 <= len(codes) <= LS_MULTI_QUOTE_BATCH_MAX:
            raise ValueError(f"t8407 batch size must be 1..{LS_MULTI_QUOTE_BATCH_MAX}, got {len(codes)}")
        if any(len(code) != 6 for code in codes):
            raise ValueError("t8407 codes must be six characters")
        body, _ = await self._post_tr(
            session,
            "t8407",
            codes[0],
            {"t8407InBlock": {"nrec": len(codes), "shcode": "".join(codes)}},
            path="/stock/market-data",
        )
        if str(body.get("rsp_cd", "")) != _LS_OK_RSP_CD:
            raise RuntimeError(f"LS t8407 failed: rsp_cd={body.get('rsp_cd')}")
        return list(body.get("t8407OutBlock1") or [])

    async def get_stock_master(self, session: aiohttp.ClientSession) -> list[dict[str, Any]]:
        """Return every listed issue's t8436 master row (both markets, all security types) in one call.

        Args:
            session: Open HTTP session.

        Returns:
            The ``t8436OutBlock`` rows, unchanged.

        Raises:
            RuntimeError: The vendor reply carries a non-``00000`` ``rsp_cd``.
        """
        body, _ = await self._post_tr(
            session,
            "t8436",
            "0",
            {"t8436InBlock": {"gubun": "0"}},
            path="/stock/etc",
        )
        if str(body.get("rsp_cd", "")) != _LS_OK_RSP_CD:
            raise RuntimeError(f"LS t8436 failed: rsp_cd={body.get('rsp_cd')}")
        return list(body.get("t8436OutBlock") or [])

    async def get_designated_issues(
        self,
        session: aiohttp.ClientSession,
        *,
        market: Literal["1", "2"],
        check: Literal["1", "2", "3", "4"],
        max_pages: int,
    ) -> list[dict[str, Any]]:
        """Return every t1404 designated issue for one market and check, following continuation pages.

        Args:
            session: Open HTTP session.
            market: ``1`` KOSPI, ``2`` KOSDAQ.
            check: ``1`` administrative issue, ``4`` investment-caution alert.
            max_pages: Upper bound on requests for this list.

        Returns:
            The ``t1404OutBlock1`` rows of all pages, in vendor order.

        Raises:
            RuntimeError: The vendor reply is not ``00000``, or pages remain after ``max_pages`` requests.
                A truncated list is never returned.
        """
        rows: list[dict[str, Any]] = []
        cts_shcode = " "
        tr_cont = "N"
        tr_cont_key = ""
        for _ in range(max_pages):
            body, headers = await self._post_tr(
                session,
                "t1404",
                market,
                {"t1404InBlock": {"gubun": market, "jongchk": check, "cts_shcode": cts_shcode}},
                tr_cont=tr_cont,
                tr_cont_key=tr_cont_key,
                path="/stock/market-data",
            )
            if str(body.get("rsp_cd", "")) != _LS_OK_RSP_CD:
                raise RuntimeError(f"LS t1404 failed: rsp_cd={body.get('rsp_cd')}")
            # t1404OutBlock is the continuation object; the issue rows are the t1404OutBlock1 array.
            rows.extend(list(body.get("t1404OutBlock1") or []))
            cont_block = body.get("t1404OutBlock")
            cts_shcode = str(cont_block.get("cts_shcode", "")) if isinstance(cont_block, dict) else ""
            if str(headers.get("tr_cont", "N")) != "Y" or not cts_shcode.strip():
                return rows
            tr_cont = "Y"
            tr_cont_key = str(headers.get("tr_cont_key", "")) or cts_shcode
        raise RuntimeError("LS t1404 page cap reached")

    async def get_sector_minute_bars(
        self, session: aiohttp.ClientSession, upcode: str, trading_date: str
    ) -> dict[str, Any]:
        """Return the vendor t8409 sector 1-minute body whose last session is ``trading_date``.

        Args:
            session: Open HTTP session.
            upcode: Three-digit sector index code.
            trading_date: ``YYYYMMDD`` end date; the vendor returns that session plus the prior tail.

        Returns:
            The vendor body, unchanged.

        Raises:
            ValueError: ``upcode`` is not three ASCII digits, or ``trading_date`` is not ``YYYYMMDD``.
        """
        if not _UPCODE_RE.fullmatch(upcode):
            raise ValueError("upcode must be three ASCII digits")
        if not _YMD_RE.fullmatch(trading_date):
            raise ValueError("trading_date must be YYYYMMDD")
        body, _ = await self._post_tr(
            session,
            "t8409",
            upcode,
            {
                "t8409InBlock": {
                    "shcode": upcode,
                    "ncnt": 1,
                    "qrycnt": 500,
                    "nday": "0",
                    "sdate": "",
                    "stime": "",
                    "edate": trading_date,
                    "etime": "",
                    "cts_date": "",
                    "cts_time": "",
                    "comp_yn": "N",
                }
            },
            path="/indtp/chart",
        )
        return body
