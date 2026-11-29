"""Discord-primary + Gmail P0-only routing tests for k-closing-alpha."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from src.tools import alerts, host_alert_contract
from src.tools.alert_policy import IncidentKind

KST = ZoneInfo("Asia/Seoul")
T0 = datetime(2026, 11, 29, 15, 26, tzinfo=KST)


def test_post_webhook_text_uses_discord_content_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

    def _fake_post(url: str, *, json: dict[str, Any], timeout: int) -> _FakeResp:
        captured.append((url, json))
        return _FakeResp()

    monkeypatch.setattr(alerts.requests, "post", _fake_post)
    assert alerts.post_webhook_text("https://discord.com/api/webhooks/1/tok", "hello") is True
    assert alerts.post_webhook_text("https://hooks.slack.com/services/a/b/c", "hello") is True
    assert captured[0][1] == {"content": "hello"}
    assert captured[1][1] == {"text": "hello"}


def test_dispatch_incident_card_routes_p0_p1_p2_correctly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(alerts.settings, "ALERT_DISCORD_WEBHOOK_CRITICAL", "https://discord.com/api/webhooks/1/crit", raising=False)
    monkeypatch.setattr(alerts.settings, "ALERT_DISCORD_WEBHOOK_OPS", "https://discord.com/api/webhooks/2/ops", raising=False)
    monkeypatch.setattr(alerts.settings, "ALERT_GMAIL_USER", "bot@gmail.com", raising=False)
    monkeypatch.setattr(alerts.settings, "ALERT_GMAIL_APP_PASSWORD", "app-pw", raising=False)
    monkeypatch.setattr(alerts.settings, "ALERT_GMAIL_TO", "ops@gmail.com", raising=False)

    discord_calls: list[tuple[str, dict[str, Any]]] = []
    gmail_calls: list[str] = []

    def _fake_discord(url: str, payload: dict[str, Any], **_kw: Any) -> host_alert_contract.ChannelResult:
        discord_calls.append((url, payload))
        return host_alert_contract.ChannelResult("discord", True, True, 204)

    def _fake_gmail(_cfg: Any, subject: str, _body: str, **_kw: Any) -> host_alert_contract.ChannelResult:
        gmail_calls.append(subject)
        return host_alert_contract.ChannelResult("gmail", True, True)

    monkeypatch.setattr(host_alert_contract, "send_discord_webhook", _fake_discord)
    monkeypatch.setattr(host_alert_contract, "send_gmail", _fake_gmail)

    # P0: order_entry -> Discord #critical + Gmail
    res_p0 = alerts.dispatch_incident_card(IncidentKind.ORDER_ENTRY, now=T0)
    assert res_p0 == {"webhook": True, "email": True}
    assert discord_calls[-1][0].endswith("/1/crit")
    assert len(gmail_calls) == 1

    # P1: collect -> Discord #critical ONLY (no Gmail)
    res_p1 = alerts.dispatch_incident_card(IncidentKind.COLLECT, now=T0)
    assert res_p1 == {"webhook": True, "email": False}
    assert discord_calls[-1][0].endswith("/1/crit")
    assert len(gmail_calls) == 1

    # P2: backup_failing -> Discord #ops ONLY (no Gmail)
    res_p2 = alerts.dispatch_incident_card(IncidentKind.BACKUP_FAILING, now=T0)
    assert res_p2 == {"webhook": True, "email": False}
    assert discord_calls[-1][0].endswith("/2/ops")
    assert len(gmail_calls) == 1

    # P2: resolved -> Discord #ops ONLY (no Gmail)
    res_ok = alerts.dispatch_incident_card(IncidentKind.ORDER_ENTRY, resolved=True, now=T0)
    assert res_ok == {"webhook": True, "email": False}
    assert discord_calls[-1][0].endswith("/2/ops")
    assert len(gmail_calls) == 1
