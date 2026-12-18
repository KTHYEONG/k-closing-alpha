from __future__ import annotations

import atexit
import logging

import pytest

from src.utils.log_tally import LogTally

_LOGGER_NAME = "tests.log_tally"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _tally(caplog, clock: _Clock, **overrides) -> LogTally:
    kwargs = {
        "key_fields": ("key_id", "kind"),
        "value_fields": ("wait_s",),
        "window_s": 60.0,
        "clock": clock,
    }
    kwargs.update(overrides)
    return LogTally(logging.getLogger(_LOGGER_NAME), "[EXEC] stage=demo", **kwargs)


def _infos(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and r.name == _LOGGER_NAME]


@pytest.fixture(autouse=True)
def _no_atexit(monkeypatch):
    monkeypatch.setattr(atexit, "register", lambda *a, **k: None)


def test_summary_line_exact(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.add(("k1", "tps_limit"), item="A", wait_s=0.5)
        clock.now = 10.0
        tally.add(("k1", "tps_limit"), item="A", wait_s=1.0)
        clock.now = 20.0
        tally.add(("k1", "tps_limit"), item="B", wait_s=0.5)
        clock.now = 30.0
        tally.flush()
    assert _infos(caplog) == [
        "[EXEC] stage=demo key_id=k1 kind=tps_limit n=3 wait_s_sum=2 wait_s_max=1 top=A:2,B:1 window_s=30.0"
    ]


def test_window_triggers_flush(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.add(("k1", "x"), item="A", wait_s=1.0)
        assert _infos(caplog) == []
        clock.now = 61.0
        tally.add(("k1", "x"), item="A", wait_s=1.0)
    records = _infos(caplog)
    assert len(records) == 1
    assert " n=2 " in records[0]


def test_keys_split_in_first_seen_order(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.add(("k2", "b"), item="A", wait_s=1.0)
        tally.add(("k1", "a"), item="A", wait_s=1.0)
        tally.flush()
    records = _infos(caplog)
    assert len(records) == 2
    assert records[0].startswith("[EXEC] stage=demo key_id=k2 kind=b ")
    assert records[1].startswith("[EXEC] stage=demo key_id=k1 kind=a ")


def test_flush_empty_is_silent(caplog) -> None:
    tally = _tally(caplog, _Clock())
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.flush()
    assert _infos(caplog) == []


def test_top_k_and_ties(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock, value_fields=(), top_k=5)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        for item in ("g", "e", "a", "f", "c", "b", "d"):
            tally.add(("k1", "x"), item=item)
        tally.flush()
    assert _infos(caplog)[0].endswith("top=a:1,b:1,c:1,d:1,e:1 window_s=0.0")


def test_sanitizes_tokens(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock, value_fields=())
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.add(("a b=c", "x"), item="x,y:z")
        tally.flush()
    line = _infos(caplog)[0]
    assert "key_id=a-b-c" in line
    assert "top=x-y-z:1" in line


def test_rejects_bad_args() -> None:
    clock = _Clock()
    logger = logging.getLogger(_LOGGER_NAME)
    with pytest.raises(ValueError, match='window_s'):
        LogTally(logger, "h", key_fields=("a",), window_s=0.0, clock=clock)
    with pytest.raises(ValueError, match='window_s'):
        LogTally(logger, "h", key_fields=("a",), window_s=float("nan"), clock=clock)
    with pytest.raises(ValueError, match='key_fields'):
        LogTally(logger, "h", key_fields=(), window_s=1.0, clock=clock)
    with pytest.raises(ValueError, match='top_k'):
        LogTally(logger, "h", key_fields=("a",), window_s=1.0, top_k=-1, clock=clock)
    with pytest.raises(ValueError, match='invalid field name'):
        LogTally(logger, "h", key_fields=("Bad-Name",), window_s=1.0, clock=clock)
    tally = LogTally(logger, "h", key_fields=("a", "b"), value_fields=("v",), window_s=1.0, clock=clock)
    with pytest.raises(ValueError, match='key arity'):
        tally.add(("only-one",), item="i", v=1.0)
    with pytest.raises(ValueError, match='unknown value fields'):
        tally.add(("x", "y"), item="i", unknown=1.0)


def test_atexit_registered_once(monkeypatch) -> None:
    registered: list[object] = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: registered.append(fn))
    tally = LogTally(logging.getLogger(_LOGGER_NAME), "h", key_fields=("a",), window_s=1.0, clock=_Clock())
    assert registered == [tally.flush]


def test_unseen_value_field_renders_zero(caplog) -> None:
    clock = _Clock()
    tally = _tally(caplog, clock, value_fields=("wait_s", "penalty_s"))
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        tally.add(("k1", "x"), item="A", wait_s=2.0)
        tally.flush()
    line = _infos(caplog)[0]
    assert "penalty_s_sum=0 penalty_s_max=0" in line
    assert "wait_s_sum=2 wait_s_max=2" in line
