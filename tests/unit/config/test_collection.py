"""CollectionSettings acquisition-limit invariant guards."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from src.config import Settings
from src.config.collection import CollectionSettings
from src.data.capture_contracts import SessionClock

SEOUL = ZoneInfo("Asia/Seoul")


def _clock(trading_date: date) -> SessionClock:
    return SessionClock.standard(trading_date)


def test_capture_root_follows_configured_data_directory(tmp_path: Path) -> None:
    """Capture root follows configured data directory."""
    settings = Settings(BASE_DIR=tmp_path, DATA_DIR=tmp_path / "data", _env_file=None)
    capture_root = settings.HISTORY_DIR / "capture"
    assert str(capture_root).startswith(str(tmp_path))
    assert settings.COLLECTION_ROOT is None


ROLLOUT_FLAGS = (
    "COLLECTION_AUCTION_ENABLED",
    "COLLECTION_ALTDATA_ENABLED",
    "COLLECTION_PIT_BACKFILL_ENABLED",
    "COLLECTION_AFTERMARKET_BOOK_ENABLED",
    "COLLECTION_RESEARCH_ROSTER_ENABLED",
    "COLLECTION_POSTCLOSE_SNAPSHOT_ENABLED",
    "DB_AUCTION_PATH_ENABLED",
)


def test_rollout_flags_removed() -> None:
    fields = CollectionSettings.model_fields
    assert not any(name in fields for name in ROLLOUT_FLAGS)
    assert "HISTORY_EVICTION_ENABLED" in fields
    assert "COLLECTION_PIT_BACKFILL_COMMON_STOCK_ONLY" in fields


def test_repair_and_normal_limits_agree() -> None:
    """Repair and normal limits agree."""
    with pytest.raises(ValueError, match="at least the normal page budget"):
        CollectionSettings(
            COLLECTION_CHART_MAX_PAGES=30,
            COLLECTION_TICK_REPAIR_MAX_PAGES=10,
            _env_file=None,
        )
    ok = CollectionSettings(
        COLLECTION_CHART_MAX_PAGES=30,
        COLLECTION_TICK_REPAIR_MAX_PAGES=30,
        _env_file=None,
    )
    assert ok.COLLECTION_TICK_REPAIR_MAX_PAGES >= ok.COLLECTION_CHART_MAX_PAGES


def test_default_repair_budget_covers_measured_worst_case_session(monkeypatch) -> None:
    """The default repair budget must exceed the heaviest measured session (~390 pages) with headroom."""
    monkeypatch.delenv("COLLECTION_TICK_REPAIR_MAX_PAGES", raising=False)
    settings = CollectionSettings(_env_file=None)
    assert settings.COLLECTION_TICK_REPAIR_MAX_PAGES >= 2 * 390


def test_backfill_change_threshold_unset_does_not_load_strategy_store(monkeypatch) -> None:
    # Given: no operator override of the entry-day reconstruction threshold
    monkeypatch.delenv("COLLECTION_BACKFILL_MIN_CHANGE_RATIO", raising=False)

    # When
    settings = CollectionSettings(_env_file=None)

    # Then: collection settings stay independent of the strategy store; the backfill resolves it later
    assert settings.COLLECTION_BACKFILL_MIN_CHANGE_RATIO is None


def test_existing_exports_remain_stable() -> None:
    """Existing exports remain stable."""
    from src import settings as settings_module

    settings = Settings(_env_file=None)
    assert settings.COLLECTION_CHART_MAX_PAGES == 30
    for name in (
        "COLLECTION_ROOT",
        "COLLECTION_RESEARCH_SLOTS",
        "COLLECTION_AUCTION_INTERVAL_SECONDS",
        "COLLECTION_REQUEST_TIMEOUT_SECONDS",
        "COLLECTION_CONCURRENCY_PER_KEY",
        "COLLECTION_CHART_MAX_PAGES",
        "COLLECTION_TICK_REPAIR_MAX_PAGES",
        "COLLECTION_TAPE_MAX_PAGES",
        "COLLECTION_ARROW_BATCH_ROWS",
        "COLLECTION_MAX_RSS_MIB",
        "COLLECTION_ALTDATA_LOOKBACK_DAYS",
        "COLLECTION_VERIFIED_CHART_ROUTES",
        "COLLECTION_OPEN_CONFIRM_SECONDS",
        "COLLECTION_SESSION_OVERRIDES",
    ):
        assert hasattr(settings, name)
        assert hasattr(settings_module, name)
    assert "CollectionSettings" in settings_module.__all__


def test_acquisition_limits_are_strict() -> None:
    """Acquisition limits are strict."""
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_AUCTION_INTERVAL_SECONDS=0, _env_file=None)
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_CONCURRENCY_PER_KEY=-1, _env_file=None)
    with pytest.raises(ValueError, match="finite"):
        CollectionSettings(COLLECTION_REQUEST_TIMEOUT_SECONDS=float("inf"), _env_file=None)
    with pytest.raises(ValueError, match="finite"):
        CollectionSettings(COLLECTION_REQUEST_TIMEOUT_SECONDS=float("nan"), _env_file=None)
    with pytest.raises(ValueError, match="greater than 30"):
        CollectionSettings(COLLECTION_OPEN_CONFIRM_SECONDS=30, _env_file=None)
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_ARROW_BATCH_ROWS=0, _env_file=None)
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_MAX_RSS_MIB=0, _env_file=None)
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_ALTDATA_LOOKBACK_DAYS=-2, _env_file=None)
    with pytest.raises(ValueError, match="greater than 0"):
        CollectionSettings(COLLECTION_CHART_MAX_PAGES=0, _env_file=None)
    with pytest.raises(ValueError, match="unique"):
        CollectionSettings(COLLECTION_RESEARCH_SLOTS=("1", "1"), _env_file=None)
    with pytest.raises(ValueError, match="decimal pool identifiers"):
        CollectionSettings(COLLECTION_RESEARCH_SLOTS=("",), _env_file=None)
    with pytest.raises(ValueError, match="decimal pool identifiers"):
        CollectionSettings(COLLECTION_RESEARCH_SLOTS=("DATA_5",), _env_file=None)
    with pytest.raises(ValueError, match=r"chart-to-venue|chart routes"):
        CollectionSettings(COLLECTION_VERIFIED_CHART_ROUTES={"": "KRX"}, _env_file=None)


def test_verified_exceptional_session_preserved() -> None:
    """Verified exceptional session."""
    trading_date = date(2026, 9, 17)
    clock = SessionClock(
        trading_date=trading_date,
        open_at=datetime(2026, 9, 17, 10, 0, tzinfo=SEOUL),
        close_at=datetime(2026, 9, 17, 14, 0, tzinfo=SEOUL),
        close_confirmation_deadline=datetime(2026, 9, 17, 14, 3, tzinfo=SEOUL),
        provenance="verified-notice",
    )
    settings = CollectionSettings(
        COLLECTION_SESSION_OVERRIDES={trading_date.isoformat(): clock},
        _env_file=None,
    )
    kept = settings.COLLECTION_SESSION_OVERRIDES[trading_date.isoformat()]
    assert kept.trading_date == trading_date
    assert kept.open_at == clock.open_at
    assert kept.close_at == clock.close_at
    assert kept.provenance == "verified-notice"


def test_raw_flag_is_not_a_settings_field() -> None:
    """COLLECTION_RAW_ENABLED is retired from fields and module exports."""
    from src import settings as settings_module

    assert "COLLECTION_RAW_ENABLED" not in CollectionSettings.model_fields
    assert "COLLECTION_RAW_ENABLED" not in settings_module.__all__


def test_stale_raw_env_value_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale COLLECTION_RAW_ENABLED env value cannot break construction."""
    monkeypatch.setenv("COLLECTION_RAW_ENABLED", "false")
    profile = CollectionSettings(_env_file=None)


def test_altdata_extra_slots_default_empty() -> None:
    profile = CollectionSettings(_env_file=None)
    assert profile.COLLECTION_ALTDATA_EXTRA_SLOTS == ()


def test_altdata_extra_slots_reject_non_decimal() -> None:
    with pytest.raises(ValueError, match="decimal pool identifiers"):
        CollectionSettings(COLLECTION_ALTDATA_EXTRA_SLOTS=("abc",), _env_file=None)


def test_altdata_extra_slots_reject_duplicates() -> None:
    with pytest.raises(ValueError, match="unique"):
        CollectionSettings(COLLECTION_ALTDATA_EXTRA_SLOTS=("2", "2"), _env_file=None)


def test_session_override_keys_must_match_trading_date() -> None:
    clock = _clock(date(2026, 9, 17))
    with pytest.raises(ValueError, match="ISO dates"):
        CollectionSettings(COLLECTION_SESSION_OVERRIDES={"not-a-date": clock}, _env_file=None)
    with pytest.raises(ValueError, match="must equal its trading_date"):
        CollectionSettings(COLLECTION_SESSION_OVERRIDES={"2026-09-18": clock}, _env_file=None)
    assert _clock(date(2026, 9, 17)).provenance == "standard_profile"


def test_slot_env_spellings_parse_identically(monkeypatch) -> None:
    """docker --env-file keeps quotes and systemd EnvironmentFile strips them; every spelling must agree."""
    import pytest

    from src.config.collection import CollectionSettings

    for raw, want in (("3", ("3",)), ("2,3", ("2", "3")), (" 2 , 3 ", ("2", "3")), ('["2","3"]', ("2", "3")), ("[2,3]", ("2", "3")), ("", ())):
        monkeypatch.setenv("COLLECTION_RESEARCH_SLOTS", raw)
        monkeypatch.setenv("COLLECTION_ALTDATA_EXTRA_SLOTS", raw)
        profile = CollectionSettings(_env_file=None)
        assert (want, want) == (profile.COLLECTION_RESEARCH_SLOTS, profile.COLLECTION_ALTDATA_EXTRA_SLOTS)

    monkeypatch.setenv("COLLECTION_RESEARCH_SLOTS", "2,2")
    with pytest.raises(ValueError, match="unique"):
        CollectionSettings(_env_file=None)
    monkeypatch.setenv("COLLECTION_RESEARCH_SLOTS", "DATA_5")
    with pytest.raises(ValueError, match="decimal"):
        CollectionSettings(_env_file=None)


def test_aftermarket_book_defaults_support_evening_capture() -> None:
    """Aftermarket book defaults describe the evening capture contract."""
    profile = CollectionSettings(_env_file=None)

    assert profile.COLLECTION_AFTERMARKET_BOOK_SLOTS == ()
    assert profile.COLLECTION_AFTERMARKET_BOOK_DENSE_SECONDS == 60
    assert profile.COLLECTION_AFTERMARKET_BOOK_FLUSH_ROUNDS == 15
    assert profile.COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES == (
        "154500",
        "160500",
        "163000",
        "170000",
        "173000",
        "180000",
        "183000",
        "190000",
        "193000",
        "195000",
        "195800",
    )


def test_aftermarket_book_slots_parse_like_research_slots(monkeypatch) -> None:
    """Aftermarket slots accept the comma spelling shared by every env loader."""
    import pytest

    from src.config.collection import CollectionSettings

    monkeypatch.setenv("COLLECTION_AFTERMARKET_BOOK_SLOTS", "2,3")
    assert CollectionSettings(_env_file=None).COLLECTION_AFTERMARKET_BOOK_SLOTS == ("2", "3")

    monkeypatch.setenv("COLLECTION_AFTERMARKET_BOOK_SLOTS", "2,2")
    with pytest.raises(ValueError, match="unique"):
        CollectionSettings(_env_file=None)


def test_aftermarket_sparse_times_reject_bad_spellings() -> None:
    """Sparse sweep instants must be increasing HHMMSS times inside the NXT evening."""
    with pytest.raises(ValueError, match="HHMMSS"):
        CollectionSettings(COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES=("1545",), _env_file=None)
    with pytest.raises(ValueError, match="strictly increasing"):
        CollectionSettings(COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES=("160000", "160000"), _env_file=None)
    with pytest.raises(ValueError, match="strictly increasing"):
        CollectionSettings(COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES=("170000", "160000"), _env_file=None)
    with pytest.raises(ValueError, match="NXT aftermarket"):
        CollectionSettings(COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES=("120000",), _env_file=None)
    with pytest.raises(ValueError, match="NXT aftermarket"):
        CollectionSettings(COLLECTION_AFTERMARKET_BOOK_SPARSE_TIMES=("200000",), _env_file=None)


def test_collection_settings_expose_toss_backfill_fields() -> None:
    """Toss backfill fields are declared with expected defaults."""
    profile = CollectionSettings(_env_file=None)
    assert (
        profile.COLLECTION_TOSS_BACKFILL_CONCURRENCY,
        profile.COLLECTION_TOSS_BASIS_VOLUME_RATIO_MIN,
        profile.COLLECTION_TOSS_BASIS_VOLUME_TOLERANCE,
        profile.COLLECTION_TOSS_RETENTION_REFERENCE_SYMBOL,
        profile.COLLECTION_TOSS_OUTAGE_FAILURE_SHARE,
        profile.COLLECTION_TOSS_BACKFILL_BLACKOUT_WINDOWS,
    ) == (8, 0.90, 1e-9, "005930", 0.5, ("0850-0940", "1510-1550"))
    assert profile.COLLECTION_BACKFILL_SLOTS == ()


def test_stale_toss_backfill_env_key_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale COLLECTION_TOSS_BACKFILL_ENABLED env value cannot break construction."""
    monkeypatch.setenv("COLLECTION_TOSS_BACKFILL_ENABLED", "true")
    profile = CollectionSettings(_env_file=None)
    assert profile.COLLECTION_BACKFILL_SLOTS == ()


def test_collection_pit_backfill_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default PIT backfill stream values load without error."""
    for key in (
        "COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO",
        "COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO",
        "COLLECTION_PIT_BACKFILL_MIN_TRADE_VALUE_100M",
        "COLLECTION_PIT_BACKFILL_MIN_MARKET_CAP_100M",
        "COLLECTION_PIT_BACKFILL_COMMON_STOCK_ONLY",
    ):
        monkeypatch.delenv(key, raising=False)
    profile = CollectionSettings(_env_file=None)
    assert (
        profile.COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO,
        profile.COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO,
        profile.COLLECTION_PIT_BACKFILL_MIN_TRADE_VALUE_100M,
        profile.COLLECTION_PIT_BACKFILL_MIN_MARKET_CAP_100M,
        profile.COLLECTION_PIT_BACKFILL_COMMON_STOCK_ONLY,
    ) == ( -1.0, 1.0, 100.0, 495.0, False)


def test_collection_pit_backfill_rejects_empty_band() -> None:
    """An empty PIT change band is rejected."""
    with pytest.raises(ValueError, match="change band"):
        CollectionSettings(
            COLLECTION_PIT_BACKFILL_MIN_CHANGE_RATIO=0.05,
            COLLECTION_PIT_BACKFILL_MAX_CHANGE_RATIO=0.05,
            _env_file=None,
        )


def test_collection_pit_backfill_rejects_nan_threshold() -> None:
    """Non-finite PIT thresholds are rejected."""
    with pytest.raises(ValueError, match="finite"):
        CollectionSettings(COLLECTION_PIT_BACKFILL_MIN_TRADE_VALUE_100M=float("nan"), _env_file=None)


def test_roster_defaults_off() -> None:
    profile = CollectionSettings(_env_file=None)

    assert profile.COLLECTION_RESEARCH_ROSTER_MIN_TRADE_VALUE_100M == 100.0
    assert profile.COLLECTION_RESEARCH_ROSTER_MIN_MARKET_CAP_100M == 500.0
    assert profile.COLLECTION_RESEARCH_ROSTER_MAX_PAGES == 6
    assert profile.COLLECTION_RESEARCH_ROSTER_MAX_MEMBERS == 400


@pytest.mark.parametrize(
    "overrides",
    [
        {"COLLECTION_RESEARCH_ROSTER_MAX_PAGES": 0},
        {"COLLECTION_RESEARCH_ROSTER_MAX_PAGES": 21},
        {"COLLECTION_RESEARCH_ROSTER_MAX_MEMBERS": 0},
    ],
)
def test_roster_bounds_validated(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="COLLECTION_RESEARCH_ROSTER_MAX_"):
        CollectionSettings(_env_file=None, **overrides)


def test_postclose_snapshot_defaults_off() -> None:
    profile = CollectionSettings(_env_file=None)

    assert profile.COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS == "153900"
    assert profile.COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY == 4


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS": "154000"}, "must precede the 15:40 aftermarket start"),
        ({"COLLECTION_POSTCLOSE_SNAPSHOT_DEADLINE_HHMMSS": "240000"}, "must be a valid HHMMSS time"),
        ({"COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY": 0}, "COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY"),
        ({"COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY": 17}, "COLLECTION_POSTCLOSE_SNAPSHOT_CONCURRENCY"),
    ],
)
def test_postclose_snapshot_bounds_validated(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CollectionSettings(_env_file=None, **overrides)


def test_handoff_slots_parse_and_validate() -> None:
    """Handoff slots accept the shared spellings; empty means off; malformed lists are rejected."""
    from src.config.collection import CollectionSettings

    base = {"COLLECTION_RESEARCH_SLOTS": ("3", "4"), "_env_file": None}
    for raw, expected in (("5", ("5",)), ("[5]", ("5",)), ("", ())):
        parsed = CollectionSettings(COLLECTION_AUCTION_HANDOFF_SLOTS=raw, **base).COLLECTION_AUCTION_HANDOFF_SLOTS
        assert parsed == expected
    with pytest.raises(ValueError, match="decimal"):
        CollectionSettings(COLLECTION_AUCTION_HANDOFF_SLOTS="a", **base)
    with pytest.raises(ValueError, match="unique"):
        CollectionSettings(COLLECTION_AUCTION_HANDOFF_SLOTS="5,5", **base)


def test_handoff_disjoint_from_research() -> None:
    from src.config.collection import CollectionSettings

    with pytest.raises(ValueError, match="disjoint"):
        CollectionSettings(
            COLLECTION_RESEARCH_SLOTS=("3", "4"),
            COLLECTION_AUCTION_HANDOFF_SLOTS=("4",),
            _env_file=None,
        )




def test_premarket_defaults_validate() -> None:
    """Premarket book defaults use slot 4 and a non-overlapping sparse schedule with a skip window."""
    profile = CollectionSettings()

    assert profile.COLLECTION_PREMARKET_BOOK_SLOTS == ("4",)
    assert profile.COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS == ("083930-084130",)
    assert CollectionSettings(COLLECTION_PREMARKET_BOOK_SLOTS="4").COLLECTION_PREMARKET_BOOK_SLOTS == ("4",)


def test_premarket_sparse_outside_window_rejected() -> None:
    """A sparse instant at or after the NXT premarket close is refused."""
    with pytest.raises(ValueError, match="inside the NXT premarket window"):
        CollectionSettings(COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("085000",))


def test_premarket_sparse_overlap_rejected() -> None:
    """Sparse sweeps closer together than their span are refused."""
    with pytest.raises(ValueError, match="must not overlap"):
        CollectionSettings(
            COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("080100", "080200"),
            COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS=150,
        )


def test_premarket_skip_window_malformed_rejected() -> None:
    """A skip window whose start does not precede its end, or is not HHMMSS, is refused."""
    with pytest.raises(ValueError, match="HHMMSS-HHMMSS"):
        CollectionSettings(COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS="0840-0839")
    with pytest.raises(ValueError, match="HHMMSS-HHMMSS"):
        CollectionSettings(COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS="0840-084000")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("COLLECTION_PREMARKET_BOOK_SPARSE_TIMES", ("08010",), "must be HHMMSS strings"),
        ("COLLECTION_PREMARKET_BOOK_SPARSE_TIMES", ("082000", "080100"), "strictly increasing"),
        ("COLLECTION_PREMARKET_BOOK_SKIP_WINDOWS", "083930-083930", "start must precede its end"),
    ],
)
def test_premarket_schedule_field_rejections(field: str, value: object, message: str) -> None:
    """Malformed premarket instants and skip windows are refused with a named reason."""
    with pytest.raises(ValueError, match=message):
        CollectionSettings(**{field: value})


def test_premarket_last_sweep_must_finish_before_close() -> None:
    """The final sparse sweep cannot run past the NXT premarket close."""
    with pytest.raises(ValueError, match="must finish before the NXT premarket close"):
        CollectionSettings(COLLECTION_PREMARKET_BOOK_SPARSE_TIMES=("084500",), COLLECTION_PREMARKET_BOOK_SPARSE_SPAN_SECONDS=601)


def test_market_context_defaults_and_comma_parsing() -> None:
    """Defaults match the probed index and program sets; env comma strings parse like the slot lists."""
    defaults = CollectionSettings(_env_file=None)
    assert defaults.COLLECTION_MARKET_CONTEXT_INDEX_CODES == ("001", "301", "101")
    assert defaults.COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS == ("P00101", "P10102")
    assert defaults.COLLECTION_MARKET_CONTEXT_PROGRAM_MAX_PAGES == 8
    assert defaults.COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS == "153930"

    parsed = CollectionSettings(
        _env_file=None,
        COLLECTION_MARKET_CONTEXT_INDEX_CODES="001, 101",
        COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS="P00101",
    )
    assert parsed.COLLECTION_MARKET_CONTEXT_INDEX_CODES == ("001", "101")
    assert parsed.COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS == ("P00101",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"COLLECTION_MARKET_CONTEXT_INDEX_CODES": "01"},
        {"COLLECTION_MARKET_CONTEXT_INDEX_CODES": "001,001"},
        {"COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS": "P00-101"},
        {"COLLECTION_MARKET_CONTEXT_PROGRAM_MARKETS": ""},
        {"COLLECTION_MARKET_CONTEXT_PROGRAM_MAX_PAGES": 0},
        {"COLLECTION_MARKET_CONTEXT_PROGRAM_MAX_PAGES": 21},
        {"COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS": "153060"},
        {"COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS": "152959"},
        {"COLLECTION_MARKET_CONTEXT_DEADLINE_HHMMSS": "154000"},
    ],
)
def test_market_context_bounds_reject_invalid_values(overrides: dict[str, object]) -> None:
    """Index codes, program markets, page budget and the 15:30-15:40 deadline window are enforced."""
    with pytest.raises(ValueError, match="COLLECTION_MARKET_CONTEXT"):
        CollectionSettings(_env_file=None, **overrides)


def test_sector_minute_defaults_and_bounds() -> None:
    """Sector minute lookback stays within the measured vendor retention; the deadline stays in the morning window."""
    defaults = CollectionSettings(_env_file=None)
    assert defaults.COLLECTION_SECTOR_MINUTE_LOOKBACK_DAYS == 75
    assert defaults.COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS == "075500"
    for overrides in (
        {"COLLECTION_SECTOR_MINUTE_LOOKBACK_DAYS": 0},
        {"COLLECTION_SECTOR_MINUTE_LOOKBACK_DAYS": 151},
        {"COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS": "080000"},
        {"COLLECTION_SECTOR_MINUTE_DEADLINE_HHMMSS": "075560"},
    ):
        with pytest.raises(ValueError, match=r"COLLECTION_SECTOR_MINUTE|sector minute"):
            CollectionSettings(_env_file=None, **overrides)


def test_aftermarket_l1_supplement_budget_default() -> None:
    from src.config.collection import CollectionSettings

    assert CollectionSettings().COLLECTION_AFTERMARKET_L1_SUPPLEMENT_BUDGET_SECONDS == 900
