import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import RiskConfig
from src.database import RiskStateStore
from src.risk_manager import AccountState, RiskManager, Side

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
NEXT_DAY = datetime(2026, 1, 16, 0, 0, tzinfo=UTC)


@pytest.fixture
def store() -> Iterator[RiskStateStore]:
    state_store = RiskStateStore(":memory:")
    yield state_store
    state_store.close()


def make_manager(store: RiskStateStore, baseline: float | None = 10_000.0) -> RiskManager:
    # Sizing tests use a round 1% risk rather than the live default.
    manager = RiskManager(RiskConfig(risk_per_trade=0.01), store)
    if baseline is not None:
        manager.kill_switch_reason(AccountState(baseline, NOW))
    return manager


def healthy(as_of: datetime = NOW) -> AccountState:
    return AccountState(10_000.0, as_of)


def test_long_stop_is_below_entry(store: RiskStateStore) -> None:
    assert make_manager(store).stop_price(Side.LONG, entry_price=100.0, atr_value=5.0) == 90.0


def test_short_stop_is_above_entry(store: RiskStateStore) -> None:
    assert make_manager(store).stop_price(Side.SHORT, entry_price=100.0, atr_value=5.0) == 110.0


def test_position_size_risks_configured_fraction_of_equity(store: RiskStateStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 5.0, healthy())

    assert decision.approved
    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 90.0


def test_short_position_risks_the_same_amount_as_long(store: RiskStateStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.SHORT, 100.0, 5.0, healthy())

    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 110.0


def test_position_size_is_capped_by_max_leverage(store: RiskStateStore) -> None:
    # A tight stop would size to 1000 units, or 10x notional, without the cap.
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 0.05, healthy())

    assert decision.quantity == pytest.approx(100.0)


def test_stop_that_would_cross_zero_rejects_long(store: RiskStateStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 60.0, healthy())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize(
    ("entry_price", "atr_value"),
    [(0.0, 5.0), (-1.0, 5.0), (100.0, 0.0), (100.0, -1.0), (float("nan"), 5.0), (100.0, float("nan"))],
)
def test_invalid_market_data_is_rejected(
    store: RiskStateStore, entry_price: float, atr_value: float
) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, entry_price, atr_value, healthy())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize("equity", [0.0, -5.0, float("nan")])
def test_invalid_equity_halts_without_corrupting_stored_state(
    store: RiskStateStore, equity: float
) -> None:
    manager = make_manager(store)

    assert manager.kill_switch_reason(AccountState(equity, NOW)) is not None
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, AccountState(equity, NOW)).approved
    snapshot = store.load_account_snapshot()
    assert snapshot is not None
    assert snapshot.high_water_mark == 10_000.0
    assert snapshot.daily_open_equity == 10_000.0


def test_first_observation_sets_the_baseline(store: RiskStateStore) -> None:
    make_manager(store, baseline=None).kill_switch_reason(AccountState(5_000.0, NOW))

    snapshot = store.load_account_snapshot()
    assert snapshot is not None
    assert snapshot.high_water_mark == 5_000.0
    assert snapshot.daily_open_equity == 5_000.0
    assert snapshot.daily_open_day == NOW.date()


def test_high_water_mark_only_ever_rises(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(10_500.0, NOW))
    manager.kill_switch_reason(AccountState(10_400.0, NOW))

    snapshot = store.load_account_snapshot()
    assert snapshot is not None
    assert snapshot.high_water_mark == 10_500.0


def test_drawdown_is_measured_from_the_high_water_mark(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(12_000.0, NOW))

    # Above the starting capital, yet 10% below the peak.
    assert manager.kill_switch_reason(AccountState(10_800.0, NEXT_DAY)) is not None
    assert store.active_reason() is not None


def test_kill_switch_stays_off_just_inside_drawdown_limit(store: RiskStateStore) -> None:
    assert make_manager(store).kill_switch_reason(AccountState(9_001.0, NEXT_DAY)) is None


def test_kill_switch_trips_at_max_drawdown(store: RiskStateStore) -> None:
    reason = make_manager(store).kill_switch_reason(AccountState(9_000.0, NOW))

    assert reason is not None
    assert "drawdown" in reason


def test_kill_switch_trips_at_max_daily_loss(store: RiskStateStore) -> None:
    reason = make_manager(store).kill_switch_reason(AccountState(9_700.0, NOW))

    assert reason is not None
    assert "daily" in reason


def test_entry_is_rejected_while_kill_switch_is_tripped(store: RiskStateStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 5.0, AccountState(8_000.0, NOW))

    assert not decision.approved
    assert decision.quantity == 0.0
    assert "drawdown" in decision.reason


def test_hard_kill_switch_stays_active_until_reset_in_sqlite(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(8_000.0, NOW))

    next_week = healthy(NOW + timedelta(days=7))
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, next_week).approved

    store.reset()

    assert manager.evaluate_entry(Side.LONG, 100.0, 5.0, next_week).approved


def test_reset_rebases_the_high_water_mark_on_current_equity(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(8_000.0, NOW))

    store.reset()

    # Without a rebase, the old peak would trip the switch again immediately.
    assert manager.kill_switch_reason(AccountState(8_000.0, NEXT_DAY)) is None
    snapshot = store.load_account_snapshot()
    assert snapshot is not None
    assert snapshot.high_water_mark == 8_000.0


def test_clearing_only_the_flag_in_sqlite_fails_safe(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite"
    store = RiskStateStore(path)
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(8_000.0, NOW))

    connection = sqlite3.connect(path)
    with connection:
        connection.execute("UPDATE kill_switch SET active = 0, reason = NULL, tripped_at = NULL")
    connection.close()

    assert manager.kill_switch_reason(AccountState(8_000.0, NEXT_DAY)) is not None
    store.close()


def test_hard_kill_switch_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "bot.sqlite"
    first_store = RiskStateStore(path)
    make_manager(first_store).kill_switch_reason(AccountState(8_000.0, NOW))
    first_store.close()

    second_store = RiskStateStore(path)
    reason = make_manager(second_store, baseline=None).kill_switch_reason(healthy())
    second_store.close()

    assert reason is not None
    assert "drawdown" in reason


def test_high_water_mark_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite"
    first_store = RiskStateStore(path)
    make_manager(first_store).kill_switch_reason(AccountState(12_000.0, NOW))
    first_store.close()

    second_store = RiskStateStore(path)
    # 10% below the peak from before the restart, though first seen by this process.
    reason = make_manager(second_store, baseline=None).kill_switch_reason(
        AccountState(10_800.0, NEXT_DAY)
    )
    second_store.close()

    assert reason is not None
    assert "drawdown" in reason


def test_daily_open_equity_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite"
    first_store = RiskStateStore(path)
    make_manager(first_store)
    first_store.close()

    second_store = RiskStateStore(path)
    reason = make_manager(second_store, baseline=None).kill_switch_reason(
        AccountState(9_700.0, NOW + timedelta(hours=1))
    )
    second_store.close()

    assert reason is not None
    assert "daily" in reason


def test_daily_halt_survives_a_restart_on_the_same_day(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite"
    first_store = RiskStateStore(path)
    make_manager(first_store).kill_switch_reason(AccountState(9_700.0, NOW))
    first_store.close()

    second_store = RiskStateStore(path)
    reason = make_manager(second_store, baseline=None).kill_switch_reason(
        healthy(NOW + timedelta(hours=1))
    )
    second_store.close()

    assert reason is not None
    assert "daily" in reason


def test_daily_halt_blocks_entries_for_the_rest_of_the_utc_day(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(9_700.0, NOW))

    last_minute = healthy(datetime(2026, 1, 15, 23, 59, tzinfo=UTC))
    decision = manager.evaluate_entry(Side.LONG, 100.0, 5.0, last_minute)

    assert not decision.approved
    assert "daily" in decision.reason


def test_daily_halt_resets_automatically_at_midnight_utc(store: RiskStateStore) -> None:
    manager = make_manager(store)
    assert manager.kill_switch_reason(AccountState(9_700.0, NOW)) is not None

    assert manager.kill_switch_reason(AccountState(9_700.0, NEXT_DAY)) is None
    assert manager.daily_halts_tripped == 1


def test_daily_open_equity_rolls_over_at_midnight_utc(store: RiskStateStore) -> None:
    manager = make_manager(store)
    manager.kill_switch_reason(AccountState(9_800.0, NEXT_DAY))

    snapshot = store.load_account_snapshot()
    assert snapshot is not None
    assert snapshot.daily_open_equity == 9_800.0
    assert snapshot.daily_open_day == NEXT_DAY.date()
    # The new day's limit is measured from the new open: 2.9% is inside it.
    assert manager.kill_switch_reason(AccountState(9_520.0, NEXT_DAY)) is None
    assert manager.kill_switch_reason(AccountState(9_500.0, NEXT_DAY)) is not None


def test_midnight_is_evaluated_in_utc_not_local_time(store: RiskStateStore) -> None:
    manager = make_manager(store)
    stockholm = timezone(timedelta(hours=1))
    manager.kill_switch_reason(AccountState(9_700.0, datetime(2026, 1, 15, 22, 0, tzinfo=UTC)))

    # 00:30 local on the 16th is still 23:30 UTC on the 15th.
    still_same_utc_day = healthy(datetime(2026, 1, 16, 0, 30, tzinfo=stockholm))
    assert manager.kill_switch_reason(still_same_utc_day) is not None


def test_daily_halt_does_not_trip_the_hard_kill(store: RiskStateStore) -> None:
    make_manager(store).kill_switch_reason(AccountState(9_700.0, NOW))
    assert store.active_reason() is None


def test_breaching_both_limits_trips_the_hard_kill(store: RiskStateStore) -> None:
    make_manager(store).kill_switch_reason(AccountState(8_900.0, NOW))
    assert store.active_reason() is not None


def test_naive_timestamp_is_rejected(store: RiskStateStore) -> None:
    with pytest.raises(ValueError):
        make_manager(store).kill_switch_reason(AccountState(10_000.0, datetime(2026, 1, 15)))


@pytest.mark.parametrize(
    "overrides",
    [
        {"risk_per_trade": 0.0},
        {"risk_per_trade": 0.11},
        {"atr_stop_multiplier": 0.0},
        {"max_leverage": 0.0},
        {"max_drawdown": 1.0},
        {"max_drawdown": 0.11},
        {"max_leverage": 1.01},
        {"max_daily_loss": 0.0},
        {"max_daily_loss": 0.2, "max_drawdown": 0.1},
    ],
)
def test_unsafe_risk_config_is_rejected(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RiskConfig(**overrides)


def test_default_limits_are_one_times_leverage_and_ten_percent_drawdown() -> None:
    config = RiskConfig()
    assert config.max_leverage == 1.0
    assert config.max_drawdown == 0.10
    assert config.risk_per_trade == 0.0025
    assert config.atr_stop_multiplier == 2.0


def test_default_risk_sizes_a_quarter_percent_loss_at_the_stop(store: RiskStateStore) -> None:
    manager = RiskManager(RiskConfig(), store)

    decision = manager.evaluate_entry(Side.LONG, 100.0, 5.0, healthy())

    assert decision.quantity * (100.0 - 90.0) == pytest.approx(25.0)
