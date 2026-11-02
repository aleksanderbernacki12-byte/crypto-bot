from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.config import RiskConfig
from src.database import KillSwitchStore
from src.risk_manager import AccountState, RiskManager, Side

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


@pytest.fixture
def store() -> Iterator[KillSwitchStore]:
    kill_switch_store = KillSwitchStore(":memory:")
    yield kill_switch_store
    kill_switch_store.close()


def make_manager(store: KillSwitchStore, **overrides: float) -> RiskManager:
    settings = {
        "risk_per_trade": 0.01,
        "atr_stop_multiplier": 2.0,
        "max_leverage": 1.0,
        "max_drawdown": 0.10,
        "max_daily_loss": 0.03,
    }
    settings.update(overrides)
    return RiskManager(RiskConfig(**settings), store)


def healthy_account() -> AccountState:
    return AccountState(equity=10_000.0, peak_equity=10_000.0, day_start_equity=10_000.0, as_of=NOW)


def test_long_stop_is_below_entry(store: KillSwitchStore) -> None:
    assert make_manager(store).stop_price(Side.LONG, entry_price=100.0, atr_value=5.0) == 90.0


def test_short_stop_is_above_entry(store: KillSwitchStore) -> None:
    assert make_manager(store).stop_price(Side.SHORT, entry_price=100.0, atr_value=5.0) == 110.0


def test_position_size_risks_configured_fraction_of_equity(store: KillSwitchStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 5.0, healthy_account())

    assert decision.approved
    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 90.0
    loss_at_stop = decision.quantity * (100.0 - decision.stop_price)
    assert loss_at_stop == pytest.approx(100.0)


def test_short_position_risks_the_same_amount_as_long(store: KillSwitchStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.SHORT, 100.0, 5.0, healthy_account())

    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 110.0


def test_position_size_is_capped_by_max_leverage(store: KillSwitchStore) -> None:
    # A tight stop would size to 1000 units, or 10x notional, without the cap.
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 0.05, healthy_account())

    assert decision.approved
    assert decision.quantity == pytest.approx(100.0)
    assert decision.quantity * 100.0 == pytest.approx(10_000.0)


def test_stop_that_would_cross_zero_rejects_long(store: KillSwitchStore) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 60.0, healthy_account())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize(
    ("entry_price", "atr_value"),
    [(0.0, 5.0), (-1.0, 5.0), (100.0, 0.0), (100.0, -1.0), (float("nan"), 5.0), (100.0, float("nan"))],
)
def test_invalid_market_data_is_rejected(store: KillSwitchStore, entry_price: float, atr_value: float) -> None:
    decision = make_manager(store).evaluate_entry(Side.LONG, entry_price, atr_value, healthy_account())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize("equity", [0.0, -5.0, float("nan")])
def test_invalid_equity_is_rejected_and_halts(store: KillSwitchStore, equity: float) -> None:
    account = AccountState(equity=equity, peak_equity=10_000.0, day_start_equity=10_000.0, as_of=NOW)

    assert make_manager(store).kill_switch_reason(account) is not None
    assert not make_manager(store).evaluate_entry(Side.LONG, 100.0, 5.0, account).approved


def test_kill_switch_stays_off_just_inside_drawdown_limit(store: KillSwitchStore) -> None:
    account = AccountState(equity=9_001.0, peak_equity=10_000.0, day_start_equity=9_001.0, as_of=NOW)
    assert make_manager(store).kill_switch_reason(account) is None


def test_kill_switch_trips_at_max_drawdown(store: KillSwitchStore) -> None:
    account = AccountState(equity=9_000.0, peak_equity=10_000.0, day_start_equity=9_000.0, as_of=NOW)
    reason = make_manager(store).kill_switch_reason(account)
    assert reason is not None
    assert "drawdown" in reason


def test_kill_switch_trips_at_max_daily_loss(store: KillSwitchStore) -> None:
    account = AccountState(equity=9_700.0, peak_equity=10_000.0, day_start_equity=10_000.0, as_of=NOW)
    reason = make_manager(store).kill_switch_reason(account)
    assert reason is not None
    assert "daily" in reason


def test_entry_is_rejected_while_kill_switch_is_tripped(store: KillSwitchStore) -> None:
    account = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0, as_of=NOW)
    decision = make_manager(store).evaluate_entry(Side.LONG, 100.0, 5.0, account)

    assert not decision.approved
    assert decision.quantity == 0.0
    assert "drawdown" in decision.reason


def test_recovered_equity_does_not_clear_a_tripped_kill_switch(store: KillSwitchStore) -> None:
    manager = make_manager(store)
    drawdown = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0, as_of=NOW)
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, drawdown).approved

    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, healthy_account()).approved


def test_hard_kill_switch_clears_only_when_reset_in_sqlite(store: KillSwitchStore) -> None:
    manager = make_manager(store)
    drawdown = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0, as_of=NOW)
    manager.evaluate_entry(Side.LONG, 100.0, 5.0, drawdown)

    next_week = AccountState(10_000.0, 10_000.0, 10_000.0, NOW + timedelta(days=7))
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, next_week).approved

    store.reset()

    assert manager.evaluate_entry(Side.LONG, 100.0, 5.0, next_week).approved


def test_hard_kill_switch_survives_a_restart(tmp_path: Path) -> None:
    database_path = tmp_path / "nested" / "bot.sqlite"
    first_store = KillSwitchStore(database_path)
    drawdown = AccountState(8_000.0, 10_000.0, 8_000.0, NOW)
    assert make_manager(first_store).kill_switch_reason(drawdown) is not None
    first_store.close()

    second_store = KillSwitchStore(database_path)
    reason = make_manager(second_store).kill_switch_reason(healthy_account())
    second_store.close()

    assert reason is not None
    assert "drawdown" in reason


def test_daily_halt_blocks_entries_for_the_rest_of_the_utc_day(store: KillSwitchStore) -> None:
    manager = make_manager(store)
    breach = AccountState(9_700.0, 10_000.0, 10_000.0, datetime(2026, 1, 15, 9, 0, tzinfo=UTC))
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, breach).approved

    recovered = AccountState(10_000.0, 10_000.0, 10_000.0, datetime(2026, 1, 15, 23, 59, tzinfo=UTC))
    decision = manager.evaluate_entry(Side.LONG, 100.0, 5.0, recovered)

    assert not decision.approved
    assert "daily" in decision.reason


def test_daily_halt_resets_automatically_at_midnight_utc(store: KillSwitchStore) -> None:
    manager = make_manager(store)
    breach = AccountState(9_700.0, 10_000.0, 10_000.0, datetime(2026, 1, 15, 23, 59, tzinfo=UTC))
    assert manager.kill_switch_reason(breach) is not None

    new_day = AccountState(9_700.0, 10_000.0, 9_700.0, datetime(2026, 1, 16, 0, 0, tzinfo=UTC))

    assert manager.kill_switch_reason(new_day) is None
    assert manager.daily_halts_tripped == 1


def test_midnight_is_evaluated_in_utc_not_local_time(store: KillSwitchStore) -> None:
    manager = make_manager(store)
    stockholm = timezone(timedelta(hours=1))
    breach = AccountState(9_700.0, 10_000.0, 10_000.0, datetime(2026, 1, 15, 22, 0, tzinfo=UTC))
    assert manager.kill_switch_reason(breach) is not None

    # 00:30 local on the 16th is still 23:30 UTC on the 15th.
    still_same_utc_day = AccountState(
        10_000.0, 10_000.0, 10_000.0, datetime(2026, 1, 16, 0, 30, tzinfo=stockholm)
    )
    assert manager.kill_switch_reason(still_same_utc_day) is not None


def test_daily_halt_is_not_persisted_as_a_hard_kill(store: KillSwitchStore) -> None:
    make_manager(store).kill_switch_reason(AccountState(9_700.0, 10_000.0, 10_000.0, NOW))
    assert store.active_reason() is None


def test_breaching_both_limits_still_trips_the_hard_kill(store: KillSwitchStore) -> None:
    make_manager(store).kill_switch_reason(AccountState(8_900.0, 10_000.0, 10_000.0, NOW))
    assert store.active_reason() is not None


def test_naive_timestamp_is_rejected(store: KillSwitchStore) -> None:
    with pytest.raises(ValueError):
        make_manager(store).kill_switch_reason(AccountState(10_000.0, 10_000.0, 10_000.0, datetime(2026, 1, 15)))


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
def test_unsafe_risk_config_is_rejected(store: KillSwitchStore, overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        make_manager(store, **overrides)


def test_default_limits_are_one_times_leverage_and_ten_percent_drawdown() -> None:
    config = RiskConfig()
    assert config.max_leverage == 1.0
    assert config.max_drawdown == 0.10
