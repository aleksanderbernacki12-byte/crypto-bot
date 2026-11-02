import pytest

from src.config import RiskConfig
from src.risk_manager import AccountState, RiskManager, Side


def make_manager(**overrides: float) -> RiskManager:
    settings = {
        "risk_per_trade": 0.01,
        "atr_stop_multiplier": 2.0,
        "max_leverage": 1.0,
        "max_drawdown": 0.10,
        "max_daily_loss": 0.03,
    }
    settings.update(overrides)
    return RiskManager(RiskConfig(**settings))


def healthy_account() -> AccountState:
    return AccountState(equity=10_000.0, peak_equity=10_000.0, day_start_equity=10_000.0)


def test_long_stop_is_below_entry() -> None:
    assert make_manager().stop_price(Side.LONG, entry_price=100.0, atr_value=5.0) == 90.0


def test_short_stop_is_above_entry() -> None:
    assert make_manager().stop_price(Side.SHORT, entry_price=100.0, atr_value=5.0) == 110.0


def test_position_size_risks_configured_fraction_of_equity() -> None:
    decision = make_manager().evaluate_entry(Side.LONG, 100.0, 5.0, healthy_account())

    assert decision.approved
    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 90.0
    loss_at_stop = decision.quantity * (100.0 - decision.stop_price)
    assert loss_at_stop == pytest.approx(100.0)


def test_short_position_risks_the_same_amount_as_long() -> None:
    decision = make_manager().evaluate_entry(Side.SHORT, 100.0, 5.0, healthy_account())

    assert decision.quantity == pytest.approx(10.0)
    assert decision.stop_price == 110.0


def test_position_size_is_capped_by_max_leverage() -> None:
    # A tight stop would size to 1000 units, or 10x notional, without the cap.
    decision = make_manager().evaluate_entry(Side.LONG, 100.0, 0.05, healthy_account())

    assert decision.approved
    assert decision.quantity == pytest.approx(100.0)
    assert decision.quantity * 100.0 == pytest.approx(10_000.0)


def test_stop_that_would_cross_zero_rejects_long() -> None:
    decision = make_manager().evaluate_entry(Side.LONG, 100.0, 60.0, healthy_account())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize(
    ("entry_price", "atr_value"),
    [(0.0, 5.0), (-1.0, 5.0), (100.0, 0.0), (100.0, -1.0), (float("nan"), 5.0), (100.0, float("nan"))],
)
def test_invalid_market_data_is_rejected(entry_price: float, atr_value: float) -> None:
    decision = make_manager().evaluate_entry(Side.LONG, entry_price, atr_value, healthy_account())

    assert not decision.approved
    assert decision.quantity == 0.0


@pytest.mark.parametrize("equity", [0.0, -5.0, float("nan")])
def test_invalid_equity_is_rejected_and_halts(equity: float) -> None:
    account = AccountState(equity=equity, peak_equity=10_000.0, day_start_equity=10_000.0)

    assert make_manager().kill_switch_reason(account) is not None
    assert not make_manager().evaluate_entry(Side.LONG, 100.0, 5.0, account).approved


def test_kill_switch_stays_off_just_inside_drawdown_limit() -> None:
    account = AccountState(equity=9_001.0, peak_equity=10_000.0, day_start_equity=9_001.0)
    assert make_manager().kill_switch_reason(account) is None


def test_kill_switch_trips_at_max_drawdown() -> None:
    account = AccountState(equity=9_000.0, peak_equity=10_000.0, day_start_equity=9_000.0)
    reason = make_manager().kill_switch_reason(account)
    assert reason is not None
    assert "drawdown" in reason


def test_kill_switch_trips_at_max_daily_loss() -> None:
    account = AccountState(equity=9_700.0, peak_equity=10_000.0, day_start_equity=10_000.0)
    reason = make_manager().kill_switch_reason(account)
    assert reason is not None
    assert "daily" in reason


def test_entry_is_rejected_while_kill_switch_is_tripped() -> None:
    account = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0)
    decision = make_manager().evaluate_entry(Side.LONG, 100.0, 5.0, account)

    assert not decision.approved
    assert decision.quantity == 0.0
    assert "drawdown" in decision.reason


def test_recovered_equity_does_not_clear_a_tripped_kill_switch() -> None:
    manager = make_manager()
    drawdown = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0)
    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, drawdown).approved

    assert not manager.evaluate_entry(Side.LONG, 100.0, 5.0, healthy_account()).approved


def test_operator_reset_clears_a_tripped_kill_switch() -> None:
    manager = make_manager()
    drawdown = AccountState(equity=8_000.0, peak_equity=10_000.0, day_start_equity=8_000.0)
    manager.evaluate_entry(Side.LONG, 100.0, 5.0, drawdown)

    manager.reset_kill_switch()

    assert manager.evaluate_entry(Side.LONG, 100.0, 5.0, healthy_account()).approved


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
        make_manager(**overrides)


def test_default_limits_are_one_times_leverage_and_ten_percent_drawdown() -> None:
    config = RiskConfig()
    assert config.max_leverage == 1.0
    assert config.max_drawdown == 0.10
