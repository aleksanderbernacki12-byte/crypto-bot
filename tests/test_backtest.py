import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import backtest
from src.backtest import (
    BASKET_SUITE,
    ROBUSTNESS_SUITE,
    GoNoGo,
    Metrics,
    SuiteEntry,
    buy_and_hold_equity,
    compute_metrics,
    evaluate_go_no_go,
    format_basket_report,
    load_market_data,
    make_dummy_ohlc,
    peak_gross_exposure,
    run_backtest,
    run_basket,
    run_suite,
    shared_account_equity,
    yearly_results,
)
from src.config import BacktestConfig, RiskConfig
from src.exchange import FUNDING_FILE_LABEL, history_path, save_funding, save_ohlcv
from src.risk_manager import Side
from src.strategy import Signal, generate_signals

# Hand calculations below use a round 1% risk rather than the live default.
RISK = RiskConfig(risk_per_trade=0.01)
# With the frame below ATR(2) is 2, so a 2x stop is 4 away, and 1% risk on 10k sizes to 25 units.
CONFIG = BacktestConfig(atr_period=2, friction_rate=0.0015)


def make_frame(
    opens: list[float], highs: list[float] | None = None, lows: list[float] | None = None
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "open": opens,
            "high": highs if highs is not None else [price + 1 for price in opens],
            "low": lows if lows is not None else [price - 1 for price in opens],
            "close": opens,
        },
        index=pd.date_range("2025-01-01", periods=len(opens), freq="4h", tz="UTC"),
    )
    return frame


def make_signals(frame: pd.DataFrame, target_positions: list[int]) -> pd.Series:
    """Express the wanted position per bar: 1 long, -1 short, 0 flat."""
    by_target = {1: Signal.LONG, -1: Signal.SHORT, 0: Signal.EXIT}
    return pd.Series([by_target[target] for target in target_positions], index=frame.index)


def test_friction_is_charged_on_both_entry_and_exit() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, 1, 1, 0, 0, 0])

    result = run_backtest(frame, signals, RISK, CONFIG)

    trade = result.trades[0]
    assert trade.quantity == pytest.approx(25.0)
    assert trade.friction_paid == pytest.approx(2_500 * 0.0015 * 2)
    assert trade.net_pnl == pytest.approx(-7.5)
    assert result.equity_curve.iloc[-1] == pytest.approx(9_992.5)


def test_exit_friction_is_charged_on_exit_notional() -> None:
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 110.0, 110.0])
    signals = make_signals(frame, [0, 0, 1, 0, 0, 0])

    result = run_backtest(frame, signals, RISK, CONFIG)

    trade = result.trades[0]
    assert trade.exit_price == 110.0
    assert trade.friction_paid == pytest.approx(3.75 + 4.125)
    assert trade.net_pnl == pytest.approx(250.0 - 7.875)
    assert result.equity_curve.iloc[-1] == pytest.approx(10_242.125)


def test_short_profits_when_price_falls() -> None:
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 90.0, 90.0])
    signals = make_signals(frame, [0, 0, -1, 0, 0, 0])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.side is Side.SHORT
    assert trade.net_pnl == pytest.approx(250.0 - (3.75 + 3.375))


def test_zero_friction_leaves_a_flat_trade_at_break_even() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, 1, 1, 0, 0, 0])

    result = run_backtest(frame, signals, RISK, BacktestConfig(atr_period=2, friction_rate=0.0))

    assert result.equity_curve.iloc[-1] == pytest.approx(10_000.0)


def test_default_friction_is_ten_basis_points_per_side() -> None:
    assert BacktestConfig().friction_rate == 0.0010


def funding_at(frame: pd.DataFrame, bars: list[int], rate: float, jitter_ms: int = 0) -> pd.Series:
    times = frame.index[bars] + pd.Timedelta(milliseconds=jitter_ms)
    return pd.Series([rate] * len(bars), index=times)


def test_funding_is_charged_only_for_events_while_the_position_is_held() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, 1, 1, 0, 0, 0])
    # Held from the open of bar 3 to the open of bar 5: the event at 3 predates the entry.
    funding = funding_at(frame, [3, 4, 5, 6], 0.0001)

    result = run_backtest(frame, signals, RISK, CONFIG, funding)

    assert result.trades[0].funding_paid == pytest.approx(2 * 2_500 * 0.0001)
    assert result.equity_curve.iloc[-1] == pytest.approx(9_992.0)


def test_short_receives_positive_funding() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, -1, -1, 0, 0, 0])

    result = run_backtest(frame, signals, RISK, CONFIG, funding_at(frame, [4, 5], 0.0001))

    assert result.trades[0].funding_paid == pytest.approx(-0.5)
    assert result.equity_curve.iloc[-1] == pytest.approx(9_993.0)


def test_funding_with_exchange_timestamp_jitter_is_still_charged() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, 1, 1, 0, 0, 0])

    result = run_backtest(frame, signals, RISK, CONFIG, funding_at(frame, [4], 0.0001, jitter_ms=5))

    assert result.trades[0].funding_paid == pytest.approx(0.25)


def test_trade_pnl_reconciles_with_equity_including_funding() -> None:
    frame = make_dummy_ohlc(days=300, timeframe="4h", seed=9)
    funding = pd.Series(0.0001, index=frame.index[::2])
    result = run_backtest(frame, generate_signals(frame), RISK, BacktestConfig(), funding)

    assert result.trades
    assert result.equity_curve.iloc[-1] == pytest.approx(
        10_000.0 + sum(trade.net_pnl for trade in result.trades)
    )


def test_long_exit_signal_closes_a_long_at_next_open() -> None:
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 105.0])
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.LONG
    signals.iloc[4] = Signal.EXIT_LONG

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "signal"
    assert trade.exit_time == frame.index[5]
    assert trade.exit_price == 105.0


def test_short_exit_signal_closes_a_short() -> None:
    frame = make_frame([100.0] * 7)
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.SHORT
    signals.iloc[4] = Signal.EXIT_SHORT

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "signal"
    assert trade.exit_time == frame.index[5]


def test_exit_signal_for_the_other_side_keeps_the_position() -> None:
    frame = make_frame([100.0] * 7)
    long_signals = pd.Series(Signal.HOLD, index=frame.index)
    long_signals.iloc[2] = Signal.LONG
    long_signals.iloc[4] = Signal.EXIT_SHORT
    short_signals = pd.Series(Signal.HOLD, index=frame.index)
    short_signals.iloc[2] = Signal.SHORT
    short_signals.iloc[4] = Signal.EXIT_LONG

    assert run_backtest(frame, long_signals, RISK, CONFIG).trades[0].exit_reason == "end_of_data"
    assert run_backtest(frame, short_signals, RISK, CONFIG).trades[0].exit_reason == "end_of_data"


def test_exit_signal_while_flat_does_nothing() -> None:
    frame = make_frame([100.0] * 5)
    signals = pd.Series(Signal.EXIT_LONG, index=frame.index)

    result = run_backtest(frame, signals, RISK, CONFIG)

    assert result.trades == []
    assert result.rejected_entries == 0


def test_signal_executes_at_next_bar_open() -> None:
    frame = make_frame([100.0, 100.0, 100.0, 103.0, 103.0, 103.0])
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.entry_time == frame.index[3]
    assert trade.entry_price == 103.0


def test_engine_has_no_look_ahead() -> None:
    frame = make_dummy_ohlc(days=120, timeframe="4h", seed=3)
    signals = generate_signals(frame)
    full = run_backtest(frame, signals, RISK, BacktestConfig())

    cutoff = 400
    truncated = run_backtest(frame.iloc[:cutoff], signals.iloc[:cutoff], RISK, BacktestConfig())

    # The final truncated bar differs only by the forced end-of-data exit.
    pd.testing.assert_series_equal(
        truncated.equity_curve.iloc[:-1], full.equity_curve.iloc[: cutoff - 1], check_exact=True
    )


def test_long_stop_fills_at_stop_price() -> None:
    frame = make_frame(
        [100.0] * 6,
        lows=[99.0, 99.0, 99.0, 99.0, 95.0, 99.0],
    )
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "stop"
    assert trade.exit_price == 96.0
    assert trade.exit_time == frame.index[4]


def test_long_stop_fills_at_open_when_price_gaps_through_it() -> None:
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 92.0, 92.0])
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "stop"
    assert trade.exit_price == 92.0


def test_short_stop_fills_at_stop_price() -> None:
    frame = make_frame(
        [100.0] * 6,
        highs=[101.0, 101.0, 101.0, 101.0, 105.0, 101.0],
    )
    signals = make_signals(frame, [0, 0, -1, -1, -1, -1])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "stop"
    assert trade.exit_price == 104.0


def test_stopped_out_position_stays_flat_on_hold() -> None:
    frame = make_frame([100.0] * 8, lows=[99.0, 99.0, 99.0, 99.0, 95.0, 99.0, 99.0, 99.0])
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.LONG

    assert len(run_backtest(frame, signals, RISK, CONFIG).trades) == 1


def test_new_entry_signal_reenters_after_a_stop() -> None:
    frame = make_frame([100.0] * 8, lows=[99.0, 99.0, 99.0, 99.0, 95.0, 99.0, 99.0, 99.0])
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1, 1, 1])

    trades = run_backtest(frame, signals, RISK, CONFIG).trades

    assert [trade.exit_reason for trade in trades] == ["stop", "end_of_data"]
    assert trades[1].entry_time == frame.index[5]


def test_hold_keeps_an_open_position() -> None:
    frame = make_frame([100.0] * 6)
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.LONG

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.exit_reason == "end_of_data"


def test_same_direction_signal_does_not_add_to_a_position() -> None:
    frame = make_frame([100.0] * 6)

    trades = run_backtest(frame, make_signals(frame, [0, 0, 1, 1, 1, 1]), RISK, CONFIG).trades

    assert len(trades) == 1


def test_signal_reversal_closes_and_opens_at_the_same_open() -> None:
    frame = make_frame([100.0] * 7)
    signals = make_signals(frame, [0, 0, 1, -1, -1, 0, 0])

    trades = run_backtest(frame, signals, RISK, CONFIG).trades

    assert [trade.side for trade in trades] == [Side.LONG, Side.SHORT]
    assert trades[0].exit_time == trades[1].entry_time


def test_open_position_is_closed_with_friction_at_end_of_data() -> None:
    frame = make_frame([100.0] * 5)
    signals = make_signals(frame, [0, 0, 1, 1, 1])

    result = run_backtest(frame, signals, RISK, CONFIG)

    assert result.trades[0].exit_reason == "end_of_data"
    assert result.equity_curve.iloc[-1] == pytest.approx(9_992.5)


def test_position_never_exceeds_one_times_leverage() -> None:
    frame = make_frame([100.0] * 6, highs=[100.01] * 6, lows=[99.99] * 6)
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1])

    trade = run_backtest(frame, signals, RISK, CONFIG).trades[0]

    assert trade.quantity * trade.entry_price <= 10_000.0


def test_kill_switch_stops_trading_after_max_drawdown() -> None:
    # Gaps through the stop: 25 units lose 1250, or 12.5%, which breaches the 10% limit.
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    signals = make_signals(frame, [0, 0, 1, 1, 0, 0, 1, 1, 1])

    result = run_backtest(frame, signals, RISK, CONFIG)

    assert len(result.trades) == 1
    assert result.halt_reason is not None
    assert "drawdown" in result.halt_reason
    assert result.trades[0].exit_time == frame.index[4]
    assert result.trades[0].exit_reason == "kill_switch"
    # The held LONG at bar 4 and the new signals at bars 7 and 8 are all refused.
    assert result.rejected_entries == 3


def test_kill_switch_flattens_at_the_open_that_reveals_the_breach() -> None:
    # The fall to 60 stays above the wide stop at 40 but breaches the daily loss limit,
    # so only the kill switch can close this position.
    risk = RiskConfig(risk_per_trade=0.10, atr_stop_multiplier=30.0)
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 60.0, 60.0, 60.0])
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.LONG

    trade = run_backtest(frame, signals, risk, CONFIG).trades[0]

    assert trade.exit_reason == "kill_switch"
    assert trade.exit_time == frame.index[4]


def test_breach_on_the_last_close_of_the_day_still_flattens_at_midnight() -> None:
    risk = RiskConfig(risk_per_trade=0.10, atr_stop_multiplier=30.0)
    frame = make_frame([100.0] * 6 + [60.0] * 2)
    frame.loc[frame.index[5], "close"] = 60.0
    frame.loc[frame.index[5], "low"] = 59.0
    signals = pd.Series(Signal.HOLD, index=frame.index)
    signals.iloc[2] = Signal.LONG

    trade = run_backtest(frame, signals, risk, CONFIG).trades[0]

    assert trade.exit_reason == "kill_switch"
    assert trade.exit_time == frame.index[6]


def test_metrics_cagr_over_two_years() -> None:
    index = pd.DatetimeIndex(["2023-01-01", "2024-12-31 12:00"], tz="UTC")
    metrics = compute_metrics(pd.Series([10_000.0, 12_100.0], index=index), [])
    assert metrics.cagr == pytest.approx(0.10)


def test_metrics_max_drawdown() -> None:
    index = pd.date_range("2025-01-01", periods=4, freq="D", tz="UTC")
    metrics = compute_metrics(pd.Series([100.0, 120.0, 90.0, 130.0], index=index), [])
    assert metrics.max_drawdown == pytest.approx(0.25)


def test_metrics_sharpe_is_annualized_from_bar_returns() -> None:
    index = pd.date_range("2025-01-01", periods=4, freq="D", tz="UTC")
    equity = pd.Series([100.0, 101.0, 100.0, 102.0], index=index)
    returns = np.array([101 / 100 - 1, 100 / 101 - 1, 102 / 100 - 1])

    metrics = compute_metrics(equity, [])

    expected = returns.mean() / returns.std(ddof=1) * math.sqrt(365.25)
    assert metrics.sharpe == pytest.approx(expected)


def test_metrics_sharpe_is_undefined_without_variance() -> None:
    index = pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC")
    assert math.isnan(compute_metrics(pd.Series([100.0] * 3, index=index), []).sharpe)


@pytest.mark.parametrize(
    ("trade_pnls", "expected"),
    [([100.0, -50.0, 50.0], 3.0), ([100.0], math.inf), ([-100.0], 0.0)],
)
def test_metrics_profit_factor(trade_pnls: list[float], expected: float) -> None:
    index = pd.date_range("2025-01-01", periods=2, freq="D", tz="UTC")
    metrics = compute_metrics(pd.Series([100.0, 101.0], index=index), trade_pnls)
    assert metrics.profit_factor == expected


def test_metrics_profit_factor_is_undefined_without_trades() -> None:
    index = pd.date_range("2025-01-01", periods=2, freq="D", tz="UTC")
    assert math.isnan(compute_metrics(pd.Series([100.0, 101.0], index=index), []).profit_factor)


def test_dummy_data_is_reproducible_and_internally_consistent() -> None:
    frame = make_dummy_ohlc(days=30, timeframe="4h", seed=1)

    pd.testing.assert_frame_equal(frame, make_dummy_ohlc(days=30, timeframe="4h", seed=1))
    assert len(frame) == 180
    assert (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
    assert (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
    assert (frame["low"] > 0).all()


def test_friction_lowers_the_result_on_identical_trades() -> None:
    frame = make_dummy_ohlc(days=120, timeframe="4h", seed=5)
    signals = generate_signals(frame)
    # A wider daily limit keeps both runs trading, so the signals and exits line up.
    loose = RiskConfig(max_daily_loss=0.10)

    with_friction = run_backtest(frame, signals, loose, BacktestConfig())
    without = run_backtest(frame, signals, loose, BacktestConfig(friction_rate=0.0))

    assert with_friction.trades
    assert with_friction.equity_curve.iloc[-1] < without.equity_curve.iloc[-1]


def test_missing_column_is_rejected() -> None:
    frame = make_frame([100.0] * 3).drop(columns="low")
    with pytest.raises(ValueError):
        run_backtest(frame, pd.Series([0, 0, 0], index=frame.index), RISK, CONFIG)


def test_misaligned_signals_are_rejected() -> None:
    frame = make_frame([100.0] * 3)
    with pytest.raises(ValueError):
        run_backtest(frame, pd.Series([0, 0]), RISK, CONFIG)


def test_unknown_signal_value_is_rejected() -> None:
    frame = make_frame([100.0] * 3)
    with pytest.raises(ValueError):
        run_backtest(frame, pd.Series([0, 9, 0], index=frame.index), RISK, CONFIG)


def test_daily_halt_lifts_at_midnight_and_trading_resumes() -> None:
    # Six 4h bars per day. The gap to 88 costs 25 units about 3%: a daily breach, not a hard one.
    frame = make_frame([100.0] * 4 + [88.0] * 8)
    signals = make_signals(frame, [0, 0, 1, 1, -1, 0, 0, 0, 1, 1, 1, 1])

    result = run_backtest(frame, signals, RISK, CONFIG)

    assert result.daily_halts == 1
    # Both same-day attempts, at bars 4 and 5, are refused.
    assert result.rejected_entries == 2
    assert result.halt_reason is None
    assert result.trades[0].exit_reason == "kill_switch"
    assert result.trades[1].entry_time == frame.index[9]


def test_backtest_never_touches_the_persistent_kill_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 50.0, 50.0, 50.0])
    signals = make_signals(frame, [0, 0, 1, 1, 1, 1, 1])

    result = run_backtest(frame, signals, RISK, CONFIG)

    assert result.halt_reason is not None
    assert list(tmp_path.iterdir()) == []


def test_win_rate_counts_profitable_trades() -> None:
    index = pd.date_range("2025-01-01", periods=2, freq="D", tz="UTC")
    metrics = compute_metrics(pd.Series([100.0, 101.0], index=index), [10.0, -5.0, -1.0, 2.0])
    assert metrics.win_rate == 0.5


def test_win_rate_is_undefined_without_trades() -> None:
    index = pd.date_range("2025-01-01", periods=2, freq="D", tz="UTC")
    assert math.isnan(compute_metrics(pd.Series([100.0, 101.0], index=index), []).win_rate)


def cached_market(data_dir: Path, symbol: str = "BTC/USDT:USDT", days: int = 300) -> pd.DataFrame:
    frame = make_dummy_ohlc(days=days, timeframe="4h", seed=11)
    frame["volume"] = 1.0
    frame = frame.rename_axis("timestamp")
    save_ohlcv(frame, history_path(data_dir, "binance", symbol, "4h"))
    funding = pd.Series(0.0001, index=frame.index[::2], name="funding_rate").rename_axis("timestamp")
    save_funding(funding, history_path(data_dir, "binance", symbol, FUNDING_FILE_LABEL))
    return frame


def test_market_data_window_includes_start_and_excludes_end(tmp_path: Path) -> None:
    frame = cached_market(tmp_path)

    ohlc, funding = load_market_data(
        tmp_path, "binance", "BTC/USDT:USDT", "4h", "2025-02-01", "2025-03-01"
    )

    assert ohlc.index[0] == pd.Timestamp("2025-02-01", tz="UTC")
    assert ohlc.index[-1] == pd.Timestamp("2025-02-28 20:00", tz="UTC")
    assert funding is not None
    assert funding.index[0] >= ohlc.index[0]
    assert funding.index[-1] < pd.Timestamp("2025-03-01", tz="UTC")
    assert len(ohlc) < len(frame)


def test_missing_cached_history_is_reported_with_the_download_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="src.exchange"):
        load_market_data(tmp_path, "binance", "ETH/USDT:USDT", "4h", "2025-01-01", "2025-02-01")


def test_perpetual_without_cached_funding_is_rejected(tmp_path: Path) -> None:
    cached_market(tmp_path)
    history_path(tmp_path, "binance", "BTC/USDT:USDT", FUNDING_FILE_LABEL).unlink()

    with pytest.raises(FileNotFoundError):
        load_market_data(tmp_path, "binance", "BTC/USDT:USDT", "4h", "2025-01-01", "2025-02-01")


def test_empty_window_is_rejected(tmp_path: Path) -> None:
    cached_market(tmp_path)

    with pytest.raises(ValueError):
        load_market_data(tmp_path, "binance", "BTC/USDT:USDT", "4h", "2030-01-01", "2030-02-01")


def test_suite_runs_the_exact_default_parameters_on_every_entry(tmp_path: Path) -> None:
    cached_market(tmp_path, "BTC/USDT:USDT")
    cached_market(tmp_path, "ETH/USDT:USDT")
    entries = (
        SuiteEntry("BTC", "BTC/USDT:USDT", "2025-01-01", "2025-10-01"),
        SuiteEntry("ETH", "ETH/USDT:USDT", "2025-01-01", "2025-10-01"),
    )

    rows = run_suite(entries, tmp_path, "binance", "4h")

    assert [row.label for row in rows] == ["BTC", "ETH"]
    ohlc, funding = load_market_data(
        tmp_path, "binance", "BTC/USDT:USDT", "4h", "2025-01-01", "2025-10-01"
    )
    direct = run_backtest(ohlc, generate_signals(ohlc), RiskConfig(), BacktestConfig(), funding)
    pd.testing.assert_series_equal(rows[0].result.equity_curve, direct.equity_curve)


def test_suite_ignores_risk_overrides_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached_market(tmp_path)
    entry = SuiteEntry("BTC", "BTC/USDT:USDT", "2025-01-01", "2025-10-01")
    baseline = run_suite((entry,), tmp_path, "binance", "4h")[0].result.equity_curve

    monkeypatch.setenv("RISK_PER_TRADE", "0.05")

    pd.testing.assert_series_equal(
        run_suite((entry,), tmp_path, "binance", "4h")[0].result.equity_curve, baseline
    )


def test_default_parameters_match_the_specification() -> None:
    assert RiskConfig().risk_per_trade == 0.0025
    assert RiskConfig().atr_stop_multiplier == 2.0
    assert BacktestConfig().friction_rate == 0.0010
    assert BacktestConfig().atr_period == 14


def test_robustness_suite_covers_the_requested_datasets() -> None:
    assert [(entry.symbol, entry.since) for entry in ROBUSTNESS_SUITE] == [
        ("BTC/USDT:USDT", "2020-01-01"),
        ("BTC/USDT:USDT", "2024-11-03"),
        ("ETH/USDT:USDT", "2024-11-03"),
        ("SOL/USDT:USDT", "2024-11-03"),
    ]
    assert len({entry.until for entry in ROBUSTNESS_SUITE}) == 1


def test_yearly_results_are_independent_runs_per_calendar_year() -> None:
    frame = make_dummy_ohlc(days=800, timeframe="4h", seed=6)
    signals = generate_signals(frame)

    results = yearly_results(frame, signals, None)

    assert list(results) == [2025, 2026, 2027]
    assert all(result.equity_curve.iloc[0] == 10_000.0 for result in results.values())
    assert results[2026].equity_curve.index[0] == pd.Timestamp("2026-01-01", tz="UTC")
    assert results[2026].equity_curve.index[-1].year == 2026


def test_buy_and_hold_tracks_price_from_the_first_open() -> None:
    frame = make_frame([100.0, 110.0, 120.0])

    assert buy_and_hold_equity(frame, 10_000.0).iloc[-1] == pytest.approx(12_000.0)
    assert buy_and_hold_equity(frame, 10_000.0).iloc[0] == pytest.approx(10_000.0)


def daily_curve(values: list[float], start: str = "2025-01-01") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D", tz="UTC"))


def test_shared_equity_sums_profit_and_loss_on_one_account() -> None:
    first = daily_curve([10_000.0, 10_100.0, 10_200.0])
    second = daily_curve([10_000.0, 9_900.0, 10_050.0])

    shared = shared_account_equity([first, second], 10_000.0)

    assert shared.tolist() == [10_000.0, 10_000.0, 10_250.0]


def test_shared_equity_is_flat_before_listing_and_after_delisting() -> None:
    delisted = daily_curve([10_000.0, 9_000.0])
    late_listing = daily_curve([10_000.0, 10_500.0], start="2025-01-03")

    shared = shared_account_equity([delisted, late_listing], 10_000.0)

    assert shared.tolist() == [10_000.0, 9_000.0, 9_000.0, 9_500.0]


def test_peak_gross_exposure_adds_overlapping_positions() -> None:
    frame = make_frame([100.0] * 9)
    first = run_backtest(frame, make_signals(frame, [0, 0, 1, 1, 1, 0, 0, 0, 0]), RISK, CONFIG)
    second = run_backtest(frame, make_signals(frame, [0, 0, 0, 1, 1, 1, 0, 0, 0]), RISK, CONFIG)

    # Each position is 25 units at 100, and the two overlap between bars 4 and 6.
    assert peak_gross_exposure(first.trades + second.trades, 10_000.0) == pytest.approx(0.5)


def test_positions_closing_and_opening_at_the_same_time_do_not_overlap() -> None:
    frame = make_frame([100.0] * 8)
    trades = run_backtest(frame, make_signals(frame, [0, 0, 1, -1, -1, 0, 0, 0]), RISK, CONFIG).trades

    assert len(trades) == 2
    assert peak_gross_exposure(trades, 10_000.0) == pytest.approx(0.25)


def make_metrics(profit_factor: float, max_drawdown: float) -> Metrics:
    return Metrics(
        cagr=0.05, sharpe=1.0, max_drawdown=max_drawdown, profit_factor=profit_factor, win_rate=0.3
    )


def test_basket_passes_only_when_both_criteria_are_met() -> None:
    verdict = evaluate_go_no_go(make_metrics(1.21, 0.09))

    assert verdict.passed
    assert verdict.failures == ()


@pytest.mark.parametrize(
    ("profit_factor", "max_drawdown", "expected_failures"),
    [
        (1.2, 0.05, 1),
        (1.1, 0.05, 1),
        (1.5, 0.10, 1),
        (1.5, 0.20, 1),
        (1.0, 0.20, 2),
        (math.nan, 0.05, 1),
        (1.5, math.nan, 1),
    ],
)
def test_basket_fails_at_or_beyond_the_limits(
    profit_factor: float, max_drawdown: float, expected_failures: int
) -> None:
    verdict = evaluate_go_no_go(make_metrics(profit_factor, max_drawdown))

    assert not verdict.passed
    assert len(verdict.failures) == expected_failures


def small_basket(data_dir: Path) -> tuple[SuiteEntry, ...]:
    cached_market(data_dir, "BTC/USDT:USDT")
    cached_market(data_dir, "ETH/USDT:USDT")
    return (
        SuiteEntry("BTC", "BTC/USDT:USDT", "2025-01-01", "2025-10-01"),
        SuiteEntry("ETH", "ETH/USDT:USDT", "2025-01-01", "2025-10-01"),
    )


def test_basket_metrics_pool_every_trade_and_use_the_shared_account(tmp_path: Path) -> None:
    result = run_basket(small_basket(tmp_path), tmp_path, "binance", "4h")

    all_trades = [trade for row in result.rows for trade in row.result.trades]
    expected = compute_metrics(result.shared_equity, [trade.net_pnl for trade in all_trades])
    assert result.metrics == expected
    assert result.shared_equity.iloc[-1] == pytest.approx(
        10_000.0 + sum(trade.net_pnl for trade in all_trades)
    )


def test_basket_refuses_to_run_with_a_missing_asset(tmp_path: Path) -> None:
    entries = small_basket(tmp_path) + (
        SuiteEntry("SOL", "SOL/USDT:USDT", "2025-01-01", "2025-10-01"),
    )

    with pytest.raises(FileNotFoundError):
        run_basket(entries, tmp_path, "binance", "4h")


def test_basket_definition_includes_requested_and_delisted_assets() -> None:
    labels = [entry.label for entry in BASKET_SUITE]

    assert len(labels) == len(set(labels)) >= 15
    assert {"BTC", "ETH", "SOL", "ADA", "XRP", "AVAX", "LINK", "DOT", "BNB", "POL"} <= set(labels)
    assert {"FTT", "XEM", "ALPHA"} <= set(labels)
    assert {entry.since for entry in BASKET_SUITE} == {"2020-01-01"}
    assert len({entry.until for entry in BASKET_SUITE}) == 1


@pytest.mark.parametrize(("profit_factor", "banner"), [(1.5, "GO"), (1.0, "NO-GO")])
def test_basket_report_flags_the_verdict_clearly(
    tmp_path: Path, profit_factor: float, banner: str
) -> None:
    result = run_basket(small_basket(tmp_path), tmp_path, "binance", "4h")
    verdict = evaluate_go_no_go(make_metrics(profit_factor, 0.05))

    report = format_basket_report(replace(result, verdict=verdict))

    assert f"VERDICT: {banner}" in report
    assert "BTC" in report and "ETH" in report


@pytest.mark.parametrize(("profit_factor", "exit_code"), [(5.0, 0), (0.1, 1)])
def test_basket_command_exit_code_reflects_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profit_factor: float, exit_code: int
) -> None:
    entries = small_basket(tmp_path)
    monkeypatch.setattr(backtest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(backtest, "BASKET_SUITE", entries)
    monkeypatch.setattr(
        backtest,
        "evaluate_go_no_go",
        lambda _: GoNoGo(passed=exit_code == 0, failures=() if exit_code == 0 else ("failed",)),
    )
    monkeypatch.setattr("sys.argv", ["backtest", "--basket"])

    with pytest.raises(SystemExit) as raised:
        backtest.main()

    assert raised.value.code == exit_code
