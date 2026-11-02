import numpy as np
import pandas as pd
import pytest

from src.backtest import make_dummy_ohlc
from src.strategy import Signal, generate_signals

# Short periods keep the hand-built price paths below readable.
FAST_PARAMS = {"breakout_period": 3, "exit_period": 2, "ema_fast_period": 5, "ema_slow_period": 20}


def make_frame(closes: list[float]) -> pd.DataFrame:
    close = np.array(closes, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close + 0.5, "low": close - 0.5, "close": close},
        index=pd.date_range("2025-01-01", periods=len(closes), freq="4h", tz="UTC"),
    )


def rising(bars: int = 60) -> list[float]:
    return [100.0 + index for index in range(bars)]


def falling(bars: int = 60) -> list[float]:
    return [200.0 - index for index in range(bars)]


def test_long_needs_breakout_above_prior_high_in_an_uptrend() -> None:
    assert generate_signals(make_frame(rising()), **FAST_PARAMS).iloc[-1] == Signal.LONG


def test_short_needs_breakdown_below_prior_low_in_a_downtrend() -> None:
    assert generate_signals(make_frame(falling()), **FAST_PARAMS).iloc[-1] == Signal.SHORT


def test_upside_breakout_in_a_downtrend_is_not_a_long() -> None:
    closes = falling()
    closes.append(closes[-1] + 5.0)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] > frame["high"].iloc[-4:-1].max()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.EXIT_SHORT


def test_downside_breakout_in_an_uptrend_is_not_a_short() -> None:
    closes = rising()
    closes.append(closes[-1] - 5.0)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] < frame["low"].iloc[-4:-1].min()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.EXIT_LONG


def test_uptrend_without_a_breakout_holds() -> None:
    closes = rising()
    closes.append(closes[-1] - 0.25)

    assert generate_signals(make_frame(closes), **FAST_PARAMS).iloc[-1] == Signal.HOLD


def test_close_exactly_at_the_prior_high_is_not_a_breakout() -> None:
    closes = rising()
    closes.append(closes[-1] + 0.5)

    assert generate_signals(make_frame(closes), **FAST_PARAMS).iloc[-1] == Signal.HOLD


def test_bar_with_its_own_extreme_can_still_break_out() -> None:
    # The current bar's high is above its close, so the channel must exclude the current bar.
    frame = make_frame(rising())

    assert frame["high"].iloc[-1] > frame["close"].iloc[-1]
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.LONG


def test_no_signal_before_the_slow_ema_is_ready() -> None:
    signals = generate_signals(make_frame(rising(250)))

    assert not signals.iloc[:199].isin([Signal.LONG, Signal.SHORT]).any()
    assert signals.iloc[199] == Signal.LONG


def test_default_periods_match_the_specification() -> None:
    frame = make_dummy_ohlc(days=200, timeframe="4h", seed=2)
    explicit = generate_signals(frame, breakout_period=20, ema_fast_period=50, ema_slow_period=200)

    pd.testing.assert_series_equal(generate_signals(frame), explicit)


def test_signals_only_use_past_and_current_bars() -> None:
    frame = make_dummy_ohlc(days=200, timeframe="4h", seed=4)
    full = generate_signals(frame)

    for cutoff in (300, 700, 1100):
        pd.testing.assert_series_equal(generate_signals(frame.iloc[:cutoff]), full.iloc[:cutoff])


def test_future_price_shock_does_not_change_past_signals() -> None:
    frame = make_dummy_ohlc(days=200, timeframe="4h", seed=4)
    shocked = frame.copy()
    shocked.iloc[800:, :] = shocked.iloc[800:, :] * 3

    pd.testing.assert_series_equal(
        generate_signals(frame).iloc[:800], generate_signals(shocked).iloc[:800]
    )


def test_close_below_the_prior_low_exits_a_long() -> None:
    closes = rising()
    closes.append(closes[-1] - 1.75)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] < frame["low"].iloc[-3:-1].min()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.EXIT_LONG


def test_close_above_the_prior_high_exits_a_short() -> None:
    closes = falling()
    closes.append(closes[-1] + 1.75)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] > frame["high"].iloc[-3:-1].max()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.EXIT_SHORT


def test_close_exactly_at_the_prior_low_does_not_exit() -> None:
    closes = rising()
    closes.append(closes[-1] - 1.5)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] == frame["low"].iloc[-3:-1].min()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.HOLD


def test_exit_channel_uses_the_exit_period_not_the_entry_period() -> None:
    # Below the 2-bar low but above the 3-bar low, so only the exit rule can fire.
    closes = rising()
    closes.append(closes[-1] - 1.75)
    frame = make_frame(closes)

    assert frame["close"].iloc[-1] > frame["low"].iloc[-4:-1].min()
    assert generate_signals(frame, **FAST_PARAMS).iloc[-1] == Signal.EXIT_LONG


def test_entry_signal_takes_priority_over_the_exit_it_implies() -> None:
    # Breaking the 20-bar low also breaks the 10-bar low, and a short entry must not be lost.
    assert generate_signals(make_frame(falling()), **FAST_PARAMS).iloc[-1] == Signal.SHORT
    assert generate_signals(make_frame(rising()), **FAST_PARAMS).iloc[-1] == Signal.LONG


def test_default_exit_period_is_ten_bars() -> None:
    frame = make_dummy_ohlc(days=200, timeframe="4h", seed=2)

    pd.testing.assert_series_equal(generate_signals(frame), generate_signals(frame, exit_period=10))
    assert not generate_signals(frame).equals(generate_signals(frame, exit_period=5))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_output_contains_only_strategy_signals(seed: int) -> None:
    signals = generate_signals(make_dummy_ohlc(days=300, timeframe="4h", seed=seed))

    assert set(np.unique(signals)) <= {
        Signal.HOLD,
        Signal.LONG,
        Signal.SHORT,
        Signal.EXIT_LONG,
        Signal.EXIT_SHORT,
    }
