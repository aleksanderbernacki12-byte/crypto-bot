"""Signal generation: a Donchian breakout filtered by the EMA trend, with a Donchian exit."""

from enum import IntEnum

import numpy as np
import pandas as pd

from src.indicators import ema, prior_highest, prior_lowest


class Signal(IntEnum):
    HOLD = 0
    LONG = 1
    SHORT = -1
    EXIT = 2
    EXIT_LONG = 3
    EXIT_SHORT = -3


def generate_signals(
    ohlc: pd.DataFrame,
    breakout_period: int = 20,
    exit_period: int = 10,
    ema_fast_period: int = 50,
    ema_slow_period: int = 200,
) -> pd.Series:
    """Return one signal per bar, computed from data available at that bar's close."""
    close = ohlc["close"]
    ema_fast = ema(close, ema_fast_period)
    ema_slow = ema(close, ema_slow_period)

    is_long = (close > prior_highest(ohlc["high"], breakout_period)) & (ema_fast > ema_slow)
    is_short = (close < prior_lowest(ohlc["low"], breakout_period)) & (ema_fast < ema_slow)
    exits_long = close < prior_lowest(ohlc["low"], exit_period)
    exits_short = close > prior_highest(ohlc["high"], exit_period)
    # An entry comes first because it also closes the opposite position when it executes.
    values = np.select(
        [is_long, is_short, exits_long, exits_short],
        [Signal.LONG, Signal.SHORT, Signal.EXIT_LONG, Signal.EXIT_SHORT],
        default=Signal.HOLD,
    )
    return pd.Series(values, index=ohlc.index, name="signal", dtype=int)
