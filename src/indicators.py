"""Pure technical indicators. Every value depends only on the current and earlier rows."""

import numpy as np
import pandas as pd


def _require_positive_period(period: int) -> None:
    if period <= 0:
        raise ValueError(f"period must be positive, got {period}")


def _seeded_average(values: pd.Series, period: int, alpha: float) -> pd.Series:
    """Exponential average seeded with the SMA of the first `period` values."""
    raw = values.to_numpy(dtype=float)
    averages = np.full(len(raw), np.nan)
    if len(raw) >= period:
        averages[period - 1] = raw[:period].mean()
        for index in range(period, len(raw)):
            averages[index] = alpha * raw[index] + (1 - alpha) * averages[index - 1]
    return pd.Series(averages, index=values.index, name=values.name)


def sma(close: pd.Series, period: int) -> pd.Series:
    _require_positive_period(period)
    return close.rolling(window=period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    _require_positive_period(period)
    return _seeded_average(close, period, alpha=2 / (period + 1))


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI. Undefined (NaN) when price has not moved over the averaging window."""
    _require_positive_period(period)
    delta = close.diff().iloc[1:]
    average_gain = _seeded_average(delta.clip(lower=0), period, alpha=1 / period)
    average_loss = _seeded_average(-delta.clip(upper=0), period, alpha=1 / period)
    total_movement = average_gain + average_loss
    strength = average_gain.where(total_movement > 0) / total_movement.where(total_movement > 0)
    return (100 * strength).reindex(close.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Wilder ATR, using the previous close so that gaps count towards the range."""
    _require_positive_period(period)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    return _seeded_average(true_range, period, alpha=1 / period)


def prior_highest(values: pd.Series, period: int) -> pd.Series:
    """Highest value of the `period` bars before the current one."""
    _require_positive_period(period)
    return values.rolling(window=period, min_periods=period).max().shift(1)


def prior_lowest(values: pd.Series, period: int) -> pd.Series:
    """Lowest value of the `period` bars before the current one."""
    _require_positive_period(period)
    return values.rolling(window=period, min_periods=period).min().shift(1)
