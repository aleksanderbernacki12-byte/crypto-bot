import numpy as np
import pandas as pd
import pytest

from src.indicators import atr, ema, prior_highest, prior_lowest, rsi, sma


def make_ohlc(rows: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, rows)))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = rng.uniform(0.001, 0.02, rows) * close
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
        }
    )


INDICATORS = {
    "sma": lambda frame: sma(frame["close"], 20),
    "ema": lambda frame: ema(frame["close"], 20),
    "rsi": lambda frame: rsi(frame["close"], 14),
    "atr": lambda frame: atr(frame["high"], frame["low"], frame["close"], 14),
    "prior_highest": lambda frame: prior_highest(frame["high"], 20),
    "prior_lowest": lambda frame: prior_lowest(frame["low"], 20),
}


@pytest.mark.parametrize("name", INDICATORS)
def test_appending_new_data_does_not_change_past_values(name: str) -> None:
    indicator = INDICATORS[name]
    full = make_ohlc()

    for cutoff in (50, 120, 299):
        truncated = indicator(full.iloc[:cutoff])
        recomputed = indicator(full).iloc[:cutoff]
        pd.testing.assert_series_equal(truncated, recomputed, check_exact=True)


@pytest.mark.parametrize("name", INDICATORS)
def test_future_price_shock_does_not_leak_backwards(name: str) -> None:
    indicator = INDICATORS[name]
    original = make_ohlc()
    shocked = original.copy()
    shocked.iloc[200:, :] = shocked.iloc[200:, :] * 10

    pd.testing.assert_series_equal(
        indicator(original).iloc[:200], indicator(shocked).iloc[:200], check_exact=True
    )
    assert not np.isclose(indicator(original).iloc[250], indicator(shocked).iloc[250])


def test_sma_matches_hand_calculation() -> None:
    result = sma(pd.Series([1.0, 2.0, 3.0, 4.0]), 2)
    assert result.isna().tolist() == [True, False, False, False]
    assert result.iloc[1:].tolist() == [1.5, 2.5, 3.5]


def test_ema_matches_hand_calculation() -> None:
    result = ema(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
    assert result.isna().tolist() == [True, True, False, False]
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[3] == pytest.approx(3.0)


def test_rsi_is_100_when_price_only_rises() -> None:
    result = rsi(pd.Series(np.arange(1.0, 31.0)), 14)
    assert result.iloc[:14].isna().all()
    assert (result.iloc[14:] == 100.0).all()


def test_rsi_is_0_when_price_only_falls() -> None:
    result = rsi(pd.Series(np.arange(30.0, 0.0, -1.0)), 14)
    assert (result.iloc[14:] == 0.0).all()


def test_rsi_is_undefined_when_price_is_flat() -> None:
    result = rsi(pd.Series(np.full(30, 5.0)), 14)
    assert result.isna().all()


def test_atr_uses_previous_close_for_gaps() -> None:
    high = pd.Series([10.0, 21.0, 22.0])
    low = pd.Series([9.0, 20.0, 21.0])
    close = pd.Series([10.0, 20.5, 21.5])

    result = atr(high, low, close, 2)

    # True ranges are 1, 11 and 1.5: the gap up must count against the prior close.
    assert result.isna().tolist() == [True, False, False]
    assert result.iloc[1] == pytest.approx(6.0)
    assert result.iloc[2] == pytest.approx(3.75)


def test_prior_highest_excludes_the_current_bar() -> None:
    result = prior_highest(pd.Series([1.0, 5.0, 2.0, 9.0, 3.0]), 2)
    assert result.isna().tolist() == [True, True, False, False, False]
    assert result.iloc[2:].tolist() == [5.0, 5.0, 9.0]


def test_prior_lowest_excludes_the_current_bar() -> None:
    result = prior_lowest(pd.Series([5.0, 1.0, 4.0, 0.5, 3.0]), 2)
    assert result.iloc[2:].tolist() == [1.0, 1.0, 0.5]


@pytest.mark.parametrize("period", [0, -1])
def test_indicators_reject_non_positive_period(period: int) -> None:
    series = pd.Series([1.0, 2.0, 3.0])
    for call in (
        lambda: sma(series, period),
        lambda: ema(series, period),
        lambda: rsi(series, period),
        lambda: atr(series, series, series, period),
        lambda: prior_highest(series, period),
        lambda: prior_lowest(series, period),
    ):
        with pytest.raises(ValueError):
            call()
