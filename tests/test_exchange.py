from pathlib import Path

import ccxt
import pandas as pd
import pytest

from src.exchange import (
    create_exchange,
    fetch_funding_history,
    fetch_ohlcv_history,
    find_missing_bars,
    history_path,
    load_funding,
    load_ohlcv,
    require_perpetual,
    resolve_since_ms,
    save_funding,
    save_ohlcv,
)

HOUR_MS = 3_600_000
BAR_MS = 4 * HOUR_MS
START_MS = 1_700_000_000_000 - 1_700_000_000_000 % BAR_MS


def candle(timestamp: int, price: float = 100.0) -> list[float]:
    return [timestamp, price, price + 1, price - 1, price, 5.0]


class FakeExchange:
    """Serves candles like a real venue: at most `limit` from `since`, plus scripted failures."""

    def __init__(self, candles: list[list[float]], failures: list[Exception] | None = None) -> None:
        self.candles = candles
        self.failures = failures or []
        self.calls: list[tuple[int, int]] = []

    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]:
        self.calls.append((since, limit))
        if self.failures:
            raise self.failures.pop(0)
        return [row for row in self.candles if row[0] >= since][:limit]

    def fetch_funding_rate_history(self, symbol: str, since: int, limit: int) -> list[dict[str, float]]:
        self.calls.append((since, limit))
        if self.failures:
            raise self.failures.pop(0)
        events = [{"timestamp": row[0], "fundingRate": row[1]} for row in self.candles]
        return [event for event in events if event["timestamp"] >= since][:limit]


def bars(count: int) -> list[list[float]]:
    return [candle(START_MS + index * BAR_MS) for index in range(count)]


def fetch(exchange: FakeExchange, *, end_bars: int = 1_000, **kwargs: int) -> pd.DataFrame:
    return fetch_ohlcv_history(
        exchange,
        "BTC/USDT",
        "4h",
        since_ms=START_MS,
        until_ms=START_MS + end_bars * BAR_MS,
        sleep=lambda _: None,
        **kwargs,
    )


def test_history_is_collected_across_pages_without_gaps_or_duplicates() -> None:
    exchange = FakeExchange(bars(25))

    frame = fetch(exchange, end_bars=25, page_limit=10)

    assert len(frame) == 25
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert len(exchange.calls) >= 3
    assert all(limit == 10 for _, limit in exchange.calls)


def test_each_page_starts_after_the_previous_one() -> None:
    exchange = FakeExchange(bars(25))

    fetch(exchange, end_bars=25, page_limit=10)

    assert [since for since, _ in exchange.calls[:3]] == [
        START_MS,
        START_MS + 10 * BAR_MS,
        START_MS + 20 * BAR_MS,
    ]


def test_exchange_returning_fewer_rows_than_limit_does_not_end_pagination_early() -> None:
    class SmallPages(FakeExchange):
        def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]:
            return super().fetch_ohlcv(symbol, timeframe, since, 3)

    assert len(fetch(SmallPages(bars(10)), end_bars=10, page_limit=10)) == 10


def test_candle_still_forming_at_the_end_time_is_dropped() -> None:
    # The page straddles the end time, so the exchange really does return the forming candle.
    until_ms = START_MS + 10 * BAR_MS + HOUR_MS

    frame = fetch_ohlcv_history(
        FakeExchange(bars(14)), "BTC/USDT", "4h", START_MS, until_ms, page_limit=7
    )

    assert len(frame) == 10
    assert frame.index[-1] == pd.Timestamp(START_MS + 9 * BAR_MS, unit="ms", tz="UTC")


def test_stalled_exchange_cannot_cause_an_endless_loop() -> None:
    class Stalled(FakeExchange):
        def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]:
            return [candle(START_MS)]

    with pytest.raises(ValueError):
        fetch(Stalled([]), end_bars=10, page_limit=5)


@pytest.mark.parametrize(
    "failure",
    [ccxt.NetworkError("down"), ccxt.RateLimitExceeded("slow"), ccxt.RequestTimeout("timeout")],
)
def test_transient_errors_are_retried(failure: Exception) -> None:
    exchange = FakeExchange(bars(5), failures=[failure, failure])

    assert len(fetch(exchange, end_bars=5, page_limit=10)) == 5


def test_retry_backoff_grows_exponentially() -> None:
    exchange = FakeExchange(bars(2), failures=[ccxt.NetworkError("down")] * 3)
    delays: list[float] = []

    fetch_ohlcv_history(
        exchange, "BTC/USDT", "4h", START_MS, START_MS + 2 * BAR_MS, sleep=delays.append
    )

    assert delays == [1.0, 2.0, 4.0]


def test_retries_are_bounded() -> None:
    exchange = FakeExchange(bars(5), failures=[ccxt.NetworkError("down")] * 10)

    with pytest.raises(ccxt.NetworkError):
        fetch(exchange, end_bars=5, max_retries=3)
    assert len(exchange.calls) == 4


def test_permanent_errors_are_not_retried() -> None:
    exchange = FakeExchange(bars(5), failures=[ccxt.BadSymbol("nope")])

    with pytest.raises(ccxt.BadSymbol):
        fetch(exchange, end_bars=5)
    assert len(exchange.calls) == 1


@pytest.mark.parametrize(
    "bad_candle",
    [
        [START_MS, 0.0, 1.0, 0.0, 1.0, 5.0],
        [START_MS, 100.0, 99.0, 98.0, 100.0, 5.0],
        [START_MS, 100.0, 101.0, 100.5, 100.0, 5.0],
    ],
)
def test_corrupt_candles_are_rejected(bad_candle: list[float]) -> None:
    with pytest.raises(ValueError):
        fetch(FakeExchange([bad_candle]), end_bars=1)


def test_missing_bars_are_detected() -> None:
    rows = bars(6)
    del rows[2:4]
    frame = fetch(FakeExchange(rows), end_bars=6)

    assert find_missing_bars(frame, "4h") == [
        pd.Timestamp(START_MS + 2 * BAR_MS, unit="ms", tz="UTC"),
        pd.Timestamp(START_MS + 3 * BAR_MS, unit="ms", tz="UTC"),
    ]


def test_saved_history_loads_back_identically(tmp_path: Path) -> None:
    frame = fetch(FakeExchange(bars(5)), end_bars=5)
    path = tmp_path / "data" / "history.csv"

    save_ohlcv(frame, path)

    pd.testing.assert_frame_equal(load_ohlcv(path), frame, check_exact=True, check_freq=False)
    assert [entry.name for entry in path.parent.iterdir()] == ["history.csv"]


def test_history_path_is_safe_for_any_symbol() -> None:
    path = history_path(Path("data"), "binance", "BTC/USDC:USDC", "4h")
    assert path == Path("data/binance_BTC-USDC-USDC_4h.csv")


def test_unknown_exchange_is_rejected() -> None:
    with pytest.raises(ValueError):
        create_exchange("not-a-real-exchange")


def test_exchange_is_created_with_rate_limiting_enabled() -> None:
    assert create_exchange("binance").enableRateLimit is True


EIGHT_HOURS_MS = 8 * HOUR_MS


def funding_rows(count: int) -> list[list[float]]:
    # Real venues stamp funding a few milliseconds late, so the rows carry that jitter too.
    return [[START_MS + index * EIGHT_HOURS_MS + index % 3, 0.0001 * (index + 1)] for index in range(count)]


def fetch_funding(exchange: FakeExchange, count: int, **kwargs: int) -> pd.Series:
    return fetch_funding_history(
        exchange,
        "BTC/USDT:USDT",
        START_MS,
        START_MS + count * EIGHT_HOURS_MS,
        sleep=lambda _: None,
        **kwargs,
    )


def test_funding_history_is_collected_across_pages() -> None:
    rates = fetch_funding(FakeExchange(funding_rows(25)), 25, page_limit=10)

    assert len(rates) == 25
    assert rates.index.is_unique and rates.index.is_monotonic_increasing
    assert rates.iloc[0] == pytest.approx(0.0001)
    assert rates.iloc[-1] == pytest.approx(0.0025)


def test_funding_after_the_end_time_is_dropped() -> None:
    assert len(fetch_funding(FakeExchange(funding_rows(10)), 4, page_limit=7)) == 4


def test_funding_download_retries_transient_errors() -> None:
    exchange = FakeExchange(funding_rows(3), failures=[ccxt.NetworkError("down")])
    assert len(fetch_funding(exchange, 3)) == 3


def test_stalled_funding_source_cannot_cause_an_endless_loop() -> None:
    class Stalled(FakeExchange):
        def fetch_funding_rate_history(self, symbol: str, since: int, limit: int) -> list[dict[str, float]]:
            return [{"timestamp": START_MS, "fundingRate": 0.0001}]

    with pytest.raises(ValueError):
        fetch_funding(Stalled([]), 5)


def test_saved_funding_loads_back_identically(tmp_path: Path) -> None:
    rates = fetch_funding(FakeExchange(funding_rows(5)), 5)
    path = tmp_path / "funding.csv"

    save_funding(rates, path)

    pd.testing.assert_series_equal(load_funding(path), rates, check_exact=True, check_freq=False)


class FakeMarkets:
    def __init__(self, is_swap: bool) -> None:
        self.is_swap = is_swap

    def load_markets(self) -> dict[str, object]:
        return {}

    def market(self, symbol: str) -> dict[str, object]:
        return {"swap": self.is_swap}


def test_perpetual_market_is_accepted() -> None:
    require_perpetual(FakeMarkets(is_swap=True), "BTC/USDT:USDT")


def test_spot_market_is_rejected_for_perpetual_history() -> None:
    with pytest.raises(ValueError):
        require_perpetual(FakeMarkets(is_swap=False), "BTC/USDT")


def test_explicit_start_date_is_used_as_utc_midnight() -> None:
    assert resolve_since_ms("2020-01-01", days=730, now_ms=1_800_000_000_000) == 1_577_836_800_000


def test_without_a_start_date_the_window_counts_back_from_now() -> None:
    now_ms = 1_800_000_000_000
    assert resolve_since_ms(None, days=2, now_ms=now_ms) == now_ms - 2 * 86_400_000
