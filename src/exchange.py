"""CCXT wrapper with rate limiting, retries, sandbox support and an OHLCV history cache."""

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

import ccxt
import pandas as pd

logger = logging.getLogger(__name__)

T = TypeVar("T")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PERPETUAL_SYMBOL = "BTC/USDT:USDT"
BASKET_START = "2020-01-01"
# Fixed before any basket result was seen. FTT, XEM and ALPHA are delisted and stay in on purpose,
# because a basket of survivors alone would flatter the strategy.
BASKET_SYMBOLS = tuple(
    f"{coin}/USDT:USDT"
    for coin in (
        "BTC", "ETH", "SOL", "ADA", "XRP", "AVAX", "LINK", "DOT", "BNB", "POL",
        "LTC", "DOGE", "ATOM", "FIL", "UNI", "FTT", "XEM", "ALPHA",
    )
)
FUNDING_FILE_LABEL = "funding"
OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
UNIX_EPOCH = pd.Timestamp(0, unit="s", tz="UTC")


class OhlcvSource(Protocol):
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]: ...


class FundingSource(Protocol):
    def fetch_funding_rate_history(
        self, symbol: str, since: int, limit: int
    ) -> list[dict[str, Any]]: ...


class MarketSource(Protocol):
    def load_markets(self) -> Any: ...

    def market(self, symbol: str) -> Any: ...


def create_exchange(
    exchange_id: str,
    api_key: str | None = None,
    api_secret: str | None = None,
    sandbox: bool = False,
) -> Any:
    if exchange_id not in ccxt.exchanges:
        raise ValueError(f"unknown exchange: {exchange_id}")
    options: dict[str, Any] = {"enableRateLimit": True}
    if api_key and api_secret:
        options |= {"apiKey": api_key, "secret": api_secret}
    exchange = getattr(ccxt, exchange_id)(options)
    if sandbox:
        exchange.set_sandbox_mode(True)
    return exchange


def require_perpetual(exchange: MarketSource, symbol: str) -> None:
    exchange.load_markets()
    if not exchange.market(symbol).get("swap"):
        raise ValueError(f"{symbol} is not a perpetual futures market")


def _call_with_retries(
    fetch_page: Callable[[], T],
    max_retries: int,
    sleep: Callable[[float], None],
) -> T:
    for attempt in range(max_retries + 1):
        try:
            return fetch_page()
        except ccxt.NetworkError as error:
            if attempt == max_retries:
                raise
            delay = 2.0**attempt
            logger.warning("Exchange request failed (%s), retrying in %.0fs", error, delay)
            sleep(delay)
    raise AssertionError("unreachable: the final attempt returns or raises")


def _candles_to_frame(candles: list[list[float]]) -> pd.DataFrame:
    frame = pd.DataFrame(candles, columns=OHLCV_COLUMNS)
    frame.index = pd.DatetimeIndex(
        pd.to_datetime(frame.pop("timestamp").astype("int64"), unit="ms", utc=True), name="timestamp"
    )
    frame = frame.astype(float)

    prices = frame[["open", "high", "low", "close"]]
    is_corrupt = (
        prices.isna().any(axis=1)
        | (prices <= 0).any(axis=1)
        | (frame["high"] < prices.max(axis=1))
        | (frame["low"] > prices.min(axis=1))
    )
    if is_corrupt.any():
        raise ValueError(f"corrupt candles from exchange, first at {frame.index[is_corrupt][0]}")
    return frame


def fetch_ohlcv_history(
    exchange: OhlcvSource,
    symbol: str,
    timeframe: str,
    since_ms: int,
    until_ms: int,
    page_limit: int = 1000,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Download all closed candles in [since_ms, until_ms), one exchange page at a time."""
    bar_ms = int(ccxt.Exchange.parse_timeframe(timeframe)) * 1000
    candles_by_time: dict[int, list[float]] = {}
    since = since_ms

    # Only an empty page ends the loop: venues may cap pages below the requested limit.
    while since < until_ms:
        page_start = since
        page = _call_with_retries(
            lambda: exchange.fetch_ohlcv(symbol, timeframe, page_start, page_limit),
            max_retries,
            sleep,
        )
        if not page:
            break
        last_time = int(page[-1][0])
        if last_time < since:
            raise ValueError(f"exchange returned no new candles after {since}")
        for candle in page:
            open_time = int(candle[0])
            # A candle ending after until_ms is still forming, and using it would leak the future.
            if since_ms <= open_time and open_time + bar_ms <= until_ms:
                candles_by_time[open_time] = candle
        since = last_time + bar_ms

    return _candles_to_frame([candles_by_time[key] for key in sorted(candles_by_time)])


def fetch_funding_history(
    exchange: FundingSource,
    symbol: str,
    since_ms: int,
    until_ms: int,
    page_limit: int = 1000,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.Series:
    """Download all funding rates in [since_ms, until_ms), one exchange page at a time."""
    rates_by_time: dict[int, float] = {}
    since = since_ms

    while since < until_ms:
        page_start = since
        page = _call_with_retries(
            lambda: exchange.fetch_funding_rate_history(symbol, page_start, page_limit),
            max_retries,
            sleep,
        )
        if not page:
            break
        last_time = int(page[-1]["timestamp"])
        if last_time < since:
            raise ValueError(f"exchange returned no new funding rates after {since}")
        for event in page:
            event_time = int(event["timestamp"])
            if since_ms <= event_time < until_ms:
                rates_by_time[event_time] = float(event["fundingRate"])
        since = last_time + 1

    times = sorted(rates_by_time)
    return pd.Series(
        [rates_by_time[time_ms] for time_ms in times],
        index=pd.DatetimeIndex(pd.to_datetime(times, unit="ms", utc=True), name="timestamp"),
        name="funding_rate",
        dtype=float,
    )


def find_missing_bars(frame: pd.DataFrame, timeframe: str) -> list[pd.Timestamp]:
    expected = pd.date_range(frame.index[0], frame.index[-1], freq=pd.Timedelta(timeframe))
    return list(expected.difference(frame.index))


def _epoch_milliseconds(index: pd.Index) -> pd.Index:
    return pd.Index((index - UNIX_EPOCH) // pd.Timedelta(milliseconds=1), name="timestamp")


def history_path(data_dir: Path, exchange_id: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "-").replace(":", "-")
    return data_dir / f"{exchange_id}_{safe_symbol}_{timeframe}.csv"


def save_ohlcv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    output.index = _epoch_milliseconds(frame.index)
    # Writing beside the target and renaming keeps an interrupted download from corrupting the cache.
    temporary_path = path.with_name(f"{path.name}.tmp")
    output.to_csv(temporary_path)
    temporary_path.replace(path)


def load_ohlcv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="timestamp")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, unit="ms", utc=True), name="timestamp")
    return frame.astype(float)


def save_funding(rates: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = rates.copy()
    output.index = _epoch_milliseconds(rates.index)
    temporary_path = path.with_name(f"{path.name}.tmp")
    output.to_csv(temporary_path)
    temporary_path.replace(path)


def load_funding(path: Path) -> pd.Series:
    rates = pd.read_csv(path, index_col="timestamp")["funding_rate"].astype(float)
    rates.index = pd.DatetimeIndex(pd.to_datetime(rates.index, unit="ms", utc=True), name="timestamp")
    return rates


def resolve_since_ms(since: str | None, days: int, now_ms: int) -> int:
    if since is None:
        return now_ms - days * 86_400_000
    return int((pd.Timestamp(since, tz="UTC") - UNIX_EPOCH) / pd.Timedelta(milliseconds=1))


def download_market(
    exchange: Any, exchange_id: str, symbol: str, timeframe: str, since_ms: int, until_ms: int
) -> None:
    require_perpetual(exchange, symbol)
    frame = fetch_ohlcv_history(exchange, symbol, timeframe, since_ms, until_ms)
    if frame.empty:
        raise SystemExit(f"no candles returned for {symbol}")
    path = history_path(DATA_DIR, exchange_id, symbol, timeframe)
    save_ohlcv(frame, path)
    print(f"{symbol}: saved {len(frame)} candles to {path}")
    print(f"  range: {frame.index[0]} to {frame.index[-1]}")
    print(f"  missing bars: {len(find_missing_bars(frame, timeframe))}")

    rates = fetch_funding_history(exchange, symbol, since_ms, until_ms)
    if rates.empty:
        raise SystemExit(f"no funding rates returned for {symbol}")
    funding_file = history_path(DATA_DIR, exchange_id, symbol, FUNDING_FILE_LABEL)
    save_funding(rates, funding_file)
    print(f"  saved {len(rates)} funding rates to {funding_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download perpetual futures OHLCV and funding history to the local cache."
    )
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default=DEFAULT_PERPETUAL_SYMBOL)
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--since", help="start date, e.g. 2020-01-01; overrides --days")
    parser.add_argument("--basket", action="store_true", help="download every basket market")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    exchange = create_exchange(arguments.exchange)
    until_ms = int(exchange.milliseconds())
    if arguments.basket:
        since_ms = resolve_since_ms(BASKET_START, arguments.days, until_ms)
        for symbol in BASKET_SYMBOLS:
            download_market(
                exchange, arguments.exchange, symbol, arguments.timeframe, since_ms, until_ms
            )
        return
    since_ms = resolve_since_ms(arguments.since, arguments.days, until_ms)
    download_market(
        exchange, arguments.exchange, arguments.symbol, arguments.timeframe, since_ms, until_ms
    )


if __name__ == "__main__":
    main()
