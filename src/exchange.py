"""CCXT wrapper with rate limiting, retries, sandbox support and an OHLCV history cache."""

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import ccxt
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
UNIX_EPOCH = pd.Timestamp(0, unit="s", tz="UTC")


class OhlcvSource(Protocol):
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int) -> list[list[float]]: ...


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


def _fetch_page_with_retries(
    exchange: OhlcvSource,
    symbol: str,
    timeframe: str,
    since: int,
    page_limit: int,
    max_retries: int,
    sleep: Callable[[float], None],
) -> list[list[float]]:
    for attempt in range(max_retries + 1):
        try:
            return exchange.fetch_ohlcv(symbol, timeframe, since, page_limit)
        except ccxt.NetworkError as error:
            if attempt == max_retries:
                raise
            delay = 2.0**attempt
            logger.warning("OHLCV fetch failed (%s), retrying in %.0fs", error, delay)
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
        page = _fetch_page_with_retries(
            exchange, symbol, timeframe, since, page_limit, max_retries, sleep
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


def find_missing_bars(frame: pd.DataFrame, timeframe: str) -> list[pd.Timestamp]:
    expected = pd.date_range(frame.index[0], frame.index[-1], freq=pd.Timedelta(timeframe))
    return list(expected.difference(frame.index))


def history_path(data_dir: Path, exchange_id: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "-").replace(":", "-")
    return data_dir / f"{exchange_id}_{safe_symbol}_{timeframe}.csv"


def save_ohlcv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = frame.copy()
    output.index = pd.Index((frame.index - UNIX_EPOCH) // pd.Timedelta(milliseconds=1), name="timestamp")
    # Writing beside the target and renaming keeps an interrupted download from corrupting the cache.
    temporary_path = path.with_name(f"{path.name}.tmp")
    output.to_csv(temporary_path)
    temporary_path.replace(path)


def load_ohlcv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="timestamp")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, unit="ms", utc=True), name="timestamp")
    return frame.astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OHLCV history to the local cache.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--days", type=int, default=730)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    exchange = create_exchange(arguments.exchange)
    until_ms = int(exchange.milliseconds())
    since_ms = until_ms - arguments.days * 86_400_000
    frame = fetch_ohlcv_history(exchange, arguments.symbol, arguments.timeframe, since_ms, until_ms)
    if frame.empty:
        raise SystemExit(f"no candles returned for {arguments.symbol}")

    path = history_path(DATA_DIR, arguments.exchange, arguments.symbol, arguments.timeframe)
    save_ohlcv(frame, path)
    print(f"Saved {len(frame)} candles to {path}")
    print(f"Range: {frame.index[0]} to {frame.index[-1]}")
    print(f"Missing bars: {len(find_missing_bars(frame, arguments.timeframe))}")


if __name__ == "__main__":
    main()
