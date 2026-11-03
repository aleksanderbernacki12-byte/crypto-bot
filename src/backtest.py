"""Event-driven backtest engine. Signals act on the next bar open, so no future data is used."""

import argparse
import math
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BacktestConfig, RiskConfig, load_settings
from src.database import RiskStateStore
from src.exchange import (
    BASKET_START,
    BASKET_SYMBOLS,
    DATA_DIR,
    DEFAULT_PERPETUAL_SYMBOL,
    FUNDING_FILE_LABEL,
    find_missing_bars,
    history_path,
    load_funding,
    load_ohlcv,
)
from src.indicators import atr
from src.risk_manager import AccountState, RiskManager, Side
from src.strategy import Signal, generate_signals

REQUIRED_COLUMNS = ("open", "high", "low", "close")
DAYS_PER_YEAR = 365.25
DUMMY_ANNUAL_VOLATILITY = 0.60
DUMMY_START_PRICE = 50_000.0


@dataclass(frozen=True)
class Trade:
    side: Side
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    friction_paid: float
    funding_paid: float
    net_pnl: float
    exit_reason: str


@dataclass(frozen=True)
class Metrics:
    cagr: float
    sharpe: float
    max_drawdown: float
    profit_factor: float
    win_rate: float


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.Series
    trades: list[Trade]
    metrics: Metrics
    halt_reason: str | None
    rejected_entries: int
    daily_halts: int


@dataclass(frozen=True)
class SuiteEntry:
    label: str
    symbol: str
    since: str
    until: str


@dataclass(frozen=True)
class SuiteRow:
    label: str
    ohlc: pd.DataFrame
    funding_rates: pd.Series | None
    result: BacktestResult
    buy_and_hold: Metrics
    missing_bars: int


# Fixed dates keep results reproducible as the cache grows. The end is exclusive.
SUITE_END = "2026-11-02 20:00"
TWO_YEAR_START = "2024-11-03"
ROBUSTNESS_SUITE = (
    SuiteEntry("BTC 2020-2026", "BTC/USDT:USDT", "2020-01-01", SUITE_END),
    SuiteEntry("BTC 2 years", "BTC/USDT:USDT", TWO_YEAR_START, SUITE_END),
    SuiteEntry("ETH 2 years", "ETH/USDT:USDT", TWO_YEAR_START, SUITE_END),
    SuiteEntry("SOL 2 years", "SOL/USDT:USDT", TWO_YEAR_START, SUITE_END),
)


BASKET_SUITE = tuple(
    SuiteEntry(symbol.split("/")[0], symbol, BASKET_START, SUITE_END) for symbol in BASKET_SYMBOLS
)
MIN_BASKET_PROFIT_FACTOR = 1.2
MAX_BASKET_DRAWDOWN = 0.10


@dataclass(frozen=True)
class GoNoGo:
    passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BasketResult:
    rows: list[SuiteRow]
    shared_equity: pd.Series
    metrics: Metrics
    peak_exposure: float
    verdict: GoNoGo


@dataclass(frozen=True)
class PortfolioResult:
    equity_curve: pd.Series
    trades_by_market: dict[str, list[Trade]]
    metrics: Metrics
    halt_reason: str | None
    halt_time: pd.Timestamp | None
    rejected_entries: int
    scaled_entries: int
    daily_halts: int
    peak_exposure_at_open: float
    peak_exposure_at_close: float


@dataclass(frozen=True)
class PortfolioBasket:
    result: PortfolioResult
    verdict: GoNoGo


@dataclass
class _OpenPosition:
    side: Side
    entry_time: pd.Timestamp
    entry_price: float
    quantity: float
    stop_price: float
    friction_paid: float
    funding_paid: float = 0.0

    @property
    def direction(self) -> int:
        return 1 if self.side is Side.LONG else -1

    @property
    def closing_signals(self) -> tuple[Signal, ...]:
        if self.side is Side.LONG:
            return (Signal.EXIT, Signal.EXIT_LONG, Signal.SHORT)
        return (Signal.EXIT, Signal.EXIT_SHORT, Signal.LONG)

    def gross_pnl(self, price: float) -> float:
        return self.direction * self.quantity * (price - self.entry_price)

    def stop_fill(self, bar_open: float, high: float, low: float) -> float | None:
        # A gap through the stop fills at the open, which is worse than the stop price.
        if self.side is Side.LONG:
            return min(self.stop_price, bar_open) if low <= self.stop_price else None
        return max(self.stop_price, bar_open) if high >= self.stop_price else None


def _validate_inputs(ohlc: pd.DataFrame, signals: pd.Series) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in ohlc.columns]
    if missing:
        raise ValueError(f"OHLC data is missing columns: {missing}")
    if not isinstance(ohlc.index, pd.DatetimeIndex) or not ohlc.index.is_monotonic_increasing:
        raise ValueError("OHLC data needs an increasing DatetimeIndex")
    if not signals.index.equals(ohlc.index):
        raise ValueError("signals must share the OHLC index")
    if not signals.isin([signal.value for signal in Signal]).all():
        raise ValueError("signals must only contain Signal values")


def _funding_per_bar(funding_rates: pd.Series | None, index: pd.DatetimeIndex) -> np.ndarray:
    if funding_rates is None or funding_rates.empty or len(index) < 2:
        return np.zeros(len(index))
    # Exchanges stamp funding a few milliseconds late, so events are matched to their bar's start.
    bar_starts = pd.DatetimeIndex(funding_rates.index).floor(index[1] - index[0])
    return funding_rates.groupby(bar_starts).sum().reindex(index, fill_value=0.0).to_numpy(dtype=float)


def run_backtest(
    ohlc: pd.DataFrame,
    signals: pd.Series,
    risk_config: RiskConfig,
    config: BacktestConfig,
    funding_rates: pd.Series | None = None,
) -> BacktestResult:
    """Simulate `signals`, known after each bar close, through the risk engine."""
    _validate_inputs(ohlc, signals)
    # A simulated breach must never trip a persistent kill switch on disk.
    with closing(RiskStateStore(":memory:")) as state_store:
        return _simulate(ohlc, signals, RiskManager(risk_config, state_store), config, funding_rates)


def _simulate(
    ohlc: pd.DataFrame,
    signals: pd.Series,
    risk_manager: RiskManager,
    config: BacktestConfig,
    funding_rates: pd.Series | None,
) -> BacktestResult:
    atr_values = atr(ohlc["high"], ohlc["low"], ohlc["close"], config.atr_period).to_numpy()
    opens, highs, lows, closes = (ohlc[column].to_numpy(dtype=float) for column in REQUIRED_COLUMNS)
    bar_signals = signals.to_numpy()
    timestamps = ohlc.index
    funding_by_bar = _funding_per_bar(funding_rates, pd.DatetimeIndex(timestamps))

    cash = config.initial_capital
    position: _OpenPosition | None = None
    close_halt_reason: str | None = None
    rejected_entries = 0
    trades: list[Trade] = []
    equity_values: list[float] = []

    def close_position(open_position: _OpenPosition, index: int, price: float, reason: str) -> None:
        nonlocal cash
        exit_friction = open_position.quantity * price * config.friction_rate
        cash += open_position.gross_pnl(price) - exit_friction
        friction_paid = open_position.friction_paid + exit_friction
        trades.append(
            Trade(
                side=open_position.side,
                entry_time=open_position.entry_time,
                exit_time=timestamps[index],
                entry_price=open_position.entry_price,
                exit_price=price,
                quantity=open_position.quantity,
                friction_paid=friction_paid,
                funding_paid=open_position.funding_paid,
                net_pnl=open_position.gross_pnl(price) - friction_paid - open_position.funding_paid,
                exit_reason=reason,
            )
        )

    for index in range(len(ohlc)):
        bar_open = opens[index]
        signal = Signal(int(bar_signals[index - 1])) if index > 0 else Signal.HOLD

        if position is not None:
            funding = position.direction * position.quantity * bar_open * funding_by_bar[index]
            cash -= funding
            position.funding_paid += funding

        open_equity = cash + (position.gross_pnl(bar_open) if position is not None else 0.0)
        open_halt_reason = risk_manager.kill_switch_reason(
            AccountState(open_equity, timestamps[index])
        )

        if position is not None:
            if close_halt_reason is not None or open_halt_reason is not None:
                close_position(position, index, bar_open, "kill_switch")
                position = None
            elif signal in position.closing_signals:
                close_position(position, index, bar_open, "signal")
                position = None

        if position is None and signal in (Signal.LONG, Signal.SHORT):
            side = Side.LONG if signal is Signal.LONG else Side.SHORT
            decision = risk_manager.evaluate_entry(
                side,
                bar_open,
                # The ATR of the bar still forming would leak this bar's range into the stop.
                atr_values[index - 1],
                AccountState(cash, timestamps[index]),
            )
            if decision.approved and decision.stop_price is not None:
                entry_friction = decision.quantity * bar_open * config.friction_rate
                cash -= entry_friction
                position = _OpenPosition(
                    side=side,
                    entry_time=timestamps[index],
                    entry_price=bar_open,
                    quantity=decision.quantity,
                    stop_price=decision.stop_price,
                    friction_paid=entry_friction,
                )
            else:
                rejected_entries += 1

        if position is not None:
            stop_fill = position.stop_fill(bar_open, highs[index], lows[index])
            if stop_fill is not None:
                close_position(position, index, stop_fill, "stop")
                position = None

        equity = cash + (position.gross_pnl(closes[index]) if position is not None else 0.0)
        close_halt_reason = risk_manager.kill_switch_reason(AccountState(equity, timestamps[index]))
        equity_values.append(equity)

    if position is not None:
        close_position(position, len(ohlc) - 1, closes[-1], "end_of_data")
        equity_values[-1] = cash

    equity_curve = pd.Series(equity_values, index=timestamps, name="equity", dtype=float)
    return BacktestResult(
        equity_curve=equity_curve,
        trades=trades,
        metrics=compute_metrics(equity_curve, [trade.net_pnl for trade in trades]),
        halt_reason=close_halt_reason,
        rejected_entries=rejected_entries,
        daily_halts=risk_manager.daily_halts_tripped,
    )


@dataclass(frozen=True)
class _AlignedMarket:
    name: str
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    signals: np.ndarray
    atr_values: np.ndarray
    funding: np.ndarray
    last_bar: int


def _align_market(
    name: str,
    ohlc: pd.DataFrame,
    signals: pd.Series,
    funding_rates: pd.Series | None,
    index: pd.DatetimeIndex,
    config: BacktestConfig,
) -> _AlignedMarket:
    _validate_inputs(ohlc, signals)
    aligned = ohlc.reindex(index)
    atr_values = atr(ohlc["high"], ohlc["low"], ohlc["close"], config.atr_period).reindex(index)
    return _AlignedMarket(
        name=name,
        opens=aligned["open"].to_numpy(dtype=float),
        highs=aligned["high"].to_numpy(dtype=float),
        lows=aligned["low"].to_numpy(dtype=float),
        closes=aligned["close"].to_numpy(dtype=float),
        signals=signals.reindex(index, fill_value=int(Signal.HOLD)).to_numpy(dtype=int),
        atr_values=atr_values.to_numpy(dtype=float),
        funding=_funding_per_bar(funding_rates, index),
        last_bar=int(index.get_indexer([ohlc.index[-1]])[0]),
    )


def _close_quantity(
    position: _OpenPosition,
    quantity: float,
    time: pd.Timestamp,
    price: float,
    reason: str,
    friction_rate: float,
) -> tuple[Trade, float]:
    """Close all or part of a position, returning the trade and the resulting cash change."""
    share = quantity / position.quantity
    exit_friction = quantity * price * friction_rate
    friction_paid = position.friction_paid * share + exit_friction
    funding_paid = position.funding_paid * share
    gross_pnl = position.direction * quantity * (price - position.entry_price)
    trade = Trade(
        side=position.side,
        entry_time=position.entry_time,
        exit_time=time,
        entry_price=position.entry_price,
        exit_price=price,
        quantity=quantity,
        friction_paid=friction_paid,
        funding_paid=funding_paid,
        net_pnl=gross_pnl - friction_paid - funding_paid,
        exit_reason=reason,
    )
    position.friction_paid -= position.friction_paid * share
    position.funding_paid -= funding_paid
    position.quantity -= quantity
    return trade, gross_pnl - exit_friction


def run_portfolio(
    markets: Mapping[str, tuple[pd.DataFrame, pd.Series, pd.Series | None]],
    risk_config: RiskConfig,
    config: BacktestConfig,
) -> PortfolioResult:
    """Trade every market from one account under account-wide leverage and kill-switch limits."""
    # A simulated breach must never trip a persistent kill switch on disk.
    with closing(RiskStateStore(":memory:")) as state_store:
        return _simulate_portfolio(
            markets, RiskManager(risk_config, state_store), risk_config.max_leverage, config
        )


def _simulate_portfolio(
    markets: Mapping[str, tuple[pd.DataFrame, pd.Series, pd.Series | None]],
    risk_manager: RiskManager,
    max_leverage: float,
    config: BacktestConfig,
) -> PortfolioResult:
    frames = [ohlc for ohlc, _, _ in markets.values()]
    index = pd.DatetimeIndex(frames[0].index)
    for ohlc in frames[1:]:
        index = index.union(ohlc.index)
    aligned_markets = [
        _align_market(name, ohlc, signals, funding_rates, index, config)
        for name, (ohlc, signals, funding_rates) in markets.items()
    ]
    friction_rate = config.friction_rate

    cash = config.initial_capital
    positions: dict[str, _OpenPosition] = {}
    last_prices: dict[str, float] = {}
    trades_by_market: dict[str, list[Trade]] = {name: [] for name in markets}
    equity_values: list[float] = []
    close_halt_reason: str | None = None
    halt_time: pd.Timestamp | None = None
    rejected_entries = 0
    scaled_entries = 0
    peak_exposure_at_open = 0.0
    peak_exposure_at_close = 0.0

    def account_equity() -> float:
        return cash + sum(
            position.gross_pnl(last_prices[name]) for name, position in positions.items()
        )

    def gross_exposure() -> float:
        return sum(position.quantity * last_prices[name] for name, position in positions.items())

    def close_part(name: str, quantity: float, time: pd.Timestamp, price: float, reason: str) -> None:
        nonlocal cash
        trade, cash_change = _close_quantity(
            positions[name], quantity, time, price, reason, friction_rate
        )
        cash += cash_change
        trades_by_market[name].append(trade)

    def close_all(name: str, time: pd.Timestamp, price: float, reason: str) -> None:
        close_part(name, positions[name].quantity, time, price, reason)
        del positions[name]

    for bar, timestamp in enumerate(index):
        open_markets = [market for market in aligned_markets if not np.isnan(market.opens[bar])]

        for market in open_markets:
            last_prices[market.name] = market.opens[bar]
            position = positions.get(market.name)
            if position is not None:
                funding = (
                    position.direction * position.quantity * market.opens[bar] * market.funding[bar]
                )
                cash -= funding
                position.funding_paid += funding

        open_halt_reason = risk_manager.kill_switch_reason(AccountState(account_equity(), timestamp))
        if close_halt_reason is not None or open_halt_reason is not None:
            for name in list(positions):
                close_all(name, timestamp, last_prices[name], "kill_switch")
        else:
            for market in open_markets:
                position = positions.get(market.name)
                if position is not None and bar > 0:
                    signal = Signal(int(market.signals[bar - 1]))
                    if signal in position.closing_signals:
                        close_all(market.name, timestamp, market.opens[bar], "signal")

            # Solves for the reduction that lands on the limit after paying its own friction.
            excess = gross_exposure() - max_leverage * account_equity()
            if excess > 0:
                reduction = excess / (1 - max_leverage * friction_rate) / gross_exposure()
                for name, position in list(positions.items()):
                    close_part(
                        name,
                        position.quantity * reduction,
                        timestamp,
                        last_prices[name],
                        "leverage_cap",
                    )

        requests = []
        for market in open_markets:
            if bar == 0 or market.name in positions:
                continue
            signal = Signal(int(market.signals[bar - 1]))
            if signal not in (Signal.LONG, Signal.SHORT):
                continue
            side = Side.LONG if signal is Signal.LONG else Side.SHORT
            decision = risk_manager.evaluate_entry(
                side,
                market.opens[bar],
                market.atr_values[bar - 1],
                AccountState(account_equity(), timestamp),
            )
            if decision.approved and decision.stop_price is not None:
                requests.append((market, side, decision.quantity, decision.stop_price))
            else:
                rejected_entries += 1

        if requests:
            wanted_notional = sum(
                quantity * market.opens[bar] for market, _, quantity, _ in requests
            )
            # Entry friction lowers equity, so the budget must leave room for it.
            budget = max(0.0, max_leverage * account_equity() - gross_exposure()) / (
                1 + max_leverage * friction_rate
            )
            scale = min(1.0, budget / wanted_notional)
            if scale < 1.0:
                scaled_entries += len(requests)
            if scale == 0.0:
                rejected_entries += len(requests)
            else:
                for market, side, quantity, stop_price in requests:
                    scaled_quantity = quantity * scale
                    entry_friction = scaled_quantity * market.opens[bar] * friction_rate
                    cash -= entry_friction
                    positions[market.name] = _OpenPosition(
                        side=side,
                        entry_time=timestamp,
                        entry_price=market.opens[bar],
                        quantity=scaled_quantity,
                        stop_price=stop_price,
                        friction_paid=entry_friction,
                    )

        peak_exposure_at_open = max(peak_exposure_at_open, gross_exposure() / account_equity())

        for market in open_markets:
            position = positions.get(market.name)
            if position is not None:
                stop_fill = position.stop_fill(market.opens[bar], market.highs[bar], market.lows[bar])
                if stop_fill is not None:
                    close_all(market.name, timestamp, stop_fill, "stop")
            last_prices[market.name] = market.closes[bar]
            if market.name in positions and bar == market.last_bar:
                close_all(market.name, timestamp, market.closes[bar], "end_of_data")

        equity = account_equity()
        equity_values.append(equity)
        peak_exposure_at_close = max(peak_exposure_at_close, gross_exposure() / equity)
        close_halt_reason = risk_manager.kill_switch_reason(AccountState(equity, timestamp))
        if halt_time is None and risk_manager.hard_halt_active():
            halt_time = timestamp

    equity_curve = pd.Series(equity_values, index=index, name="equity", dtype=float)
    pnls = [trade.net_pnl for trades in trades_by_market.values() for trade in trades]
    return PortfolioResult(
        equity_curve=equity_curve,
        trades_by_market=trades_by_market,
        metrics=compute_metrics(equity_curve, pnls),
        halt_reason=close_halt_reason,
        halt_time=halt_time,
        rejected_entries=rejected_entries,
        scaled_entries=scaled_entries,
        daily_halts=risk_manager.daily_halts_tripped,
        peak_exposure_at_open=peak_exposure_at_open,
        peak_exposure_at_close=peak_exposure_at_close,
    )


def compute_metrics(equity_curve: pd.Series, trade_pnls: Sequence[float]) -> Metrics:
    if len(equity_curve) < 2:
        raise ValueError("metrics need at least two equity points")

    index = pd.DatetimeIndex(equity_curve.index)
    years = (index[-1] - index[0]) / pd.Timedelta(days=DAYS_PER_YEAR)
    total_growth = equity_curve.iloc[-1] / equity_curve.iloc[0]
    cagr = total_growth ** (1 / years) - 1 if total_growth > 0 else -1.0

    returns = equity_curve.pct_change().iloc[1:]
    volatility = returns.std()
    bars_per_year = pd.Timedelta(days=DAYS_PER_YEAR) / pd.Series(index).diff().median()
    sharpe = (
        returns.mean() / volatility * math.sqrt(bars_per_year) if volatility > 0 else math.nan
    )

    drawdowns = (equity_curve.cummax() - equity_curve) / equity_curve.cummax()

    gross_profit = sum(pnl for pnl in trade_pnls if pnl > 0)
    gross_loss = -sum(pnl for pnl in trade_pnls if pnl < 0)
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = math.inf if gross_profit > 0 else math.nan

    return Metrics(
        cagr=float(cagr),
        sharpe=float(sharpe),
        max_drawdown=float(drawdowns.max()),
        profit_factor=float(profit_factor),
        win_rate=sum(pnl > 0 for pnl in trade_pnls) / len(trade_pnls) if trade_pnls else math.nan,
    )


def make_dummy_ohlc(days: int, timeframe: str, seed: int) -> pd.DataFrame:
    """Driftless synthetic random walk, for exercising the engine rather than judging a strategy."""
    bar_length = pd.Timedelta(timeframe)
    rows = int(pd.Timedelta(days=days) / bar_length)
    bar_volatility = DUMMY_ANNUAL_VOLATILITY * math.sqrt(bar_length / pd.Timedelta(days=DAYS_PER_YEAR))
    generator = np.random.default_rng(seed)

    log_returns = generator.normal(0.0, bar_volatility, rows)
    closes = DUMMY_START_PRICE * np.exp(np.cumsum(log_returns))
    opens = np.concatenate(([DUMMY_START_PRICE], closes[:-1]))
    upper_wicks = np.abs(generator.normal(0.0, bar_volatility / 2, rows))
    lower_wicks = np.abs(generator.normal(0.0, bar_volatility / 2, rows))
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * (1 + upper_wicks),
            "low": np.minimum(opens, closes) * np.exp(-lower_wicks),
            "close": closes,
        },
        index=pd.date_range("2025-01-01", periods=rows, freq=bar_length, tz="UTC"),
    )


def format_report(result: BacktestResult, config: BacktestConfig) -> str:
    trades = result.trades
    return "\n".join(
        [
            f"Period:           {result.equity_curve.index[0]:%Y-%m-%d} to "
            f"{result.equity_curve.index[-1]:%Y-%m-%d} ({len(result.equity_curve)} bars)",
            f"Start equity:     {config.initial_capital:,.2f}",
            f"Final equity:     {result.equity_curve.iloc[-1]:,.2f}",
            f"Trades:           {len(trades)} (win rate {result.metrics.win_rate:.1%})",
            f"Friction paid:    {sum(trade.friction_paid for trade in trades):,.2f} "
            f"({config.friction_rate:.2%} per side)",
            f"Funding paid:     {sum(trade.funding_paid for trade in trades):,.2f}",
            f"Rejected entries: {result.rejected_entries}",
            f"Daily halts:      {result.daily_halts}",
            f"Halt at end:      {result.halt_reason or 'none'}",
            f"CAGR:             {result.metrics.cagr:.2%}",
            f"Sharpe ratio:     {result.metrics.sharpe:.2f}",
            f"Max drawdown:     {result.metrics.max_drawdown:.2%}",
            f"Profit factor:    {result.metrics.profit_factor:.2f}",
        ]
    )


def load_market_data(
    data_dir: Path,
    exchange_id: str,
    symbol: str,
    timeframe: str,
    since: str | None,
    until: str | None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Load cached candles and funding for the half-open window [since, until)."""
    path = history_path(data_dir, exchange_id, symbol, timeframe)
    funding_file = history_path(data_dir, exchange_id, symbol, FUNDING_FILE_LABEL)
    is_perpetual = ":" in symbol
    if not path.exists() or (is_perpetual and not funding_file.exists()):
        raise FileNotFoundError(
            f"no cached history for {symbol}; run: python -m src.exchange "
            f"--exchange {exchange_id} --symbol {symbol} --timeframe {timeframe}"
        )

    def in_window(index: pd.Index) -> np.ndarray:
        mask = np.ones(len(index), dtype=bool)
        if since is not None:
            mask &= index >= pd.Timestamp(since, tz="UTC")
        if until is not None:
            mask &= index < pd.Timestamp(until, tz="UTC")
        return mask

    history = load_ohlcv(path)
    ohlc = history[in_window(history.index)]
    if ohlc.empty:
        raise ValueError(f"no cached candles for {symbol} in [{since}, {until})")
    if not is_perpetual:
        return ohlc, None
    funding = load_funding(funding_file)
    return ohlc, funding[in_window(funding.index)]


def buy_and_hold_equity(ohlc: pd.DataFrame, capital: float) -> pd.Series:
    return ohlc["close"] / ohlc["open"].iloc[0] * capital


def yearly_results(
    ohlc: pd.DataFrame, signals: pd.Series, funding_rates: pd.Series | None
) -> dict[int, BacktestResult]:
    """Run each calendar year from fresh capital, so one halt cannot hide later regimes."""
    results: dict[int, BacktestResult] = {}
    for year in sorted(set(ohlc.index.year)):
        in_year = ohlc.index.year == year
        results[int(year)] = run_backtest(
            ohlc[in_year], signals[in_year], RiskConfig(), BacktestConfig(), funding_rates
        )
    return results


def run_suite(
    entries: Sequence[SuiteEntry], data_dir: Path, exchange_id: str, timeframe: str
) -> list[SuiteRow]:
    """Run every entry with the same default parameters, ignoring environment overrides."""
    rows = []
    for entry in entries:
        ohlc, funding_rates = load_market_data(
            data_dir, exchange_id, entry.symbol, timeframe, entry.since, entry.until
        )
        config = BacktestConfig()
        rows.append(
            SuiteRow(
                label=entry.label,
                ohlc=ohlc,
                funding_rates=funding_rates,
                result=run_backtest(
                    ohlc, generate_signals(ohlc), RiskConfig(), config, funding_rates
                ),
                buy_and_hold=compute_metrics(
                    buy_and_hold_equity(ohlc, config.initial_capital), []
                ),
                missing_bars=len(find_missing_bars(ohlc, timeframe)),
            )
        )
    return rows


def shared_account_equity(curves: Sequence[pd.Series], capital: float) -> pd.Series:
    """Sum each asset's profit and loss on one account, flat outside its trading history."""
    index = curves[0].index
    for curve in curves[1:]:
        index = index.union(curve.index)
    profit_and_loss = [
        (curve - capital).reindex(index).ffill().fillna(0.0) for curve in curves
    ]
    return capital + sum(profit_and_loss[1:], profit_and_loss[0])


def peak_gross_exposure(trades: Sequence[Trade], capital: float) -> float:
    """Largest total notional held at once, as a multiple of `capital`."""
    # Exits sort first at equal times, because a reversal never holds both positions.
    events = sorted(
        event
        for trade in trades
        for event in (
            (trade.entry_time, 1, trade.quantity * trade.entry_price),
            (trade.exit_time, 0, -trade.quantity * trade.entry_price),
        )
    )
    exposure = 0.0
    peak = 0.0
    for _, _, notional in events:
        exposure += notional
        peak = max(peak, exposure)
    return peak / capital


def evaluate_go_no_go(metrics: Metrics) -> GoNoGo:
    """Apply the acceptance criteria fixed before the basket was run. NaN never passes."""
    failures = []
    if not metrics.profit_factor > MIN_BASKET_PROFIT_FACTOR:
        failures.append(
            f"profit factor {metrics.profit_factor:.2f} is not above {MIN_BASKET_PROFIT_FACTOR:.2f}"
        )
    if not metrics.max_drawdown < MAX_BASKET_DRAWDOWN:
        failures.append(
            f"max drawdown {metrics.max_drawdown:.2%} is not below {MAX_BASKET_DRAWDOWN:.2%}"
        )
    return GoNoGo(passed=not failures, failures=tuple(failures))


def run_basket(
    entries: Sequence[SuiteEntry], data_dir: Path, exchange_id: str, timeframe: str
) -> BasketResult:
    rows = run_suite(entries, data_dir, exchange_id, timeframe)
    capital = BacktestConfig().initial_capital
    shared_equity = shared_account_equity(
        [row.result.equity_curve for row in rows], capital
    )
    trades = [trade for row in rows for trade in row.result.trades]
    metrics = compute_metrics(shared_equity, [trade.net_pnl for trade in trades])
    return BasketResult(
        rows=rows,
        shared_equity=shared_equity,
        metrics=metrics,
        peak_exposure=peak_gross_exposure(trades, capital),
        verdict=evaluate_go_no_go(metrics),
    )


def format_basket_report(basket: BasketResult) -> str:
    metrics = basket.metrics
    trades = [trade for row in basket.rows for trade in row.result.trades]
    profitable = sum(row.result.equity_curve.iloc[-1] > BacktestConfig().initial_capital for row in basket.rows)
    lines = [
        "AGGREGATE (one shared account, every asset at the full risk per trade)",
        f"Assets:             {len(basket.rows)} ({profitable} profitable)",
        f"Period:             {basket.shared_equity.index[0]:%Y-%m-%d} to "
        f"{basket.shared_equity.index[-1]:%Y-%m-%d}",
        f"Trades:             {len(trades)}",
        f"Final equity:       {basket.shared_equity.iloc[-1]:,.2f}",
        f"CAGR:               {metrics.cagr:.2%}",
        f"Sharpe ratio:       {metrics.sharpe:.2f}",
        f"Max drawdown:       {metrics.max_drawdown:.2%}",
        f"Profit factor:      {metrics.profit_factor:.2f}",
        f"Win rate:           {metrics.win_rate:.1%}",
        f"Friction paid:      {sum(trade.friction_paid for trade in trades):,.2f}",
        f"Funding paid:       {sum(trade.funding_paid for trade in trades):,.2f}",
        f"Peak gross exposure: {basket.peak_exposure:.2f}x",
        "",
        "PER ASSET",
        format_comparison(basket.rows),
        "",
        f"Criteria: profit factor > {MIN_BASKET_PROFIT_FACTOR:.2f} and "
        f"max drawdown < {MAX_BASKET_DRAWDOWN:.2%}",
    ]
    lines.extend(f"  FAILED: {failure}" for failure in basket.verdict.failures)
    lines.append(f"VERDICT: {'GO' if basket.verdict.passed else 'NO-GO'}")
    return "\n".join(lines)


def run_portfolio_basket(
    entries: Sequence[SuiteEntry], data_dir: Path, exchange_id: str, timeframe: str
) -> PortfolioBasket:
    """Run the basket on one account with default parameters, ignoring environment overrides."""
    markets = {}
    for entry in entries:
        ohlc, funding_rates = load_market_data(
            data_dir, exchange_id, entry.symbol, timeframe, entry.since, entry.until
        )
        markets[entry.label] = (ohlc, generate_signals(ohlc), funding_rates)
    result = run_portfolio(markets, RiskConfig(), BacktestConfig())
    return PortfolioBasket(result=result, verdict=evaluate_go_no_go(result.metrics))


def format_portfolio_report(basket: PortfolioBasket) -> str:
    result = basket.result
    metrics = result.metrics
    trades = [trade for market in result.trades_by_market.values() for trade in market]
    reductions = sum(trade.exit_reason == "leverage_cap" for trade in trades)
    lines = [
        "PORTFOLIO (one shared account, account-wide 1.0x leverage and kill switch)",
        f"Markets:               {len(result.trades_by_market)}",
        f"Period:                {result.equity_curve.index[0]:%Y-%m-%d} to "
        f"{result.equity_curve.index[-1]:%Y-%m-%d}",
        f"Trade records:         {len(trades)} (of which {reductions} leverage reductions)",
        f"Final equity:          {result.equity_curve.iloc[-1]:,.2f}",
        f"CAGR:                  {metrics.cagr:.2%}",
        f"Sharpe ratio:          {metrics.sharpe:.2f}",
        f"Max drawdown:          {metrics.max_drawdown:.2%}",
        f"Profit factor:         {metrics.profit_factor:.2f}",
        f"Win rate:              {metrics.win_rate:.1%}",
        f"Friction paid:         {sum(trade.friction_paid for trade in trades):,.2f}",
        f"Funding paid:          {sum(trade.funding_paid for trade in trades):,.2f}",
        f"Peak exposure at open: {result.peak_exposure_at_open:.3f}x",
        f"Peak exposure at close: {result.peak_exposure_at_close:.3f}x",
        f"Scaled entries:        {result.scaled_entries}",
        f"Rejected entries:      {result.rejected_entries}",
        f"Daily halts:           {result.daily_halts}",
        f"Hard kill switch:      "
        + (
            f"{result.halt_time:%Y-%m-%d %H:%M} ({result.halt_reason})"
            if result.halt_time is not None
            else "not tripped"
        ),
        "",
        "PER MARKET (contribution to the shared account)",
        f"{'Market':<8}{'Trades':>7}{'Net PnL':>12}{'PF':>7}{'WinRate':>9}",
    ]
    for name, market_trades in result.trades_by_market.items():
        pnls = [trade.net_pnl for trade in market_trades]
        gross_profit = sum(pnl for pnl in pnls if pnl > 0)
        gross_loss = -sum(pnl for pnl in pnls if pnl < 0)
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else math.nan
        win_rate = sum(pnl > 0 for pnl in pnls) / len(pnls) if pnls else math.nan
        lines.append(
            f"{name:<8}{len(pnls):>7}{sum(pnls):>12,.2f}{profit_factor:>7.2f}{win_rate:>9.1%}"
        )
    lines.extend(
        [
            "",
            f"Criteria: profit factor > {MIN_BASKET_PROFIT_FACTOR:.2f} and "
            f"max drawdown < {MAX_BASKET_DRAWDOWN:.2%}",
        ]
    )
    lines.extend(f"  FAILED: {failure}" for failure in basket.verdict.failures)
    lines.append(f"VERDICT: {'GO' if basket.verdict.passed else 'NO-GO'}")
    return "\n".join(lines)


def format_comparison(rows: Sequence[SuiteRow]) -> str:
    header = (
        f"{'Dataset':<16}{'Bars':>7}{'Miss':>5}{'Trades':>7}{'CAGR':>9}{'Sharpe':>8}{'MaxDD':>8}"
        f"{'PF':>7}{'WinRate':>9}{'B&H CAGR':>10}{'B&H DD':>8}  {'First':<11}{'Last':<11}Halt"
    )
    lines = [header]
    for row in rows:
        metrics = row.result.metrics
        halt = "-"
        if row.result.halt_reason is not None:
            halt = f"{row.result.trades[-1].exit_time:%Y-%m-%d}: {row.result.halt_reason}"
        lines.append(
            f"{row.label:<16}{len(row.ohlc):>7}{row.missing_bars:>5}{len(row.result.trades):>7}"
            f"{metrics.cagr:>9.2%}{metrics.sharpe:>8.2f}{metrics.max_drawdown:>8.2%}"
            f"{metrics.profit_factor:>7.2f}{metrics.win_rate:>9.1%}"
            f"{row.buy_and_hold.cagr:>10.2%}{row.buy_and_hold.max_drawdown:>8.2%}  "
            f"{row.ohlc.index[0]:%Y-%m-%d} {row.ohlc.index[-1]:%Y-%m-%d} {halt}"
        )
    return "\n".join(lines)


def format_yearly(row: SuiteRow) -> str:
    lines = [f"{row.label}, each calendar year from fresh capital:"]
    lines.append(f"{'Year':<6}{'Trades':>7}{'Return':>9}{'Sharpe':>8}{'MaxDD':>8}{'PF':>7}{'WinRate':>9}{'B&H':>9}  Halt")
    signals = generate_signals(row.ohlc)
    for year, result in yearly_results(row.ohlc, signals, row.funding_rates).items():
        metrics = result.metrics
        equity = result.equity_curve
        in_year = row.ohlc[row.ohlc.index.year == year]
        buy_and_hold = in_year["close"].iloc[-1] / in_year["open"].iloc[0] - 1
        lines.append(
            f"{year:<6}{len(result.trades):>7}{equity.iloc[-1] / equity.iloc[0] - 1:>9.2%}"
            f"{metrics.sharpe:>8.2f}{metrics.max_drawdown:>8.2%}{metrics.profit_factor:>7.2f}"
            f"{metrics.win_rate:>9.1%}{buy_and_hold:>9.2%}  {result.halt_reason or '-'}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a backtest.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default=DEFAULT_PERPETUAL_SYMBOL)
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--since", help="start date, inclusive; overrides --days")
    parser.add_argument("--until", help="end date, exclusive")
    parser.add_argument("--dummy", action="store_true", help="use synthetic random-walk data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--friction", type=float, default=BacktestConfig().friction_rate)
    parser.add_argument(
        "--suite", action="store_true", help="run the robustness suite with default parameters"
    )
    parser.add_argument(
        "--basket", action="store_true", help="run the basket test and its go/no-go criteria"
    )
    parser.add_argument(
        "--portfolio", action="store_true", help="run the basket on one shared account"
    )
    arguments = parser.parse_args()

    if arguments.portfolio:
        try:
            portfolio = run_portfolio_basket(
                BASKET_SUITE, DATA_DIR, arguments.exchange, arguments.timeframe
            )
        except FileNotFoundError as error:
            parser.error(str(error))
        print(format_portfolio_report(portfolio))
        raise SystemExit(0 if portfolio.verdict.passed else 1)

    if arguments.basket:
        try:
            basket = run_basket(BASKET_SUITE, DATA_DIR, arguments.exchange, arguments.timeframe)
        except FileNotFoundError as error:
            parser.error(str(error))
        print(format_basket_report(basket))
        raise SystemExit(0 if basket.verdict.passed else 1)

    if arguments.suite:
        try:
            rows = run_suite(ROBUSTNESS_SUITE, DATA_DIR, arguments.exchange, arguments.timeframe)
        except FileNotFoundError as error:
            parser.error(str(error))
        print(format_comparison(rows))
        print()
        print(format_yearly(rows[0]))
        return

    funding_rates: pd.Series | None = None
    if arguments.dummy:
        ohlc = make_dummy_ohlc(arguments.days, arguments.timeframe, arguments.seed)
        source = f"SYNTHETIC random walk (seed {arguments.seed}), labelled {arguments.symbol}"
    else:
        since = arguments.since
        if since is None and arguments.until is None:
            history_file = history_path(
                DATA_DIR, arguments.exchange, arguments.symbol, arguments.timeframe
            )
            if history_file.exists():
                last_bar = load_ohlcv(history_file).index[-1]
                since = str(last_bar - pd.Timedelta(days=arguments.days))
        try:
            ohlc, funding_rates = load_market_data(
                DATA_DIR,
                arguments.exchange,
                arguments.symbol,
                arguments.timeframe,
                since,
                arguments.until,
            )
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        source = (
            f"{arguments.exchange} {arguments.symbol} {arguments.timeframe}, "
            f"{len(find_missing_bars(ohlc, arguments.timeframe))} missing bars"
        )

    config = BacktestConfig(friction_rate=arguments.friction)
    result = run_backtest(ohlc, generate_signals(ohlc), load_settings().risk, config, funding_rates)
    print(f"Data: {source}")
    print(format_report(result, config))


if __name__ == "__main__":
    main()
