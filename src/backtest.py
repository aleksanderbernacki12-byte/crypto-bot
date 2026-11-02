"""Event-driven backtest engine. Signals act on the next bar open, so no future data is used."""

import argparse
import math
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import BacktestConfig, RiskConfig, load_settings
from src.database import KillSwitchStore
from src.exchange import DATA_DIR, find_missing_bars, history_path, load_ohlcv
from src.indicators import atr, sma
from src.risk_manager import AccountState, RiskManager, Side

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


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.Series
    trades: list[Trade]
    metrics: Metrics
    halt_reason: str | None
    rejected_entries: int
    daily_halts: int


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
    if not signals.isin((-1, 0, 1)).all():
        raise ValueError("signals must only contain -1, 0 or 1")


def run_backtest(
    ohlc: pd.DataFrame,
    signals: pd.Series,
    risk_config: RiskConfig,
    config: BacktestConfig,
) -> BacktestResult:
    """Simulate `signals` (the position wanted after each bar close) through the risk engine."""
    _validate_inputs(ohlc, signals)
    # A simulated breach must never trip the persistent live kill switch.
    with closing(KillSwitchStore(":memory:")) as kill_switch_store:
        return _simulate(ohlc, signals, RiskManager(risk_config, kill_switch_store), config)


def _simulate(
    ohlc: pd.DataFrame,
    signals: pd.Series,
    risk_manager: RiskManager,
    config: BacktestConfig,
) -> BacktestResult:
    atr_values = atr(ohlc["high"], ohlc["low"], ohlc["close"], config.atr_period).to_numpy()
    opens, highs, lows, closes = (ohlc[column].to_numpy(dtype=float) for column in REQUIRED_COLUMNS)
    wanted_positions = signals.to_numpy()
    timestamps = ohlc.index

    cash = config.initial_capital
    equity = config.initial_capital
    peak_equity = config.initial_capital
    day_start_equity = config.initial_capital
    current_day = None
    position: _OpenPosition | None = None
    acted_on_signal = 0
    halt_reason: str | None = None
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
        wanted = int(wanted_positions[index - 1]) if index > 0 else 0
        if index > 0:
            if position is not None and halt_reason is not None:
                close_position(position, index, opens[index], "kill_switch")
                position = None
            elif position is not None and wanted != acted_on_signal:
                close_position(position, index, opens[index], "signal")
                position = None

        # After the exits above, so a breach on the day's last bar still flattens at midnight.
        day = timestamps[index].normalize()
        if day != current_day:
            current_day = day
            day_start_equity = equity

        if index > 0:
            if wanted != acted_on_signal and wanted != 0:
                side = Side.LONG if wanted == 1 else Side.SHORT
                decision = risk_manager.evaluate_entry(
                    side,
                    opens[index],
                    # The ATR of the bar still forming would leak this bar's range into the stop.
                    atr_values[index - 1],
                    AccountState(cash, peak_equity, day_start_equity, timestamps[index]),
                )
                if decision.approved and decision.stop_price is not None:
                    entry_friction = decision.quantity * opens[index] * config.friction_rate
                    cash -= entry_friction
                    position = _OpenPosition(
                        side=side,
                        entry_time=timestamps[index],
                        entry_price=opens[index],
                        quantity=decision.quantity,
                        stop_price=decision.stop_price,
                        friction_paid=entry_friction,
                    )
                else:
                    rejected_entries += 1
            acted_on_signal = wanted

        if position is not None:
            stop_fill = position.stop_fill(opens[index], highs[index], lows[index])
            if stop_fill is not None:
                close_position(position, index, stop_fill, "stop")
                position = None

        if position is not None:
            funding = (
                position.direction * position.quantity * closes[index] * config.funding_rate_per_bar
            )
            cash -= funding
            position.funding_paid += funding

        equity = cash + (position.gross_pnl(closes[index]) if position is not None else 0.0)
        peak_equity = max(peak_equity, equity)
        halt_reason = risk_manager.kill_switch_reason(
            AccountState(equity, peak_equity, day_start_equity, timestamps[index])
        )
        equity_values.append(equity)

    if position is not None:
        close_position(position, len(ohlc) - 1, closes[-1], "end_of_data")
        equity_values[-1] = cash

    equity_curve = pd.Series(equity_values, index=timestamps, name="equity", dtype=float)
    return BacktestResult(
        equity_curve=equity_curve,
        trades=trades,
        metrics=compute_metrics(equity_curve, [trade.net_pnl for trade in trades]),
        halt_reason=halt_reason,
        rejected_entries=rejected_entries,
        daily_halts=risk_manager.daily_halts_tripped,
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


def sma_crossover_signals(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """Placeholder long/short signal for running the engine until strategy.py exists."""
    spread = sma(close, fast) - sma(close, slow)
    return np.sign(spread).fillna(0).astype(int)


def format_report(result: BacktestResult, config: BacktestConfig) -> str:
    trades = result.trades
    winners = sum(1 for trade in trades if trade.net_pnl > 0)
    win_rate = winners / len(trades) if trades else math.nan
    return "\n".join(
        [
            f"Period:           {result.equity_curve.index[0]:%Y-%m-%d} to "
            f"{result.equity_curve.index[-1]:%Y-%m-%d} ({len(result.equity_curve)} bars)",
            f"Start equity:     {config.initial_capital:,.2f}",
            f"Final equity:     {result.equity_curve.iloc[-1]:,.2f}",
            f"Trades:           {len(trades)} (win rate {win_rate:.1%})",
            f"Friction paid:    {sum(trade.friction_paid for trade in trades):,.2f} "
            f"({config.friction_rate:.2%} per side)",
            f"Rejected entries: {result.rejected_entries}",
            f"Daily halts:      {result.daily_halts}",
            f"Halt at end:      {result.halt_reason or 'none'}",
            f"CAGR:             {result.metrics.cagr:.2%}",
            f"Sharpe ratio:     {result.metrics.sharpe:.2f}",
            f"Max drawdown:     {result.metrics.max_drawdown:.2%}",
            f"Profit factor:    {result.metrics.profit_factor:.2f}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a backtest.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--symbol", default="BTC/USDC:USDC")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--dummy", action="store_true", help="use synthetic random-walk data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--friction", type=float, default=BacktestConfig().friction_rate)
    arguments = parser.parse_args()

    if arguments.dummy:
        ohlc = make_dummy_ohlc(arguments.days, arguments.timeframe, arguments.seed)
        source = f"SYNTHETIC random walk (seed {arguments.seed}), labelled {arguments.symbol}"
    else:
        path = history_path(DATA_DIR, arguments.exchange, arguments.symbol, arguments.timeframe)
        if not path.exists():
            parser.error(
                f"no cached history at {path}; run: python -m src.exchange "
                f"--exchange {arguments.exchange} --symbol {arguments.symbol} "
                f"--timeframe {arguments.timeframe} --days {arguments.days}"
            )
        history = load_ohlcv(path)
        ohlc = history[history.index >= history.index[-1] - pd.Timedelta(days=arguments.days)]
        source = (
            f"{arguments.exchange} {arguments.symbol} {arguments.timeframe}, "
            f"{len(find_missing_bars(ohlc, arguments.timeframe))} missing bars"
        )

    config = BacktestConfig(friction_rate=arguments.friction)
    result = run_backtest(
        ohlc, sma_crossover_signals(ohlc["close"]), load_settings().risk, config
    )
    print(f"Data: {source}")
    print(format_report(result, config))


if __name__ == "__main__":
    main()
