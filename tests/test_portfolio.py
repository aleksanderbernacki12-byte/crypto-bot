import pandas as pd
import pytest

from src import backtest
from src.backtest import (
    SuiteEntry,
    evaluate_go_no_go,
    format_portfolio_report,
    make_dummy_ohlc,
    run_backtest,
    run_portfolio,
    run_portfolio_basket,
)
from src.config import BacktestConfig, RiskConfig
from src.exchange import FUNDING_FILE_LABEL, history_path, save_funding, save_ohlcv
from src.strategy import Signal, generate_signals

RISK = RiskConfig(risk_per_trade=0.01)
CONFIG = BacktestConfig(atr_period=2, friction_rate=0.0015)
BY_TARGET = {1: Signal.LONG, -1: Signal.SHORT, 0: Signal.EXIT}


def make_frame(
    opens: list[float], spread: float = 1.0, start: str = "2025-01-01"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": opens,
            "high": [price + spread for price in opens],
            "low": [price - spread for price in opens],
            "close": opens,
        },
        index=pd.date_range(start, periods=len(opens), freq="4h", tz="UTC"),
    )


def market(frame: pd.DataFrame, targets: list[int], funding: pd.Series | None = None) -> tuple:
    signals = pd.Series([BY_TARGET[target] for target in targets], index=frame.index)
    return (frame, signals, funding)


def test_one_asset_portfolio_matches_the_single_asset_engine() -> None:
    frame = make_dummy_ohlc(days=500, timeframe="4h", seed=3)
    funding = pd.Series(0.0001, index=frame.index[::2])
    signals = generate_signals(frame)
    risk = RiskConfig()

    single = run_backtest(frame, signals, risk, BacktestConfig(), funding)
    portfolio = run_portfolio({"A": (frame, signals, funding)}, risk, BacktestConfig())

    assert single.trades
    pd.testing.assert_series_equal(portfolio.equity_curve, single.equity_curve, check_freq=False)
    assert portfolio.trades_by_market["A"] == single.trades


def test_profit_and_loss_of_all_markets_share_one_account() -> None:
    first = make_frame([100.0, 100.0, 100.0, 100.0, 110.0, 110.0])
    second = make_frame([100.0, 100.0, 100.0, 100.0, 90.0, 90.0])
    markets = {
        "A": market(first, [0, 0, 1, 0, 0, 0]),
        "B": market(second, [0, 0, 1, 0, 0, 0]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    pnl_first = result.trades_by_market["A"][0].net_pnl
    pnl_second = result.trades_by_market["B"][0].net_pnl
    assert pnl_first > 0 > pnl_second
    assert result.equity_curve.iloc[-1] == pytest.approx(10_000.0 + pnl_first + pnl_second)


def test_competing_signals_share_capital_pro_rata_within_one_times_leverage() -> None:
    # Tight stops make each market want the whole account on its own.
    first = make_frame([100.0] * 6, spread=0.01)
    second = make_frame([100.0] * 6, spread=0.01)
    markets = {
        "A": market(first, [0, 0, 1, 1, 1, 1]),
        "B": market(second, [0, 0, 1, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    quantity_first = result.trades_by_market["A"][0].quantity
    quantity_second = result.trades_by_market["B"][0].quantity
    assert quantity_first == pytest.approx(quantity_second)
    # Entry friction lowers equity too, so the budget leaves room for it.
    assert (quantity_first + quantity_second) * 100.0 == pytest.approx(10_000.0 / 1.0015)
    assert result.scaled_entries == 2
    assert result.peak_exposure_at_open <= 1.0 + 1e-9


def test_signals_that_fit_within_the_limit_are_not_scaled() -> None:
    markets = {
        "A": market(make_frame([100.0] * 6), [0, 0, 1, 1, 1, 1]),
        "B": market(make_frame([100.0] * 6), [0, 0, 1, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert result.trades_by_market["A"][0].quantity == pytest.approx(25.0)
    assert result.trades_by_market["B"][0].quantity == pytest.approx(25.0)
    assert result.scaled_entries == 0


def test_entry_is_refused_when_no_capital_remains() -> None:
    first = make_frame([100.0] * 7, spread=0.01)
    second = make_frame([100.0] * 7, spread=0.01)
    markets = {
        "A": market(first, [0, 0, 1, 1, 1, 1, 1]),
        "B": market(second, [0, 0, 0, 1, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert result.trades_by_market["B"] == []
    assert result.rejected_entries >= 1
    assert result.peak_exposure_at_open <= 1.0 + 1e-9


def test_price_drift_above_the_limit_is_reduced_at_the_next_open() -> None:
    # A losing short grows in notional while equity falls, so leverage rises above 1x.
    risk = RiskConfig(risk_per_trade=0.10, atr_stop_multiplier=5.0, max_daily_loss=0.10)
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 105.0, 105.0, 105.0])

    result = run_portfolio({"A": market(frame, [0, 0, -1, -1, -1, -1, -1])}, risk, CONFIG)

    trades = result.trades_by_market["A"]
    assert trades[0].exit_reason == "leverage_cap"
    assert trades[0].exit_time == frame.index[4]
    assert 0 < trades[0].quantity < trades[1].quantity
    assert result.peak_exposure_at_open <= 1.0 + 1e-9
    assert result.equity_curve.iloc[-1] == pytest.approx(
        10_000.0 + sum(trade.net_pnl for trade in trades)
    )


def test_exposure_at_close_is_measured_even_above_the_limit() -> None:
    risk = RiskConfig(risk_per_trade=0.10, atr_stop_multiplier=5.0, max_daily_loss=0.10)
    frame = make_frame([100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    frame.loc[frame.index[3], ["close", "high"]] = [105.0, 106.0]

    result = run_portfolio({"A": market(frame, [0, 0, -1, -1, -1, -1])}, risk, CONFIG)

    assert result.peak_exposure_at_close > 1.0


def test_shared_kill_switch_flattens_every_market_and_stops_all_trading() -> None:
    # 25 units gap from 100 to 50 in one market: 12.5% of the shared account.
    falling = make_frame([100.0, 100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    calm = make_frame([100.0] * 9)
    markets = {
        "A": market(falling, [0, 0, 1, 1, 1, 1, 1, 1, 1]),
        "B": market(calm, [0, 0, 1, 1, 1, 0, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert [trade.exit_reason for trade in result.trades_by_market["A"]] == ["kill_switch"]
    assert [trade.exit_reason for trade in result.trades_by_market["B"]] == ["kill_switch"]
    assert result.trades_by_market["B"][0].exit_time == falling.index[4]
    assert result.halt_reason is not None and "drawdown" in result.halt_reason
    assert result.halt_time == falling.index[4]
    assert result.rejected_entries > 0
    assert result.equity_curve.iloc[-1] == result.equity_curve.iloc[4]


def test_losses_across_markets_trip_the_kill_switch_together() -> None:
    # Each market alone loses under 10%, and only the shared account breaches the limit.
    risk = RiskConfig(max_daily_loss=0.10, risk_per_trade=0.01)
    markets = {
        name: market(
            make_frame([100.0, 100.0, 100.0, 100.0, 76.0, 76.0, 76.0]), [0, 0, 1, 1, 1, 1, 1]
        )
        for name in ("A", "B")
    }

    result = run_portfolio(markets, risk, CONFIG)

    assert result.halt_reason is not None and "drawdown" in result.halt_reason
    assert evaluate_go_no_go(result.metrics).passed is False


def test_daily_halt_lifts_at_midnight_for_the_whole_account() -> None:
    # Six 4h bars per day. The gap to 88 costs about 3% of the account: daily, not hard.
    falling = make_frame([100.0] * 4 + [88.0] * 8)
    calm = make_frame([100.0] * 12)
    markets = {
        "A": market(falling, [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        "B": market(calm, [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert result.daily_halts == 1
    assert result.halt_reason is None
    trades = result.trades_by_market["B"]
    assert trades[0].exit_reason == "kill_switch"
    assert trades[1].entry_time == calm.index[9]


def test_funding_is_charged_per_market_while_held() -> None:
    frame = make_frame([100.0] * 7)
    funding = pd.Series([0.0001, 0.0001], index=frame.index[[4, 5]])
    markets = {
        "A": market(frame, [0, 0, 1, 1, 0, 0, 0], funding),
        "B": market(frame, [0, 0, 0, 0, 0, 0, 0]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert result.trades_by_market["A"][0].funding_paid == pytest.approx(0.5)
    assert result.equity_curve.iloc[-1] == pytest.approx(9_992.0)


def test_markets_can_start_and_end_at_different_times() -> None:
    delisted = make_frame([100.0] * 6)
    late = make_frame([100.0] * 6, start="2025-01-01 16:00")
    markets = {
        "A": market(delisted, [0, 0, 1, 1, 1, 1]),
        "B": market(late, [0, 0, 1, 1, 1, 1]),
    }

    result = run_portfolio(markets, RISK, CONFIG)

    assert result.trades_by_market["A"][0].exit_reason == "end_of_data"
    assert result.trades_by_market["A"][0].exit_time == delisted.index[-1]
    assert result.trades_by_market["B"][0].entry_time == late.index[3]
    assert len(result.equity_curve) == len(delisted.index.union(late.index))


def test_portfolio_has_no_look_ahead() -> None:
    first = make_dummy_ohlc(days=200, timeframe="4h", seed=4)
    second = make_dummy_ohlc(days=200, timeframe="4h", seed=5)

    def run(rows: int) -> pd.Series:
        markets = {
            name: (frame.iloc[:rows], generate_signals(frame.iloc[:rows]), None)
            for name, frame in (("A", first), ("B", second))
        }
        return run_portfolio(markets, RiskConfig(), BacktestConfig()).equity_curve

    pd.testing.assert_series_equal(run(800).iloc[:-1], run(1_200).iloc[:799], check_exact=True)


def test_every_entry_passes_the_risk_engine() -> None:
    # ATR is undefined on the first bars, so the risk engine must refuse these entries.
    frame = make_frame([100.0] * 5)
    result = run_portfolio({"A": market(frame, [1, 1, 0, 0, 0])}, RISK, BacktestConfig(atr_period=4))

    assert result.trades_by_market["A"] == []
    assert result.rejected_entries == 2


def cached_market(data_dir, symbol: str, seed: int) -> None:
    frame = make_dummy_ohlc(days=300, timeframe="4h", seed=seed).rename_axis("timestamp")
    frame["volume"] = 1.0
    save_ohlcv(frame, history_path(data_dir, "binance", symbol, "4h"))
    funding = pd.Series(0.0001, index=frame.index[::2], name="funding_rate").rename_axis("timestamp")
    save_funding(funding, history_path(data_dir, "binance", symbol, FUNDING_FILE_LABEL))


def small_basket(data_dir) -> tuple[SuiteEntry, ...]:
    cached_market(data_dir, "BTC/USDT:USDT", 11)
    cached_market(data_dir, "ETH/USDT:USDT", 12)
    return (
        SuiteEntry("BTC", "BTC/USDT:USDT", "2025-01-01", "2025-10-01"),
        SuiteEntry("ETH", "ETH/USDT:USDT", "2025-01-01", "2025-10-01"),
    )


def test_basket_run_uses_defaults_and_ignores_environment(tmp_path, monkeypatch) -> None:
    entries = small_basket(tmp_path)
    baseline = run_portfolio_basket(entries, tmp_path, "binance", "4h").result.equity_curve

    monkeypatch.setenv("RISK_PER_TRADE", "0.05")

    pd.testing.assert_series_equal(
        run_portfolio_basket(entries, tmp_path, "binance", "4h").result.equity_curve, baseline
    )


def test_basket_run_refuses_a_missing_market(tmp_path) -> None:
    entries = small_basket(tmp_path) + (
        SuiteEntry("SOL", "SOL/USDT:USDT", "2025-01-01", "2025-10-01"),
    )

    with pytest.raises(FileNotFoundError):
        run_portfolio_basket(entries, tmp_path, "binance", "4h")


def test_report_states_verdict_and_per_market_results(tmp_path) -> None:
    report = format_portfolio_report(
        run_portfolio_basket(small_basket(tmp_path), tmp_path, "binance", "4h")
    )

    assert "VERDICT: " in report
    assert "BTC" in report and "ETH" in report
    assert "Peak exposure at open" in report


@pytest.mark.parametrize(("passed", "exit_code"), [(True, 0), (False, 1)])
def test_portfolio_command_exit_code_reflects_the_verdict(
    tmp_path, monkeypatch, passed: bool, exit_code: int
) -> None:
    entries = small_basket(tmp_path)
    monkeypatch.setattr(backtest, "DATA_DIR", tmp_path)
    monkeypatch.setattr(backtest, "BASKET_SUITE", entries)
    monkeypatch.setattr(
        backtest,
        "evaluate_go_no_go",
        lambda _: backtest.GoNoGo(passed=passed, failures=() if passed else ("failed",)),
    )
    monkeypatch.setattr("sys.argv", ["backtest", "--portfolio"])

    with pytest.raises(SystemExit) as raised:
        backtest.main()

    assert raised.value.code == exit_code
