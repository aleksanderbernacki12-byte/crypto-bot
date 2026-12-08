# crypto-bot (archived: NO-GO)

A trend-following crypto trading system that was **killed before it ever traded**, by criteria fixed in advance.
It stays here because how it was stopped matters more than the strategy.

## What was built

- **Risk engine** (`risk_manager.py`): 0.25 % of equity at risk per trade, ATR-based stops, 1x maximum leverage and a
  two-tier kill switch that halts trading at a 10 % drawdown from the high-water mark.
- **Backtest engine** (`backtest.py`) on Binance perpetual data including funding costs, with a robustness suite, a
  basket test across coins and a portfolio test on one shared account.
- **Strategy**: 20-bar breakout with an EMA 50/200 trend filter and a 10-bar trailing exit, long and short, on 4-hour bars.
- **Tests** for indicators, strategy, risk, backtest, portfolio and data download (`pytest tests/`).

## Why it was killed

The go/no-go criteria were committed before the final runs: profit factor and a maximum drawdown below 10 % on a
single shared account.

| Test | Result | Verdict |
|---|---|---|
| Basket | Max drawdown 14.26 % | NO-GO |
| Portfolio, one account | Max drawdown 10.32 %; the kill switch tripped on 2020-10-20 and left 88 % of 2020–2026 untraded | NO-GO |

The profit factor of 1.50 only covers the months before the kill switch tripped, so it does not rescue the result.
Order placement and live connections were then removed: `execution.py` and `main.py` are empty on purpose, and the
exchange client can only read public data.

## Run the evaluation

```sh
pip install -r requirements.txt
python -m src.backtest --suite       # robustness suite
python -m src.backtest --basket      # basket test, prints GO/NO-GO
python -m src.backtest --portfolio   # portfolio test on one account
```
