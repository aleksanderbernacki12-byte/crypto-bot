# CLAUDE.md — Systemspecifikation för Algoritmisk Kryptobot

## 1. Projektöversikt & Språkregler
Detta projekt är ett modulärt, händelsestyrt handelssystem i Python för automatiserad kryptohandel (Spot samt Perpetual Futures Long/Short) via `ccxt`.
- **Språkregel:** Kommunicera med användaren på **svenska**, men skriv all källkod, kommentarer, docstrings, loggmeddelanden och tester på **engelska**.
- **Grundprincip:** Kapitalbevarande går alltid före avkastning. Ingen kod får exekvera ordrar mot börsen utan att först passera riskmotorn (`risk_manager.py`) och ha verifierats i sandbox/paper-läge.

## 2. Teknisk Stack & Kommandon
- **Python:** 3.11+
- **Kärnbibliotek:** `ccxt`, `pandas`, `numpy`, `pydantic`, `python-dotenv`, `sqlite3` (inbyggt), `pytest`
- **Installera beroenden:** `pip install ccxt pandas numpy pydantic python-dotenv pytest`
- **Kör enhetstester:** `pytest tests/ -v`
- **Kör backtest:** `python -m src.backtest --symbol BTC/USDC:USDC --timeframe 4h --days 365`
- **Kör bot i Paper/Sandbox-läge:** `python -m src.main --mode paper`

## 3. Mappstruktur (Strikt Separation of Concerns)
Bygg och underhåll följande struktur:
```text
.
├── CLAUDE.md
├── .env.example
├── requirements.txt
├── data/                   # Lokal cache för historisk OHLCV-data (Parquet/CSV) & SQLite-databas
├── src/
│   ├── __init__.py
│   ├── config.py           # Pydantic-baserad konfiguration och miljövariabelladdning
│   ├── database.py         # SQLite-hantering för orderstate, positioner och idempotens
│   ├── exchange.py         # CCXT-wrapper med retry-logik, rate-limiting och sandbox-stöd
│   ├── indicators.py       # Rena matematiska funktioner (ingen I/O, noll look-ahead bias)
│   ├── strategy.py         # Signalgenerering (Long, Short, Exit, Hold)
│   ├── risk_manager.py     # Positionsstorlek, ATR-stop-loss, max drawdown & kill-switch
│   ├── execution.py        # Orderläggning (postOnly limit, server-side stop-loss, idempotens)
│   ├── backtest.py         # Realistisk backtestmotor med avgifter, spread, slippage & funding
│   └── main.py             # Huvudloop och schemaläggning
└── tests/
    ├── test_indicators.py  # Verifierar att inga signaler läcker framtida data (look-ahead test)
    ├── test_risk.py        # Verifierar positionsstorlek och kill-switches
    └── test_backtest.py    # Verifierar friktionsberäkningar
```
