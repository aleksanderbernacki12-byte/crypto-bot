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

## 4. Handelsstrategi & Matematiska Regler (Uppdaterad)
Systemet implementerar en Trend- & Breakout-strategi (Long/Short) på `4h`:

- **Indikatorer (`indicators.py`):**
  - `high_20`: 20-perioders rullande högsta (`df['high'].shift(1).rolling(20).max()`)
  - `low_20`: 20-perioders rullande lägsta (`df['low'].shift(1).rolling(20).min()`)
  - `high_10`: 10-perioders rullande högsta (används för Short exit)
  - `low_10`: 10-perioders rullande lägsta (används för Long exit)
  - `ema_50` & `ema_200`: Trendfilter.
  - `atr_14`: 14-perioders ATR.

- **In- och Utgångsregler (`strategy.py`):**
  - **LONG ENTRY:** Stängningskurs > `high_20` OCH `ema_50` > `ema_200`.
  - **LONG EXIT:** Stängningskurs < `low_10` (dynamisk trailing exit) ELLER hård ATR-stop träffas.
  - **SHORT ENTRY:** Stängningskurs < `low_20` OCH `ema_50` < `ema_200`.
  - **SHORT EXIT:** Stängningskurs > `high_10` (dynamisk trailing exit) ELLER hård ATR-stop träffas.

## 5. Riskregler (`risk_manager.py`)
1. **Risk per affär:** `0.0025` (0.25 % av kontots värde).
2. **Initial Stop-Loss:** Sätts vid entry till `2.0 * ATR` från inköpspriset. (Denna flyttas inte, men 10-perioders-exiten ovan agerar glidande vinsthemtagning).
3. **Max Hävstång:** `1.0x`
4. **Max Drawdown (Kill-switch):** `10.0 %` från High-Water Mark.

## 6. Projektstatus: ARKIVERAT (NO-GO)
Strategin underkändes i portföljtestet 2026-11-03 (`python -m src.backtest --portfolio`): Max Drawdown 10,32 % mot kravet under 10 %, med hård kill-switch 2020-10-20.
- All kod för LIVE-läge, API-nycklar och sandbox är borttagen, så `exchange.py` kan bara hämta publik data. Beskrivningarna av sandbox och orderläggning i avsnitt 1–3 gäller inte längre.
- Projektet är en backtest- och riskmotor utan live-koppling. `src/execution.py` och `src/main.py` är avsiktligt tomma, och kommandot för Paper/Sandbox-läge i avsnitt 2 fungerar inte.
- Bygg ingen orderläggning eller live-körning utan ett nytt, uttryckligt beslut och ett nytt GO på förbestämda kriterier.
