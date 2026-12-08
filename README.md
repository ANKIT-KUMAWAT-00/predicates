# XAUUSD Quant Market Intelligence & Trading Assistant

Real-time Gold/USD market intelligence terminal with TradingView Lightweight Charts, FastAPI WebSockets, market structure analysis, DBSCAN/HDBSCAN S/R clustering, breakout/retest/fakeout engines, unsupervised ML (HMM, K-Means, PCA, Isolation Forest, PyTorch Autoencoder, CUSUM & PELT), macro fundamentals (DXY, US10Y, Fed RSS, Economic Calendar in IST), AI Decision Engine, and chronological walk-forward backtesting.

## Market Data Architecture & Provider Limitations

1. **MetaTrader 5 (`mt5`) — Primary Broker Architecture**:
   - Configurable broker symbol names (`XAUUSD`, `GOLD`, `XAUUSDm`, `XAUUSD.pro`, etc.).
   - **Platform Limitation**: Official `MetaTrader5` PyPI wheels only support Windows. On macOS/Linux, configure `MT5_BRIDGE_URL` to connect to a Windows/Wine MT5 HTTP bridge.
2. **Swissquote Live Spot (`swissquote`) — Free Institutional Spot XAU/USD (No API Key)**:
   - Streams live OTC Spot `XAU/USD` Bid/Ask ticks and computes real spread (`ask - bid`).
   - **Limitation**: Swissquote public BBO does not provide a historical candle REST endpoint; historical bars accumulate from live ticks and persist in SQLite/PostgreSQL.
3. **Kraken `PAXG/USD` (`kraken_paxg`) & Binance `PAXGUSDT` (`binance_paxg`) — Free 24/7 Historical + Live**:
   - Tokenized physical gold (1 PAXG = 1 troy oz) with immediate 720–1000 historical candles across `1m`, `5m`, `15m`, `30m`, `1h` and live Bid/Ask quotes.
   - **Limitation**: Trades on crypto exchanges at a small spread/discount relative to OTC FX Spot XAU/USD. Meanwhile, the header always tracks live Swissquote Spot `XAU/USD` Bid/Ask alongside it.
4. **COMEX Gold Futures `GC=F` (`yahoo_gcf`) — Free Deep Historical + Live**:
   - Deep intraday historical candles via Yahoo Finance.
   - **Limitation**: Futures contract (carries futures-spot basis, settlement breaks, and no live Bid/Ask spread).
5. **OANDA v20 (`oanda`) & Twelve Data (`twelvedata`)**:
   - Supported via `.env` (`OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, `TWELVEDATA_API_KEY`) for true Spot `XAU_USD` historical + live feeds.

## Local Development

```bash
# 1. Backend
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000

# 2. Frontend
cd frontend && npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173/`.

## Docker Compose (PostgreSQL + Redis + FastAPI + Vite)

```bash
docker compose up --build
```

## Tests

```bash
.venv/bin/pytest -v
```
