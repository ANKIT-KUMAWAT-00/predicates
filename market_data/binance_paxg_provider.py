from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class BinancePAXGProvider(MarketDataProvider):
    """
    Free 24/7 Binance public REST market data for PAXGUSDT (tokenized physical gold).
    Provides up to 1000 historical OHLCV candles across 1m/5m/15m/30m/1h + live bookTicker Bid/Ask.
    """

    provider_id = "binance_paxg"
    provider_name = "Binance PAXG/USDT (24/7 Gold Proxy)"
    BASE_URL = "https://api.binance.com/api/v3"

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "XAUUSD-Quant-Terminal/1.0"})

    @property
    def default_symbol(self) -> str:
        return "PAXGUSDT"

