from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class KrakenPAXGProvider(MarketDataProvider):
    """
    Free 24/7 Kraken public REST market data for PAXG/USD (tokenized physical gold).
    Provides up to 720 real historical OHLCV candles across 1m/5m/15m/30m/1h + live Bid/Ask ticker.
    """

    provider_id = "kraken_paxg"
    provider_name = "Kraken PAXG/USD (24/7 Gold Proxy)"
    BASE_URL = "https://api.kraken.com/0/public"

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "XAUUSD-Quant-Terminal/1.0"})

    @property
    def default_symbol(self) -> str:
        return "PAXG/USD"

