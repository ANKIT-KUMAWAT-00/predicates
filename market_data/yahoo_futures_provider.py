from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class YahooFuturesProvider(MarketDataProvider):
    """
    Free Yahoo Finance COMEX Gold Futures (GC=F) intraday OHLCV feed.
    Provides deep multi-day/multi-month historical candles across 1m/5m/15m/30m/1h.
    Limitation: Futures contract (futures-spot basis vs XAU/USD) and no Bid/Ask spread.
    """

    provider_id = "yahoo_gcf"
    provider_name = "COMEX Gold Futures GC=F (Yahoo)"
    BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "Mozilla/5.0"})

    @property
    def default_symbol(self) -> str:
        return "GC=F"

