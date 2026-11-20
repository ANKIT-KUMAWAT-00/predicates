from __future__ import annotations

from typing import List, Optional

import httpx

from config import Settings
from data_processing.processor import resample_candles
from data_processing.storage import MarketStorage
from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class SwissquoteLiveProvider(MarketDataProvider):
    """
    Free institutional Spot XAU/USD Bid/Ask feed from Swissquote public BBO API.
    No API key required. Aggregates real-time ticks into persisted OHLCV candles.
    """

    provider_id = "swissquote"
    provider_name = "Swissquote Live Spot (XAU/USD)"
    BASE_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument"

    def __init__(self, settings: Settings, storage: MarketStorage) -> None:
        self.settings = settings
        self.storage = storage
        self._client = httpx.AsyncClient(timeout=6.0, headers={"User-Agent": "XAUUSD-Quant-Terminal/1.0"})

    @property
    def default_symbol(self) -> str:
        return self.settings.swissquote_instrument or "XAU/USD"

