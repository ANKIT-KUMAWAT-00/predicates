from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from config import Settings
from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class TwelveDataProvider(MarketDataProvider):
    """
    Twelve Data free-tier provider for Spot XAU/USD historical + live quotes.
    Requires TWELVEDATA_API_KEY in .env (free tier has 8 req/min & 800 req/day limit).
    """

    provider_id = "twelvedata"
    provider_name = "Twelve Data (Spot XAU/USD)"
    BASE_URL = "https://api.twelvedata.com"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(timeout=8.0)

    @property
    def default_symbol(self) -> str:
        return "XAU/USD"

    def _normalize_symbol(self, symbol: Optional[str]) -> str:
        s = (symbol or self.default_symbol).strip().upper()
        if s in {"XAUUSD", "GOLD", "XAU_USD"}:
            return "XAU/USD"
        return s

