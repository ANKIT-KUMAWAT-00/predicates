from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from config import Settings
from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class OandaProvider(MarketDataProvider):
    """
    OANDA v20 Practice/Live API provider for true Spot XAU_USD historical + live Bid/Ask.
    Requires a free OANDA practice API key (OANDA_API_KEY + OANDA_ACCOUNT_ID).
    """

    provider_id = "oanda"
    provider_name = "OANDA v20 (Spot XAU_USD)"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        host = (
            "https://api-fxtrade.oanda.com"
            if settings.oanda_environment == "live"
            else "https://api-fxpractice.oanda.com"
        )
        self.base_url = f"{host}/v3"
        headers = {}
        if settings.oanda_api_key:
            headers["Authorization"] = f"Bearer {settings.oanda_api_key}"
        self._client = httpx.AsyncClient(timeout=8.0, headers=headers)

    @property
    def default_symbol(self) -> str:
        return "XAU_USD"

