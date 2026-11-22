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

    async def check_availability(self) -> ProviderInfo:
        if not self.settings.twelvedata_api_key:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="api_key",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="XAU/USD",
                supported_symbols=["XAU/USD"],
                limitations="Free tier limited to 8 calls/min & 800 calls/day; requires TWELVEDATA_API_KEY.",
                unavailable_reason="TWELVEDATA_API_KEY not configured.",
            )
        try:
            q = await self.fetch_latest_quote("XAU/USD")
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="api_key",
                is_available=q is not None,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="XAU/USD",
                supported_symbols=["XAU/USD"],
                limitations="Twelve Data free tier (8 req/min).",
            )
        except Exception as exc:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="api_key",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="XAU/USD",
                supported_symbols=["XAU/USD"],
                limitations="Requires TWELVEDATA_API_KEY.",
                unavailable_reason=str(exc),
            )

