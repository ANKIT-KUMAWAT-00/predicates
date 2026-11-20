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

    def _endpoint(self, symbol: Optional[str] = None) -> str:
        sym = (symbol or self.default_symbol).strip().upper()
        if sym in {"XAUUSD", "GOLD", "XAU_USD"}:
            base, quote = "XAU", "USD"
        elif "/" in sym:
            base, quote = sym.split("/", 1)
        else:
            base, quote = "XAU", "USD"
        return f"{self.BASE_URL}/{base}/{quote}"

    async def check_availability(self) -> ProviderInfo:
        try:
            quote = await self.fetch_latest_quote(self.default_symbol)
            ok = quote is not None and quote.bid > 0 and quote.ask > 0
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="spot_free",
                is_available=ok,
                is_spot_xauusd=True,
                supports_historical=False,
                supports_live_ticks=True,
                default_symbol="XAU/USD",
                supported_symbols=["XAU/USD", "XAUUSD", "GOLD"],
                limitations=(
                    "Free live institutional Spot XAU/USD BBO ticks (no API key). "
                    "Upstream has no historical candle REST endpoint, so candles accumulate from live ticks and persist in local DB."
                ),
                unavailable_reason=None if ok else "Empty BBO response from Swissquote.",
            )
        except Exception as exc:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="spot_free",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=False,
                supports_live_ticks=True,
                default_symbol="XAU/USD",
                supported_symbols=["XAU/USD", "XAUUSD", "GOLD"],
                limitations="Free live institutional Spot XAU/USD BBO ticks.",
                unavailable_reason=str(exc),
            )

