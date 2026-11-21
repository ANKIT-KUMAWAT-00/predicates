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

    async def check_availability(self) -> ProviderInfo:
        try:
            q = await self.fetch_latest_quote(self.default_symbol)
            ok = q is not None and q.mid > 0
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="futures_proxy",
                is_available=ok,
                is_spot_xauusd=False,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="GC=F",
                supported_symbols=["GC=F"],
                limitations=(
                    "COMEX Gold Futures (GC=F), not OTC Spot XAU/USD: includes futures-spot basis/carry, "
                    "COMEX daily settlement breaks, and no live Bid/Ask spread."
                ),
            )
        except Exception as exc:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="futures_proxy",
                is_available=False,
                is_spot_xauusd=False,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="GC=F",
                supported_symbols=["GC=F"],
                limitations="COMEX Gold Futures (GC=F) via Yahoo Finance.",
                unavailable_reason=str(exc),
            )

