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

    async def check_availability(self) -> ProviderInfo:
        try:
            q = await self.fetch_latest_quote(self.default_symbol)
            ok = q is not None and q.bid > 0
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="exchange_proxy",
                is_available=ok,
                is_spot_xauusd=False,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="PAXG/USD",
                supported_symbols=["PAXG/USD", "PAXGUSD"],
                limitations=(
                    "PAXG/USD is tokenized physical gold (1 PAXG = 1 troy oz) trading 24/7 on Kraken. "
                    "Trades at a small crypto-market premium/discount vs OTC Spot XAU/USD; ideal free 24/7 historical + live feed when MT5 is absent."
                ),
            )
        except Exception as exc:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="exchange_proxy",
                is_available=False,
                is_spot_xauusd=False,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="PAXG/USD",
                supported_symbols=["PAXG/USD"],
                limitations="Kraken public PAXG/USD feed.",
                unavailable_reason=str(exc),
            )

