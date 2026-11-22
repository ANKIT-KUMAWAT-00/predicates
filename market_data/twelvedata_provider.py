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

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        if not self.settings.twelvedata_api_key:
            raise RuntimeError("TWELVEDATA_API_KEY not configured.")
        sym = self._normalize_symbol(symbol)
        interval_map = {
            Timeframe.M1: "1min",
            Timeframe.M5: "5min",
            Timeframe.M15: "15min",
            Timeframe.M30: "30min",
            Timeframe.H1: "1h",
        }
        resp = await self._client.get(
            f"{self.BASE_URL}/time_series",
            params={
                "symbol": sym,
                "interval": interval_map[timeframe],
                "outputsize": min(limit, 5000),
                "timezone": "UTC",
                "apikey": self.settings.twelvedata_api_key,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        values = data.get("values") or []
        candles: List[Candle] = []
        for row in reversed(values):
            dt = datetime.strptime(row["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            candles.append(
                Candle(
                    time=int(dt.timestamp()),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row.get("volume") or 0),
                    tick_count=1,
                    is_closed=True,
                    provider=self.provider_id,
                    symbol=sym,
                    timeframe=timeframe,
                )
            )
        return candles

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        if not self.settings.twelvedata_api_key:
            return None
        sym = self._normalize_symbol(symbol)
        resp = await self._client.get(
            f"{self.BASE_URL}/price",
            params={"symbol": sym, "apikey": self.settings.twelvedata_api_key},
        )
        resp.raise_for_status()
        price = float(resp.json().get("price") or 0)
        if price <= 0:
            return None
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=sym,
            bid=price,
            ask=price,
            note="Twelve Data XAU/USD",
        )

    async def close(self) -> None:
        await self._client.aclose()
