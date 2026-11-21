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

    def _normalize_instrument(self, symbol: Optional[str]) -> str:
        s = (symbol or self.default_symbol).strip().upper()
        if s in {"XAUUSD", "XAU/USD", "GOLD"}:
            return "XAU_USD"
        return s.replace("/", "_")

    async def check_availability(self) -> ProviderInfo:
        if not self.settings.oanda_api_key or not self.settings.oanda_account_id:
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="api_key",
                is_available=False,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="XAU_USD",
                supported_symbols=["XAU_USD"],
                limitations="Requires free OANDA Practice API key & Account ID in .env.",
                unavailable_reason="OANDA_API_KEY / OANDA_ACCOUNT_ID not configured.",
            )
        try:
            q = await self.fetch_latest_quote("XAU_USD")
            return ProviderInfo(
                id=self.provider_id,
                name=self.provider_name,
                category="api_key",
                is_available=q is not None,
                is_spot_xauusd=True,
                supports_historical=True,
                supports_live_ticks=True,
                default_symbol="XAU_USD",
                supported_symbols=["XAU_USD"],
                limitations="OANDA Practice/Live FX & Bullion feed.",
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
                default_symbol="XAU_USD",
                supported_symbols=["XAU_USD"],
                limitations="Requires OANDA API key.",
                unavailable_reason=str(exc),
            )

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        inst = self._normalize_instrument(symbol)
        gran_map = {
            Timeframe.M1: "M1",
            Timeframe.M5: "M5",
            Timeframe.M15: "M15",
            Timeframe.M30: "M30",
            Timeframe.H1: "H1",
        }
        resp = await self._client.get(
            f"{self.base_url}/instruments/{inst}/candles",
            params={"granularity": gran_map[timeframe], "count": min(limit, 5000), "price": "M"},
        )
        resp.raise_for_status()
        candles: List[Candle] = []
        for c in resp.json().get("candles", []):
            mid = c.get("mid") or {}
            ts = int(datetime.fromisoformat(c["time"].replace("Z", "+00:00")).timestamp())
            candles.append(
                Candle(
                    time=ts,
                    open=float(mid["o"]),
                    high=float(mid["h"]),
                    low=float(mid["l"]),
                    close=float(mid["c"]),
                    volume=float(c.get("volume", 0)),
                    tick_count=int(c.get("volume", 1)),
                    is_closed=bool(c.get("complete", True)),
                    provider=self.provider_id,
                    symbol=inst,
                    timeframe=timeframe,
                )
            )
        return candles

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        if not self.settings.oanda_account_id:
            return None
        inst = self._normalize_instrument(symbol)
        resp = await self._client.get(
            f"{self.base_url}/accounts/{self.settings.oanda_account_id}/pricing",
            params={"instruments": inst},
        )
        resp.raise_for_status()
        prices = resp.json().get("prices", [])
        if not prices:
            return None
        p = prices[0]
        bid = float(p["bids"][0]["price"])
        ask = float(p["asks"][0]["price"])
        ts_ms = int(datetime.fromisoformat(p["time"].replace("Z", "+00:00")).timestamp() * 1000)
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=inst,
            bid=bid,
            ask=ask,
            timestamp_ms=ts_ms,
            volume=1.0,
            note="OANDA v20 Spot XAU_USD",
        )

    async def close(self) -> None:
        await self._client.aclose()
