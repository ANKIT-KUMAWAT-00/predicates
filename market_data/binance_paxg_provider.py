from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import httpx

from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class BinancePAXGProvider(MarketDataProvider):
    """
    Free 24/7 Binance public REST market data for PAXGUSDT (tokenized physical gold).
    Provides up to 1000 historical OHLCV candles across 1m/5m/15m/30m/1h + live bookTicker Bid/Ask.
    """

    provider_id = "binance_paxg"
    provider_name = "Binance PAXG/USDT (24/7 Gold Proxy)"
    BASE_URL = "https://api.binance.com/api/v3"

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "XAUUSD-Quant-Terminal/1.0"})

    @property
    def default_symbol(self) -> str:
        return "PAXGUSDT"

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
                default_symbol="PAXGUSDT",
                supported_symbols=["PAXGUSDT", "PAXG/USDT"],
                limitations=(
                    "PAXGUSDT is tokenized physical gold quoted in USDT on Binance (24/7). "
                    "May trade slightly below/above OTC Spot XAU/USD due to USDT peg & crypto orderflow."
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
                default_symbol="PAXGUSDT",
                supported_symbols=["PAXGUSDT"],
                limitations="Binance public PAXGUSDT feed.",
                unavailable_reason=str(exc),
            )

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        sym = self.resolve_symbol(symbol)
        resp = await self._client.get(
            f"{self.BASE_URL}/klines",
            params={"symbol": "PAXGUSDT", "interval": timeframe.value, "limit": min(limit, 1000)},
        )
        resp.raise_for_status()
        rows = resp.json()
        candles: List[Candle] = []
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        for r in rows:
            close_time_ms = int(r[6])
            candles.append(
                Candle(
                    time=int(r[0]) // 1000,
                    open=float(r[1]),
                    high=float(r[2]),
                    low=float(r[3]),
                    close=float(r[4]),
                    volume=float(r[5]),
                    tick_count=int(r[8]),
                    is_closed=close_time_ms < now_ms,
                    provider=self.provider_id,
                    symbol=sym,
                    timeframe=timeframe,
                )
            )
        return candles

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        sym = self.resolve_symbol(symbol)
        resp = await self._client.get(f"{self.BASE_URL}/ticker/bookTicker", params={"symbol": "PAXGUSDT"})
        resp.raise_for_status()
        d = resp.json()
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=sym,
            bid=float(d["bidPrice"]),
            ask=float(d["askPrice"]),
            timestamp_ms=int(datetime.now(timezone.utc).timestamp() * 1000),
            volume=1.0,
            note="Binance PAXGUSDT Live BookTicker",
        )

    async def close(self) -> None:
        await self._client.aclose()
