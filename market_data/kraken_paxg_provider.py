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

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        sym = self.resolve_symbol(symbol)
        interval_map = {
            Timeframe.M1: 1,
            Timeframe.M5: 5,
            Timeframe.M15: 15,
            Timeframe.M30: 30,
            Timeframe.H1: 60,
        }
        resp = await self._client.get(
            f"{self.BASE_URL}/OHLC",
            params={"pair": "PAXGUSD", "interval": interval_map[timeframe]},
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            raise RuntimeError(f"Kraken OHLC error: {data['error']}")
        result = data.get("result", {})
        rows = None
        for k, v in result.items():
            if k != "last" and isinstance(v, list):
                rows = v
                break
        if not rows:
            return []

        rows = rows[-limit:]
        candles: List[Candle] = []
        for idx, r in enumerate(rows):
            # [time, open, high, low, close, vwap, volume, count]
            candles.append(
                Candle(
                    time=int(r[0]),
                    open=float(r[1]),
                    high=float(r[2]),
                    low=float(r[3]),
                    close=float(r[4]),
                    volume=float(r[6]),
                    tick_count=int(r[7]),
                    is_closed=idx < len(rows) - 1,
                    provider=self.provider_id,
                    symbol=sym,
                    timeframe=timeframe,
                )
            )
        return candles

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        sym = self.resolve_symbol(symbol)
        resp = await self._client.get(f"{self.BASE_URL}/Ticker", params={"pair": "PAXGUSD"})
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            return None
        result = data.get("result", {})
        pair_data = next((v for v in result.values() if isinstance(v, dict)), None)
        if not pair_data:
            return None
        ask = float(pair_data["a"][0])
        bid = float(pair_data["b"][0])
        vol_24h = float(pair_data["v"][0])
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=sym,
            bid=bid,
            ask=ask,
            timestamp_ms=int(datetime.now(timezone.utc).timestamp() * 1000),
            volume=1.0,
            note=f"Kraken PAXG/USD 24/7 Live BBO (24h vol: {vol_24h:.2f})",
        )

    async def close(self) -> None:
        await self._client.aclose()
