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

    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        sym = self.resolve_symbol(symbol)
        range_map = {
            Timeframe.M1: "5d",
            Timeframe.M5: "1mo",
            Timeframe.M15: "1mo",
            Timeframe.M30: "1mo",
            Timeframe.H1: "3mo",
        }
        resp = await self._client.get(
            f"{self.BASE_URL}/{sym}",
            params={"interval": timeframe.value, "range": range_map[timeframe]},
        )
        resp.raise_for_status()
        chart = resp.json().get("chart", {})
        results = chart.get("result") or []
        if not results:
            return []

        res = results[0]
        timestamps = res.get("timestamp") or []
        quote = (res.get("indicators") or {}).get("quote", [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        vols = quote.get("volume") or []

        candles: List[Candle] = []
        for idx, ts in enumerate(timestamps):
            o = opens[idx] if idx < len(opens) else None
            h = highs[idx] if idx < len(highs) else None
            l = lows[idx] if idx < len(lows) else None
            c = closes[idx] if idx < len(closes) else None
            v = vols[idx] if idx < len(vols) else 0
            if None in (o, h, l, c):
                continue
            candles.append(
                Candle(
                    time=int(ts),
                    open=float(o),
                    high=float(h),
                    low=float(l),
                    close=float(c),
                    volume=float(v or 0),
                    tick_count=max(1, int(v or 1)),
                    is_closed=idx < len(timestamps) - 1,
                    provider=self.provider_id,
                    symbol=sym,
                    timeframe=timeframe,
                )
            )
        return candles[-limit:]

    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        sym = self.resolve_symbol(symbol)
        resp = await self._client.get(
            f"{self.BASE_URL}/{sym}",
            params={"interval": "1m", "range": "1d"},
        )
        resp.raise_for_status()
        results = resp.json().get("chart", {}).get("result") or []
        if not results:
            return None
        meta = results[0].get("meta", {})
        price = float(meta.get("regularMarketPrice") or 0)
        if price <= 0:
            return None
        mkt_ts = int(meta.get("regularMarketTime") or datetime.now(timezone.utc).timestamp())
        return QuoteTick.from_bid_ask(
            provider=self.provider_id,
            symbol=sym,
            bid=price,
            ask=price,
            timestamp_ms=mkt_ts * 1000,
            volume=1.0,
            note="COMEX Futures last trade (no bid/ask spread)",
        )

    async def close(self) -> None:
        await self._client.aclose()
