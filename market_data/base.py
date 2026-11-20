from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class MarketDataProvider(ABC):
    """Abstract interface for real-time and historical Gold/XAUUSD providers."""

    provider_id: str
    provider_name: str

    @abstractmethod
    async def check_availability(self) -> ProviderInfo:
        """Check whether the provider can connect right now without simulating data."""

    @abstractmethod
    async def fetch_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        limit: int = 500,
    ) -> List[Candle]:
        """Return historical candles in chronological order (oldest -> newest)."""

    @abstractmethod
    async def fetch_latest_quote(self, symbol: str) -> Optional[QuoteTick]:
        """Fetch latest real-time Bid/Ask/Mid quote."""

    def resolve_symbol(self, requested_symbol: Optional[str] = None) -> str:
        return requested_symbol or self.default_symbol

    @property
    @abstractmethod
    def default_symbol(self) -> str:
        ...
