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

