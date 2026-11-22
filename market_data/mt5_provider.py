from __future__ import annotations

import platform
from datetime import datetime, timezone
from typing import List, Optional

import httpx

from config import Settings
from market_data.base import MarketDataProvider
from market_data.models import Candle, ProviderInfo, QuoteTick, Timeframe


class MT5Provider(MarketDataProvider):
    """
    MetaTrader 5 provider supporting:
    1) Native MetaTrader5 Python package (Windows with running MT5 terminal)
    2) Remote MT5_BRIDGE_URL HTTP gateway (for macOS/Linux Docker deployments)
    Supports broker-specific symbol names (XAUUSD, GOLD, XAUUSDm, XAUUSD.pro, etc.).
    """

    provider_id = "mt5"
    provider_name = "MetaTrader 5 (Broker)"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._mt5 = None
        self._resolved_symbol: Optional[str] = None

    @property
    def default_symbol(self) -> str:
        return self._resolved_symbol or self.settings.xauusd_symbol

    def _try_import_native(self):
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5  # type: ignore

            self._mt5 = mt5
            return mt5
        except ImportError:
            return None

