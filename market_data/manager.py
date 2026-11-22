from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from config import Settings
from data_processing.processor import apply_tick_to_candles, sanitize_and_deduplicate
from data_processing.storage import MarketStorage
from market_data.base import MarketDataProvider
from market_data.binance_paxg_provider import BinancePAXGProvider
from market_data.kraken_paxg_provider import KrakenPAXGProvider
from market_data.models import (
    Candle,
    ConnectionState,
    DataQualityReport,
    ProviderInfo,
    ProviderRuntimeStatus,
    QuoteTick,
    Timeframe,
)
from market_data.mt5_provider import MT5Provider
from market_data.oanda_provider import OandaProvider
from market_data.swissquote_provider import SwissquoteLiveProvider
from market_data.twelvedata_provider import TwelveDataProvider
from market_data.yahoo_futures_provider import YahooFuturesProvider

logger = logging.getLogger(__name__)


class MarketDataManager:
    """
    Coordinates live market data providers, maintains timeframe candle buffers,
    persists live ticks into OHLCV bars, handles reconnect backoff, and broadcasts
    live updates to connected WebSocket subscribers.
    """

    def __init__(self, settings: Settings, storage: MarketStorage) -> None:
        self.settings = settings
        self.storage = storage

        self.swissquote = SwissquoteLiveProvider(settings, storage)
        self.providers: Dict[str, MarketDataProvider] = {
            "mt5": MT5Provider(settings),
            "oanda": OandaProvider(settings),
            "twelvedata": TwelveDataProvider(settings),
            "swissquote": self.swissquote,
            "kraken_paxg": KrakenPAXGProvider(),
            "binance_paxg": BinancePAXGProvider(),
            "yahoo_gcf": YahooFuturesProvider(),
        }
        self.provider_infos: Dict[str, ProviderInfo] = {}

        self.active_provider_id: str = "swissquote"
        self.active_symbol: str = "XAU/USD"
        self.last_quote: Optional[QuoteTick] = None
        self.spot_reference_quote: Optional[QuoteTick] = None
        self.last_update_ms: Optional[int] = None
        self.last_error: Optional[str] = None

        # Candle cache keyed by (provider_id, symbol, timeframe)
        self._candles: Dict[Tuple[str, str, Timeframe], List[Candle]] = {}
        self._quality: Dict[Tuple[str, str, Timeframe], DataQualityReport] = {}
        self._historical_loaded: Set[Tuple[str, str, Timeframe]] = set()
        self._subscribers: Set[asyncio.Queue[Dict[str, Any]]] = set()

        self._poll_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        await self.refresh_providers()
        await self._select_initial_provider()
        self._stop_event.clear()
        self._poll_task = asyncio.create_task(self._live_loop(), name="market-data-live-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        for p in self.providers.values():
            close_fn = getattr(p, "close", None)
            if close_fn:
                await close_fn()

