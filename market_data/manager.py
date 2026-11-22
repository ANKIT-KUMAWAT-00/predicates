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


