from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class Timeframe(str, Enum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"

    @property
    def seconds(self) -> int:
        return {
            Timeframe.M1: 60,
            Timeframe.M5: 300,
            Timeframe.M15: 900,
            Timeframe.M30: 1800,
            Timeframe.H1: 3600,
        }[self]

    def align_timestamp(self, epoch_sec: int) -> int:
        step = self.seconds
        return (epoch_sec // step) * step


class ConnectionState(str, Enum):
    LIVE = "LIVE"
    DELAYED = "DELAYED"
    DISCONNECTED = "DISCONNECTED"


class QuoteTick(BaseModel):
    provider: str
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    spread_bps: float
    timestamp_ms: int
    timestamp_iso: str
    volume: float = 0.0
    is_live: bool = True
    note: Optional[str] = None

    @classmethod
    def from_bid_ask(
        cls,
        provider: str,
        symbol: str,
        bid: float,
        ask: float,
        timestamp_ms: Optional[int] = None,
        volume: float = 0.0,
        note: Optional[str] = None,
    ) -> "QuoteTick":
        ts_ms = timestamp_ms or int(datetime.now(timezone.utc).timestamp() * 1000)
        mid = round((bid + ask) / 2.0, 4)
        spread = round(max(0.0, ask - bid), 4)
        spread_bps = round((spread / mid) * 10_000, 2) if mid > 0 else 0.0
        ts_iso = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat()
        return cls(
            provider=provider,
            symbol=symbol,
            bid=round(bid, 4),
            ask=round(ask, 4),
            mid=mid,
            spread=spread,
            spread_bps=spread_bps,
            timestamp_ms=ts_ms,
            timestamp_iso=ts_iso,
            volume=volume,
            is_live=True,
            note=note,
        )


class Candle(BaseModel):
    time: int = Field(..., description="UTC Unix epoch seconds aligned to timeframe start")
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    tick_count: int = 1
    is_closed: bool = True
    provider: str = ""
    symbol: str = ""
    timeframe: Timeframe = Timeframe.M1


class DataQualityReport(BaseModel):
    total_candles: int
    duplicates_removed: int
    invalid_candles_dropped: int
    missing_intervals: int
    missing_timestamps: List[int] = Field(default_factory=list)
    first_timestamp: Optional[int] = None
    last_timestamp: Optional[int] = None


class ProviderInfo(BaseModel):
    id: str
    name: str
    category: str  # "broker" | "spot_free" | "exchange_proxy" | "futures_proxy" | "api_key"
    is_available: bool
    is_spot_xauusd: bool
    supports_historical: bool
    supports_live_ticks: bool
    default_symbol: str
    supported_symbols: List[str] = Field(default_factory=list)
    limitations: str
    unavailable_reason: Optional[str] = None


class ProviderRuntimeStatus(BaseModel):
    active_provider: str
    active_provider_name: str
    symbol: str
    connection_state: ConnectionState
    last_update_ms: Optional[int] = None
    last_update_iso: Optional[str] = None
    age_seconds: Optional[float] = None
    error_message: Optional[str] = None
    limitations: str = ""
    is_spot_xauusd: bool = True
    available_providers: List[ProviderInfo] = Field(default_factory=list)
    spot_reference_quote: Optional[QuoteTick] = None
