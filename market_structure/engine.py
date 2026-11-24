from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class SwingPoint(BaseModel):
    index: int
    time: int
    price: float
    kind: Literal["high", "low"]
    label: Literal["HH", "LH", "HL", "LL", "SH", "SL"]


class SupplyDemandZone(BaseModel):
    id: str
    zone_type: Literal["supply", "demand"]
    low: float
    high: float
    origin_time: int
    impulse_atr: float
    mitigated: bool


class LiquiditySweepEvent(BaseModel):
    time: int
    side: Literal["buy_side", "sell_side"]
    swept_level: float
    wick_extreme: float
    close_price: float
    candle_index: int
    note: str


class SessionLevels(BaseModel):
    prev_day_high: Optional[float] = None
    prev_day_low: Optional[float] = None
    current_day_high: Optional[float] = None
    current_day_low: Optional[float] = None
    prev_asian_high: Optional[float] = None
    prev_asian_low: Optional[float] = None
    prev_london_high: Optional[float] = None
    prev_london_low: Optional[float] = None
    prev_ny_high: Optional[float] = None
    prev_ny_low: Optional[float] = None


class MarketStructureOutput(BaseModel):
    timeframe: str
    trend_structure: Literal["BULLISH", "BEARISH", "RANGING"]
    last_swing_high: Optional[SwingPoint] = None
    last_swing_low: Optional[SwingPoint] = None
    swings: List[SwingPoint] = Field(default_factory=list)
    sequence: List[str] = Field(default_factory=list)
    supply_demand_zones: List[SupplyDemandZone] = Field(default_factory=list)
    liquidity_sweeps: List[LiquiditySweepEvent] = Field(default_factory=list)
    session_levels: SessionLevels = Field(default_factory=SessionLevels)
    summary: str = ""


def _session_name(hour_utc: int) -> str:
    if 0 <= hour_utc < 7:
        return "asian"
    if 7 <= hour_utc < 13:
        return "london"
    if 13 <= hour_utc < 21:
        return "ny"
    return "late_ny"


