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


