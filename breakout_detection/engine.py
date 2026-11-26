from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from support_resistance.engine import SRZone


class BreakoutEvent(BaseModel):
    direction: Literal["BULLISH", "BEARISH"]
    status: Literal["CONFIRMED", "POTENTIAL", "WEAK", "FAILED"]
    zone_id: str
    level_price: float
    zone_low: float
    zone_high: float
    breakout_time: int
    breakout_index: int
    close_price: float
    atr_distance: float
    body_to_wick_ratio: float
    momentum_roc5: float
    volume_zscore: float
    cusum_shift: bool
    iforest_anomaly: bool
    wick_only: bool = False
    reasons: List[str] = Field(default_factory=list)


class BreakoutAnalysisOutput(BaseModel):
    timeframe: str
    latest_breakout: Optional[BreakoutEvent] = None
    recent_breakouts: List[BreakoutEvent] = Field(default_factory=list)
    active_status: Literal["CONFIRMED", "POTENTIAL", "WEAK", "FAILED", "NONE"] = "NONE"
    summary: str = ""


