from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from breakout_detection.engine import BreakoutEvent
from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class RetestAnalysisOutput(BaseModel):
    timeframe: str
    direction: Literal["BULLISH_RETEST", "BEARISH_RETEST", "NONE"] = "NONE"
    status: Literal["SUCCESSFUL", "FAILED", "PENDING", "NONE"] = "NONE"
    retest_zone_low: Optional[float] = None
    retest_zone_high: Optional[float] = None
    breakout_level: Optional[float] = None
    candles_since_breakout: int = 0
    distance_from_zone_atr: Optional[float] = None
    retest_depth_atr: Optional[float] = None
    rejection_wick_ratio: Optional[float] = None
    closing_direction: Optional[Literal["BULLISH", "BEARISH", "NEUTRAL"]] = None
    momentum_confirmed: bool = False
    volatility_state: Literal["LOW", "NORMAL", "HIGH"] = "NORMAL"
    confirmation_time: Optional[int] = None
    reasons: List[str] = Field(default_factory=list)


