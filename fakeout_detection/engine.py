from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from breakout_detection.engine import BreakoutAnalysisOutput
from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from market_structure.engine import LiquiditySweepEvent, MarketStructureOutput


class FakeoutSignal(BaseModel):
    time: int
    trap_type: Literal["BULL_TRAP", "BEAR_TRAP"]
    level_price: float
    wick_extreme: float
    close_price: float
    rejection_wick_ratio: float
    iforest_anomaly: bool
    is_reversal_confirmed: bool
    note: str


class FakeoutAnalysisOutput(BaseModel):
    timeframe: str
    risk_level: Literal["LOW", "MODERATE", "HIGH", "EXTREME"]
    trap_detected: Literal["NONE", "BULL_TRAP", "BEAR_TRAP"]
    recent_fakeouts: List[FakeoutSignal] = Field(default_factory=list)
    liquidity_sweeps_count: int = 0
    sweep_guidance: str = ""
    reasons: List[str] = Field(default_factory=list)


