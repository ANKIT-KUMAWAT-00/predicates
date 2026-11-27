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


def detect_fakeouts(
    candles: List[Candle],
    structure: MarketStructureOutput,
    breakouts: BreakoutAnalysisOutput,
    timeframe: Timeframe,
) -> FakeoutAnalysisOutput:
    """
    Combine rule-based trap/rejection checks with Isolation Forest anomaly detection.
    Explicitly distinguishes liquidity sweeps from confirmed structural reversals.
    """
    if len(candles) < 25:
        return FakeoutAnalysisOutput(
            timeframe=timeframe.value,
            risk_level="LOW",
            trap_detected="NONE",
            sweep_guidance="Insufficient candles for fakeout analysis.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    closes = ind["close"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    vol_zs = ind["vol_zscore"].to_numpy(dtype=float)
    times = ind["time"].to_numpy(dtype=int)

    upper_wicks = highs - np.maximum(opens, closes)
    lower_wicks = np.minimum(opens, closes) - lows
    ranges = np.maximum(highs - lows, 1e-6)

