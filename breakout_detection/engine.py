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


def _compute_cusum_flags(returns: np.ndarray, k_sigma: float = 0.5, h_sigma: float = 3.0) -> np.ndarray:
    """Two-sided tabular CUSUM change-point detector on standardized returns."""
    n = len(returns)
    flags = np.zeros(n, dtype=bool)
    if n < 20:
        return flags

    sigma = max(float(np.std(returns[: max(20, n // 2)])), 1e-6)
    k = k_sigma * sigma
    h = h_sigma * sigma
    s_pos = 0.0
    s_neg = 0.0
    mean_r = float(np.mean(returns))

    for i in range(n):
        x = returns[i] - mean_r
        s_pos = max(0.0, s_pos + x - k)
        s_neg = max(0.0, s_neg - x - k)
        if s_pos > h or s_neg > h:
            flags[i] = True
            s_pos = 0.0
            s_neg = 0.0
    return flags


