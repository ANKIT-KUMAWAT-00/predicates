from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class ManipulationZoneOutput(BaseModel):
    timeframe: str
    in_manipulation_zone: bool = False
    zone_low: Optional[float] = None
    zone_high: Optional[float] = None
    efficiency_ratio: float = 1.0
    wick_dominance: float = 1.0
    overlap_ratio: float = 0.0
    equal_high_low_pools: int = 0
    manipulation_score: float = Field(0.0, ge=0.0, le=100.0)
    escape_condition: str = ""
    reasons: List[str] = Field(default_factory=list)


def detect_manipulation_zone(
    candles: List[Candle],
    timeframe: Timeframe,
    window: int = 20,
) -> ManipulationZoneOutput:
    """
    Detect stop-hunt / chop / manipulation ranges where directional follow-through fails:
    - Low Kaufman Efficiency Ratio (ER < 0.25)
    - High wick-to-body ratio across the window
    - Tight overlapping bar bodies + equal highs / equal lows liquidity pools
    """
    if len(candles) < window + 5:
        return ManipulationZoneOutput(
            timeframe=timeframe.value,
            escape_condition="Insufficient bars for manipulation zone analysis.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)
    recent = ind.iloc[-window:]

    closes = recent["close"].to_numpy(dtype=float)
    opens = recent["open"].to_numpy(dtype=float)
    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)
    atr = max(float(ind["atr14"].iloc[-1]), closes[-1] * 0.0002, 0.1)

    # 1. Kaufman Efficiency Ratio
    net_move = abs(closes[-1] - closes[0])
    total_path = float(np.sum(np.abs(np.diff(closes))))
    er = float(net_move / max(total_path, 1e-6))

    # 2. Wick dominance over bodies
    bodies = np.abs(closes - opens)
    wicks = (highs - np.maximum(opens, closes)) + (np.minimum(opens, closes) - lows)
    wick_dom = float(np.sum(wicks) / max(float(np.sum(bodies)), 1e-6))

