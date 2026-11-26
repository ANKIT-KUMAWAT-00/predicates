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


def analyze_retest(
    candles: List[Candle],
    breakout: Optional[BreakoutEvent],
    timeframe: Timeframe,
) -> RetestAnalysisOutput:
    """
    After a valid breakout (CONFIRMED or POTENTIAL), track price returning
    to the broken S/R zone and classify the retest outcome.
    """
    if (
        breakout is None
        or breakout.status in {"FAILED", "WEAK"}
        or breakout.wick_only
        or len(candles) < 10
    ):
        return RetestAnalysisOutput(
            timeframe=timeframe.value,
            reasons=["No active confirmed/potential breakout to monitor for retest."],
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    b_idx = breakout.breakout_index
    n = len(df)
    if b_idx >= n - 1:
        return RetestAnalysisOutput(
            timeframe=timeframe.value,
            direction="BULLISH_RETEST" if breakout.direction == "BULLISH" else "BEARISH_RETEST",
            status="PENDING",
            retest_zone_low=breakout.zone_low,
            retest_zone_high=breakout.zone_high,
            breakout_level=breakout.level_price,
            candles_since_breakout=0,
            reasons=["Breakout occurred on current candle; awaiting pullback/retest."],
        )

