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


def detect_swings(
    df: pd.DataFrame,
    left_bars: int = 3,
    right_bars: int = 3,
) -> List[SwingPoint]:
    """Detect non-repainting fractal swing highs and swing lows, labeled HH/LH/HL/LL."""
    n = len(df)
    if n < left_bars + right_bars + 1:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=int)

    raw_swings: List[tuple[int, int, float, Literal["high", "low"]]] = []
    for i in range(left_bars, n - right_bars):
        win_h = highs[i - left_bars : i + right_bars + 1]
        win_l = lows[i - left_bars : i + right_bars + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) >= 1:
            # Ensure strict local peak on left to avoid flat plateau duplicates
            if highs[i] > np.max(highs[i - left_bars : i]):
                raw_swings.append((i, int(times[i]), float(highs[i]), "high"))
        if lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) >= 1:
            if lows[i] < np.min(lows[i - left_bars : i]):
                raw_swings.append((i, int(times[i]), float(lows[i]), "low"))

    raw_swings.sort(key=lambda x: x[0])

    labeled: List[SwingPoint] = []
    prev_high: Optional[float] = None
    prev_low: Optional[float] = None

    for idx, t, price, kind in raw_swings:
        if kind == "high":
            if prev_high is None:
                lbl: Literal["HH", "LH", "HL", "LL", "SH", "SL"] = "SH"
            elif price > prev_high:
                lbl = "HH"
            else:
                lbl = "LH"
            prev_high = price
        else:
            if prev_low is None:
                lbl = "SL"
            elif price > prev_low:
                lbl = "HL"
            else:
                lbl = "LL"
            prev_low = price

        labeled.append(SwingPoint(index=idx, time=t, price=round(price, 4), kind=kind, label=lbl))

    return labeled


