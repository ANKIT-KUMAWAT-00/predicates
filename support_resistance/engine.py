from __future__ import annotations

import math
from typing import List, Literal
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from market_structure.engine import SwingPoint, detect_swings


class SRZone(BaseModel):
    id: str
    zone_type: Literal["support", "resistance", "pivot"]
    low: float
    high: float
    center: float
    touches: int
    rejection_strength: float
    historical_reaction_atr: float
    distance_pct: float
    recency_score: float
    timeframe: str
    score: float = Field(..., ge=0.0, le=100.0)
    last_touch_time: int
    clustering_method: str


class SRAnalysisOutput(BaseModel):
    timeframe: str
    method: str
    current_price: float
    atr14: float
    zones: List[SRZone] = Field(default_factory=list)
    nearest_support: SRZone | None = None
    nearest_resistance: SRZone | None = None


TIMEFRAME_WEIGHTS = {
    Timeframe.M1: 0.55,
    Timeframe.M5: 0.70,
    Timeframe.M15: 0.85,
    Timeframe.M30: 0.92,
    Timeframe.H1: 1.00,
}


def _split_wide_cluster(pts: List[SwingPoint], max_span: float) -> List[List[SwingPoint]]:
    """Prevent DBSCAN chaining from merging swings into overly wide bands."""
    ordered = sorted(pts, key=lambda p: p.price)
    groups: List[List[SwingPoint]] = []
    curr: List[SwingPoint] = []
    for p in ordered:
        if not curr or (p.price - curr[0].price) <= max_span:
            curr.append(p)
        else:
            groups.append(curr)
            curr = [p]
    if curr:
        groups.append(curr)
    return groups


