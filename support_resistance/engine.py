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


def cluster_support_resistance(
    candles: List[Candle],
    timeframe: Timeframe,
    swings: List[SwingPoint] | None = None,
    use_hdbscan: bool = False,
    max_zones: int = 10,
) -> SRAnalysisOutput:
    """
    Cluster swing high/low prices into compact, ATR-bounded support and resistance zones
    using DBSCAN or HDBSCAN, then score each zone across 6 quantitative factors.
    """
    if len(candles) < 20:
        last_close = candles[-1].close if candles else 0.0
        return SRAnalysisOutput(
            timeframe=timeframe.value,
            method="DBSCAN",
            current_price=last_close,
            atr14=0.0,
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)
    current_price = float(ind["close"].iloc[-1])
    atr = max(float(ind["atr14"].iloc[-1]), current_price * 0.0002, 0.1)

    if swings is None:
        swings = detect_swings(df, left_bars=3, right_bars=3)

    if len(swings) < 3:
        return SRAnalysisOutput(
            timeframe=timeframe.value,
            method="DBSCAN",
            current_price=round(current_price, 4),
            atr14=round(atr, 4),
        )

    prices = np.array([[s.price] for s in swings], dtype=float)
    # Keep epsilon proportional to ATR so 1m zones stay tight (never multi-dollar chaining)
    eps = max(0.45 * atr, current_price * 0.00025)
    max_cluster_span = max(1.1 * atr, current_price * 0.0006)

    method_used = "DBSCAN"
    labels: np.ndarray

    if use_hdbscan and len(swings) >= 8:
        try:
            import hdbscan  # type: ignore

            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=2,
                min_samples=1,
                cluster_selection_epsilon=float(eps),
            )
            labels = clusterer.fit_predict(prices)
            method_used = "HDBSCAN"
        except Exception:
            labels = DBSCAN(eps=eps, min_samples=2).fit_predict(prices)
    else:
        labels = DBSCAN(eps=eps, min_samples=2).fit_predict(prices)

