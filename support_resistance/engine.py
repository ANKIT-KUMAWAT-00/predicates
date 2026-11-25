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

    raw_clusters: List[List[SwingPoint]] = []
    grouped: dict[int, List[SwingPoint]] = {}
    for lbl, sp in zip(labels, swings):
        if lbl != -1:
            grouped.setdefault(int(lbl), []).append(sp)

    for pts in grouped.values():
        raw_clusters.extend(_split_wide_cluster(pts, max_cluster_span))

    # Also include recent unclustered extreme highs/lows if they define clear boundaries
    recent_extremes = [sp for sp, lbl in zip(swings, labels) if lbl == -1][-4:]
    for sp in recent_extremes:
        raw_clusters.append([sp])

    if not raw_clusters:
        for sp in swings[-4:]:
            raw_clusters.append([sp])

    highs_arr = df["high"].to_numpy(dtype=float)
    lows_arr = df["low"].to_numpy(dtype=float)
    closes_arr = df["close"].to_numpy(dtype=float)
    opens_arr = df["open"].to_numpy(dtype=float)
    times_arr = df["time"].to_numpy(dtype=int)
    n_bars = len(df)
    tf_weight = TIMEFRAME_WEIGHTS.get(timeframe, 0.75)

    zones: List[SRZone] = []
    half_band = min(0.22 * atr, current_price * 0.0003)

    for cid, pts in enumerate(raw_clusters):
        raw_prices = [p.price for p in pts]
        z_low = min(raw_prices) - half_band
        z_high = max(raw_prices) + half_band
        z_center = float(np.mean(raw_prices))

        touches = 0
        rejections: List[float] = []
        reactions: List[float] = []
        last_touch_idx = max(p.index for p in pts)
        last_touch_time = int(times_arr[min(last_touch_idx, n_bars - 1)])

        for i in range(n_bars):
            if lows_arr[i] <= z_high and highs_arr[i] >= z_low:
                touches += 1
                last_touch_idx = i
                last_touch_time = int(times_arr[i])
                rng = max(highs_arr[i] - lows_arr[i], 1e-6)
                if closes_arr[i] >= z_center:
                    wick = max(0.0, min(opens_arr[i], closes_arr[i]) - lows_arr[i])
                else:
                    wick = max(0.0, highs_arr[i] - max(opens_arr[i], closes_arr[i]))
                rejections.append(min(1.0, wick / rng))

                fwd_end = min(n_bars, i + 9)
                if fwd_end > i + 1:
                    if closes_arr[i] >= z_center:
                        move = float(np.max(highs_arr[i + 1 : fwd_end]) - z_center)
                    else:
                        move = float(z_center - np.min(lows_arr[i + 1 : fwd_end]))
                    reactions.append(max(0.0, move / atr))

        rejection_strength = float(np.mean(rejections)) if rejections else 0.3
        reaction_atr = float(np.mean(reactions)) if reactions else 0.5
        bars_ago = max(0, (n_bars - 1) - last_touch_idx)
        recency_score = math.exp(-bars_ago / max(30.0, n_bars * 0.25))

        dist_pct = abs(current_price - z_center) / max(current_price, 1e-6) * 100.0
        dist_atr = abs(current_price - z_center) / atr
        proximity_score = math.exp(-dist_atr / 6.0)

        # Cap raw touches contribution and weight multi-swing clusters higher
        swing_bonus = min(1.0, len(pts) / 3.0)
        touch_norm = 0.5 * min(1.0, touches / 10.0) + 0.5 * swing_bonus
        rej_norm = min(1.0, rejection_strength * 1.5)
        react_norm = min(1.0, reaction_atr / 3.0)

        raw_score = (
            0.25 * touch_norm
            + 0.18 * rej_norm
            + 0.20 * react_norm
            + 0.15 * proximity_score
            + 0.12 * recency_score
            + 0.10 * tf_weight
        ) * 100.0

        if current_price > z_high:
            z_type: Literal["support", "resistance", "pivot"] = "support"
        elif current_price < z_low:
            z_type = "resistance"
        else:
            z_type = "pivot"

        zones.append(
            SRZone(
                id=f"sr_{timeframe.value}_{cid}",
                zone_type=z_type,
                low=round(z_low, 4),
                high=round(z_high, 4),
                center=round(z_center, 4),
                touches=touches,
                rejection_strength=round(rejection_strength, 3),
                historical_reaction_atr=round(reaction_atr, 2),
                distance_pct=round(dist_pct, 3),
                recency_score=round(recency_score, 3),
                timeframe=timeframe.value,
                score=round(min(100.0, max(0.0, raw_score)), 1),
                last_touch_time=last_touch_time,
                clustering_method=method_used,
            )
        )

    zones.sort(key=lambda z: z.score, reverse=True)
    top_zones = zones[:max_zones]

    # Strict separation: nearest_support MUST be strictly below current_price (zone_type == "support")
    supports = [z for z in top_zones if z.zone_type == "support"]
    resistances = [z for z in top_zones if z.zone_type == "resistance"]
    nearest_sup = max(supports, key=lambda z: z.high) if supports else None
    nearest_res = min(resistances, key=lambda z: z.low) if resistances else None

    return SRAnalysisOutput(
        timeframe=timeframe.value,
        method=method_used,
        current_price=round(current_price, 4),
        atr14=round(atr, 4),
        zones=top_zones,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
    )
