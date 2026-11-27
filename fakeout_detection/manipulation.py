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

    # 3. Core body overlap density (20th-80th percentile box vs total range)
    q_low = float(np.percentile(np.minimum(opens, closes), 15))
    q_high = float(np.percentile(np.maximum(opens, closes), 85))
    inside_cnt = sum(1 for c in closes if q_low <= c <= q_high)
    overlap_ratio = inside_cnt / len(closes)

    # 4. Equal highs / equal lows liquidity pools within 0.35 ATR
    tol = 0.35 * atr
    eq_pools = 0
    for i in range(len(highs) - 2):
        if any(abs(highs[i] - highs[j]) <= tol for j in range(i + 2, len(highs))):
            eq_pools += 1
        if any(abs(lows[i] - lows[j]) <= tol for j in range(i + 2, len(lows))):
            eq_pools += 1
    eq_pools = min(eq_pools, 10)

    # Zone boundaries from recent range extremes inside window
    z_low = round(float(np.percentile(lows, 10)), 2)
    z_high = round(float(np.percentile(highs, 90)), 2)
    curr_px = float(closes[-1])
    price_inside = (z_low - 0.15 * atr) <= curr_px <= (z_high + 0.15 * atr)

    # Composite manipulation score (0-100)
    er_score = max(0.0, min(1.0, (0.35 - er) / 0.30)) * 45.0
    wick_score = max(0.0, min(1.0, (wick_dom - 0.8) / 1.5)) * 25.0
    ov_score = max(0.0, min(1.0, (overlap_ratio - 0.5) / 0.4)) * 15.0
    eq_score = min(1.0, eq_pools / 5.0) * 15.0
    manip_score = round(er_score + wick_score + ov_score + eq_score, 1)

    in_manip = bool(price_inside and (manip_score >= 52.0 or er < 0.22))

    reasons: List[str] = []
    if er < 0.25:
        reasons.append(f"Low Efficiency Ratio (ER={er:.2f}) — high two-way chop.")
    if wick_dom >= 1.4:
        reasons.append(f"Heavy stop-hunt wicks (wick/body={wick_dom:.2f}x).")
    if eq_pools >= 3:
        reasons.append(f"{eq_pools} Equal High/Low liquidity pools inviting sweeps.")
    if not reasons:
        reasons.append(f"Clean directional efficiency (ER={er:.2f}).")

    escape = (
        f"Wait for decisive candle close outside manipulation box {z_low:.2f}–{z_high:.2f} (> 0.4 ATR beyond boundary)."
        if in_manip
        else f"Price outside manipulation chop (ER={er:.2f})."
    )

    return ManipulationZoneOutput(
        timeframe=timeframe.value,
        in_manipulation_zone=in_manip,
        zone_low=z_low,
        zone_high=z_high,
        efficiency_ratio=round(er, 3),
        wick_dominance=round(wick_dom, 2),
        overlap_ratio=round(overlap_ratio, 2),
        equal_high_low_pools=eq_pools,
        manipulation_score=manip_score,
        escape_condition=escape,
        reasons=reasons,
    )
