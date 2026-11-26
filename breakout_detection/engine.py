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


def detect_breakouts(
    candles: List[Candle],
    zones: List[SRZone],
    timeframe: Timeframe,
    lookback_bars: int = 24,
) -> BreakoutAnalysisOutput:
    if len(candles) < 25 or not zones:
        return BreakoutAnalysisOutput(
            timeframe=timeframe.value,
            summary="Insufficient candles or S/R zones for breakout detection.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    closes = ind["close"].to_numpy(dtype=float)
    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    atrs = ind["atr14"].to_numpy(dtype=float)
    rocs = ind["roc5"].to_numpy(dtype=float)
    vol_zs = ind["vol_zscore"].to_numpy(dtype=float)
    body_ratios = ind["body_ratio"].to_numpy(dtype=float)
    times = ind["time"].to_numpy(dtype=int)

    returns = np.diff(closes, prepend=closes[0]) / np.maximum(closes, 1e-6)
    cusum_flags = _compute_cusum_flags(returns)

    # Isolation Forest over candle expansion features (fit on historical portion before recent lookback)
    feats = np.column_stack(
        [
            np.abs(returns),
            (highs - lows) / np.maximum(atrs, 1e-6),
            body_ratios,
            np.clip(vol_zs, -5.0, 5.0),
        ]
    )
    train_end = max(20, len(feats) - lookback_bars)
    iforest = IsolationForest(contamination=0.06, random_state=42)
    iforest.fit(feats[:train_end])
    if_preds = iforest.predict(feats)  # -1 = anomaly

    start_idx = max(2, len(df) - lookback_bars)
    events: List[BreakoutEvent] = []

    for i in range(start_idx, len(df)):
        c_curr = closes[i]
        c_prev = closes[i - 1]
        o_curr = opens[i]
        h_curr = highs[i]
        l_curr = lows[i]
        atr = max(float(atrs[i]), 1e-6)
        b_ratio = float(body_ratios[i])
        roc = float(rocs[i])
        vz = float(vol_zs[i])
        cusum_hit = bool(cusum_flags[i])
        if_anom = bool(if_preds[i] == -1)
        t_curr = int(times[i])
        is_closed = bool(candles[i].is_closed)

        for z in zones[:8]:
            if z.zone_type == "pivot":
                continue
            # Check bullish breakout above resistance
            if c_prev <= z.high and (c_curr > z.high or h_curr > z.high):
                wick_only = c_curr <= z.high and h_curr > z.high
                atr_dist = (c_curr - z.high) / atr
                reasons: List[str] = []

                if wick_only:
                    status: Literal["CONFIRMED", "POTENTIAL", "WEAK", "FAILED"] = "FAILED"
                    reasons.append("Wick pierced above resistance but candle failed to close beyond zone.")
                else:
                    # Check subsequent bars for failure (closed back inside zone)
                    failed_later = False
                    if i < len(df) - 1:
                        if np.min(closes[i + 1 : min(len(df), i + 5)]) < z.high:
                            failed_later = True

                    if failed_later:
                        status = "FAILED"
                        reasons.append("Subsequent candle closed back inside broken resistance.")
                    else:
                        score_pts = 0
                        if atr_dist >= 0.25:
                            score_pts += 2
                            reasons.append(f"Close {atr_dist:.2f} ATR beyond resistance")
                        elif atr_dist > 0:
                            reasons.append(f"Shallow close ({atr_dist:.2f} ATR) beyond resistance")
                        if b_ratio >= 0.55:
                            score_pts += 1
                            reasons.append(f"Strong body ratio ({b_ratio:.2f})")
                        if roc > 0.05:
                            score_pts += 1
                            reasons.append(f"Positive momentum (ROC5={roc:.2f}%)")
                        if vz >= 0.5:
                            score_pts += 1
                            reasons.append(f"Elevated tick volume (z={vz:.2f})")
                        if cusum_hit:
                            score_pts += 1
                            reasons.append("CUSUM upward regime shift triggered")
                        if if_anom:
                            reasons.append("Isolation Forest flagged expansion anomaly")

                        if not is_closed:
                            status = "POTENTIAL"
                            reasons.append("Bar still forming (awaiting candle close)")
                        elif score_pts >= 4 and atr_dist >= 0.25 and b_ratio >= 0.5:
                            status = "CONFIRMED"
                        elif score_pts >= 2:
                            status = "POTENTIAL"
                        else:
                            status = "WEAK"

                events.append(
                    BreakoutEvent(
                        direction="BULLISH",
                        status=status,
                        zone_id=z.id,
                        level_price=z.high,
                        zone_low=z.low,
                        zone_high=z.high,
                        breakout_time=t_curr,
                        breakout_index=i,
                        close_price=round(c_curr, 4),
                        atr_distance=round(atr_dist, 3),
                        body_to_wick_ratio=round(b_ratio, 3),
                        momentum_roc5=round(roc, 3),
                        volume_zscore=round(vz, 2),
                        cusum_shift=cusum_hit,
                        iforest_anomaly=if_anom,
                        wick_only=wick_only,
                        reasons=reasons,
                    )
                )

            # Check bearish breakout below support
            elif c_prev >= z.low and (c_curr < z.low or l_curr < z.low):
                wick_only = c_curr >= z.low and l_curr < z.low
                atr_dist = (z.low - c_curr) / atr
                reasons = []

                if wick_only:
                    status = "FAILED"
                    reasons.append("Wick pierced below support but candle failed to close beyond zone.")
                else:
                    failed_later = False
                    if i < len(df) - 1:
                        if np.max(closes[i + 1 : min(len(df), i + 5)]) > z.low:
                            failed_later = True

                    if failed_later:
                        status = "FAILED"
                        reasons.append("Subsequent candle closed back inside broken support.")
                    else:
                        score_pts = 0
                        if atr_dist >= 0.25:
                            score_pts += 2
                            reasons.append(f"Close {atr_dist:.2f} ATR below support")
                        elif atr_dist > 0:
                            reasons.append(f"Shallow close ({atr_dist:.2f} ATR) below support")
                        if b_ratio >= 0.55:
                            score_pts += 1
                            reasons.append(f"Strong body ratio ({b_ratio:.2f})")
                        if roc < -0.05:
                            score_pts += 1
                            reasons.append(f"Negative momentum (ROC5={roc:.2f}%)")
                        if vz >= 0.5:
                            score_pts += 1
                            reasons.append(f"Elevated tick volume (z={vz:.2f})")
                        if cusum_hit:
                            score_pts += 1
                            reasons.append("CUSUM downward regime shift triggered")
                        if if_anom:
                            reasons.append("Isolation Forest flagged expansion anomaly")

                        if not is_closed:
                            status = "POTENTIAL"
                            reasons.append("Bar still forming (awaiting candle close)")
                        elif score_pts >= 4 and atr_dist >= 0.25 and b_ratio >= 0.5:
                            status = "CONFIRMED"
                        elif score_pts >= 2:
                            status = "POTENTIAL"
                        else:
                            status = "WEAK"

                events.append(
                    BreakoutEvent(
                        direction="BEARISH",
                        status=status,
                        zone_id=z.id,
                        level_price=z.low,
                        zone_low=z.low,
                        zone_high=z.high,
                        breakout_time=t_curr,
                        breakout_index=i,
                        close_price=round(c_curr, 4),
                        atr_distance=round(atr_dist, 3),
                        body_to_wick_ratio=round(b_ratio, 3),
                        momentum_roc5=round(roc, 3),
                        volume_zscore=round(vz, 2),
                        cusum_shift=cusum_hit,
                        iforest_anomaly=if_anom,
                        wick_only=wick_only,
                        reasons=reasons,
                    )
                )

    events.sort(key=lambda e: e.breakout_index)
    latest = events[-1] if events else None
    active_status = latest.status if latest else "NONE"
    summary = (
        f"Latest breakout: {latest.direction} {latest.status} at {latest.level_price:.2f} "
        f"(ATR dist={latest.atr_distance:.2f}, body={latest.body_to_wick_ratio:.2f})."
        if latest
        else "No recent S/R breakout detected in lookback window."
    )

    return BreakoutAnalysisOutput(
        timeframe=timeframe.value,
        latest_breakout=latest,
        recent_breakouts=events[-10:],
        active_status=active_status,
        summary=summary,
    )
