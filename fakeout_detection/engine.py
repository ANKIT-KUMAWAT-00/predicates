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

    feats = np.column_stack(
        [
            ranges / atrs,
            upper_wicks / ranges,
            lower_wicks / ranges,
            np.clip(vol_zs, -5.0, 5.0),
        ]
    )
    iforest = IsolationForest(contamination=0.07, random_state=42)
    iforest.fit(feats)
    anom_flags = iforest.predict(feats) == -1

    signals: List[FakeoutSignal] = []
    reasons: List[str] = []

    # Evaluate liquidity sweeps against structural confirmation (do NOT auto-classify as reversal)
    sweeps: List[LiquiditySweepEvent] = structure.liquidity_sweeps
    for sw in sweeps[-5:]:
        idx = min(sw.candle_index, len(df) - 1)
        rng = ranges[idx]
        if sw.side == "buy_side":
            rej_ratio = float(upper_wicks[idx] / rng)
            # Only consider reversal bias if HTF/local structure isn't strongly opposing or follow-through bar closed bearish
            follow_bear = idx + 1 < len(df) and closes[idx + 1] < opens[idx + 1]
            if rej_ratio >= 0.40 or follow_bear:
                signals.append(
                    FakeoutSignal(
                        time=sw.time,
                        trap_type="BULL_TRAP",
                        level_price=sw.swept_level,
                        wick_extreme=sw.wick_extreme,
                        close_price=sw.close_price,
                        rejection_wick_ratio=round(rej_ratio, 3),
                        iforest_anomaly=bool(anom_flags[idx]),
                        is_reversal_confirmed=bool(follow_bear and structure.trend_structure != "BULLISH"),
                        note=(
                            f"Buy-side sweep above {sw.swept_level:.2f} with {rej_ratio:.0%} upper rejection wick. "
                            + ("Bearish follow-through present." if follow_bear else "Sweep alone is not a confirmed reversal.")
                        ),
                    )
                )
        else:
            rej_ratio = float(lower_wicks[idx] / rng)
            follow_bull = idx + 1 < len(df) and closes[idx + 1] > opens[idx + 1]
            if rej_ratio >= 0.40 or follow_bull:
                signals.append(
                    FakeoutSignal(
                        time=sw.time,
                        trap_type="BEAR_TRAP",
                        level_price=sw.swept_level,
                        wick_extreme=sw.wick_extreme,
                        close_price=sw.close_price,
                        rejection_wick_ratio=round(rej_ratio, 3),
                        iforest_anomaly=bool(anom_flags[idx]),
                        is_reversal_confirmed=bool(follow_bull and structure.trend_structure != "BEARISH"),
                        note=(
                            f"Sell-side sweep below {sw.swept_level:.2f} with {rej_ratio:.0%} lower rejection wick. "
                            + ("Bullish follow-through present." if follow_bull else "Sweep alone is not a confirmed reversal.")
                        ),
                    )
                )

    # Also incorporate failed breakouts
    for bo in breakouts.recent_breakouts[-4:]:
        if bo.status == "FAILED":
            trap: Literal["BULL_TRAP", "BEAR_TRAP"] = (
                "BULL_TRAP" if bo.direction == "BULLISH" else "BEAR_TRAP"
            )
            idx = min(bo.breakout_index, len(df) - 1)
            rej = float((upper_wicks[idx] if trap == "BULL_TRAP" else lower_wicks[idx]) / ranges[idx])
            signals.append(
                FakeoutSignal(
                    time=bo.breakout_time,
                    trap_type=trap,
                    level_price=bo.level_price,
                    wick_extreme=float(highs[idx] if trap == "BULL_TRAP" else lows[idx]),
                    close_price=bo.close_price,
                    rejection_wick_ratio=round(rej, 3),
                    iforest_anomaly=bo.iforest_anomaly,
                    is_reversal_confirmed=False,
                    note=f"Failed {bo.direction.lower()} breakout around {bo.level_price:.2f} closed back inside range.",
                )
            )

    signals.sort(key=lambda s: s.time)
    # Deduplicate by (time, trap_type) so one bar touching multiple zones isn't double-counted
    deduped_signals: List[FakeoutSignal] = []
    seen_keys = set()
    for s in signals:
        k = (s.time, s.trap_type)
        if k not in seen_keys:
            seen_keys.add(k)
            deduped_signals.append(s)
    signals = deduped_signals

    recent_window = len(df) - 6
    recent_anoms = int(np.sum(anom_flags[max(0, recent_window) :]))
    recent_sigs = [s for s in signals if s.time >= int(times[max(0, recent_window)])]

    risk_pts = 0
    if len(recent_sigs) >= 2:
        risk_pts += 2
        reasons.append(f"{len(recent_sigs)} trap/failed-breakout signal(s) in last 6 bars.")
    elif len(recent_sigs) == 1:
        risk_pts += 1
        reasons.append("1 trap/failed-breakout signal in last 6 bars.")
    if recent_anoms >= 2:
        risk_pts += 1
        reasons.append(f"Isolation Forest flagged {recent_anoms} abnormal rejection/range candle(s) recently.")
    if breakouts.active_status == "FAILED":
        risk_pts += 1
        reasons.append("Most recent breakout attempt FAILED (closed back inside range).")

    if risk_pts >= 4:
        risk: Literal["LOW", "MODERATE", "HIGH", "EXTREME"] = "EXTREME"
    elif risk_pts == 3:
        risk = "HIGH"
    elif risk_pts >= 1:
        risk = "MODERATE"
    else:
        risk = "LOW"
        reasons.append("No recent failed breakouts or extreme rejection traps detected.")

    trap_detected: Literal["NONE", "BULL_TRAP", "BEAR_TRAP"] = (
        recent_sigs[-1].trap_type if recent_sigs else "NONE"
    )
    guidance = (
        "Liquidity sweeps detected; treat sweeps as stop-runs requiring structural break + follow-through before calling a reversal."
        if sweeps
        else "No active liquidity sweeps in recent bars."
    )

    return FakeoutAnalysisOutput(
        timeframe=timeframe.value,
        risk_level=risk,
        trap_detected=trap_detected,
        recent_fakeouts=signals[-6:],
        liquidity_sweeps_count=len(sweeps),
        sweep_guidance=guidance,
        reasons=reasons,
    )
