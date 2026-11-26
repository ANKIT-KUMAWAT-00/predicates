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

    post = ind.iloc[b_idx + 1 :]
    candles_since = len(post)
    curr = ind.iloc[-1]
    atr = max(float(curr["atr14"]), 1e-6)
    med_atr = max(float(ind["atr14"].tail(50).median()), 1e-6)
    vol_ratio = atr / med_atr
    vol_state: Literal["LOW", "NORMAL", "HIGH"] = (
        "HIGH" if vol_ratio > 1.35 else "LOW" if vol_ratio < 0.75 else "NORMAL"
    )

    z_low = breakout.zone_low
    z_high = breakout.zone_high
    level = breakout.level_price
    curr_close = float(curr["close"])
    curr_open = float(curr["open"])
    curr_high = float(curr["high"])
    curr_low = float(curr["low"])
    curr_rng = max(curr_high - curr_low, 1e-6)
    close_dir: Literal["BULLISH", "BEARISH", "NEUTRAL"] = (
        "BULLISH" if curr_close > curr_open else "BEARISH" if curr_close < curr_open else "NEUTRAL"
    )

    reasons: List[str] = []

    if breakout.direction == "BULLISH":
        direction: Literal["BULLISH_RETEST", "BEARISH_RETEST", "NONE"] = "BULLISH_RETEST"
        dist_atr = (curr_close - z_high) / atr
        min_post_low = float(post["low"].min())
        depth_atr = max(0.0, (z_high - min_post_low) / atr)
        touched_zone = min_post_low <= z_high + 0.25 * atr
        broke_below_fail = curr_close < z_low - 0.15 * atr

        # Check rejection wick on most recent touch bar
        touch_bars = post[post["low"] <= z_high + 0.25 * atr]
        if not touch_bars.empty:
            tb = touch_bars.iloc[-1]
            tb_rng = max(float(tb["high"]) - float(tb["low"]), 1e-6)
            rej_wick = max(0.0, min(float(tb["open"]), float(tb["close"])) - float(tb["low"])) / tb_rng
            tb_close = float(tb["close"])
            tb_time = int(tb["time"])
        else:
            rej_wick = max(0.0, min(curr_open, curr_close) - curr_low) / curr_rng
            tb_close = curr_close
            tb_time = int(curr["time"])

        mom_ok = float(curr["roc5"]) > 0 or float(curr["macd_hist"]) > 0

        if broke_below_fail:
            status: Literal["SUCCESSFUL", "FAILED", "PENDING", "NONE"] = "FAILED"
            reasons.append(f"Price fell back through broken zone floor ({z_low:.2f}).")
        elif touched_zone and curr_close > z_high and (rej_wick >= 0.30 or close_dir == "BULLISH") and tb_close >= z_low:
            status = "SUCCESSFUL"
            reasons.append(f"Price retested resistance-turned-support ({z_high:.2f}) with lower wick {rej_wick:.2f} and closed above.")
            if mom_ok:
                reasons.append("Momentum indicators confirm bullish continuation.")
        else:
            status = "PENDING"
            reasons.append(
                f"Price is {dist_atr:.2f} ATR above breakout level after {candles_since} bars; awaiting clean zone retest."
            )
    else:
        direction = "BEARISH_RETEST"
        dist_atr = (z_low - curr_close) / atr
        max_post_high = float(post["high"].max())
        depth_atr = max(0.0, (max_post_high - z_low) / atr)
        touched_zone = max_post_high >= z_low - 0.25 * atr
        broke_above_fail = curr_close > z_high + 0.15 * atr

        touch_bars = post[post["high"] >= z_low - 0.25 * atr]
        if not touch_bars.empty:
            tb = touch_bars.iloc[-1]
            tb_rng = max(float(tb["high"]) - float(tb["low"]), 1e-6)
            rej_wick = max(0.0, float(tb["high"]) - max(float(tb["open"]), float(tb["close"]))) / tb_rng
            tb_close = float(tb["close"])
            tb_time = int(tb["time"])
        else:
            rej_wick = max(0.0, curr_high - max(curr_open, curr_close)) / curr_rng
            tb_close = curr_close
            tb_time = int(curr["time"])

        mom_ok = float(curr["roc5"]) < 0 or float(curr["macd_hist"]) < 0

        if broke_above_fail:
            status = "FAILED"
            reasons.append(f"Price reclaimed above broken zone ceiling ({z_high:.2f}).")
        elif touched_zone and curr_close < z_low and (rej_wick >= 0.30 or close_dir == "BEARISH") and tb_close <= z_high:
            status = "SUCCESSFUL"
            reasons.append(f"Price retested broken support ({z_low:.2f}) with upper wick {rej_wick:.2f} and closed below.")
            if mom_ok:
                reasons.append("Momentum indicators confirm bearish continuation.")
        else:
            status = "PENDING"
            reasons.append(
                f"Price is {dist_atr:.2f} ATR below breakout level after {candles_since} bars; awaiting clean zone retest."
            )

    return RetestAnalysisOutput(
        timeframe=timeframe.value,
        direction=direction,
        status=status,
        retest_zone_low=z_low,
        retest_zone_high=z_high,
        breakout_level=level,
        candles_since_breakout=candles_since,
        distance_from_zone_atr=round(dist_atr, 3),
        retest_depth_atr=round(depth_atr, 3),
        rejection_wick_ratio=round(rej_wick, 3),
        closing_direction=close_dir,
        momentum_confirmed=mom_ok,
        volatility_state=vol_state,
        confirmation_time=tb_time if status == "SUCCESSFUL" else None,
        reasons=reasons,
    )
