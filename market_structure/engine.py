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


def compute_session_levels(df: pd.DataFrame) -> SessionLevels:
    if df.empty:
        return SessionLevels()

    dts = [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in df["time"]]
    dates = [dt.date() for dt in dts]
    sessions = [(_session_name(dt.hour), dt.date()) for dt in dts]

    tmp = df.copy()
    tmp["date"] = dates
    tmp["session"] = [s[0] for s in sessions]

    unique_days = sorted(tmp["date"].unique())
    levels = SessionLevels()

    if unique_days:
        curr_day = unique_days[-1]
        curr_df = tmp[tmp["date"] == curr_day]
        levels.current_day_high = round(float(curr_df["high"].max()), 4)
        levels.current_day_low = round(float(curr_df["low"].min()), 4)
    if len(unique_days) >= 2:
        prev_day = unique_days[-2]
        prev_df = tmp[tmp["date"] == prev_day]
        levels.prev_day_high = round(float(prev_df["high"].max()), 4)
        levels.prev_day_low = round(float(prev_df["low"].min()), 4)

    # Most recent completed Asian / London / NY sessions
    current_dt = dts[-1]
    current_sess = (_session_name(current_dt.hour), current_dt.date())

    for s_name, attr_h, attr_l in [
        ("asian", "prev_asian_high", "prev_asian_low"),
        ("london", "prev_london_high", "prev_london_low"),
        ("ny", "prev_ny_high", "prev_ny_low"),
    ]:
        grouped = tmp[tmp["session"] == s_name].groupby("date")
        days_for_sess = sorted(grouped.groups.keys())
        completed_days = [d for d in days_for_sess if (s_name, d) != current_sess]
        if completed_days:
            target_df = grouped.get_group(completed_days[-1])
            setattr(levels, attr_h, round(float(target_df["high"].max()), 4))
            setattr(levels, attr_l, round(float(target_df["low"].min()), 4))

    return levels


def detect_supply_demand_zones(ind_df: pd.DataFrame, max_zones: int = 8) -> List[SupplyDemandZone]:
    if len(ind_df) < 10:
        return []

    zones: List[SupplyDemandZone] = []
    opens = ind_df["open"].to_numpy(dtype=float)
    highs = ind_df["high"].to_numpy(dtype=float)
    lows = ind_df["low"].to_numpy(dtype=float)
    closes = ind_df["close"].to_numpy(dtype=float)
    atrs = ind_df["atr14"].to_numpy(dtype=float)
    times = ind_df["time"].to_numpy(dtype=int)

    for i in range(1, len(ind_df) - 1):
        atr = max(float(atrs[i]), 1e-6)
        body = closes[i] - opens[i]
        abs_body = abs(body)
        rng = max(highs[i] - lows[i], 1e-6)
        body_ratio = abs_body / rng

        if abs_body >= 1.35 * atr and body_ratio >= 0.6:
            base_low = float(lows[i - 1])
            base_high = float(highs[i - 1])
            if body > 0:
                # Bullish displacement -> Demand zone at base candle
                mitigated = bool(np.min(lows[i + 1 :]) <= base_high)
                zones.append(
                    SupplyDemandZone(
                        id=f"dem_{times[i-1]}",
                        zone_type="demand",
                        low=round(base_low, 4),
                        high=round(base_high, 4),
                        origin_time=int(times[i - 1]),
                        impulse_atr=round(abs_body / atr, 2),
                        mitigated=mitigated,
                    )
                )
            else:
                # Bearish displacement -> Supply zone at base candle
                mitigated = bool(np.max(highs[i + 1 :]) >= base_low)
                zones.append(
                    SupplyDemandZone(
                        id=f"sup_{times[i-1]}",
                        zone_type="supply",
                        low=round(base_low, 4),
                        high=round(base_high, 4),
                        origin_time=int(times[i - 1]),
                        impulse_atr=round(abs_body / atr, 2),
                        mitigated=mitigated,
                    )
                )

    # Prefer unmitigated and most recent zones
    zones.sort(key=lambda z: (not z.mitigated, z.origin_time), reverse=True)
    return zones[:max_zones]


def detect_liquidity_sweeps(
    df: pd.DataFrame,
    swings: List[SwingPoint],
    lookback_bars: int = 40,
) -> List[LiquiditySweepEvent]:
    if df.empty or not swings:
        return []

    sweeps: List[LiquiditySweepEvent] = []
    start_idx = max(0, len(df) - lookback_bars)
    swing_highs = [s for s in swings if s.kind == "high"]
    swing_lows = [s for s in swings if s.kind == "low"]

    for i in range(start_idx, len(df)):
        row = df.iloc[i]
        t = int(row["time"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])

        # Buy-side liquidity sweep above a prior swing high (wick above, close back below)
        prior_hs = [s for s in swing_highs if s.index < i - 1]
        for sh in prior_hs[-4:]:
            if h > sh.price and c < sh.price:
                sweeps.append(
                    LiquiditySweepEvent(
                        time=t,
                        side="buy_side",
                        swept_level=sh.price,
                        wick_extreme=round(h, 4),
                        close_price=round(c, 4),
                        candle_index=i,
                        note=f"Wick swept swing high {sh.price:.2f} and closed back inside at {c:.2f}",
                    )
                )
                break

        # Sell-side liquidity sweep below a prior swing low (wick below, close back above)
        prior_ls = [s for s in swing_lows if s.index < i - 1]
        for sl in prior_ls[-4:]:
            if l < sl.price and c > sl.price:
                sweeps.append(
                    LiquiditySweepEvent(
                        time=t,
                        side="sell_side",
                        swept_level=sl.price,
                        wick_extreme=round(l, 4),
                        close_price=round(c, 4),
                        candle_index=i,
                        note=f"Wick swept swing low {sl.price:.2f} and closed back inside at {c:.2f}",
                    )
                )
                break

    return sweeps[-10:]


def analyze_market_structure(
    candles: List[Candle],
    timeframe: Timeframe,
    left_bars: int = 3,
    right_bars: int = 3,
) -> MarketStructureOutput:
    if len(candles) < 15:
        return MarketStructureOutput(
            timeframe=timeframe.value,
            trend_structure="RANGING",
            summary="Insufficient candles for swing structure classification.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind_df = compute_indicators_df(df)
    swings = detect_swings(df, left_bars=left_bars, right_bars=right_bars)

    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    last_sh = highs[-1] if highs else None
    last_sl = lows[-1] if lows else None

    recent_labels = [s.label for s in swings[-6:] if s.label in {"HH", "HL", "LH", "LL"}]
    bull_pts = sum(1 for x in recent_labels if x in {"HH", "HL"})
    bear_pts = sum(1 for x in recent_labels if x in {"LH", "LL"})

    if bull_pts >= bear_pts + 2 or (
        last_sh and last_sl and last_sh.label == "HH" and last_sl.label == "HL"
    ):
        trend: Literal["BULLISH", "BEARISH", "RANGING"] = "BULLISH"
    elif bear_pts >= bull_pts + 2 or (
        last_sh and last_sl and last_sh.label == "LH" and last_sl.label == "LL"
    ):
        trend = "BEARISH"
    else:
        trend = "RANGING"

    sd_zones = detect_supply_demand_zones(ind_df)
    sweeps = detect_liquidity_sweeps(df, swings)
    sess = compute_session_levels(df)

    seq = [s.label for s in swings[-8:]]
    summary = (
        f"{timeframe.value.upper()} structure is {trend} "
        f"(recent swings: {' -> '.join(seq) if seq else 'none'}). "
        f"Active S/D zones: {sum(1 for z in sd_zones if not z.mitigated)} unmitigated; "
        f"recent sweeps: {len(sweeps)}."
    )

    return MarketStructureOutput(
        timeframe=timeframe.value,
        trend_structure=trend,
        last_swing_high=last_sh,
        last_swing_low=last_sl,
        swings=swings[-30:],
        sequence=seq,
        supply_demand_zones=sd_zones,
        liquidity_sweeps=sweeps,
        session_levels=sess,
        summary=summary,
    )
