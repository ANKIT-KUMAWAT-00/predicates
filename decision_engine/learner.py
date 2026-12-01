from __future__ import annotations

import json
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from data_processing.storage import MarketStorage
from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class LearnedLesson(BaseModel):
    side: Literal["BUY", "SELL"]
    entry_time: int
    outcome: Literal["WIN", "LOSS", "TIMEOUT"]
    mfe_atr: float
    mae_atr: float
    source: Literal["LIVE_DB", "WALK_FORWARD"]
    note: str


class AdaptiveLearnerOutput(BaseModel):
    timeframe: str
    total_lessons: int = 0
    db_live_lessons: int = 0
    db_live_win_rate: Optional[float] = None
    learned_win_rate: Optional[float] = None
    learned_tp_atr: float = 1.4
    learned_sl_atr: float = 1.3
    mistake_veto_buy: bool = False
    mistake_veto_sell: bool = False
    buy_veto_reason: str = ""
    sell_veto_reason: str = ""
    recent_lessons: List[LearnedLesson] = Field(default_factory=list)
    summary: str = ""


def build_setup_feature_vector(
    ind_df: pd.DataFrame,
    idx: int,
    nearest_res: Optional[float] = None,
    nearest_sup: Optional[float] = None,
) -> List[float]:
    """Extract normalized 6D state vector strictly using bars <= idx (zero look-ahead)."""
    closes = ind_df["close"].to_numpy(dtype=float)
    highs = ind_df["high"].to_numpy(dtype=float)
    lows = ind_df["low"].to_numpy(dtype=float)
    opens = ind_df["open"].to_numpy(dtype=float)
    atr = max(float(ind_df["atr14"].iloc[idx]), 1e-6)

    w_start = max(0, idx - 20)
    seg_c = closes[w_start : idx + 1]
    net = abs(seg_c[-1] - seg_c[0]) if len(seg_c) > 1 else 0.0
    path = float(np.sum(np.abs(np.diff(seg_c)))) if len(seg_c) > 1 else 1.0
    er20 = net / max(path, 1e-6)

    ema20 = float(ind_df["ema20"].iloc[idx])
    ema50 = float(ind_df["ema50"].iloc[idx])
    trend_dist = (ema20 - ema50) / atr

    rsi_norm = (float(ind_df["rsi14"].iloc[idx]) - 50.0) / 50.0
    roc5 = float(ind_df["roc5"].iloc[idx])

    rng = max(highs[idx] - lows[idx], 1e-6)
    wick_ratio = (rng - abs(closes[idx] - opens[idx])) / rng

    px = closes[idx]
    if nearest_res and nearest_res > px:
        room_up = min(5.0, (nearest_res - px) / atr)
    else:
        room_up = 2.5
    if nearest_sup and nearest_sup < px:
        room_dn = min(5.0, (px - nearest_sup) / atr)
    else:
        room_dn = 2.5

    return [
        round(er20, 4),
        round(np.clip(trend_dist, -3.0, 3.0), 4),
        round(rsi_norm, 4),
        round(np.clip(roc5, -2.0, 2.0), 4),
        round(wick_ratio, 4),
        round(min(room_up, room_dn), 4),
    ]


