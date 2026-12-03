from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from market_structure.engine import detect_swings


class BacktestTrade(BaseModel):
    side: Literal["BUY", "SELL"]
    entry_time: int
    exit_time: int
    entry_price: float
    exit_price: float
    sl: float
    tp: float
    pnl_net: float
    duration_bars: int
    regime_bucket: Literal["NORMAL", "HIGH_VOL_SHOCK"]
    fold: int
    exit_reason: Literal["TP", "SL", "TIME_STOP"]


class BacktestPeriodMetrics(BaseModel):
    label: str
    total_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    expectancy_usd: float
    avg_trade_duration_bars: float
    net_pnl_usd: float


