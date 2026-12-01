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


