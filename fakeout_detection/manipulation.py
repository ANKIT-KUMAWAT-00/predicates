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


