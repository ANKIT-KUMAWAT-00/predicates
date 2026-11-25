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


