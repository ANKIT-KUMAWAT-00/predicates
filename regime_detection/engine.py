from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
import ruptures as rpt
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


RegimeLabel = Literal[
    "TRENDING_BULLISH",
    "TRENDING_BEARISH",
    "SIDEWAYS_RANGING",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
    "POTENTIAL_REGIME_TRANSITION",
]


class ChangePointEvent(BaseModel):
    index: int
    time: int
    method: Literal["PELT", "CUSUM"]
    note: str


