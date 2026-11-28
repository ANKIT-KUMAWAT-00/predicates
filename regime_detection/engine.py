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


class RegimeDetectionOutput(BaseModel):
    timeframe: str
    regime: RegimeLabel
    hmm_state: int
    hmm_state_probabilities: List[float] = Field(default_factory=list)
    hmm_entropy: float = 0.0
    kmeans_cluster: int = 0
    kmeans_label: str = ""
    pca_explained_variance: List[float] = Field(default_factory=list)
    pca_current_coords: List[float] = Field(default_factory=list)
    changepoints: List[ChangePointEvent] = Field(default_factory=list)
    bars_since_last_changepoint: Optional[int] = None
    volatility_percentile: float = 50.0
    evidence: List[str] = Field(default_factory=list)
    explanation: str = ""
    model_health: Literal["HEALTHY", "WARMUP", "DEGRADED"] = "HEALTHY"


def _cusum_indices(values: np.ndarray, k_std: float = 0.5, h_std: float = 3.5) -> List[int]:
    if len(values) < 20:
        return []
    mu = float(np.mean(values))
    sigma = max(float(np.std(values)), 1e-6)
    k = k_std * sigma
    h = h_std * sigma
    sp, sn = 0.0, 0.0
    hits: List[int] = []
    for i, x in enumerate(values):
        d = float(x) - mu
        sp = max(0.0, sp + d - k)
        sn = max(0.0, sn - d - k)
        if sp > h or sn > h:
            hits.append(i)
            sp, sn = 0.0, 0.0
    return hits


