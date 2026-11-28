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


def analyze_market_regime(
    candles: List[Candle],
    timeframe: Timeframe,
) -> RegimeDetectionOutput:
    """
    Combine HMM, K-Means, PCA, CUSUM, and PELT (ruptures) to classify the
    current market regime and explain the quantitative evidence behind it.
    """
    if len(candles) < 40:
        return RegimeDetectionOutput(
            timeframe=timeframe.value,
            regime="SIDEWAYS_RANGING",
            hmm_state=0,
            model_health="WARMUP",
            evidence=[f"Only {len(candles)} candles available; minimum 40 required for HMM/PELT."],
            explanation="Model warming up — awaiting more historical bars.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    closes = ind["close"].to_numpy(dtype=float)
    atrs = ind["atr14"].to_numpy(dtype=float)
    times = ind["time"].to_numpy(dtype=int)

    log_ret = np.diff(np.log(np.maximum(closes, 1e-6)), prepend=np.log(max(closes[0], 1e-6)))
    atr_pct = atrs / np.maximum(closes, 1e-6) * 100.0
    roc5 = ind["roc5"].to_numpy(dtype=float)
    body_ratio = ind["body_ratio"].to_numpy(dtype=float)
    rsi_norm = (ind["rsi14"].to_numpy(dtype=float) - 50.0) / 50.0
    vol_z = np.clip(ind["vol_zscore"].to_numpy(dtype=float), -4.0, 4.0)

    X_raw = np.column_stack([log_ret * 100.0, atr_pct, roc5, body_ratio, rsi_norm, vol_z])
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 1. PCA dimensionality reduction
    n_pca = min(3, X_scaled.shape[1])
    pca = PCA(n_components=n_pca, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_var = [round(float(v), 3) for v in pca.explained_variance_ratio_]
    pca_curr = [round(float(v), 3) for v in X_pca[-1]]

    # 2. Hidden Markov Model (4 states)
    n_states = 4 if len(X_scaled) >= 80 else 3
    hmm_features = X_scaled[:, :3]  # returns, ATR%, momentum
    try:
        hmm = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=150,
            random_state=42,
        )
        hmm.fit(hmm_features)
        post_probs = hmm.predict_proba(hmm_features)
        states = hmm.predict(hmm_features)
        health: Literal["HEALTHY", "WARMUP", "DEGRADED"] = "HEALTHY"
    except Exception:
        states = np.zeros(len(X_scaled), dtype=int)
        post_probs = np.ones((len(X_scaled), 1))
        health = "DEGRADED"

