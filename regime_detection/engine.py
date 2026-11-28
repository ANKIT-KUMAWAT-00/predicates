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

    curr_state = int(states[-1])
    curr_probs = [round(float(p), 3) for p in post_probs[-1]]
    entropy = float(-np.sum([p * math.log(max(p, 1e-12)) for p in post_probs[-1]]))
    max_entropy = math.log(max(len(curr_probs), 2))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Empirical profile of the current HMM state
    state_mask = states == curr_state
    state_mean_ret = float(np.mean(log_ret[state_mask]) * 100.0) if np.any(state_mask) else 0.0
    state_mean_atr = float(np.mean(atr_pct[state_mask])) if np.any(state_mask) else float(atr_pct[-1])

    # 3. K-Means behavior clustering
    n_clusters = 4 if len(X_scaled) >= 60 else 3
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    km_labels = km.fit_predict(X_pca)
    curr_km = int(km_labels[-1])
    km_mask = km_labels == curr_km
    km_ret = float(np.mean(roc5[km_mask])) if np.any(km_mask) else 0.0
    km_atr = float(np.mean(atr_pct[km_mask])) if np.any(km_mask) else float(atr_pct[-1])
    med_atr_pct = float(np.median(atr_pct))

    if km_atr > med_atr_pct * 1.25:
        km_desc = "High-Volatility Expansion"
    elif km_ret > 0.06:
        km_desc = "Bullish Momentum Cluster"
    elif km_ret < -0.06:
        km_desc = "Bearish Momentum Cluster"
    else:
        km_desc = "Low-Momentum Compression"

    # 4. Change-point detection (PELT via ruptures + CUSUM)
    cp_events: List[ChangePointEvent] = []
    signal_2d = np.column_stack([log_ret * 100.0, atr_pct])
    try:
        min_sz = max(8, len(signal_2d) // 20)
        algo = rpt.Pelt(model="rbf", min_size=min_sz).fit(signal_2d)
        pen = max(3.0, math.log(len(signal_2d)) * 1.8)
        bkps = algo.predict(pen=pen)
        for idx in bkps[:-1]:  # last element is len(signal)
            if 0 <= idx < len(times):
                cp_events.append(
                    ChangePointEvent(
                        index=int(idx),
                        time=int(times[idx]),
                        method="PELT",
                        note="Structural shift in return/volatility distribution (PELT).",
                    )
                )
    except Exception:
        pass

    for idx in _cusum_indices(log_ret * 100.0)[-4:]:
        cp_events.append(
            ChangePointEvent(
                index=int(idx),
                time=int(times[idx]),
                method="CUSUM",
                note="Cumulative directional return shift (CUSUM).",
            )
        )

    cp_events.sort(key=lambda e: e.index)
    bars_since_cp = (len(df) - 1 - cp_events[-1].index) if cp_events else None

    # Volatility percentile across window
    curr_atr_pct = float(atr_pct[-1])
    vol_percentile = float(np.mean(atr_pct <= curr_atr_pct) * 100.0)
    state_switched_recently = len(states) >= 4 and len(set(states[-4:])) > 1

    # Map evidence into canonical regime label
    curr_ema20 = float(ind["ema20"].iloc[-1])
    curr_ema50 = float(ind["ema50"].iloc[-1])
    curr_close = float(closes[-1])
    curr_roc = float(roc5[-1])

    evidence: List[str] = [
        f"HMM State #{curr_state} (prob={max(curr_probs):.2f}, mean_ret={state_mean_ret:+.4f}%, entropy={norm_entropy:.2f})",
        f"K-Means Cluster #{curr_km}: {km_desc}",
        f"ATR Volatility Percentile: {vol_percentile:.0f}th (ATR={atrs[-1]:.2f}, {curr_atr_pct:.3f}% of price)",
        f"PCA variance explained (top {n_pca}): {[round(v * 100, 1) for v in pca_var]}%",
    ]
    if bars_since_cp is not None:
        evidence.append(f"Last change-point ({cp_events[-1].method}) occurred {bars_since_cp} bar(s) ago.")

    if norm_entropy > 0.68 or (bars_since_cp is not None and bars_since_cp <= 3) or state_switched_recently:
        regime: RegimeLabel = "POTENTIAL_REGIME_TRANSITION"
        evidence.append("Elevated HMM posterior entropy or recent change-point indicates regime transition.")
    elif vol_percentile >= 85.0:
        regime = "HIGH_VOLATILITY"
    elif vol_percentile <= 20.0 and abs(curr_roc) < 0.08:
        regime = "LOW_VOLATILITY"
    elif (curr_close > curr_ema20 > curr_ema50 and curr_roc > 0.02) or (state_mean_ret > 0.015 and curr_close > curr_ema50):
        regime = "TRENDING_BULLISH"
    elif (curr_close < curr_ema20 < curr_ema50 and curr_roc < -0.02) or (state_mean_ret < -0.015 and curr_close < curr_ema50):
        regime = "TRENDING_BEARISH"
    else:
        regime = "SIDEWAYS_RANGING"

    explanation = (
        f"Detected {regime.replace('_', ' ')} on {timeframe.value.upper()}: "
        f"HMM state #{curr_state} ({max(curr_probs):.0%} posterior), "
        f"K-Means '{km_desc}', volatility at {vol_percentile:.0f}th percentile."
    )

    return RegimeDetectionOutput(
        timeframe=timeframe.value,
        regime=regime,
        hmm_state=curr_state,
        hmm_state_probabilities=curr_probs,
        hmm_entropy=round(norm_entropy, 3),
        kmeans_cluster=curr_km,
        kmeans_label=km_desc,
        pca_explained_variance=pca_var,
        pca_current_coords=pca_curr,
        changepoints=cp_events[-8:],
        bars_since_last_changepoint=bars_since_cp,
        volatility_percentile=round(vol_percentile, 1),
        evidence=evidence,
        explanation=explanation,
        model_health=health,
    )
