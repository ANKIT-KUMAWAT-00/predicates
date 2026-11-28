from __future__ import annotations

from typing import List, Literal
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class AnomalyEvent(BaseModel):
    time: int
    index: int
    iforest_score: float
    autoencoder_mse: float
    reason: str


class AnomalyDetectionOutput(BaseModel):
    timeframe: str
    is_anomalous_now: bool
    iforest_anomaly_now: bool
    autoencoder_anomaly_now: bool
    current_iforest_score: float
    current_ae_mse: float
    ae_threshold_p95: float
    recent_anomalies: List[AnomalyEvent] = Field(default_factory=list)
    summary: str = ""


class _MarketAutoencoder(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 8),
            nn.Tanh(),
            nn.Linear(8, 3),
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.Tanh(),
            nn.Linear(8, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def detect_anomalies(
    candles: List[Candle],
    timeframe: Timeframe,
) -> AnomalyDetectionOutput:
    """
    Run Isolation Forest + a PyTorch Autoencoder on bar microstructure features
    to detect unusual market behavior without forcing directional signals.
    """
    if len(candles) < 40:
        return AnomalyDetectionOutput(
            timeframe=timeframe.value,
            is_anomalous_now=False,
            iforest_anomaly_now=False,
            autoencoder_anomaly_now=False,
            current_iforest_score=0.0,
            current_ae_mse=0.0,
            ae_threshold_p95=0.0,
            summary=f"Insufficient candles ({len(candles)} < 40) for anomaly models.",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    closes = ind["close"].to_numpy(dtype=float)
    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    times = ind["time"].to_numpy(dtype=int)

    ret = np.diff(closes, prepend=closes[0]) / np.maximum(closes, 1e-6)
    rng_atr = (highs - lows) / atrs
    body_ratio = ind["body_ratio"].to_numpy(dtype=float)
    upper_wick = (highs - np.maximum(opens, closes)) / np.maximum(highs - lows, 1e-6)
    lower_wick = (np.minimum(opens, closes) - lows) / np.maximum(highs - lows, 1e-6)
    vol_z = np.clip(ind["vol_zscore"].to_numpy(dtype=float), -5.0, 5.0)
    rsi_diff = np.diff(ind["rsi14"].to_numpy(dtype=float), prepend=50.0)

    X = np.column_stack([ret * 100.0, rng_atr, body_ratio, upper_wick, lower_wick, vol_z, rsi_diff])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    split = max(30, len(X) - 10)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:split])
    X_all = scaler.transform(X)

