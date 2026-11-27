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


