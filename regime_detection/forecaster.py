from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class MLForecastOutput(BaseModel):
    timeframe: str
    horizon_bars: int = 5
    prob_up: float = 0.0
    prob_down: float = 0.0
    prob_neutral: float = 1.0
    ml_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    gbdt_prob_up: float = 0.0
    gbdt_prob_down: float = 0.0
    gru_prob_up: float = 0.0
    gru_prob_down: float = 0.0
    oos_directional_precision: Optional[float] = None
    oos_directional_signals: int = 0
    edge_verified: bool = False
    model_status: Literal["TRAINED", "WARMUP", "UNVERIFIED_EDGE"] = "WARMUP"
    summary: str = ""
    top_drivers: List[str] = Field(default_factory=list)


class _TemporalGRU(nn.Module):
    """Lightweight 2-layer GRU sequence classifier over rolling bar microstructure features."""

    def __init__(self, n_features: int, hidden_dim: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 3),  # 0=DOWN, 1=NEUTRAL, 2=UP
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


