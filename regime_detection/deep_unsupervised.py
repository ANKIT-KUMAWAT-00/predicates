from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from regime_detection.forecaster import _build_feature_matrix


ClusterArchetype = Literal[
    "BULLISH_EXPANSION_CLUSTER",
    "BEARISH_EXPANSION_CLUSTER",
    "CHOP_MANIPULATION_CLUSTER",
    "LOW_VOL_COMPRESSION_CLUSTER",
    "TRANSITION_VOLATILITY_CLUSTER",
]


class LatentClusterProfile(BaseModel):
    cluster_id: int
    archetype: ClusterArchetype
    train_count: int
    mean_fwd_atr: float
    median_mfe_up_atr: float
    median_mfe_down_atr: float
    chop_rate: float
    oos_samples: int
    oos_hit_rate: Optional[float] = None


