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


class DeepUnsupervisedOutput(BaseModel):
    timeframe: str
    latent_dim: int = 8
    n_clusters: int = 6
    active_cluster: int = 0
    cluster_archetype: ClusterArchetype = "CHOP_MANIPULATION_CLUSTER"
    cluster_posterior_prob: float = 0.0
    latent_vector: List[float] = Field(default_factory=list)
    vae_recon_mse: float = 0.0
    vae_mse_p95: float = 0.0
    is_novel_regime_shift: bool = False
    cluster_chop_rate: float = 0.5
    cluster_median_mfe_atr: float = 1.4
    cluster_oos_hit_rate: Optional[float] = None
    cluster_oos_samples: int = 0
    cluster_edge_verified: bool = False
    model_status: Literal["TRAINED", "WARMUP"] = "WARMUP"
    clusters: List[LatentClusterProfile] = Field(default_factory=list)
    summary: str = ""


class _TemporalConvVAE(nn.Module):
    """
    Deep 1D Dilated Temporal Convolutional Variational Autoencoder (TCN-VAE).
    Encodes (batch, features, seq_len) -> 8D Gaussian latent space (mu, logvar)
    with residual dilated convolutions, trained jointly with reconstruction,
    KL regularization, and temporal-neighborhood triplet contrastive loss.
    """

    def __init__(self, in_channels: int, seq_len: int = 16, latent_dim: int = 8) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.encoder_conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 24, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
        )
        flat_dim = 24 * seq_len
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, flat_dim)
        self.decoder_conv = nn.Sequential(
            nn.Conv1d(24, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, in_channels, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_conv(x)
        h_flat = h.flatten(start_dim=1)
        return self.fc_mu(h_flat), torch.clamp(self.fc_logvar(h_flat), -6.0, 4.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + torch.randn_like(std) * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc_dec(z)).view(z.size(0), 24, self.seq_len)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


