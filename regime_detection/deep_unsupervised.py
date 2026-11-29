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


def run_deep_unsupervised(
    candles: List[Candle],
    timeframe: Timeframe,
    spread: float = 0.35,
    seq_len: int = 16,
    horizon: int = 6,
) -> DeepUnsupervisedOutput:
    """
    Causal Deep Unsupervised TCN-VAE + Temporal Contrastive + BayesianGMM engine:
    - Fits strictly on chronological prefix [:train_end] (zero look-ahead)
    - Discovers up to 6 latent multi-bar market archetypes
    - Validates cluster directional bias & MFE out-of-sample on [train_end+horizon : -horizon]
    """
    min_bars = 120
    if len(candles) < min_bars:
        return DeepUnsupervisedOutput(
            timeframe=timeframe.value,
            model_status="WARMUP",
            summary=f"Need >= {min_bars} bars for Deep TCN-VAE + BayesianGMM (have {len(candles)}).",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)
    X_raw, _ = _build_feature_matrix(ind)

    closes = ind["close"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    n = len(df)

    # Chronological causal split with purge gap
    usable_end = n - horizon
    train_end = int(usable_end * 0.70)
    val_start = train_end + horizon
    warmup_skip = 20

    scaler = StandardScaler()
    scaler.fit(X_raw[warmup_skip:train_end])
    X_scaled = np.clip(scaler.transform(X_raw), -5.0, 5.0)

    # Build (N_seq, C, seq_len) tensors
    seq_indices: List[int] = []
    seq_list: List[np.ndarray] = []
    for idx in range(warmup_skip + seq_len - 1, n):
        window = X_scaled[idx - seq_len + 1 : idx + 1].T  # (C, seq_len)
        seq_indices.append(idx)
        seq_list.append(window)

    if len(seq_list) < 60:
        return DeepUnsupervisedOutput(
            timeframe=timeframe.value,
            model_status="WARMUP",
            summary="Insufficient sequence windows for Deep TCN-VAE.",
        )

    seq_arr = np.array(seq_list, dtype=np.float32)
    idx_arr = np.array(seq_indices, dtype=int)

    train_mask = idx_arr < train_end
    val_mask = (idx_arr >= val_start) & (idx_arr < usable_end)
    X_tr_t = torch.from_numpy(seq_arr[train_mask])
    X_all_t = torch.from_numpy(seq_arr)

    torch.manual_seed(42)
    np.random.seed(42)
    model = _TemporalConvVAE(in_channels=X_scaled.shape[1], seq_len=seq_len, latent_dim=8)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-4)

    # Joint VAE + Temporal-Neighborhood Contrastive Training
    model.train()
    n_tr = X_tr_t.size(0)
    for _ in range(38):
        opt.zero_grad()
        recon, mu, logvar = model(X_tr_t)
        recon_loss = F.mse_loss(recon, X_tr_t)
        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

        # Temporal consistency: adjacent windows closer than shifted windows
        if n_tr > 10:
            z_norm = F.normalize(mu, dim=1)
            pos_sim = torch.sum(z_norm[:-1] * z_norm[1:], dim=1)
            perm = torch.roll(torch.arange(n_tr), shifts=max(5, n_tr // 3))
            neg_sim = torch.sum(z_norm[:-1] * z_norm[perm[:-1]], dim=1)
            contrast_loss = torch.mean(F.relu(neg_sim - pos_sim + 0.25))
        else:
            contrast_loss = torch.tensor(0.0)

        loss = recon_loss + 0.04 * kl_loss + 0.15 * contrast_loss
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        recon_all, mu_all, _ = model(X_all_t)
        per_bar_mse = torch.mean((recon_all - X_all_t) ** 2, dim=(1, 2)).numpy()
        Z_all = mu_all.numpy()

    mse_p95 = float(np.percentile(per_bar_mse[train_mask], 95))
    curr_mse = float(per_bar_mse[-1])
    is_novel = bool(curr_mse > mse_p95)

    # Fit BayesianGaussianMixture strictly on causal training latent vectors
    n_clusters = 6 if np.sum(train_mask) >= 60 else 4
    bgmm = BayesianGaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        weight_concentration_prior=0.5,
        max_iter=200,
        random_state=42,
    )
    Z_tr = Z_all[train_mask]
    bgmm.fit(Z_tr)

    all_probs = bgmm.predict_proba(Z_all)
    all_labels = bgmm.predict(Z_all)

    # Precompute causal forward ATR moves & MFE for profiling clusters
    fwd_atr = np.zeros(len(seq_indices), dtype=float)
    mfe_up_atr = np.zeros(len(seq_indices), dtype=float)
    mfe_dn_atr = np.zeros(len(seq_indices), dtype=float)
    is_chop = np.zeros(len(seq_indices), dtype=bool)

    for k_i, bar_i in enumerate(seq_indices):
        if bar_i + horizon < n:
            atr_i = atrs[bar_i]
            cost = max(0.35 * atr_i + spread, closes[bar_i] * 0.0003)
            mv = closes[bar_i + horizon] - closes[bar_i]
            fwd_atr[k_i] = mv / atr_i
            mfe_up_atr[k_i] = float(np.max(highs[bar_i + 1 : bar_i + horizon + 1]) - closes[bar_i]) / atr_i
            mfe_dn_atr[k_i] = float(closes[bar_i] - np.min(lows[bar_i + 1 : bar_i + horizon + 1])) / atr_i
            is_chop[k_i] = abs(mv) < cost

    profiles: Dict[int, LatentClusterProfile] = {}
    for cid in range(n_clusters):
        tr_c = train_mask & (all_labels == cid)
        val_c = val_mask & (all_labels == cid)
        tr_cnt = int(np.sum(tr_c))
        if tr_cnt == 0:
            continue

        mean_fwd = float(np.mean(fwd_atr[tr_c]))
        med_up = float(np.median(mfe_up_atr[tr_c]))
        med_dn = float(np.median(mfe_dn_atr[tr_c]))
        chop_r = float(np.mean(is_chop[tr_c]))

        if chop_r >= 0.62:
            arch: ClusterArchetype = "CHOP_MANIPULATION_CLUSTER"
        elif mean_fwd >= 0.30 and med_up > med_dn * 1.15:
            arch = "BULLISH_EXPANSION_CLUSTER"
        elif mean_fwd <= -0.30 and med_dn > med_up * 1.15:
            arch = "BEARISH_EXPANSION_CLUSTER"
        elif med_up < 0.8 and med_dn < 0.8:
            arch = "LOW_VOL_COMPRESSION_CLUSTER"
        else:
            arch = "TRANSITION_VOLATILITY_CLUSTER"

        val_cnt = int(np.sum(val_c))
        oos_hit: Optional[float] = None
        if val_cnt > 0 and arch in {"BULLISH_EXPANSION_CLUSTER", "BEARISH_EXPANSION_CLUSTER"}:
            if arch == "BULLISH_EXPANSION_CLUSTER":
                hits = int(np.sum(fwd_atr[val_c] > 0.15))
            else:
                hits = int(np.sum(fwd_atr[val_c] < -0.15))
            oos_hit = round(hits / val_cnt * 100.0, 1)

        profiles[cid] = LatentClusterProfile(
            cluster_id=cid,
            archetype=arch,
            train_count=tr_cnt,
            mean_fwd_atr=round(mean_fwd, 2),
            median_mfe_up_atr=round(med_up, 2),
            median_mfe_down_atr=round(med_dn, 2),
            chop_rate=round(chop_r, 2),
            oos_samples=val_cnt,
            oos_hit_rate=oos_hit,
        )

    active_cid = int(all_labels[-1])
    active_prob = float(all_probs[-1, active_cid])
    active_prof = profiles.get(active_cid)

    if active_prof:
        arch_now = active_prof.archetype
        chop_now = active_prof.chop_rate
        oos_hr = active_prof.oos_hit_rate
        oos_n = active_prof.oos_samples
        mfe_now = (
            active_prof.median_mfe_up_atr
            if arch_now == "BULLISH_EXPANSION_CLUSTER"
            else active_prof.median_mfe_down_atr
            if arch_now == "BEARISH_EXPANSION_CLUSTER"
            else max(0.9, min(active_prof.median_mfe_up_atr, active_prof.median_mfe_down_atr))
        )
        edge_ok = bool(oos_hr is not None and oos_n >= 4 and oos_hr >= 56.0)
    else:
        arch_now = "TRANSITION_VOLATILITY_CLUSTER"
        chop_now = 0.5
        oos_hr = None
        oos_n = 0
        mfe_now = 1.3
        edge_ok = False

    summary = (
        f"TCN-VAE + BayesianGMM Cluster #{active_cid} ({arch_now.replace('_', ' ')}, p={active_prob:.0%}): "
        f"chop={chop_now:.0%}, MFE={mfe_now:.2f} ATR"
        + (f", OOS hit={oos_hr}% ({oos_n} bars)" if oos_hr is not None else "")
        + (" [NOVELTY SHIFT]" if is_novel else "")
    )

    return DeepUnsupervisedOutput(
        timeframe=timeframe.value,
        latent_dim=8,
        n_clusters=len(profiles),
        active_cluster=active_cid,
        cluster_archetype=arch_now,
        cluster_posterior_prob=round(active_prob, 3),
        latent_vector=[round(float(v), 3) for v in Z_all[-1]],
        vae_recon_mse=round(curr_mse, 4),
        vae_mse_p95=round(mse_p95, 4),
        is_novel_regime_shift=is_novel,
        cluster_chop_rate=round(chop_now, 2),
        cluster_median_mfe_atr=round(float(np.clip(mfe_now, 0.85, 2.5)), 2),
        cluster_oos_hit_rate=oos_hr,
        cluster_oos_samples=oos_n,
        cluster_edge_verified=edge_ok,
        model_status="TRAINED",
        clusters=sorted(profiles.values(), key=lambda p: p.train_count, reverse=True),
        summary=summary,
    )
