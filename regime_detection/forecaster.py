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


def _build_feature_matrix(ind: pd.DataFrame) -> tuple[np.ndarray, List[str]]:
    closes = ind["close"].to_numpy(dtype=float)
    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    ema20 = ind["ema20"].to_numpy(dtype=float)
    ema50 = ind["ema50"].to_numpy(dtype=float)
    ema200 = ind["ema200"].to_numpy(dtype=float)
    vwap = ind["vwap"].fillna(ind["close"]).to_numpy(dtype=float)
    bb_upper = ind["bb_upper"].to_numpy(dtype=float)
    bb_lower = ind["bb_lower"].to_numpy(dtype=float)

    s_close = pd.Series(closes)
    ret1 = s_close.pct_change(1).fillna(0.0).to_numpy() * 100.0
    ret3 = s_close.pct_change(3).fillna(0.0).to_numpy() * 100.0
    ret5 = s_close.pct_change(5).fillna(0.0).to_numpy() * 100.0
    ret12 = s_close.pct_change(12).fillna(0.0).to_numpy() * 100.0

    dist_ema20 = (closes - ema20) / atrs
    dist_ema50 = (closes - ema50) / atrs
    ema_spread_fast = (ema20 - ema50) / atrs
    ema_spread_slow = (ema50 - ema200) / atrs
    dist_vwap = (closes - vwap) / atrs

    bb_width = np.maximum(bb_upper - bb_lower, 1e-6)
    bb_pos = (closes - bb_lower) / bb_width - 0.5
    atr_pct = atrs / np.maximum(closes, 1e-6) * 100.0

    rsi_centered = (ind["rsi14"].to_numpy(dtype=float) - 50.0) / 50.0
    macd_hist_atr = ind["macd_hist"].to_numpy(dtype=float) / atrs
    body_ratio = ind["body_ratio"].to_numpy(dtype=float)
    signed_body = np.sign(closes - opens) * body_ratio

    rng = np.maximum(highs - lows, 1e-6)
    upper_wick = (highs - np.maximum(opens, closes)) / rng
    lower_wick = (np.minimum(opens, closes) - lows) / rng
    vol_z = np.clip(ind["vol_zscore"].to_numpy(dtype=float), -4.0, 4.0)
    signed_vol = np.sign(closes - opens) * np.abs(vol_z)

    names = [
        "ret1", "ret3", "ret5", "ret12",
        "dist_ema20", "dist_ema50", "ema20_50", "ema50_200",
        "dist_vwap", "bb_pos", "atr_pct", "rsi",
        "macd_atr", "signed_body", "upper_wick", "lower_wick", "signed_vol",
    ]
    X = np.column_stack(
        [
            ret1, ret3, ret5, ret12,
            dist_ema20, dist_ema50, ema_spread_fast, ema_spread_slow,
            dist_vwap, bb_pos, atr_pct, rsi_centered,
            macd_hist_atr, signed_body, upper_wick, lower_wick, signed_vol,
        ]
    )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def run_ml_forecaster(
    candles: List[Candle],
    timeframe: Timeframe,
    spread: float = 0.35,
    horizon: int = 5,
    seq_len: int = 10,
) -> MLForecastOutput:
    """
    Train a causal HistGradientBoosting + PyTorch GRU ensemble on historical bars
    with a chronological purge gap, verify directional precision out-of-sample,
    and output calibrated UP / DOWN / NEUTRAL probabilities for the next `horizon` bars.
    """
    min_bars = 120
    if len(candles) < min_bars:
        return MLForecastOutput(
            timeframe=timeframe.value,
            horizon_bars=horizon,
            model_status="WARMUP",
            summary=f"Need >= {min_bars} candles for causal GBDT+GRU training (have {len(candles)}).",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)
    X, feat_names = _build_feature_matrix(ind)

    closes = ind["close"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    n = len(df)

    # Cost-aware 3-class labels: 0=DOWN, 1=NEUTRAL, 2=UP
    y = np.ones(n, dtype=int)
    for t in range(n - horizon):
        fwd_move = closes[t + horizon] - closes[t]
        threshold = max(0.35 * atrs[t] + spread, closes[t] * 0.0003)
        if fwd_move > threshold:
            y[t] = 2
        elif fwd_move < -threshold:
            y[t] = 0
        else:
            y[t] = 1

    # Chronological split with purge gap to prevent any look-ahead leakage
    usable_end = n - horizon
    train_end = int(usable_end * 0.72)
    val_start = train_end + horizon
    if train_end < 60 or val_start >= usable_end - 10:
        return MLForecastOutput(
            timeframe=timeframe.value,
            horizon_bars=horizon,
            model_status="WARMUP",
            summary="Insufficient non-overlapping bars for purged walk-forward split.",
        )

    warmup_skip = 25
    X_train_raw = X[warmup_skip:train_end]
    y_train = y[warmup_skip:train_end]
    X_val_raw = X[val_start:usable_end]
    y_val = y[val_start:usable_end]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_all = scaler.transform(X)

    # 1. HistGradientBoostingClassifier (handles non-linear interactions cleanly)
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 2:
        return MLForecastOutput(
            timeframe=timeframe.value,
            horizon_bars=horizon,
            model_status="WARMUP",
            summary="Market stayed within transaction cost band across training window.",
        )

    gbdt = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=4,
        learning_rate=0.06,
        min_samples_leaf=10,
        l2_regularization=1.0,
        random_state=42,
    )
    gbdt.fit(X_train, y_train)

    def _expand_probs(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
        out = np.zeros((len(probs), 3), dtype=float)
        for col_idx, cls_id in enumerate(classes):
            out[:, int(cls_id)] = probs[:, col_idx]
        return out

    gbdt_val_probs = _expand_probs(gbdt.predict_proba(X_val), gbdt.classes_)
    gbdt_now_probs = _expand_probs(gbdt.predict_proba(X_all[-1:]), gbdt.classes_)[0]

    # 2. PyTorch GRU sequence forecaster over rolling `seq_len` windows
    def _make_sequences(start_idx: int, end_idx: int) -> tuple[np.ndarray, np.ndarray]:
        seqs, targets = [], []
        for idx in range(max(start_idx, seq_len), end_idx):
            seqs.append(X_all[idx - seq_len + 1 : idx + 1])
            targets.append(y[idx])
        if not seqs:
            return np.empty((0, seq_len, X_all.shape[1])), np.empty((0,), dtype=int)
        return np.array(seqs, dtype=np.float32), np.array(targets, dtype=int)

    X_seq_tr, y_seq_tr = _make_sequences(warmup_skip + seq_len, train_end)
    X_seq_val, _ = _make_sequences(val_start, usable_end)

    gru_val_probs = gbdt_val_probs.copy()
    gru_now_probs = gbdt_now_probs.copy()

    if len(X_seq_tr) >= 30 and len(X_seq_val) >= 5:
        torch.manual_seed(42)
        gru_model = _TemporalGRU(X_all.shape[1])
        opt = torch.optim.AdamW(gru_model.parameters(), lr=0.015, weight_decay=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        tx = torch.from_numpy(X_seq_tr)
        ty = torch.from_numpy(y_seq_tr)
        gru_model.train()
        for _ in range(35):
            opt.zero_grad()
            logits = gru_model(tx)
            loss = loss_fn(logits, ty)
            loss.backward()
            opt.step()

        gru_model.eval()
        with torch.no_grad():
            if len(X_seq_val) == len(X_val):
                gru_val_probs = torch.softmax(gru_model(torch.from_numpy(X_seq_val)), dim=1).numpy()
            now_seq = torch.from_numpy(X_all[-seq_len:].astype(np.float32)).unsqueeze(0)
            gru_now_probs = torch.softmax(gru_model(now_seq), dim=1).numpy()[0]

    # Ensemble probabilities (0=DOWN, 1=NEUTRAL, 2=UP)
    ens_val = 0.55 * gbdt_val_probs + 0.45 * gru_val_probs
    ens_now = 0.55 * gbdt_now_probs + 0.45 * gru_now_probs

    # Out-of-sample directional precision on non-neutral calls
    dir_hits = 0
    dir_total = 0
    for probs, actual in zip(ens_val, y_val):
        p_down, _, p_up = probs
        if p_up >= 0.48 and p_up > p_down + 0.08:
            dir_total += 1
            if actual == 2:
                dir_hits += 1
        elif p_down >= 0.48 and p_down > p_up + 0.08:
            dir_total += 1
            if actual == 0:
                dir_hits += 1

    oos_prec = round((dir_hits / dir_total) * 100.0, 1) if dir_total > 0 else None
    edge_verified = bool(dir_total >= 5 and oos_prec is not None and oos_prec >= 55.0)

    p_down_now = float(ens_now[0])
    p_neu_now = float(ens_now[1])
    p_up_now = float(ens_now[2])

    if p_up_now >= 0.48 and p_up_now > p_down_now + 0.08:
        bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "BULLISH"
    elif p_down_now >= 0.48 and p_down_now > p_up_now + 0.08:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    # Top current standardized drivers
    curr_z = X_all[-1]
    top_idx = np.argsort(np.abs(curr_z))[::-1][:3]
    drivers = [f"{feat_names[idx]}={curr_z[idx]:+.2f}σ" for idx in top_idx]

    status: Literal["TRAINED", "WARMUP", "UNVERIFIED_EDGE"] = (
        "TRAINED" if edge_verified else "UNVERIFIED_EDGE"
    )
    summary = (
        f"GBDT+GRU {horizon}-bar forecast: UP={p_up_now:.0%}, DOWN={p_down_now:.0%}, NEUTRAL={p_neu_now:.0%}. "
        + (
            f"OOS precision={oos_prec}% ({dir_total} signals) — edge verified."
            if edge_verified
            else f"OOS precision={oos_prec if oos_prec is not None else 'N/A'}% ({dir_total} signals) — edge unverified, caution advised."
        )
    )

    return MLForecastOutput(
        timeframe=timeframe.value,
        horizon_bars=horizon,
        prob_up=round(p_up_now, 3),
        prob_down=round(p_down_now, 3),
        prob_neutral=round(p_neu_now, 3),
        ml_bias=bias,
        gbdt_prob_up=round(float(gbdt_now_probs[2]), 3),
        gbdt_prob_down=round(float(gbdt_now_probs[0]), 3),
        gru_prob_up=round(float(gru_now_probs[2]), 3),
        gru_prob_down=round(float(gru_now_probs[0]), 3),
        oos_directional_precision=oos_prec,
        oos_directional_signals=dir_total,
        edge_verified=edge_verified,
        model_status=status,
        summary=summary,
        top_drivers=drivers,
    )
