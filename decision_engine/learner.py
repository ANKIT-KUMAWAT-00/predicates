from __future__ import annotations

import json
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from data_processing.storage import MarketStorage
from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe


class LearnedLesson(BaseModel):
    side: Literal["BUY", "SELL"]
    entry_time: int
    outcome: Literal["WIN", "LOSS", "TIMEOUT"]
    mfe_atr: float
    mae_atr: float
    source: Literal["LIVE_DB", "WALK_FORWARD"]
    note: str


class AdaptiveLearnerOutput(BaseModel):
    timeframe: str
    total_lessons: int = 0
    db_live_lessons: int = 0
    db_live_win_rate: Optional[float] = None
    learned_win_rate: Optional[float] = None
    learned_tp_atr: float = 1.4
    learned_sl_atr: float = 1.3
    mistake_veto_buy: bool = False
    mistake_veto_sell: bool = False
    buy_veto_reason: str = ""
    sell_veto_reason: str = ""
    recent_lessons: List[LearnedLesson] = Field(default_factory=list)
    summary: str = ""


def build_setup_feature_vector(
    ind_df: pd.DataFrame,
    idx: int,
    nearest_res: Optional[float] = None,
    nearest_sup: Optional[float] = None,
) -> List[float]:
    """Extract normalized 6D state vector strictly using bars <= idx (zero look-ahead)."""
    closes = ind_df["close"].to_numpy(dtype=float)
    highs = ind_df["high"].to_numpy(dtype=float)
    lows = ind_df["low"].to_numpy(dtype=float)
    opens = ind_df["open"].to_numpy(dtype=float)
    atr = max(float(ind_df["atr14"].iloc[idx]), 1e-6)

    w_start = max(0, idx - 20)
    seg_c = closes[w_start : idx + 1]
    net = abs(seg_c[-1] - seg_c[0]) if len(seg_c) > 1 else 0.0
    path = float(np.sum(np.abs(np.diff(seg_c)))) if len(seg_c) > 1 else 1.0
    er20 = net / max(path, 1e-6)

    ema20 = float(ind_df["ema20"].iloc[idx])
    ema50 = float(ind_df["ema50"].iloc[idx])
    trend_dist = (ema20 - ema50) / atr

    rsi_norm = (float(ind_df["rsi14"].iloc[idx]) - 50.0) / 50.0
    roc5 = float(ind_df["roc5"].iloc[idx])

    rng = max(highs[idx] - lows[idx], 1e-6)
    wick_ratio = (rng - abs(closes[idx] - opens[idx])) / rng

    px = closes[idx]
    if nearest_res and nearest_res > px:
        room_up = min(5.0, (nearest_res - px) / atr)
    else:
        room_up = 2.5
    if nearest_sup and nearest_sup < px:
        room_dn = min(5.0, (px - nearest_sup) / atr)
    else:
        room_dn = 2.5

    return [
        round(er20, 4),
        round(np.clip(trend_dist, -3.0, 3.0), 4),
        round(rsi_norm, 4),
        round(np.clip(roc5, -2.0, 2.0), 4),
        round(wick_ratio, 4),
        round(min(room_up, room_dn), 4),
    ]


async def evaluate_and_learn(
    storage: Optional[MarketStorage],
    provider: str,
    symbol: str,
    candles: List[Candle],
    timeframe: Timeframe,
    current_features: List[float],
    nearest_sup_price: Optional[float] = None,
    nearest_res_price: Optional[float] = None,
) -> AdaptiveLearnerOutput:
    """
    1) Resolve any PENDING live signal predictions in SQLite against new candles.
    2) Extract causal historical trade outcomes + MFE/MAE from the candle history.
    3) Adapt TP/SL multipliers from actual achievable MFE and veto setups matching past failures.
    """
    if len(candles) < 70:
        return AdaptiveLearnerOutput(
            timeframe=timeframe.value,
            summary="Warming up Mistake-Memory Learner (< 70 bars).",
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)
    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    closes = ind["close"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 1e-6)
    ema20 = ind["ema20"].to_numpy(dtype=float)
    ema50 = ind["ema50"].to_numpy(dtype=float)
    roc5 = ind["roc5"].to_numpy(dtype=float)
    times = ind["time"].to_numpy(dtype=int)

    # 1. Evaluate & resolve PENDING live signals stored in DB
    db_lessons: List[tuple[str, List[float], str, float, float, int]] = []
    if storage is not None:
        pending_rows = await storage.load_signals(provider, symbol, timeframe.value, status="PENDING", limit=50)
        for row in pending_rows:
            later = df[df["time"] > row.entry_time]
            if later.empty:
                continue
            atr_sig = max(row.atr, 1e-6)
            mfe = 0.0
            mae = 0.0
            resolved_status: Optional[str] = None
            resolved_ts: Optional[int] = None

            for _, bar in later.head(20).iterrows():
                bh, bl, bt = float(bar["high"]), float(bar["low"]), int(bar["time"])
                if row.side == "BUY":
                    mfe = max(mfe, (bh - row.entry_price) / atr_sig)
                    mae = max(mae, (row.entry_price - bl) / atr_sig)
                    if bl <= row.sl:
                        resolved_status, resolved_ts = "LOSS", bt
                        break
                    if bh >= row.tp:
                        resolved_status, resolved_ts = "WIN", bt
                        break
                else:
                    mfe = max(mfe, (row.entry_price - bl) / atr_sig)
                    mae = max(mae, (bh - row.entry_price) / atr_sig)
                    if bh >= row.sl:
                        resolved_status, resolved_ts = "LOSS", bt
                        break
                    if bl <= row.tp:
                        resolved_status, resolved_ts = "WIN", bt
                        break

            if resolved_status is None and len(later) >= 16:
                last_c = float(later.iloc[15]["close"])
                pnl_dir = (last_c - row.entry_price) if row.side == "BUY" else (row.entry_price - last_c)
                resolved_status = "WIN" if pnl_dir > 0 else "TIMEOUT"
                resolved_ts = int(later.iloc[15]["time"])

            if resolved_status and resolved_ts is not None:
                await storage.resolve_signal(row.id, resolved_status, mfe, mae, resolved_ts)

        resolved_rows = await storage.load_signals(provider, symbol, timeframe.value, limit=150)
        for r in resolved_rows:
            if r.status != "PENDING":
                try:
                    fv = json.loads(r.features_json)
                    db_lessons.append((r.side, fv, r.status, r.mfe_atr, r.mae_atr, r.entry_time))
                except Exception:
                    pass

    # 2. Extract causal historical experiences (simulated walk-forward lessons on past bars)
    hist_lessons: List[tuple[str, List[float], str, float, float, int]] = []
    n = len(df)
    i = 35
    horizon = 16
    while i < n - horizon - 1:
        atr_i = atrs[i]
        prior_h = float(np.max(highs[i - 18 : i]))
        prior_l = float(np.min(lows[i - 18 : i]))

        bull = closes[i] > prior_h or (closes[i] > ema20[i] > ema50[i] and roc5[i] > 0.03)
        bear = closes[i] < prior_l or (closes[i] < ema20[i] < ema50[i] and roc5[i] < -0.03)
        if not (bull ^ bear):
            i += 2
            continue

        side = "BUY" if bull else "SELL"
        entry_px = opens[i + 1]
        sl_dist = 1.3 * atr_i
        tp_dist = 1.6 * atr_i
        fv = build_setup_feature_vector(ind, i, prior_h + atr_i, prior_l - atr_i)

        mfe = 0.0
        mae = 0.0
        outcome = "TIMEOUT"
        exit_j = min(n - 1, i + horizon)
        for j in range(i + 1, min(n, i + horizon + 1)):
            if side == "BUY":
                mfe = max(mfe, (highs[j] - entry_px) / atr_i)
                mae = max(mae, (entry_px - lows[j]) / atr_i)
                if lows[j] <= entry_px - sl_dist:
                    outcome, exit_j = "LOSS", j
                    break
                if highs[j] >= entry_px + tp_dist:
                    outcome, exit_j = "WIN", j
                    break
            else:
                mfe = max(mfe, (entry_px - lows[j]) / atr_i)
                mae = max(mae, (highs[j] - entry_px) / atr_i)
                if highs[j] >= entry_px + sl_dist:
                    outcome, exit_j = "LOSS", j
                    break
                if lows[j] <= entry_px - tp_dist:
                    outcome, exit_j = "WIN", j
                    break

        if outcome == "TIMEOUT":
            net = (closes[exit_j] - entry_px) if side == "BUY" else (entry_px - closes[exit_j])
            outcome = "WIN" if net > 0.2 * atr_i else "LOSS"

        hist_lessons.append((side, fv, outcome, round(mfe, 2), round(mae, 2), int(times[i])))
        i = exit_j + 2

    all_lessons = db_lessons + hist_lessons

    # 3. Adapt TP/SL from empirical MFE/MAE (weight live DB outcomes 2x)
    win_mfes = [l[3] for l in all_lessons if l[2] == "WIN"]
    all_mfes = [l[3] for l in all_lessons]
    win_maes = [l[4] for l in all_lessons if l[2] == "WIN"]

    if len(all_mfes) >= 6:
        # Realistic achievable TP = 55th percentile of all setups' MFE (clamped to [0.9, 2.2] ATR)
        learned_tp = float(np.clip(np.percentile(all_mfes, 55), 0.9, 2.2))
        if win_mfes:
            learned_tp = float(np.clip(0.5 * learned_tp + 0.5 * np.percentile(win_mfes, 45), 0.9, 2.2))
    else:
        learned_tp = 1.4

    if len(win_maes) >= 4:
        learned_sl = float(np.clip(np.percentile(win_maes, 75) + 0.15, 1.0, 1.8))
    else:
        learned_sl = 1.3

    # 4. k-NN Mistake-Memory similarity check separately for BUY and SELL
    def _check_side_veto(target_side: str) -> tuple[bool, str]:
        side_rows = [l for l in all_lessons if l[0] == target_side]
        if len(side_rows) < 5:
            return False, ""
        mat = np.array([l[1] for l in side_rows], dtype=float)
        cur = np.array(current_features, dtype=float)
        stds = np.maximum(np.std(mat, axis=0), 1e-3)
        dists = np.linalg.norm((mat - cur) / stds, axis=1)
        k = min(7, len(side_rows))
        nn_idx = np.argsort(dists)[:k]
        nn = [side_rows[idx] for idx in nn_idx]
        losses = sum(1 for x in nn if x[2] != "WIN")
        avg_mfe = float(np.mean([x[3] for x in nn]))
        loss_rate = losses / k
        if loss_rate >= 0.65:
            return True, (
                f"Mistake-Memory Veto ({target_side}): {losses}/{k} similar past setups failed "
                f"(avg MFE {avg_mfe:.2f} ATR)."
            )
        return False, ""

    veto_buy, buy_reason = _check_side_veto("BUY")
    veto_sell, sell_reason = _check_side_veto("SELL")

    db_wins = sum(1 for l in db_lessons if l[2] == "WIN")
    db_wr = round(db_wins / len(db_lessons) * 100.0, 1) if db_lessons else None
    all_wins = sum(1 for l in all_lessons if l[2] == "WIN")
    all_wr = round(all_wins / len(all_lessons) * 100.0, 1) if all_lessons else None

    recent_out: List[LearnedLesson] = []
    for side, _, outc, mfe, mae, ts in (db_lessons[-4:] + hist_lessons[-4:])[-6:]:
        src: Literal["LIVE_DB", "WALK_FORWARD"] = "LIVE_DB" if any(d[5] == ts and d[0] == side for d in db_lessons) else "WALK_FORWARD"
        recent_out.append(
            LearnedLesson(
                side=side,  # type: ignore
                entry_time=ts,
                outcome=outc,  # type: ignore
                mfe_atr=round(mfe, 2),
                mae_atr=round(mae, 2),
                source=src,
                note=f"{side} {outc} (MFE={mfe:.2f} ATR, MAE={mae:.2f} ATR)",
            )
        )

    summary = (
        f"Learned from {len(all_lessons)} past setups ({len(db_lessons)} live DB): "
        f"win rate={all_wr if all_wr is not None else 'N/A'}%, adapted TP={learned_tp:.2f} ATR, SL={learned_sl:.2f} ATR."
    )

    return AdaptiveLearnerOutput(
        timeframe=timeframe.value,
        total_lessons=len(all_lessons),
        db_live_lessons=len(db_lessons),
        db_live_win_rate=db_wr,
        learned_win_rate=all_wr,
        learned_tp_atr=round(learned_tp, 2),
        learned_sl_atr=round(learned_sl, 2),
        mistake_veto_buy=veto_buy,
        mistake_veto_sell=veto_sell,
        buy_veto_reason=buy_reason,
        sell_veto_reason=sell_reason,
        recent_lessons=recent_out,
        summary=summary,
    )
