from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

import numpy as np
import pandas as pd

from indicators.technical import compute_indicators_df
from market_data.models import Candle, Timeframe
from market_structure.engine import detect_swings


class BacktestTrade(BaseModel):
    side: Literal["BUY", "SELL"]
    entry_time: int
    exit_time: int
    entry_price: float
    exit_price: float
    sl: float
    tp: float
    pnl_net: float
    duration_bars: int
    regime_bucket: Literal["NORMAL", "HIGH_VOL_SHOCK"]
    fold: int
    exit_reason: Literal["TP", "SL", "TIME_STOP"]


class BacktestPeriodMetrics(BaseModel):
    label: str
    total_trades: int
    win_rate: float
    profit_factor: float
    max_drawdown_pct: float
    expectancy_usd: float
    avg_trade_duration_bars: float
    net_pnl_usd: float


class WalkForwardBacktestOutput(BaseModel):
    timeframe: str
    total_bars_tested: int
    walk_forward_folds: int
    spread_assumed: float
    commission_per_trade: float
    slippage_assumed: float
    overall: BacktestPeriodMetrics
    normal_periods: BacktestPeriodMetrics
    high_vol_news_periods: BacktestPeriodMetrics
    recent_trades: List[BacktestTrade] = Field(default_factory=list)
    disclaimer: str = (
        "Walk-forward chronological backtest (no look-ahead bias; strict causal window per bar). "
        "Past historical metrics do not guarantee future profitability."
    )


def _compute_metrics(label: str, trades: List[BacktestTrade], initial_equity: float = 10000.0) -> BacktestPeriodMetrics:
    if not trades:
        return BacktestPeriodMetrics(
            label=label,
            total_trades=0,
            win_rate=0.0,
            profit_factor=0.0,
            max_drawdown_pct=0.0,
            expectancy_usd=0.0,
            avg_trade_duration_bars=0.0,
            net_pnl_usd=0.0,
        )

    pnls = np.array([t.pnl_net for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_rate = float(len(wins) / len(pnls) * 100.0)
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    equity = initial_equity + np.cumsum(pnls)
    peak = np.maximum.accumulate(np.insert(equity, 0, initial_equity))[1:]
    dd_pct = float(np.max((peak - equity) / np.maximum(peak, 1e-6) * 100.0))

    return BacktestPeriodMetrics(
        label=label,
        total_trades=len(trades),
        win_rate=round(win_rate, 2),
        profit_factor=round(pf, 2),
        max_drawdown_pct=round(dd_pct, 2),
        expectancy_usd=round(float(np.mean(pnls)), 2),
        avg_trade_duration_bars=round(float(np.mean([t.duration_bars for t in trades])), 1),
        net_pnl_usd=round(float(np.sum(pnls)), 2),
    )


def run_walk_forward_backtest(
    candles: List[Candle],
    timeframe: Timeframe,
    spread: float = 0.50,
    commission: float = 0.07,
    slippage: float = 0.15,
    n_folds: int = 3,
    high_impact_timestamps: Optional[List[int]] = None,
) -> WalkForwardBacktestOutput:
    """
    Chronological walk-forward backtest over historical XAUUSD candles.
    Zero look-ahead bias: every signal at bar t uses only candles[:t+1],
    enters at bar t+1 open (with spread + slippage), and splits results into
    normal periods vs high-impact volatility/news periods.
    """
    if len(candles) < 90:
        empty = _compute_metrics("All", [])
        return WalkForwardBacktestOutput(
            timeframe=timeframe.value,
            total_bars_tested=len(candles),
            walk_forward_folds=0,
            spread_assumed=spread,
            commission_per_trade=commission,
            slippage_assumed=slippage,
            overall=empty,
            normal_periods=_compute_metrics("Normal Periods", []),
            high_vol_news_periods=_compute_metrics("High-Vol / News Periods", []),
        )

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    opens = ind["open"].to_numpy(dtype=float)
    highs = ind["high"].to_numpy(dtype=float)
    lows = ind["low"].to_numpy(dtype=float)
    closes = ind["close"].to_numpy(dtype=float)
    atrs = np.maximum(ind["atr14"].to_numpy(dtype=float), 0.2)
    ema20 = ind["ema20"].to_numpy(dtype=float)
    ema50 = ind["ema50"].to_numpy(dtype=float)
    rsi = ind["rsi14"].to_numpy(dtype=float)
    roc5 = ind["roc5"].to_numpy(dtype=float)
    times = ind["time"].to_numpy(dtype=int)

    n = len(df)
    warmup = 50
    usable = n - warmup - 2
    fold_size = max(15, usable // max(1, n_folds))

    news_set = set(high_impact_timestamps or [])
    trades: List[BacktestTrade] = []

    i = warmup
    while i < n - 2:
        fold_idx = min(n_folds, ((i - warmup) // fold_size) + 1)

        # Causal ATR quantile & causal swing window strictly up to bar i (no look-ahead)
        hist_atr = atrs[max(0, i - 50) : i + 1]
        atr_p85 = float(np.percentile(hist_atr, 85))
        is_news_window = any(abs(int(times[i]) - nt) <= 3600 for nt in news_set)
        is_shock = bool(atrs[i] >= atr_p85 * 1.15 or is_news_window)
        bucket: Literal["NORMAL", "HIGH_VOL_SHOCK"] = "HIGH_VOL_SHOCK" if is_shock else "NORMAL"

        # Causal local resistance/support over prior [i-25 : i] (excluding i so breakout is causal)
        prior_high = float(np.max(highs[i - 25 : i]))
        prior_low = float(np.min(lows[i - 25 : i]))
        atr_i = float(atrs[i])

        # Causal EMA alignment + momentum breakout signal
        bull_signal = (
            closes[i] > prior_high
            and closes[i] > ema20[i] > ema50[i]
            and roc5[i] > 0.03
            and 45.0 <= rsi[i] <= 74.0
        )
        bear_signal = (
            closes[i] < prior_low
            and closes[i] < ema20[i] < ema50[i]
            and roc5[i] < -0.03
            and 26.0 <= rsi[i] <= 55.0
        )

        if not (bull_signal or bear_signal):
            i += 1
            continue

        side: Literal["BUY", "SELL"] = "BUY" if bull_signal else "SELL"
        entry_idx = i + 1
        half_sp = spread / 2.0
        if side == "BUY":
            entry_px = opens[entry_idx] + half_sp + slippage
            sl_px = entry_px - 1.5 * atr_i
            tp_px = entry_px + 2.4 * atr_i
        else:
            entry_px = opens[entry_idx] - half_sp - slippage
            sl_px = entry_px + 1.5 * atr_i
            tp_px = entry_px - 2.4 * atr_i

        # Walk forward bar-by-bar from entry_idx up to 24 bars max
        exit_idx = min(n - 1, entry_idx + 24)
        exit_px = closes[exit_idx]
        exit_reason: Literal["TP", "SL", "TIME_STOP"] = "TIME_STOP"

        for j in range(entry_idx, min(n, entry_idx + 25)):
            if side == "BUY":
                if lows[j] - half_sp <= sl_px:
                    exit_idx = j
                    exit_px = sl_px - slippage
                    exit_reason = "SL"
                    break
                if highs[j] - half_sp >= tp_px:
                    exit_idx = j
                    exit_px = tp_px - slippage
                    exit_reason = "TP"
                    break
            else:
                if highs[j] + half_sp >= sl_px:
                    exit_idx = j
                    exit_px = sl_px + slippage
                    exit_reason = "SL"
                    break
                if lows[j] + half_sp <= tp_px:
                    exit_idx = j
                    exit_px = tp_px + slippage
                    exit_reason = "TP"
                    break

        if exit_reason == "TIME_STOP":
            exit_px = (closes[exit_idx] - half_sp - slippage) if side == "BUY" else (closes[exit_idx] + half_sp + slippage)

        raw_pnl = (exit_px - entry_px) if side == "BUY" else (entry_px - exit_px)
        net_pnl = raw_pnl - commission

        trades.append(
            BacktestTrade(
                side=side,
                entry_time=int(times[entry_idx]),
                exit_time=int(times[exit_idx]),
                entry_price=round(entry_px, 2),
                exit_price=round(exit_px, 2),
                sl=round(sl_px, 2),
                tp=round(tp_px, 2),
                pnl_net=round(net_pnl, 2),
                duration_bars=max(1, exit_idx - entry_idx + 1),
                regime_bucket=bucket,
                fold=fold_idx,
                exit_reason=exit_reason,
            )
        )
        i = exit_idx + 1

    normal_trades = [t for t in trades if t.regime_bucket == "NORMAL"]
    shock_trades = [t for t in trades if t.regime_bucket == "HIGH_VOL_SHOCK"]

    return WalkForwardBacktestOutput(
        timeframe=timeframe.value,
        total_bars_tested=n - warmup,
        walk_forward_folds=n_folds,
        spread_assumed=spread,
        commission_per_trade=commission,
        slippage_assumed=slippage,
        overall=_compute_metrics("Overall Walk-Forward", trades),
        normal_periods=_compute_metrics("Normal Periods", normal_trades),
        high_vol_news_periods=_compute_metrics("High-Vol / News Periods", shock_trades),
        recent_trades=trades[-20:],
    )
