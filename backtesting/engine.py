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


