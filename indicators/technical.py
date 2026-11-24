from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from market_data.models import Candle


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return None
    return round(float(val), 4)


def compute_indicators_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute core technical indicators on an OHLCV DataFrame without look-ahead bias.
    Columns added: ema20, ema50, ema200, vwap, atr14, rsi14, macd, macd_signal,
    macd_hist, bb_upper, bb_mid, bb_lower, body_ratio, roc5, vol_zscore.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_ = out["open"].astype(float)
    vol = out["volume"].astype(float).replace(0, 1.0)

    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    out["ema200"] = close.ewm(span=200, adjust=False).mean()

    # Session/rolling intraday VWAP (resets daily UTC)
    dt_idx = pd.to_datetime(out["time"], unit="s", utc=True)
    day_key = dt_idx.dt.date
    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * vol
    out["vwap"] = tp_vol.groupby(day_key).cumsum() / vol.groupby(day_key).cumsum().replace(0, np.nan)

    # ATR 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1 / 14.0, adjust=False).mean()

