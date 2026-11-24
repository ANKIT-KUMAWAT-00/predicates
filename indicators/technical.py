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

    # RSI 14 (Wilder)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi14"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi14"] = out["rsi14"].fillna(50.0)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20, min_periods=1).mean()
    bb_std = close.rolling(20, min_periods=1).std(ddof=0).fillna(0.0)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std

    # Candle morphology & momentum
    candle_range = (high - low).replace(0, np.nan)
    out["body_ratio"] = ((close - open_).abs() / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["roc5"] = close.pct_change(5).fillna(0.0) * 100.0
    vol_mean = vol.rolling(20, min_periods=1).mean()
    vol_std = vol.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)
    out["vol_zscore"] = ((vol - vol_mean) / vol_std).fillna(0.0)

    return out


def build_chart_overlays(candles: List[Candle]) -> Dict[str, Any]:
    """Return time-aligned indicator series formatted for TradingView Lightweight Charts."""
    if not candles:
        return {
            "ema20": [],
            "ema50": [],
            "ema200": [],
            "vwap": [],
            "bb_upper": [],
            "bb_lower": [],
            "rsi14": [],
            "atr14": [],
            "latest": {},
        }

    df = pd.DataFrame([c.model_dump() for c in candles])
    ind = compute_indicators_df(df)

    def series_points(col: str) -> List[Dict[str, Any]]:
        pts: List[Dict[str, Any]] = []
        for t, v in zip(ind["time"], ind[col]):
            fv = _safe_float(v)
            if fv is not None:
                pts.append({"time": int(t), "value": fv})
        return pts

    last = ind.iloc[-1]
    latest = {
        "ema20": _safe_float(last["ema20"]),
        "ema50": _safe_float(last["ema50"]),
        "ema200": _safe_float(last["ema200"]),
        "vwap": _safe_float(last["vwap"]),
        "atr14": _safe_float(last["atr14"]),
        "rsi14": _safe_float(last["rsi14"]),
        "macd": _safe_float(last["macd"]),
        "macd_signal": _safe_float(last["macd_signal"]),
        "macd_hist": _safe_float(last["macd_hist"]),
        "bb_upper": _safe_float(last["bb_upper"]),
        "bb_lower": _safe_float(last["bb_lower"]),
        "body_ratio": _safe_float(last["body_ratio"]),
        "roc5": _safe_float(last["roc5"]),
        "vol_zscore": _safe_float(last["vol_zscore"]),
    }

    return {
        "ema20": series_points("ema20"),
        "ema50": series_points("ema50"),
        "ema200": series_points("ema200"),
        "vwap": series_points("vwap"),
        "bb_upper": series_points("bb_upper"),
        "bb_lower": series_points("bb_lower"),
        "rsi14": series_points("rsi14"),
        "atr14": series_points("atr14"),
        "latest": latest,
    }
