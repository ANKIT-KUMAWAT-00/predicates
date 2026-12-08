from __future__ import annotations

import math
from typing import List

from anomaly_detection.engine import detect_anomalies
from backtesting.engine import run_walk_forward_backtest
from breakout_detection.engine import detect_breakouts
from decision_engine.engine import evaluate_decision
from decision_engine.learner import build_setup_feature_vector, evaluate_and_learn
from fakeout_detection.engine import detect_fakeouts
from fakeout_detection.manipulation import detect_manipulation_zone
from fundamental_analysis.news_scraper import classify_news_impact
from fundamental_analysis.speeches import classify_speech_tone
from indicators.technical import build_chart_overlays
from market_data.models import Candle, QuoteTick, Timeframe
from market_structure.engine import analyze_market_structure
from market_structure.mtf import analyze_multi_timeframe
from regime_detection.deep_unsupervised import run_deep_unsupervised
from regime_detection.engine import analyze_market_regime
from regime_detection.forecaster import run_ml_forecaster
from retest_detection.engine import analyze_retest
from support_resistance.engine import SRZone, cluster_support_resistance


def _build_structured_candles(n: int = 160, trend_per_bar: float = 0.25) -> List[Candle]:
    """Deterministic oscillating price series for repeatable quantitative engine unit tests."""
    candles: List[Candle] = []
    t0 = 1700000000
    price = 3700.0
    for i in range(n):
        wave = 6.0 * math.sin(i * 0.45)
        o = price + wave
        c = o + trend_per_bar + (1.4 if i % 4 == 0 else -0.6)
        h = max(o, c) + 1.2 + (0.4 if i % 7 == 0 else 0.0)
        l = min(o, c) - 1.1
        price += trend_per_bar
        candles.append(
            Candle(
                time=t0 + i * 300,
                open=round(o, 2),
                high=round(h, 2),
                low=round(l, 2),
                close=round(c, 2),
                volume=100.0 + (i % 10) * 15.0,
                tick_count=40 + (i % 5) * 10,
                is_closed=True,
                provider="test",
                symbol="XAUUSD",
                timeframe=Timeframe.M5,
            )
        )
    return candles


def test_wick_only_breakout_is_never_confirmed():
    candles = _build_structured_candles(60, trend_per_bar=0.0)
    # Force final bar to wick above resistance at 3710.0 but close back below at 3708.5
    last = candles[-1]
    candles[-2] = candles[-2].model_copy(update={"close": 3708.0, "high": 3709.0, "low": 3706.0, "open": 3707.0})
    candles[-1] = last.model_copy(update={"open": 3708.0, "high": 3714.0, "low": 3707.5, "close": 3708.5})

    zones = [
        SRZone(
            id="res_1",
            zone_type="resistance",
            low=3709.0,
            high=3710.0,
            center=3709.5,
            touches=4,
            rejection_strength=0.6,
            historical_reaction_atr=1.5,
            distance_pct=0.05,
            recency_score=0.9,
            timeframe="5m",
            score=82.0,
            last_touch_time=candles[-5].time,
            clustering_method="DBSCAN",
        )
    ]
    bo = detect_breakouts(candles, zones, Timeframe.M5, lookback_bars=5)
    assert bo.latest_breakout is not None
    assert bo.latest_breakout.wick_only is True
    assert bo.latest_breakout.status != "CONFIRMED"


def test_mtf_conflict_detection():
    bear_1h = _build_structured_candles(100, trend_per_bar=-0.6)
    bear_15m = _build_structured_candles(100, trend_per_bar=-0.4)
    bull_5m = _build_structured_candles(100, trend_per_bar=0.5)
    bull_1m = _build_structured_candles(100, trend_per_bar=0.4)

    mtf = analyze_multi_timeframe(
        {
            Timeframe.H1: bear_1h,
            Timeframe.M15: bear_15m,
            Timeframe.M5: bull_5m,
            Timeframe.M1: bull_1m,
        }
    )
    assert mtf.conflict_detected is True
    assert mtf.alignment_state == "PULLBACK_IN_BEARISH_TREND"
    assert "retracement" in mtf.explanation.lower()


