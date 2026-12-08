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


