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


def test_full_ml_and_decision_and_backtest_pipeline():
    candles = _build_structured_candles(180, trend_per_bar=0.25)
    overlays = build_chart_overlays(candles)
    structure = analyze_market_structure(candles, Timeframe.M5)
    sr_dbscan = cluster_support_resistance(candles, Timeframe.M5, swings=structure.swings, use_hdbscan=False)
    sr_hdbscan = cluster_support_resistance(candles, Timeframe.M5, swings=structure.swings, use_hdbscan=True)

    assert len(structure.swings) > 0
    assert len(sr_dbscan.zones) > 0
    assert sr_hdbscan.method in {"HDBSCAN", "DBSCAN"}

    bo = detect_breakouts(candles, sr_dbscan.zones, Timeframe.M5)
    rt = analyze_retest(candles, bo.latest_breakout, Timeframe.M5)
    fk = detect_fakeouts(candles, structure, bo, Timeframe.M5)
    reg = analyze_market_regime(candles, Timeframe.M5)
    anom = detect_anomalies(candles, Timeframe.M5)
    mtf = analyze_multi_timeframe(
        {Timeframe.H1: candles, Timeframe.M15: candles, Timeframe.M5: candles, Timeframe.M1: candles}
    )

    assert reg.model_health == "HEALTHY"
    assert len(reg.hmm_state_probabilities) >= 3
    assert len(reg.pca_explained_variance) >= 2
    assert anom.ae_threshold_p95 >= 0.0

    # Verify strict S/R zone bounds & nearest_support / nearest_resistance separation
    if sr_dbscan.nearest_support is not None:
        assert sr_dbscan.nearest_support.zone_type == "support"
        assert sr_dbscan.nearest_support.high < sr_dbscan.current_price
    if sr_dbscan.nearest_resistance is not None:
        assert sr_dbscan.nearest_resistance.zone_type == "resistance"
        assert sr_dbscan.nearest_resistance.low > sr_dbscan.current_price

    ml_fc = run_ml_forecaster(candles, Timeframe.M5, spread=0.50)
    assert ml_fc.model_status in {"TRAINED", "UNVERIFIED_EDGE"}
    assert abs((ml_fc.prob_up + ml_fc.prob_down + ml_fc.prob_neutral) - 1.0) < 0.02

    deep_u = run_deep_unsupervised(candles, Timeframe.M5, spread=0.50)
    assert deep_u.model_status == "TRAINED"
    assert deep_u.latent_dim == 8
    assert len(deep_u.latent_vector) == 8
    assert len(deep_u.clusters) >= 1

    bt = run_walk_forward_backtest(candles, Timeframe.M5, spread=0.50)
    assert bt.walk_forward_folds == 3
    assert bt.total_bars_tested > 0

    quote = QuoteTick.from_bid_ask("swissquote", "XAU/USD", 3745.0, 3745.5)
    dec = evaluate_decision(
        current_price=candles[-1].close,
        atr14=float(overlays["latest"]["atr14"] or 2.0),
        indicators_latest=overlays["latest"],
        structure=structure,
        sr=sr_dbscan,
        breakout=bo,
        retest=rt,
        fakeout=fk,
        regime=reg,
        anomaly=anom,
        mtf=mtf,
        quote=quote,
        ml_forecast=ml_fc,
    )
    assert dec.decision in {"BUY", "SELL", "WAIT", "NO TRADE"}
    assert dec.oos_calibrated_win_rate is None  # not calibrated when oos_calibration omitted


def test_news_causal_impact_classification():
    imp_bear, score_bear, drivers_bear, _ = classify_news_impact(
        "Gold drops 1% as investors anticipate Fed rate hike",
        "Rising US Treasury yields and a stronger dollar weigh on bullion ahead of FOMC.",
    )
    assert imp_bear == "BEARISH_FOR_GOLD"
    assert score_bear < -0.3
    assert len(drivers_bear) >= 1

    imp_bull, score_bull, drivers_bull, _ = classify_news_impact(
        "Gold surges as Treasury yields drop on dovish Fed rate cut bets",
        "Central bank gold reserves accumulation and weaker USD lift XAUUSD.",
    )
    assert imp_bull == "BULLISH_FOR_GOLD"
    assert score_bull > 0.3
    assert len(drivers_bull) >= 1


async def test_manipulation_zone_and_mistake_memory_learner():
    # Construct choppy range-bound candles (manipulation box)
    chop: List[Candle] = []
    t0 = 1700000000
    for i in range(120):
        # Oscillate tightly around 3735 +/- 3 with big wicks
        mid = 3735.0 + (2.5 if i % 2 == 0 else -2.5)
        o = mid - 0.5
        c = mid + 0.4
        h = max(o, c) + 2.2
        l = min(o, c) - 2.2
        chop.append(
            Candle(
                time=t0 + i * 300,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=50.0,
                tick_count=20,
                is_closed=True,
                provider="test",
                symbol="XAUUSD",
                timeframe=Timeframe.M5,
            )
        )
    manip = detect_manipulation_zone(chop, Timeframe.M5)
    assert manip.in_manipulation_zone is True
    assert manip.efficiency_ratio < 0.25

    from data_processing.processor import candles_to_dataframe
    from indicators.technical import compute_indicators_df

    ind_df = compute_indicators_df(candles_to_dataframe(chop))
    fv = build_setup_feature_vector(ind_df, len(ind_df) - 1)
    learner = await evaluate_and_learn(
        storage=None,
        provider="test",
        symbol="XAUUSD",
        candles=chop,
        timeframe=Timeframe.M5,
        current_features=fv,
    )
    assert learner.learned_tp_atr >= 0.9
    assert learner.learned_tp_atr <= 2.2


def test_us_speech_tone_classification():
    tone_h, imp_h, sc_h, _ = classify_speech_tone(
        "Fed Chair warns inflation remains sticky, rate hike on table",
        "Monetary policy must stay restrictive and higher for longer.",
    )
    assert tone_h == "HAWKISH"
    assert imp_h == "BEARISH_FOR_GOLD"
    assert sc_h < -0.3

    tone_d, imp_d, sc_d, _ = classify_speech_tone(
        "FOMC governor signals rate cut on cooling labor market",
        "Accommodative policy and easing warranted as jobs growth slows.",
    )
    assert tone_d == "DOVISH"
    assert imp_d == "BULLISH_FOR_GOLD"
    assert sc_d > 0.3
