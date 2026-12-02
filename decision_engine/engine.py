from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

from anomaly_detection.engine import AnomalyDetectionOutput
from breakout_detection.engine import BreakoutAnalysisOutput
from decision_engine.learner import AdaptiveLearnerOutput
from fakeout_detection.engine import FakeoutAnalysisOutput
from fakeout_detection.manipulation import ManipulationZoneOutput
from fundamental_analysis.engine import FundamentalAnalysisOutput
from market_data.models import QuoteTick
from market_structure.engine import MarketStructureOutput
from market_structure.mtf import MultiTimeframeOutput
from regime_detection.deep_unsupervised import DeepUnsupervisedOutput
from regime_detection.engine import RegimeDetectionOutput
from regime_detection.forecaster import MLForecastOutput
from retest_detection.engine import RetestAnalysisOutput
from support_resistance.engine import SRAnalysisOutput


class TradePlan(BaseModel):
    side: Literal["BUY", "SELL"]
    status: Literal["ACTIVE", "STANDBY"]
    trigger_condition: str
    entry_zone_low: float
    entry_zone_high: float
    stop_loss: float
    take_profit: float
    take_profit_1: Optional[float] = None
    risk_reward_ratio: float


class TradeDecisionOutput(BaseModel):
    decision: Literal["BUY", "SELL", "WAIT", "NO TRADE"]
    current_regime: str
    market_structure: str
    support_resistance_summary: str
    breakout_confirmation: str
    retest_confirmation: str
    fakeout_risk: str
    manipulation_status: str = "CLEAR"
    momentum_status: str
    mtf_alignment: str
    news_risk: str
    breaking_news_focus: str = "No breaking gold headline"
    speech_focus: str = "No recent US/Fed speech"
    spread_conditions: str
    ml_forecast_summary: str = "Not run"
    deep_latent_summary: str = "Not run"
    learning_summary: str = "Warming up"

    entry_zone_low: Optional[float] = None
    entry_zone_high: Optional[float] = None
    invalidation_level: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    take_profit_1: Optional[float] = None
    risk_reward_ratio: Optional[float] = None

    buy_plan: Optional[TradePlan] = None
    sell_plan: Optional[TradePlan] = None

    reasons_for: List[str] = Field(default_factory=list)
    reasons_against: List[str] = Field(default_factory=list)

    oos_calibrated_win_rate: Optional[float] = None
    oos_sample_size: int = 0
    calibration_note: str = "Not calibrated yet — run walk-forward backtest on historical candles."


def _build_buy_plan(
    current_price: float,
    atr: float,
    sr: SRAnalysisOutput,
    structure: MarketStructureOutput,
    is_active: bool,
    learned_tp_atr: float,
    learned_sl_atr: float,
    manipulation: Optional[ManipulationZoneOutput] = None,
) -> TradePlan:
    res = sr.nearest_resistance
    sup = sr.nearest_support
    sh_price = structure.last_swing_high.price if structure.last_swing_high else None

    if is_active:
        e_low = round(current_price - 0.2 * atr, 2)
        e_high = round(current_price + 0.1 * atr, 2)
        trigger = f"Active bullish confluence at market ({current_price:.2f})."
    elif manipulation and manipulation.in_manipulation_zone and manipulation.zone_high:
        breakout_lvl = max(manipulation.zone_high, res.high if res else manipulation.zone_high)
        e_low = round(breakout_lvl + 0.05 * atr, 2)
        e_high = round(breakout_lvl + 0.25 * atr, 2)
        trigger = f"Wait for escape above manipulation box ({manipulation.zone_high:.2f}) — BUY close > {e_low:.2f}"
    else:
        breakout_lvl = res.high if res else (sh_price if sh_price and sh_price > current_price else current_price + 0.7 * atr)
        if sup and 0 <= (current_price - sup.high) <= 1.0 * atr:
            e_low = round(sup.low, 2)
            e_high = round(sup.high, 2)
            trigger = f"BUY on bullish rejection off support {sup.low:.2f}–{sup.high:.2f} OR candle close > {breakout_lvl:.2f}"
        else:
            e_low = round(breakout_lvl, 2)
            e_high = round(breakout_lvl + 0.2 * atr, 2)
            trigger = f"BUY on confirmed candle close above resistance {breakout_lvl:.2f} (+ bullish retest)"

    mid_entry = (e_low + e_high) / 2.0
    max_sl_dist = min(2.0, learned_sl_atr + 0.5) * atr
    if sup and 0 < (mid_entry - sup.low) <= max_sl_dist:
        sl = round(min(sup.low - 0.15 * atr, mid_entry - 0.85 * atr), 2)
    else:
        sl = round(mid_entry - learned_sl_atr * atr, 2)
    risk = max(mid_entry - sl, 0.5 * atr)

    # Find next resistance strictly above entry (and above current_price for standby)
    res_candidates = [z for z in sr.zones if z.low > max(mid_entry + 0.8 * atr, current_price + 0.25 * atr)]
    next_res = min(res_candidates, key=lambda z: z.low) if res_candidates else res

    desired_tp1 = mid_entry + max(1.35 * risk, learned_tp_atr * atr)
    desired_tp2 = mid_entry + max(2.1 * risk, (learned_tp_atr + 0.7) * atr)

    if next_res and next_res.low > mid_entry + 0.8 * atr:
        wall_cap = next_res.low - 0.1 * atr
        tp1 = round(min(desired_tp1, wall_cap), 2)
        tp_final = round(max(tp1, min(desired_tp2, wall_cap)), 2)
    else:
        tp1 = round(desired_tp1, 2)
        tp_final = round(desired_tp2, 2)

    rr = round(max(0.1, (tp1 - mid_entry) / risk), 2)
    return TradePlan(
        side="BUY",
        status="ACTIVE" if is_active else "STANDBY",
        trigger_condition=trigger,
        entry_zone_low=e_low,
        entry_zone_high=e_high,
        stop_loss=sl,
        take_profit=tp_final,
        take_profit_1=tp1,
        risk_reward_ratio=rr,
    )


def _build_sell_plan(
    current_price: float,
    atr: float,
    sr: SRAnalysisOutput,
    structure: MarketStructureOutput,
    is_active: bool,
    learned_tp_atr: float,
    learned_sl_atr: float,
    manipulation: Optional[ManipulationZoneOutput] = None,
) -> TradePlan:
    res = sr.nearest_resistance
    sup = sr.nearest_support
    sl_price = structure.last_swing_low.price if structure.last_swing_low else None

    if is_active:
        e_low = round(current_price - 0.1 * atr, 2)
        e_high = round(current_price + 0.2 * atr, 2)
        trigger = f"Active bearish confluence at market ({current_price:.2f})."
    elif manipulation and manipulation.in_manipulation_zone and manipulation.zone_low:
        breakdown_lvl = min(manipulation.zone_low, sup.low if sup else manipulation.zone_low)
        e_low = round(breakdown_lvl - 0.25 * atr, 2)
        e_high = round(breakdown_lvl - 0.05 * atr, 2)
        trigger = f"Wait for escape below manipulation box ({manipulation.zone_low:.2f}) — SELL close < {e_high:.2f}"
    else:
        breakdown_lvl = sup.low if sup else (sl_price if sl_price and sl_price < current_price else current_price - 0.7 * atr)
        if res and 0 <= (res.low - current_price) <= 1.0 * atr:
            e_low = round(res.low, 2)
            e_high = round(res.high, 2)
            trigger = f"SELL on bearish rejection at resistance {res.low:.2f}–{res.high:.2f} OR candle close < {breakdown_lvl:.2f}"
        else:
            e_low = round(breakdown_lvl - 0.2 * atr, 2)
            e_high = round(breakdown_lvl, 2)
            trigger = f"SELL on confirmed candle close below support {breakdown_lvl:.2f} (+ bearish retest)"

    mid_entry = (e_low + e_high) / 2.0
    max_sl_dist = min(2.0, learned_sl_atr + 0.5) * atr
    if res and 0 < (res.high - mid_entry) <= max_sl_dist:
        sl = round(max(res.high + 0.15 * atr, mid_entry + 0.85 * atr), 2)
    else:
        sl = round(mid_entry + learned_sl_atr * atr, 2)
    risk = max(sl - mid_entry, 0.5 * atr)

    # Find next support strictly below the breakdown entry (never target the zone already being broken!)
    sup_candidates = [z for z in sr.zones if z.high < min(mid_entry - 0.8 * atr, current_price - 0.25 * atr)]
    next_sup = max(sup_candidates, key=lambda z: z.high) if sup_candidates else None

    desired_tp1 = mid_entry - max(1.35 * risk, learned_tp_atr * atr)
    desired_tp2 = mid_entry - max(2.1 * risk, (learned_tp_atr + 0.7) * atr)

    if next_sup and next_sup.high < mid_entry - 0.8 * atr:
        wall_cap = next_sup.high + 0.1 * atr
        tp1 = round(max(desired_tp1, wall_cap), 2)
        tp_final = round(min(tp1, max(desired_tp2, wall_cap)), 2)
    else:
        tp1 = round(desired_tp1, 2)
        tp_final = round(desired_tp2, 2)

    rr = round(max(0.1, (mid_entry - tp1) / risk), 2)
    return TradePlan(
        side="SELL",
        status="ACTIVE" if is_active else "STANDBY",
        trigger_condition=trigger,
        entry_zone_low=e_low,
        entry_zone_high=e_high,
        stop_loss=sl,
        take_profit=tp_final,
        take_profit_1=tp1,
        risk_reward_ratio=rr,
    )


def evaluate_decision(
    current_price: float,
    atr14: float,
    indicators_latest: dict,
    structure: MarketStructureOutput,
    sr: SRAnalysisOutput,
    breakout: BreakoutAnalysisOutput,
    retest: RetestAnalysisOutput,
    fakeout: FakeoutAnalysisOutput,
    regime: RegimeDetectionOutput,
    anomaly: AnomalyDetectionOutput,
    mtf: MultiTimeframeOutput,
    fundamentals: Optional[FundamentalAnalysisOutput] = None,
    quote: Optional[QuoteTick] = None,
    oos_calibration: Optional[dict] = None,
    ml_forecast: Optional[MLForecastOutput] = None,
    manipulation: Optional[ManipulationZoneOutput] = None,
    learner: Optional[AdaptiveLearnerOutput] = None,
    deep_unsupervised: Optional[DeepUnsupervisedOutput] = None,
) -> TradeDecisionOutput:
    """
    Synthesize structure, S/R, breakout, retest, fakeout, manipulation zone,
    online mistake-memory learner, GBDT+GRU ML forecaster, MTF, fundamentals, and spread.
    """
    atr = max(atr14, current_price * 0.0005, 0.2)
    reasons_for: List[str] = []
    reasons_against: List[str] = []

    learned_tp_atr = learner.learned_tp_atr if learner else 1.4
    learned_sl_atr = learner.learned_sl_atr if learner else 1.3
    learning_summary = learner.summary if learner else "Learner inactive"

    deep_summary = deep_unsupervised.summary if deep_unsupervised else "Deep TCN-VAE inactive"
    if deep_unsupervised and deep_unsupervised.model_status == "TRAINED":
        # Ground TP realistically by blending MFE learner with current deep latent cluster's median MFE
        learned_tp_atr = round(min(learned_tp_atr, 0.5 * learned_tp_atr + 0.5 * deep_unsupervised.cluster_median_mfe_atr), 2)

    if quote is not None:
        spread = quote.spread
        spread_atr = spread / atr
        if spread_atr > 0.35 or quote.spread_bps > 12.0:
            spread_cond = f"ELEVATED ({spread:.2f}, {spread_atr:.2f} ATR)"
            reasons_against.append(f"Spread is wide relative to ATR ({spread:.2f} = {spread_atr:.2f} ATR).")
        else:
            spread_cond = f"NORMAL ({spread:.2f}, {quote.spread_bps:.1f} bps)"
    else:
        spread_atr = 0.0
        spread_cond = "UNKNOWN (no live quote)"

    high_news = bool(fundamentals and fundamentals.high_impact_news_within_60m)
    live_news = fundamentals.news if fundamentals else None
    live_speeches = fundamentals.speeches if fundamentals else None
    breaking_focus_str = "No breaking gold headline"
    if live_news and live_news.breaking_focus:
        bf = live_news.breaking_focus
        breaking_focus_str = f"[{bf.impact.replace('_FOR_GOLD', '')} {bf.age_minutes}m ago] {bf.title} — {bf.expected_market_effect}"

    speech_focus_str = "No recent US/Fed policy speech"
    if live_speeches and live_speeches.top_speech:
        sp = live_speeches.top_speech
        speech_focus_str = f"[{sp.policy_tone} · {sp.speaker_or_source} · {sp.age_hours}h ago] {sp.title}"

    if fundamentals is None:
        news_risk = "UNCHECKED"
    elif high_news:
        news_risk = "HIGH (High-impact USD release within 60m)"
        reasons_against.append("High-impact USD economic event scheduled within ±60 minutes.")
    elif live_news and live_news.breaking_news_active:
        news_risk = f"ACTIVE NEWS ({live_news.sentiment}, score {live_news.sentiment_score:+.2f})"
    else:
        news_risk = f"NORMAL (Macro bias: {fundamentals.macro_bias_for_gold})"

    rsi = float(indicators_latest.get("rsi14") or 50.0)
    macd_hist = float(indicators_latest.get("macd_hist") or 0.0)
    roc5 = float(indicators_latest.get("roc5") or 0.0)
    ema20 = float(indicators_latest.get("ema20") or current_price)
    ema50 = float(indicators_latest.get("ema50") or current_price)

    if macd_hist > 0 and roc5 > 0:
        mom_status = f"BULLISH (RSI={rsi:.1f}, ROC5={roc5:+.2f}%)"
    elif macd_hist < 0 and roc5 < 0:
        mom_status = f"BEARISH (RSI={rsi:.1f}, ROC5={roc5:+.2f}%)"
    else:
        mom_status = f"MIXED (RSI={rsi:.1f}, ROC5={roc5:+.2f}%)"

    sup_txt = f"{sr.nearest_support.center:.2f} (score {sr.nearest_support.score:.0f})" if sr.nearest_support else "None"
    res_txt = f"{sr.nearest_resistance.center:.2f} (score {sr.nearest_resistance.score:.0f})" if sr.nearest_resistance else "None"
    sr_summary = f"Support: {sup_txt} | Resistance: {res_txt}"

    manip_status = "CLEAR"
    in_manip = bool(manipulation and manipulation.in_manipulation_zone)
    if manipulation and manipulation.zone_low and manipulation.zone_high:
        if in_manip:
            manip_status = f"TRAPPED IN MANIPULATION ({manipulation.zone_low:.2f}–{manipulation.zone_high:.2f}, ER={manipulation.efficiency_ratio:.2f})"
            reasons_against.append(
                f"Price is inside active manipulation/chop box {manipulation.zone_low:.2f}–{manipulation.zone_high:.2f} "
                f"(ER={manipulation.efficiency_ratio:.2f}, score={manipulation.manipulation_score:.0f}/100)."
            )
        else:
            manip_status = f"CLEAR (ER={manipulation.efficiency_ratio:.2f}, score={manipulation.manipulation_score:.0f})"

    no_trade_blockers: List[str] = []
    if fakeout.risk_level == "EXTREME":
        no_trade_blockers.append("Fakeout / trap risk is EXTREME.")
    if high_news:
        no_trade_blockers.append("Imminent high-impact USD news event window.")
    if spread_atr > 0.50:
        no_trade_blockers.append("Bid/ask spread exceeds 0.50 ATR.")
    if anomaly.is_anomalous_now and regime.regime == "HIGH_VOLATILITY":
        no_trade_blockers.append("Simultaneous microstructure anomaly & high-volatility spike.")

    bull_score = 0
    bear_score = 0

    if structure.trend_structure == "BULLISH":
        bull_score += 2
    elif structure.trend_structure == "BEARISH":
        bear_score += 2

    if mtf.alignment_state == "ALIGNED_BULLISH":
        bull_score += 2
    elif mtf.alignment_state == "ALIGNED_BEARISH":
        bear_score += 2
    elif mtf.alignment_state == "PULLBACK_IN_BEARISH_TREND":
        bear_score += 1
        reasons_against.append(mtf.explanation)
    elif mtf.alignment_state == "PULLBACK_IN_BULLISH_TREND":
        bull_score += 1
        reasons_against.append(mtf.explanation)
    else:
        reasons_against.append(mtf.explanation)

    if regime.regime == "TRENDING_BULLISH":
        bull_score += 2
    elif regime.regime == "TRENDING_BEARISH":
        bear_score += 2
    elif current_price > ema20 > ema50:
        bull_score += 1
    elif current_price < ema20 < ema50:
        bear_score += 1

    if regime.regime in {"SIDEWAYS_RANGING", "POTENTIAL_REGIME_TRANSITION"}:
        reasons_against.append(f"Regime is {regime.regime.replace('_', ' ')} — watch breakout trigger levels.")

    bo_evt = breakout.latest_breakout
    if bo_evt and bo_evt.status == "CONFIRMED":
        if bo_evt.direction == "BULLISH":
            bull_score += 2
        else:
            bear_score += 2
    elif bo_evt and bo_evt.status == "POTENTIAL":
        if bo_evt.direction == "BULLISH":
            bull_score += 1
        else:
            bear_score += 1

    if retest.status == "SUCCESSFUL":
        if retest.direction == "BULLISH_RETEST":
            bull_score += 2
        elif retest.direction == "BEARISH_RETEST":
            bear_score += 2

    if macd_hist > 0 and roc5 > 0 and rsi < 75:
        bull_score += 1
    elif macd_hist < 0 and roc5 < 0 and rsi > 25:
        bear_score += 1

    if fakeout.trap_detected == "BULL_TRAP":
        reasons_against.append("Recent bull trap / buy-side sweep above highs increases upside fakeout risk.")
        bull_score = max(0, bull_score - 1)
    elif fakeout.trap_detected == "BEAR_TRAP":
        reasons_against.append("Recent bear trap / sell-side sweep below lows increases downside fakeout risk.")
        bear_score = max(0, bear_score - 1)

    ml_summary = ml_forecast.summary if ml_forecast else "ML forecaster unavailable."
    if ml_forecast and ml_forecast.model_status != "WARMUP":
        if ml_forecast.edge_verified:
            if ml_forecast.ml_bias == "BULLISH":
                bull_score += 2
                reasons_for.append(
                    f"GBDT+GRU ensemble verified BULLISH (UP={ml_forecast.prob_up:.0%}, OOS={ml_forecast.oos_directional_precision}%)."
                )
            elif ml_forecast.ml_bias == "BEARISH":
                bear_score += 2
                reasons_for.append(
                    f"GBDT+GRU ensemble verified BEARISH (DOWN={ml_forecast.prob_down:.0%}, OOS={ml_forecast.oos_directional_precision}%)."
                )
        else:
            reasons_against.append(
                f"GBDT+GRU OOS precision ({ml_forecast.oos_directional_precision or 'N/A'}%) is below edge threshold — treating ML forecast as informational only."
            )

    is_ltf = structure.timeframe in {"1m", "5m"}
    htf_blocks_buy = is_ltf and mtf.higher_tf_bias == "BEARISH"
    htf_blocks_sell = is_ltf and mtf.higher_tf_bias == "BULLISH"
    if htf_blocks_buy:
        reasons_against.append("Higher-TF (1H/15M) downtrend active — counter-trend BUY signals blocked on LTF.")
    if htf_blocks_sell:
        reasons_against.append("Higher-TF (1H/15M) uptrend active — counter-trend SELL signals blocked on LTF.")

    ml_veto_buy = bool(ml_forecast and ml_forecast.edge_verified and ml_forecast.ml_bias == "BEARISH")
    ml_veto_sell = bool(ml_forecast and ml_forecast.edge_verified and ml_forecast.ml_bias == "BULLISH")

    news_veto_buy = False
    news_veto_sell = False
    if live_news and live_news.breaking_news_active:
        if live_news.sentiment == "BEARISH" and live_news.sentiment_score <= -0.25:
            bear_score += 1
            reasons_against.append(f"Breaking news is BEARISH for gold ({live_news.sentiment_score:+.2f}): {breaking_focus_str}")
            if live_news.sentiment_score <= -0.45:
                news_veto_buy = True
                reasons_against.append("Strong bearish breaking news blocks long (BUY) entries.")
        elif live_news.sentiment == "BULLISH" and live_news.sentiment_score >= 0.25:
            bull_score += 1
            reasons_against.append(f"Breaking news is BULLISH for gold ({live_news.sentiment_score:+.2f}): {breaking_focus_str}")
            if live_news.sentiment_score >= 0.45:
                news_veto_sell = True
                reasons_against.append("Strong bullish breaking news blocks short (SELL) entries.")

    # Official US / Fed speech policy tone impact
    if live_speeches and live_speeches.recent_speech_active:
        if live_speeches.overall_tone == "HAWKISH" and live_speeches.tone_score <= -0.30:
            bear_score += 1
            reasons_against.append(f"Recent US/Fed speech tone is HAWKISH ({live_speeches.tone_score:+.2f}): {speech_focus_str}")
            if live_speeches.tone_score <= -0.50:
                news_veto_buy = True
                reasons_against.append("Strong hawkish US/Fed speech tone blocks long (BUY) entries.")
        elif live_speeches.overall_tone == "DOVISH" and live_speeches.tone_score >= 0.30:
            bull_score += 1
            reasons_against.append(f"Recent US/Fed speech tone is DOVISH ({live_speeches.tone_score:+.2f}): {speech_focus_str}")
            if live_speeches.tone_score >= 0.50:
                news_veto_sell = True
                reasons_against.append("Strong dovish US/Fed speech tone blocks short (SELL) entries.")
        elif live_speeches.overall_tone == "MIXED_VOLATILITY":
            reasons_against.append(f"Conflicting US/Fed policy speeches detected ({speech_focus_str}) — expect elevated volatility.")

    # Mistake-memory k-NN veto from past failures
    learner_veto_buy = bool(learner and learner.mistake_veto_buy)
    learner_veto_sell = bool(learner and learner.mistake_veto_sell)
    if learner_veto_buy and learner:
        reasons_against.append(learner.buy_veto_reason)
    if learner_veto_sell and learner:
        reasons_against.append(learner.sell_veto_reason)

    # Deep Unsupervised TCN-VAE + BayesianGMM integration
    deep_blocks_trade = False
    deep_veto_buy = False
    deep_veto_sell = False
    if deep_unsupervised and deep_unsupervised.model_status == "TRAINED":
        if (
            deep_unsupervised.cluster_archetype == "CHOP_MANIPULATION_CLUSTER"
            and deep_unsupervised.cluster_posterior_prob >= 0.58
            and deep_unsupervised.cluster_chop_rate >= 0.65
        ):
            deep_blocks_trade = True
            reasons_against.append(
                f"Deep TCN-VAE places market in CHOP/MANIPULATION latent cluster #{deep_unsupervised.active_cluster} "
                f"(chop={deep_unsupervised.cluster_chop_rate:.0%}, p={deep_unsupervised.cluster_posterior_prob:.0%})."
            )
        elif deep_unsupervised.cluster_edge_verified:
            if deep_unsupervised.cluster_archetype == "BULLISH_EXPANSION_CLUSTER":
                bull_score += 2
                deep_veto_sell = True
                reasons_for.append(
                    f"Deep TCN-VAE verified BULLISH latent cluster #{deep_unsupervised.active_cluster} "
                    f"(OOS hit={deep_unsupervised.cluster_oos_hit_rate}%)."
                )
            elif deep_unsupervised.cluster_archetype == "BEARISH_EXPANSION_CLUSTER":
                bear_score += 2
                deep_veto_buy = True
                reasons_for.append(
                    f"Deep TCN-VAE verified BEARISH latent cluster #{deep_unsupervised.active_cluster} "
                    f"(OOS hit={deep_unsupervised.cluster_oos_hit_rate}%)."
                )
        if deep_unsupervised.is_novel_regime_shift:
            reasons_against.append(
                f"TCN-VAE reconstruction MSE ({deep_unsupervised.vae_recon_mse:.3f}) > p95 ({deep_unsupervised.vae_mse_p95:.3f}): novel microstructure shift."
            )

    # Pre-compute candidate plans with learned TP/SL & S/R wall caps
    cand_buy = _build_buy_plan(
        current_price, atr, sr, structure, True, learned_tp_atr, learned_sl_atr, manipulation
    )
    cand_sell = _build_sell_plan(
        current_price, atr, sr, structure, True, learned_tp_atr, learned_sl_atr, manipulation
    )
    wall_blocks_buy = cand_buy.risk_reward_ratio < 0.90
    wall_blocks_sell = cand_sell.risk_reward_ratio < 0.90
    if wall_blocks_buy:
        reasons_against.append(
            f"Nearest resistance ({sr.nearest_resistance.low:.2f}) leaves insufficient R:R ({cand_buy.risk_reward_ratio:.2f}) for BUY."
            if sr.nearest_resistance else "Insufficient BUY R:R."
        )
    if wall_blocks_sell:
        reasons_against.append(
            f"Nearest support ({sr.nearest_support.high:.2f}) leaves insufficient R:R ({cand_sell.risk_reward_ratio:.2f}) for SELL."
            if sr.nearest_support else "Insufficient SELL R:R."
        )

    decision: Literal["BUY", "SELL", "WAIT", "NO TRADE"] = "WAIT"

    if no_trade_blockers:
        decision = "NO TRADE"
        reasons_against.extend(no_trade_blockers)
    elif in_manip or deep_blocks_trade:
        decision = "WAIT"
    elif (
        bull_score >= 5
        and bull_score >= bear_score + 2
        and fakeout.risk_level in {"LOW", "MODERATE"}
        and not htf_blocks_buy
        and not ml_veto_buy
        and not news_veto_buy
        and not learner_veto_buy
        and not deep_veto_buy
        and not wall_blocks_buy
    ):
        decision = "BUY"
    elif (
        bear_score >= 5
        and bear_score >= bull_score + 2
        and fakeout.risk_level in {"LOW", "MODERATE"}
        and not htf_blocks_sell
        and not ml_veto_sell
        and not news_veto_sell
        and not learner_veto_sell
        and not deep_veto_sell
        and not wall_blocks_sell
    ):
        decision = "SELL"
    else:
        decision = "WAIT"

    buy_plan = _build_buy_plan(
        current_price, atr, sr, structure, decision == "BUY", learned_tp_atr, learned_sl_atr, manipulation
    )
    sell_plan = _build_sell_plan(
        current_price, atr, sr, structure, decision == "SELL", learned_tp_atr, learned_sl_atr, manipulation
    )

    entry_low = entry_high = invalidation = sl = tp = tp1 = rr = None
    if decision == "BUY":
        entry_low = buy_plan.entry_zone_low
        entry_high = buy_plan.entry_zone_high
        sl = buy_plan.stop_loss
        invalidation = round(sl + 0.15 * atr, 2)
        tp1 = buy_plan.take_profit_1
        tp = buy_plan.take_profit
        rr = buy_plan.risk_reward_ratio
        reasons_for.extend([
            f"{structure.timeframe.upper()} market structure is {structure.trend_structure} ({' -> '.join(structure.sequence[-4:]) or 'N/A'}).",
            f"Multi-timeframe state: {mtf.alignment_state} (bull_score={bull_score} vs bear_score={bear_score}).",
            f"TP adapted from empirical MFE ({learned_tp_atr:.2f} ATR) and capped before opposing resistance.",
        ])
    elif decision == "SELL":
        entry_low = sell_plan.entry_zone_low
        entry_high = sell_plan.entry_zone_high
        sl = sell_plan.stop_loss
        invalidation = round(sl - 0.15 * atr, 2)
        tp1 = sell_plan.take_profit_1
        tp = sell_plan.take_profit
        rr = sell_plan.risk_reward_ratio
        reasons_for.extend([
            f"{structure.timeframe.upper()} market structure is {structure.trend_structure} ({' -> '.join(structure.sequence[-4:]) or 'N/A'}).",
            f"Multi-timeframe state: {mtf.alignment_state} (bear_score={bear_score} vs bull_score={bull_score}).",
            f"TP adapted from empirical MFE ({learned_tp_atr:.2f} ATR) and capped before opposing support.",
        ])
    else:
        if bull_score > bear_score:
            reasons_for.append(f"Bullish lean ({bull_score} vs {bear_score}) — see Standby BUY breakout trigger below.")
        elif bear_score > bull_score:
            reasons_for.append(f"Bearish lean ({bear_score} vs {bull_score}) — see Standby SELL breakout trigger below.")
        else:
            reasons_for.append("Directional scores are balanced — wait for escape outside manipulation/S&R boundaries.")

    oos_wr = None
    oos_n = 0
    cal_note = "Not calibrated yet — run walk-forward backtest on historical candles."
    if oos_calibration:
        oos_n = int(oos_calibration.get("total_trades", 0))
        if oos_n >= 5:
            oos_wr = round(float(oos_calibration.get("win_rate", 0.0)), 1)
            cal_note = (
                f"Calibrated from {oos_n} out-of-sample walk-forward trades "
                f"(PF={oos_calibration.get('profit_factor', 0.0):.2f}, "
                f"spread={oos_calibration.get('spread_cost', 0.0):.2f})."
            )
        else:
            cal_note = f"Only {oos_n} out-of-sample trades triggered in current history; too few for statistical calibration."

    return TradeDecisionOutput(
        decision=decision,
        current_regime=f"{regime.regime} (HMM state #{regime.hmm_state})",
        market_structure=f"{structure.trend_structure} ({' -> '.join(structure.sequence[-4:]) or 'N/A'})",
        support_resistance_summary=sr_summary,
        breakout_confirmation=f"{bo_evt.direction} {bo_evt.status} @ {bo_evt.level_price:.2f}" if bo_evt else "NONE",
        retest_confirmation=f"{retest.direction} {retest.status}" if retest.status != "NONE" else "NONE",
        fakeout_risk=f"{fakeout.risk_level} (trap={fakeout.trap_detected})",
        manipulation_status=manip_status,
        momentum_status=mom_status,
        mtf_alignment=mtf.alignment_state,
        news_risk=news_risk,
        breaking_news_focus=breaking_focus_str,
        speech_focus=speech_focus_str,
        spread_conditions=spread_cond,
        ml_forecast_summary=ml_summary,
        deep_latent_summary=deep_summary,
        learning_summary=learning_summary,
        entry_zone_low=entry_low,
        entry_zone_high=entry_high,
        invalidation_level=invalidation,
        stop_loss=sl,
        take_profit=tp,
        take_profit_1=tp1,
        risk_reward_ratio=rr,
        buy_plan=buy_plan,
        sell_plan=sell_plan,
        reasons_for=reasons_for,
        reasons_against=reasons_against,
        oos_calibrated_win_rate=oos_wr,
        oos_sample_size=oos_n,
        calibration_note=cal_note,
    )
