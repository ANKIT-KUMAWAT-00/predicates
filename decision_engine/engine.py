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


