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

