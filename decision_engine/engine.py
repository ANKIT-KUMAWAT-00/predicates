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


