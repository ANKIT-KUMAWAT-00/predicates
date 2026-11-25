from __future__ import annotations

from typing import Dict, List, Literal
from pydantic import BaseModel, Field

from market_data.models import Candle, Timeframe
from market_structure.engine import MarketStructureOutput, analyze_market_structure


class TimeframeBias(BaseModel):
    timeframe: str
    role: str
    structure: Literal["BULLISH", "BEARISH", "RANGING"]
    last_sequence: List[str] = Field(default_factory=list)


class MultiTimeframeOutput(BaseModel):
    biases: List[TimeframeBias]
    alignment_state: Literal[
        "ALIGNED_BULLISH",
        "ALIGNED_BEARISH",
        "PULLBACK_IN_BEARISH_TREND",
        "PULLBACK_IN_BULLISH_TREND",
        "CONFLICTED_RANGING",
    ]
    conflict_detected: bool
    higher_tf_bias: Literal["BULLISH", "BEARISH", "RANGING"]
    lower_tf_bias: Literal["BULLISH", "BEARISH", "RANGING"]
    explanation: str


