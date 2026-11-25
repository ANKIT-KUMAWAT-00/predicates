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


TF_ROLES = {
    Timeframe.M1: "Entry & execution",
    Timeframe.M5: "Short-term structure",
    Timeframe.M15: "Trend confirmation",
    Timeframe.H1: "Larger market direction",
}


def analyze_multi_timeframe(
    candles_by_tf: Dict[Timeframe, List[Candle]],
    structures_by_tf: Dict[Timeframe, MarketStructureOutput] | None = None,
) -> MultiTimeframeOutput:
    """
    Evaluate 1m, 5m, 15m, and 1h market structure together and explicitly
    detect retracements vs aligned trends without treating lower-TF bounces as reversals.
    """
    ordered = [Timeframe.H1, Timeframe.M15, Timeframe.M5, Timeframe.M1]
    structs: Dict[Timeframe, MarketStructureOutput] = {}

    for tf in ordered:
        if structures_by_tf and tf in structures_by_tf:
            structs[tf] = structures_by_tf[tf]
        else:
            structs[tf] = analyze_market_structure(candles_by_tf.get(tf, []), tf)

    biases = [
        TimeframeBias(
            timeframe=tf.value,
            role=TF_ROLES[tf],
            structure=structs[tf].trend_structure,
            last_sequence=structs[tf].sequence[-4:],
        )
        for tf in ordered
    ]

