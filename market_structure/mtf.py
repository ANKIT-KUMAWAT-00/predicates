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

    h1 = structs[Timeframe.H1].trend_structure
    m15 = structs[Timeframe.M15].trend_structure
    m5 = structs[Timeframe.M5].trend_structure
    m1 = structs[Timeframe.M1].trend_structure

    # Higher timeframe consensus (1H + 15M)
    if h1 == "BULLISH" and m15 == "BULLISH":
        htf: Literal["BULLISH", "BEARISH", "RANGING"] = "BULLISH"
    elif h1 == "BEARISH" and m15 == "BEARISH":
        htf = "BEARISH"
    elif h1 in {"BULLISH", "BEARISH"} and m15 == "RANGING":
        htf = h1
    else:
        htf = "RANGING"

    # Lower timeframe consensus (5M + 1M)
    if m5 == "BULLISH" and m1 == "BULLISH":
        ltf: Literal["BULLISH", "BEARISH", "RANGING"] = "BULLISH"
    elif m5 == "BEARISH" and m1 == "BEARISH":
        ltf = "BEARISH"
    elif m5 in {"BULLISH", "BEARISH"}:
        ltf = m5
    else:
        ltf = m1

    if htf == "BULLISH" and ltf == "BULLISH":
        state: MultiTimeframeOutput.__fields__["alignment_state"].annotation = "ALIGNED_BULLISH"  # type: ignore
        conflict = False
        explanation = "All timeframes (1H, 15M, 5M, 1M) align bullish."
    elif htf == "BEARISH" and ltf == "BEARISH":
        state = "ALIGNED_BEARISH"
        conflict = False
        explanation = "Higher and lower timeframes align bearish."
    elif htf == "BEARISH" and ltf == "BULLISH":
        state = "PULLBACK_IN_BEARISH_TREND"
        conflict = True
        explanation = (
            f"1H ({h1}) / 15M ({m15}) remain bearish while 5M ({m5}) / 1M ({m1}) turned bullish: "
            "potential short-term bullish retracement inside a larger bearish structure (not a confirmed reversal)."
        )
    elif htf == "BULLISH" and ltf == "BEARISH":
        state = "PULLBACK_IN_BULLISH_TREND"
        conflict = True
        explanation = (
            f"1H ({h1}) / 15M ({m15}) remain bullish while 5M ({m5}) / 1M ({m1}) turned bearish: "
            "potential short-term bearish pullback inside a larger bullish structure (not a confirmed reversal)."
        )
    else:
        state = "CONFLICTED_RANGING"
        conflict = h1 != m15 or m5 != m1
        explanation = (
            f"Timeframes show mixed or ranging structure (1H={h1}, 15M={m15}, 5M={m5}, 1M={m1}). "
            "Wait for clearer HTF/LTF alignment."
        )

    return MultiTimeframeOutput(
        biases=biases,
        alignment_state=state,
        conflict_detected=conflict,
        higher_tf_bias=htf,
        lower_tf_bias=ltf,
        explanation=explanation,
    )
