from __future__ import annotations

import math
from typing import Dict, List, Tuple

import pandas as pd

from market_data.models import Candle, DataQualityReport, QuoteTick, Timeframe


def sanitize_and_deduplicate(
    candles: List[Candle],
    timeframe: Timeframe,
) -> Tuple[List[Candle], DataQualityReport]:
    """
    Validate OHLCV values, remove duplicate timestamps, sort chronologically,
    and detect missing timeframe intervals without fabricating fake bars.
    """
    if not candles:
        return [], DataQualityReport(
            total_candles=0,
            duplicates_removed=0,
            invalid_candles_dropped=0,
            missing_intervals=0,
        )

    deduped: Dict[int, Candle] = {}
    duplicates_removed = 0
    invalid_dropped = 0

    for c in candles:
        vals = (c.open, c.high, c.low, c.close)
        if not all(math.isfinite(v) and v > 0 for v in vals):
            invalid_dropped += 1
            continue
        if c.high < c.low:
            invalid_dropped += 1
            continue

