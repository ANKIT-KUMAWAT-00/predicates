from __future__ import annotations

from data_processing.processor import (
    apply_tick_to_candles,
    resample_candles,
    sanitize_and_deduplicate,
)
from market_data.models import Candle, QuoteTick, Timeframe


def test_sanitize_deduplicates_drops_invalid_and_flags_gaps():
    candles = [
        Candle(time=1700000000, open=2000, high=2002, low=1999, close=2001, volume=10, tick_count=5, is_closed=True),
        Candle(time=1700000000, open=2000, high=2003, low=1999, close=2002, volume=15, tick_count=8, is_closed=True),
        Candle(time=1700000060, open=-5, high=2000, low=1998, close=1999, volume=1, tick_count=1, is_closed=True),
        # Skip 1700000060 & 1700000120 -> gap
        Candle(time=1700000180, open=2002, high=2005, low=2001, close=2004, volume=12, tick_count=6, is_closed=True),
    ]
    cleaned, report = sanitize_and_deduplicate(candles, Timeframe.M1)
    assert len(cleaned) == 2
    assert report.duplicates_removed == 1
    assert report.invalid_candles_dropped == 1
    assert report.missing_intervals == 2
    assert cleaned[0].close == 2002


