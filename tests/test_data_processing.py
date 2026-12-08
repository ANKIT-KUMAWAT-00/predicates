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


def test_resample_1m_to_5m():
    base = [
        Candle(time=1700000100 + i * 60, open=2000 + i, high=2005 + i, low=1998 + i, close=2001 + i, volume=2.0, tick_count=3, is_closed=True)
        for i in range(5)
    ]
    m5 = resample_candles(base, Timeframe.M5, "swissquote", "XAU/USD")
    assert len(m5) == 1
    assert m5[0].open == 2000
    assert m5[0].high == 2009
    assert m5[0].low == 1998
    assert m5[0].close == 2005
    assert m5[0].volume == 10.0
    assert m5[0].tick_count == 15


def test_apply_tick_updates_and_rolls_candle():
    candles = []
    t1 = QuoteTick.from_bid_ask("swissquote", "XAU/USD", 3750.0, 3750.5, timestamp_ms=1700000110_000)
    candles, bar1 = apply_tick_to_candles(candles, t1, Timeframe.M1)
    assert len(candles) == 1
    assert bar1.close == 3750.25
    assert not bar1.is_closed

    t2 = QuoteTick.from_bid_ask("swissquote", "XAU/USD", 3751.0, 3751.5, timestamp_ms=1700000130_000)
    candles, bar2 = apply_tick_to_candles(candles, t2, Timeframe.M1)
    assert len(candles) == 1
    assert bar2.high == 3751.25
    assert bar2.tick_count == 2

    t3 = QuoteTick.from_bid_ask("swissquote", "XAU/USD", 3749.0, 3749.5, timestamp_ms=1700000165_000)
    candles, bar3 = apply_tick_to_candles(candles, t3, Timeframe.M1)
    assert len(candles) == 2
    assert candles[0].is_closed is True
    assert bar3.open == 3749.25
