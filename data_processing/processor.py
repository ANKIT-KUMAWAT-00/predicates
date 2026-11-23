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

        aligned_ts = timeframe.align_timestamp(int(c.time))
        normalized = c.model_copy(
            update={
                "time": aligned_ts,
                "high": max(c.open, c.high, c.low, c.close),
                "low": min(c.open, c.high, c.low, c.close),
                "timeframe": timeframe,
            }
        )
        if aligned_ts in deduped:
            duplicates_removed += 1
            existing = deduped[aligned_ts]
            # Prefer closed candle or higher tick_count / volume
            if (not existing.is_closed and normalized.is_closed) or (
                normalized.tick_count >= existing.tick_count
            ):
                deduped[aligned_ts] = normalized
        else:
            deduped[aligned_ts] = normalized

    sorted_candles = [deduped[t] for t in sorted(deduped.keys())]
    missing_ts: List[int] = []
    step = timeframe.seconds

    for i in range(1, len(sorted_candles)):
        prev_t = sorted_candles[i - 1].time
        curr_t = sorted_candles[i].time
        diff = curr_t - prev_t
        if diff > step:
            gap_bars = (diff // step) - 1
            # Flag up to 200 gap timestamps so weekend closures don't bloat payload
            if gap_bars <= 20:
                for k in range(1, gap_bars + 1):
                    missing_ts.append(prev_t + k * step)
            else:
                missing_ts.append(prev_t + step)

    report = DataQualityReport(
        total_candles=len(sorted_candles),
        duplicates_removed=duplicates_removed,
        invalid_candles_dropped=invalid_dropped,
        missing_intervals=len(missing_ts),
        missing_timestamps=missing_ts[:100],
        first_timestamp=sorted_candles[0].time if sorted_candles else None,
        last_timestamp=sorted_candles[-1].time if sorted_candles else None,
    )
    return sorted_candles, report


def resample_candles(
    base_candles: List[Candle],
    target_tf: Timeframe,
    provider: str,
    symbol: str,
) -> List[Candle]:
    """Aggregate lower-timeframe candles (e.g. 1m) into a higher timeframe."""
    if not base_candles:
        return []
    if target_tf == Timeframe.M1:
        return [c.model_copy(update={"timeframe": Timeframe.M1}) for c in base_candles]

    buckets: Dict[int, List[Candle]] = {}
    for c in base_candles:
        bucket_ts = target_tf.align_timestamp(c.time)
        buckets.setdefault(bucket_ts, []).append(c)

    result: List[Candle] = []
    step = target_tf.seconds
    for bucket_ts in sorted(buckets.keys()):
        group = sorted(buckets[bucket_ts], key=lambda x: x.time)
        is_closed = all(g.is_closed for g in group) and (
            group[-1].time + group[-1].timeframe.seconds >= bucket_ts + step
        )
        result.append(
            Candle(
                time=bucket_ts,
                open=group[0].open,
                high=max(g.high for g in group),
                low=min(g.low for g in group),
                close=group[-1].close,
                volume=round(sum(g.volume for g in group), 4),
                tick_count=sum(g.tick_count for g in group),
                is_closed=is_closed,
                provider=provider,
                symbol=symbol,
                timeframe=target_tf,
            )
        )
    return result


def apply_tick_to_candles(
    candles: List[Candle],
    tick: QuoteTick,
    timeframe: Timeframe,
) -> Tuple[List[Candle], Candle]:
    """Update the active forming candle or open a new timeframe bar from a live QuoteTick."""
    tick_sec = int(tick.timestamp_ms // 1000)
    bar_ts = timeframe.align_timestamp(tick_sec)
    price = tick.mid

    if candles and candles[-1].time == bar_ts:
        curr = candles[-1]
        updated = curr.model_copy(
            update={
                "high": round(max(curr.high, price), 4),
                "low": round(min(curr.low, price), 4),
                "close": round(price, 4),
                "volume": round(curr.volume + max(tick.volume, 1.0), 4),
                "tick_count": curr.tick_count + 1,
                "is_closed": False,
            }
        )
        candles[-1] = updated
        return candles, updated

    if candles and candles[-1].time < bar_ts:
        candles[-1] = candles[-1].model_copy(update={"is_closed": True})

    new_bar = Candle(
        time=bar_ts,
        open=round(price, 4),
        high=round(price, 4),
        low=round(price, 4),
        close=round(price, 4),
        volume=round(max(tick.volume, 1.0), 4),
        tick_count=1,
        is_closed=False,
        provider=tick.provider,
        symbol=tick.symbol,
        timeframe=timeframe,
    )
    candles.append(new_bar)
    return candles, new_bar


def candles_to_dataframe(candles: List[Candle]) -> pd.DataFrame:
    """Convert canonical Candle list into a UTC-indexed pandas DataFrame."""
    if not candles:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "tick_count", "is_closed"])
    df = pd.DataFrame([c.model_dump() for c in candles])
    df = df.sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    return df
